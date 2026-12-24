#define RP(k) __syncthreads()  // the phase barriers are needed either way
// Route prior (SPEEDY_FC_ROUTE_PRIOR, changes which experts run): an expert whose groups all sit on the cards gets a bonus
// on its logit for the top-10; the weights stay those of the plain logits. Decode steps only, as in the older engine part.
// Compiled for Flash-Next alone: the other models' kernels keep their parameters and code.
#define FC_RP_CAT2(a, b) a##b
#define FC_RP_CAT(a, b) FC_RP_CAT2(a, b)
#define FC_RP_Qwen38_FlashNext 1
#if FC_RP_CAT(FC_RP_, FC_MODEL)
#define FC_ROUTE_PRIOR 1
#define FC_RP_PARAM , const unsigned char* __restrict__ whole, float bonus
#define FC_RP_ARG(L) , (L).whole, route_bonus_
#define FC_RP_NONE , nullptr, 0.f
// the value experts are picked by (a broken logit counts as the lowest, so that real experts are always picked)
__device__ __forceinline__ float rp_score(float x, const unsigned char* whole, float bonus, int e) {
    return whole ? fmaxf(x, -1e30f) + (whole[e] ? bonus : 0.f) : x;
}
#else
#define FC_ROUTE_PRIOR 0
#define FC_RP_PARAM
#define FC_RP_ARG(L)
#define FC_RP_NONE
#endif
// Router v4: (a) k_topk_rows: one block per row, top-10 by per-warp redux.sync + parallel ranking of the 160
// candidates (ties by index), renormalized weights -> gsel/gw [MAXM][10] and the shared gate -> gsh[MAXM];
// (b) k_jobs: one block builds the jobs of all rows (hit experts' local groups in (expert, group) order + shared).
__global__ void __launch_bounds__(NE) k_topk_rows(const float* __restrict__ lg, int nsplit, int* __restrict__ gsel,
                                                   float* __restrict__ gw, float* __restrict__ gsh, int* __restrict__ stats,
                                                   int split_rows FC_RP_PARAM) {
    __shared__ unsigned ck[NWE * TOPK];
    __shared__ int ci2[NWE * TOPK];
    __shared__ float wv[TOPK];
    __shared__ int wi[TOPK];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, t = blockIdx.x;
    float x = 0.f;
    for (int sp = 0; sp < nsplit; sp++) x += lg[((size_t)sp * split_rows + t) * RROWS + e];
    if (e == 0) {
        float xs = 0.f;
        for (int sp = 0; sp < nsplit; sp++) xs += lg[((size_t)sp * split_rows + t) * RROWS + NE];
        gsh[t] = sigm(xs);
    }
    // 10 rounds of a block-wide argmax: per warp redux.sync max + lowest lane, the 16 warp winners (double-buffered
    // smem) compared by every thread (ties: lower index) - one barrier per round
#if FC_ROUTE_PRIOR
    unsigned key = fkey(rp_score(x, whole, bonus, e));
#else
    unsigned key = fkey(x);
#endif
    for (int k = 0; k < TOPK; k++) {
        const unsigned M = __reduce_max_sync(0xffffffffu, key);
        const int l = __ffs(__ballot_sync(0xffffffffu, key == M)) - 1;
        if (lane == 0) { ck[(k & 1) * NWE + warp] = M; ci2[(k & 1) * NWE + warp] = warp * 32 + l; }
        __syncthreads();
        unsigned bk = ck[(k & 1) * NWE];
        int bi = ci2[(k & 1) * NWE];
#pragma unroll
        for (int w2 = 1; w2 < NWE; w2++) {
            const unsigned k2 = ck[(k & 1) * NWE + w2];
            if (k2 > bk) { bk = k2; bi = ci2[(k & 1) * NWE + w2]; }  // same key: the lower warp (lower index) wins
        }
        if (bi == e) key = 0u;
#if FC_ROUTE_PRIOR
        if (whole && bi == e) wv[k] = x;  // the plain logit
        if (e == 0) { if (!whole) wv[k] = kfloat(bk); wi[k] = bi; }
#else
        if (e == 0) { wv[k] = kfloat(bk); wi[k] = bi; }
#endif
    }
    __syncthreads();
    if (e < 32) {
#if FC_ROUTE_PRIOR
        float top = wv[0];
        if (whole)
            for (int k = 1; k < TOPK; k++) top = fmaxf(top, wv[k]);
        const float v = e < TOPK ? __expf(wv[e] - top) : 0.f;
#else
        const float v = e < TOPK ? __expf(wv[e] - wv[0]) : 0.f;
#endif
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (e < TOPK) {
            gsel[t * TOPK + e] = wi[e];
            gw[t * TOPK + e] = v / tot;
            if (stats) atomicAdd(stats + wi[e], 1);
        }
    }
}
// k_jobs (grouped rows) on gridDim.x blocks: every block derives the same hit set and job offsets
// (one thread per expert, the same scan), then writes the job records and row lists of its slice of the experts only
// (block b: experts [b * NE / nb, (b + 1) * NE / nb); the shared expert: the last block). Outputs identical to k_jobs
// with jrow (bit-identical job list, rows and weights).
__global__ void __launch_bounds__(NE) k_jobs_p(int m, const int* __restrict__ gmap, const char* __restrict__ groups,
                                                ColdTab ct, int ndev, const int* __restrict__ gsel,
                                                const float* __restrict__ gw, const float* __restrict__ gsh,
                                                MoeJob* __restrict__ jobs, float* __restrict__ jw, int* __restrict__ njobs,
                                                unsigned* __restrict__ coldcnt, int* __restrict__ jrow) {
    __shared__ float wsel[MAXM][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[MAXM];
    __shared__ int shg[NGRP];
    __shared__ int wtot[NWE];
    constexpr int KSL = MAXM + 4;
    __shared__ __align__(4) signed char ksel[NE][KSL];
    __shared__ int jst[NE + 1], jct[NE + 1], hl[NE + 1], nhit;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, nb = gridDim.x, b = blockIdx.x;
    const int e0 = b * NE / nb, e1 = (b + 1) * NE / nb;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) gm[g] = gmap[e * NGRP + g];
    hitm[e] = 0;
    for (int i = 0; i < KSL / 4; i++) reinterpret_cast<int*>(ksel[e])[i] = -1;
    if (e < m) shw[e] = gsh[e];
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    if (e == 0) nhit = 0;
    __syncthreads();
    if (e < m * TOPK) {
        const int tt = e / TOPK, k = e % TOPK;
        const int id = gsel[tt * TOPK + k];
        wsel[tt][k] = gw[tt * TOPK + k];
        hitm[id] = 1;
        ksel[id][tt] = (signed char)k;
    }
    __syncthreads();
    int c = 0;
    if (hitm[e])
#pragma unroll
        for (int g = 0; g < NGRP; g++) c += gm[g] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w = 0; w < NWE; w++) { if (w < warp) base += wtot[w]; total += wtot[w]; }
    auto rec = [&](int j, int li, int shg_g = -1) {
        jobs[j] = grp_job(groups, li, ndev, ct, coldcnt, gmap, shg_g);
    };
    if (c && e >= e0 && e < e1) {
        int j = base + inc - c;
        jst[e] = j; jct[e] = c;
#pragma unroll
        for (int g = 0; g < NGRP; g++) if (gm[g] >= 0) rec(j++, gm[g]);
        hl[atomicAdd(&nhit, 1)] = e;
    }
    if (e == 0 && b == nb - 1) {
        int ns = 0, j = total;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail)
        for (int g = 0; g < NGRP; g++) if (shg[g] >= 0) { rec(j++, shg[g], g); ns++; }
        jst[NE] = total; jct[NE] = ns;
        if (ns) hl[atomicAdd(&nhit, 1)] = NE;
        *njobs = total + ns;
    }
    __syncthreads();
    for (int h = warp; h < nhit; h += NWE) {
        const int ex = hl[h];
        const bool shared = ex == NE;
        const int tt = lane;
        float w = 0.f;
        bool hit = false;
        if (tt < m) {
            if (shared) { w = shw[tt]; hit = true; }
            else { const int k = ksel[ex][tt]; if (k >= 0) { w = wsel[tt][k]; hit = true; } }
        }
        const unsigned msk = __ballot_sync(0xffffffffu, hit);
        const int nr = __popc(msk), pos = __popc(msk & ((1u << lane) - 1u));
        for (int q = 0; q < jct[ex]; q++) {
            const int j = jst[ex] + q;
            if (hit) { jrow[j * (MAXM + 1) + 1 + pos] = tt; jw[j * MAXM + pos] = w; }
            if (lane == 0) jrow[j * (MAXM + 1)] = nr;
        }
    }
}

// Router v5 (decode, m <= 8, INT8 router): router GEMV + top-10 + job list in one kernel (was 3 launches:
// gemv_w8 8.0 + k_topk_rows 5.5 + k_jobs 4.8 us per layer at m = 4). GEMV: grid (9 tile quads, 5 K splits) x 16
// warps, warp = (16-row tile, 128-k group); the 4 groups of a split are summed by one warp in gemv_w8_kernel's
// order (its 5 warps x 4 groups, acc += c * sg, then warps 1..4 added in order): logits bit-identical to gemv_w8.
// The last block to finish adds the 5 splits, takes the top-10 of each row with one warp per row (lowest index on
// ties, as k_topk_rows) and builds the jobs (k_jobs).
constexpr int RF_TILES = RROWS / 16, RF_SPLIT = H / 128 / 4;  // QFN 33 / 5, Qwen4-35B 17 / 4
static_assert(RROWS % 16 == 0 && (H / 128) % 4 == 0 && NE <= 512, "k_route_f: tiles / K splits / one thread per expert");
__global__ void __launch_bounds__(512) k_route_f(const uint4* __restrict__ q, const bf16* __restrict__ s,
                                                 const bf16* __restrict__ x, int m, float* __restrict__ part,
                                                 unsigned* __restrict__ cnt, float* __restrict__ lg,
                                                 int* __restrict__ gsel, float* __restrict__ gw, float* __restrict__ gsh,
                                                 int* __restrict__ stats, const int* __restrict__ gmap,
                                                 const char* __restrict__ groups, ColdTab ct, int ndev,
                                                 MoeJob* __restrict__ jobs, float* __restrict__ jw,
                                                 int* __restrict__ njobs, unsigned* __restrict__ coldcnt FC_RP_PARAM) {
    constexpr int K = H, groupsK = K >> 7;
    __shared__ float cs[16][32][4];
    __shared__ float sgs[16][32][2];
    __shared__ unsigned s_last;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    const int g = lane >> 2, t = lane & 3;
    {
        const int tile = blockIdx.x * 4 + (warp >> 2), gi = blockIdx.y * 4 + (warp & 3);
        if (tile < RF_TILES) {
            const uint4* qp = q + (size_t)tile * (K >> 5) * 32 + lane;
            const bf16* sp = s + (size_t)tile * groupsK * 16;
            const bool act = g < m;
            const bf16* xr = x + (size_t)(act ? g : 0) * H + 2 * t;
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 128 + (i * 2 + h) * 16;
                    uint32_t a[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], a);
                    // x loaded unconditionally (xr is clamped to row 0), the value selected after: the loads
                    // no longer sit behind a branch per k-step (same values)
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + k0));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + k0 + 8));
                    const uint32_t b0 = act ? f2h2(f0.x, f0.y) : 0u, b1 = act ? f2h2(f1.x, f1.y) : 0u;
                    mma16(c, a, b0, b1);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) cs[warp][lane][i] = c[i];
            sgs[warp][lane][0] = __bfloat162float(sp[gi * 16 + g]);
            sgs[warp][lane][1] = __bfloat162float(sp[gi * 16 + g + 8]);
        }
        __syncthreads();
        if (tile < RF_TILES && (warp & 3) == 0) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float sg = sgs[warp + j][lane][0], sg8 = sgs[warp + j][lane][1];
                acc[0] += cs[warp + j][lane][0] * sg;
                acc[1] += cs[warp + j][lane][1] * sg;
                acc[2] += cs[warp + j][lane][2] * sg8;
                acc[3] += cs[warp + j][lane][3] * sg8;
            }
            *reinterpret_cast<float4*>(part + (((size_t)blockIdx.y * RF_TILES + tile) * 32 + lane) * 4) =
                make_float4(acc[0], acc[1], acc[2], acc[3]);
        }
    }
    __syncthreads();
    if (e == 0) {
        __threadfence();
        s_last = atomicAdd(cnt, 1u) == gridDim.x * gridDim.y - 1;
    }
    __syncthreads();
    if (!s_last) return;
    // ---- last block: logits, top-10 per row, jobs
    __shared__ float lgs[8][RROWS];
    __shared__ float wsel[8][TOPK];
    __shared__ int hitm[NE];
    __shared__ float shw[8];
    __shared__ int shg[NGRP];
    __shared__ int wtot[16];
    __shared__ __align__(8) signed char ksel[NE][8];
    constexpr bool RF_ALL = NE == 512;  // one thread per expert (QFN); fewer experts: threads e >= NE hold none
    const bool eh = RF_ALL || e < NE;
    int gm[NGRP];
#pragma unroll
    for (int gg = 0; gg < NGRP; gg++) gm[gg] = eh ? gmap[e * NGRP + gg] : -1;
    if (eh) {
        hitm[e] = 0;
        *reinterpret_cast<unsigned long long*>(ksel[e]) = ~0ull;
    }
    if (e >= 32 && e < 32 + NGRP) shg[e - 32] = gmap[NE * NGRP + e - 32];
    constexpr int RF_IT = (RF_TILES * 32 + 511) / 512;
    float4 pv[RF_IT][RF_SPLIT];  // all partial loads in flight at once
#pragma unroll
    for (int u = 0; u < RF_IT; u++) {
        const int it = e + u * 512;
        if (it < RF_TILES * 32)
#pragma unroll
            for (int ks = 0; ks < RF_SPLIT; ks++)
                pv[u][ks] = __ldcg(reinterpret_cast<const float4*>(part + ((size_t)ks * RF_TILES * 32 + it) * 4));
    }
#pragma unroll
    for (int u = 0; u < RF_IT; u++) {
        const int it = e + u * 512;
        if (it >= RF_TILES * 32) continue;
        const int tile = it >> 5, ln = it & 31;
        float4 a = pv[u][0];
#pragma unroll
        for (int ks = 1; ks < RF_SPLIT; ks++) {
            const float4 b = pv[u][ks];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        const int gg = ln >> 2, tt = ln & 3, n0 = 2 * tt, n1 = 2 * tt + 1, r0 = tile * 16 + gg;
        if (n0 < m) { lgs[n0][r0] = a.x; lgs[n0][r0 + 8] = a.z; lg[(size_t)n0 * RROWS + r0] = a.x; lg[(size_t)n0 * RROWS + r0 + 8] = a.z; }
        if (n1 < m) { lgs[n1][r0] = a.y; lgs[n1][r0 + 8] = a.w; lg[(size_t)n1 * RROWS + r0] = a.y; lg[(size_t)n1 * RROWS + r0 + 8] = a.w; }
    }
    __syncthreads();
    if (warp < m) {  // top-10 of row `warp`: lane holds experts lane + 32 i; 10 rounds of warp max + lowest index
        const int tr = warp;
        unsigned key[NWE];
#pragma unroll
#if FC_ROUTE_PRIOR
        for (int i = 0; i < NWE; i++) key[i] = fkey(rp_score(lgs[tr][lane + 32 * i], whole, bonus, lane + 32 * i));
#else
        for (int i = 0; i < NWE; i++) key[i] = fkey(lgs[tr][lane + 32 * i]);
#endif
        unsigned lm = key[0];
        int li = 0;
#pragma unroll
        for (int i = 1; i < NWE; i++) if (key[i] > lm) { lm = key[i]; li = i; }
        float myv = 0.f, top = 0.f;
        int myi = 0;
        for (int k = 0; k < TOPK; k++) {
            const unsigned M = __reduce_max_sync(0xffffffffu, lm);
            const unsigned I = __reduce_min_sync(0xffffffffu, lm == M ? (unsigned)(lane + 32 * li) : 0xffffffffu);
            if (k == 0) top = kfloat(M);
            if (lane == k) { myv = kfloat(M); myi = (int)I; }
            if (lane == (int)(I & 31)) {
#pragma unroll
                for (int i = 0; i < NWE; i++) if (i == li) key[i] = 0u;
                lm = key[0]; li = 0;
#pragma unroll
                for (int i = 1; i < NWE; i++) if (key[i] > lm) { lm = key[i]; li = i; }
            }
        }
#if FC_ROUTE_PRIOR
        if (whole) {  // the weights: plain logits, against the largest of the ten
            myv = top = lane < TOPK ? lgs[tr][myi] : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        }
#endif
        const float v = lane < TOPK ? __expf(myv - top) : 0.f;
        float tot = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane < TOPK) {
            const float wgt = v / tot;
            gsel[tr * TOPK + lane] = myi;
            gw[tr * TOPK + lane] = wgt;
            wsel[tr][lane] = wgt;
            hitm[myi] = 1;
            ksel[myi][tr] = (signed char)lane;
            if (stats) atomicAdd(stats + myi, 1);
        }
        if (lane == 0) {
            const float sh = sigm(0.f + lgs[tr][NE]);
            gsh[tr] = sh;
            shw[tr] = sh;
        }
    }
    __syncthreads();
    int c = 0;
    if (eh && hitm[e])
#pragma unroll
        for (int gg = 0; gg < NGRP; gg++) c += gm[gg] >= 0;
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += n;
    }
    if (lane == 31) wtot[warp] = inc;
    __syncthreads();
    int base = 0, total = 0;
    for (int w2 = 0; w2 < 16; w2++) { if (w2 < warp) base += wtot[w2]; total += wtot[w2]; }
    auto emit = [&](int ex, int j, bool shared) {
        for (int gg = 0; gg < NGRP; gg++) {
            const int li = shared ? shg[gg] : gm[gg];
            if (li < 0) continue;
            MoeJob jb = grp_job(groups, li, ndev, ct, coldcnt, gmap, shared ? gg : -1);
            jobs[j] = jb;
            for (int tt = 0; tt < m; tt++) {
                float w = 0.f;
                if (shared) w = shw[tt];
                else if (ksel[ex][tt] >= 0) w = wsel[tt][ksel[ex][tt]];
                jw[j * MAXM + tt] = w;
            }
            j++;
        }
    };
    if (c) emit(e, base + inc - c, false);
    if (e == 0) {
        int ns = 0;
        for (int gg = 0; gg < NGRP; gg++) ns += shg[gg] >= 0;
        // (KEEP: the shared expert's groups go last; k_moe_dn WF 1 / 5 finds its INT8 records as the list tail)
        emit(NE, total, true);
        *njobs = total + ns;
        *cnt = 0u;
    }
}

// high bits of an INT6 matrix [N][K] (2-bit fields, 16 per word in column order) -> one uint2 per uint4 of the
// repack_w4 layout (the low words): word x of the uint2 holds the uint4's words 0 (A) / 1 (B), y words 2 / 3; slot n of a
// low word (repack_w4: nibble n) gets its 2 bits at, A: 4 + 2n (n < 4) / 20 + 2 (n - 4), B: {0, 2, 12, 14}[n & 3] + 16 (n >> 2)
// (gemv_h16.cuh xh_dequant_i6, prompt_kernels.cuh q_dequant_i6)
__device__ __forceinline__ uint32_t i6_src_hi(const uint32_t* q, int K, int row, int k) {
    return (q[(size_t)row * (K >> 4) + (k >> 4)] >> (2 * (k & 15))) & 3u;
}
__global__ void k_i6_hi(const uint32_t* __restrict__ src, int N, int K, uint2* __restrict__ dst) {
    const size_t u = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (u >= (size_t)N * K / 32) return;
    uint32_t out[2] = {0u, 0u};
    const int chunks = K >> 6;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const size_t idx = 4 * u + j;  // the low word's index (repack_w4_kernel)
        const int lane = (idx >> 2) & 31;
        const size_t chunk_id = idx >> 7;
        const int r = chunk_id / chunks, c = chunk_id % chunks;
        const int g = lane >> 2, t = lane & 3;
        const int k0 = c * 64 + j * 16 + 2 * t, row = r * 16 + g;
        const uint32_t sl[8] = {i6_src_hi(src, K, row, k0), i6_src_hi(src, K, row + 8, k0), i6_src_hi(src, K, row, k0 + 8),
                                i6_src_hi(src, K, row + 8, k0 + 8), i6_src_hi(src, K, row, k0 + 1), i6_src_hi(src, K, row + 8, k0 + 1),
                                i6_src_hi(src, K, row, k0 + 9), i6_src_hi(src, K, row + 8, k0 + 9)};
        constexpr int pb[4] = {0, 2, 12, 14};
        uint32_t o = 0;
#pragma unroll
        for (int n = 0; n < 8; n++) o |= sl[n] << ((j & 1) == 0 ? (n < 4 ? 4 + 2 * n : 20 + 2 * (n - 4)) : pb[n & 3] + 16 * (n >> 2));
        out[j >> 1] |= o;
    }
    dst[u] = make_uint2(out[0], out[1]);
}
// WF 2 / 3: the NF4 pair table in shared memory (built by the block; nullptr / no code for the other formats)
#define FC_NF4_TABLE_NOSYNC                     \
    uint32_t* nf4t = nullptr;                   \
    if constexpr (WF == 2 || WF == 3) {        \
        __shared__ uint32_t nf4t_s[256];        \
        nf4_table_init(nf4t_s);                 \
        nf4t = nf4t_s;                          \
    }                                           \
    (void)nf4t
#define FC_NF4_TABLE      \
    FC_NF4_TABLE_NOSYNC;  \
    if constexpr (WF == 2 || WF == 3) __syncthreads()
// gate_up of every job: one block per (16-row tile of the group's 256 GLU-interleaved rows, job), 4 warps split
// K = 2560; NT 8-token tiles. Epilogue: act = silu(gate) * up * jw[job][t] -> XH acth[job][t][128]. H16 numerics.
template <int WF>  // weight format (with_expert_format)
// min blocks per SM: same code, a ptxas schedule that is faster (mb_moedec 49 jobs: gu 22.2 -> 22.0 us,
// dn 15.5 -> 13.3 us; any min-blocks bound gives the dn schedule); bit-identical
// WF 4 (INT6, + 16 registers of preloaded high words): 8 blocks capped it at 64 registers with an 8 B
// spill; 5 blocks = 90 registers, no spill (mb_i6dec pair 49 jobs m 1 41.2 -> 40.3 us, m 4 42.6 -> 41.4, 66 jobs level;
// 7 / 6 blocks lose at 66 jobs)
__global__ void __launch_bounds__(128, WF == 4 ? 5 : 8) k_moe_gu(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                const float* __restrict__ jw, const __half* __restrict__ x,
                                                __half* __restrict__ acth, int m) {
    constexpr int NT = 1;
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const MoeJob jb = jobs[job];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 4;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int groups = H >> 7, chunks = H >> 6;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* qp = jb.gq + (size_t)r * chunks * 32 + lane;
    const __half* sp = jb.gs + (size_t)r * groups * 16;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = 8 * j + g < m ? 8 * j + g : 0;
        xr[j] = reinterpret_cast<const uint4*>(x + (size_t)tok * H + t4 * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (job_s8<WF>(jb.gq)) {  // INT8 shared-expert record (W8 layout; weights loaded per group)
        const uint4* q8 = job_untag(jb.gq) + (size_t)r * (H / 32) * 32 + lane;
        const bf16* s8 = reinterpret_cast<const bf16*>(jb.gs) + (size_t)r * groups * 16;
        // the next group's 4 uint4 + scales in flight while this one computes (a dependent load per chunk made the
        // shared-expert blocks the kernel's tail)
        uint4 nw[4];
        bf16 ns0 = bf16(0.f), ns8 = bf16(0.f);
        if (gb < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * gb + i) * 32);
            ns0 = s8[gb * 16 + g]; ns8 = s8[gb * 16 + g + 8];
        }
        for (int gi = gb; gi < ge; gi++) {
            const uint4 cw[4] = {nw[0], nw[1], nw[2], nw[3]};
            const float sg = __bfloat162float(ns0) * (16.f * kXhScale);
            const float sg8 = __bfloat162float(ns8) * (16.f * kXhScale);
            if (gi + 1 < ge) {
#pragma unroll
                for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * (gi + 1) + i) * 32);
                ns0 = s8[(gi + 1) * 16 + g]; ns8 = s8[(gi + 1) * 16 + g + 8];
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2 * gi + c;
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) { hacc[j][0] = hacc[j][1] = 0u; b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) xh_flush(acc[j], hacc[j], sg, sg8);
            }
        }
    } else {
    // all of the warp's weights and scales first (5 groups): one memory round trip, which matters for cold groups
    // read over PCIe from host memory
    constexpr int GW = groups / 4;
    uint4 wv[GW][2];
    uint2 hv[GW][2];  // WF 4: the high-bit words of wv (same index in the group's gate_up high plane)
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        wv[a2][0] = __ldg(qp + (size_t)(2 * gi) * 32);
        wv[a2][1] = __ldg(qp + (size_t)(2 * gi + 1) * 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.gq) + I6_GH_OFF) + (size_t)r * chunks * 32 + lane;
            hv[a2][0] = __ldg(hp + (size_t)(2 * gi) * 32);
            hv[a2][1] = __ldg(hp + (size_t)(2 * gi + 1) * 32);
        } else {
            hv[a2][0] = hv[a2][1] = make_uint2(0u, 0u);
        }
        sgv[a2][0] = __half2float(sp[gi * 16 + g]) * (kXhScale * wf_scale<WF>());
        sgv[a2][1] = __half2float(sp[gi * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
    }
    FC_NF4_TABLE;
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        const float sg = sgv[a2][0], sg8 = sgv[a2][1];
        const uint4 w0 = wv[a2][0], w1 = wv[a2][1];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? hv[a2][1] : hv[a2][0];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) { hacc[j][0] = hacc[j][1] = 0u; b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) xh_flush(acc[j], hacc[j], sg, sg8);
        }
    }
    }
    __shared__ float red[4][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp != 0) return;
    __half* ab = acth + (size_t)job * MAXM * GRP;
    const int col = r * 8 + g;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) store_xh(ab + (size_t)n0 * GRP, col, silu(acc[j][0]) * acc[j][2] * jw[job * MAXM + n0]);
        if (n1 < m) store_xh(ab + (size_t)n1 * GRP, col, silu(acc[j][1]) * acc[j][3] * jw[job * MAXM + n1]);
    }
}
// decode MoE down sums in exact fixed point (M1): every job's per-row term (h x sg, as xh_flush) is
// rounded once to a multiple of 2^-30 and added as an integer, so the sum of a row is independent of the job order and of
// how the jobs are split over warps (the job list is the union of all rows' experts); one conversion back at the end
constexpr float kDnFx = 1073741824.f, kDnFxInv = 1.f / 1073741824.f;
// nf: t x 0 summed = 0 while every term is finite, NaN after an inf / NaN term (the integer sums would hide it as a
// finite value): the kernels poison their outputs with it, so the non-finite guards still see a fault
__device__ __forceinline__ void xh_flush_fx(long long acc[4], uint32_t h[2], float sg, float sg8, float& nf) {
    const float2 lo = __half22float2(*reinterpret_cast<__half2*>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<__half2*>(&h[1]));
    const float t0 = lo.x * sg, t1 = lo.y * sg, t2 = hi.x * sg8, t3 = hi.y * sg8;
    acc[0] += __float2ll_rn(t0 * kDnFx);
    acc[1] += __float2ll_rn(t1 * kDnFx);
    acc[2] += __float2ll_rn(t2 * kDnFx);
    acc[3] += __float2ll_rn(t3 * kDnFx);
    nf += ((t0 * 0.f + t1 * 0.f) + (t2 * 0.f + t3 * 0.f));
    h[0] = h[1] = 0u;
}
template <bool FX, typename A>
__device__ __forceinline__ void dn_flush(A acc[4], uint32_t h[2], float sg, float sg8, float& nf) {
    if constexpr (FX) xh_flush_fx(acc, h, sg, sg8, nf);
    else xh_flush(acc, h, sg, sg8);
}
__device__ __forceinline__ float dn_out(float v) { return v; }
__device__ __forceinline__ float dn_out(long long v) { return __ll2float_rn(v) * kDnFxInv; }
// down of all jobs as ONE GEMV: N = 2560, K = 128 x njobs (job j's K slice = its 128 activations, already weighted).
// One block per 16-row tile, 8 warps split the jobs; partial sums -> part[t][2560] directly.
// FX (M1, SPEEDY_FC_ATTN_CHUNK=1 = full batch invariance): exact fixed-point sums (xh_flush_fx); FX = false:
// float sums, the default (a row's sum then depends on how the job list falls on the 8 warps)
template <bool FX, int WF>
__global__ void __launch_bounds__(256, 2) k_moe_dn(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                const __half* __restrict__ acth, float* __restrict__ part, int m) {
    constexpr int NT = 1;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 8;
    const int g = lane >> 2, t4 = lane & 3;
    const int nj = *njobs;
    // the 8 warps split the job list evenly; the sums are exact fixed point (xh_flush_fx), so a row's result does not
    // depend on how the list (the union of every row's experts) falls on the warps (M1)
    const int jb0 = warp * nj / nwarps, jb1 = (warp + 1) * nj / nwarps;
    using Acc = typename std::conditional<FX, long long, float>::type;
    float nf = 0.f;  // FX: non-finite flag (xh_flush_fx)
    __shared__ float nfb;
    if (FX && threadIdx.x == 0) nfb = 0.f;
    FC_NF4_TABLE_NOSYNC;
    if (FX || WF == 2 || WF == 3) __syncthreads();
    Acc acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
    if constexpr (wf_has_rec(WF) && WF != 4) {  // (INT6 keeps the mixed loop below: its routed words need the high-bit plane)
    // the INT8 shared-expert records are the tail of the job list (every job builder emits the shared expert's
    // groups last; see the job builders): the warp's routed jobs run a pipeline without the per-job format branch (no record registers), then
    // its records; same jobs in the same order with the same arithmetic as the mixed loop below (bit-identical)
    int rs = jb1;
    while (rs > jb0 && job_s8<WF>(jobs[rs - 1].gq)) rs--;
    uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = nw0;
    float ns0 = 0.f, ns8 = 0.f;
    if (jb0 < rs) {
        const MoeJob jb = jobs[jb0];
        const uint4* qp = jb.dq + (size_t)r * 2 * 32 + lane;
        nw0 = __ldg(qp); nw1 = __ldg(qp + 32);
        ns0 = __half2float(jb.ds[r * 16 + g]) * kXhScale; ns8 = __half2float(jb.ds[r * 16 + g + 8]) * kXhScale;
    }
    for (int jj = jb0; jj < rs; jj++) {
        const uint4 w0 = nw0, w1 = nw1;
        const float sg = ns0, sg8 = ns8;
        if (jj + 1 < rs) {
            const MoeJob jn = jobs[jj + 1];
            const uint4* qn = jn.dq + (size_t)r * 2 * 32 + lane;
            nw0 = __ldg(qn); nw1 = __ldg(qn + 32);
            ns0 = __half2float(jn.ds[r * 16 + g]) * kXhScale; ns8 = __half2float(jn.ds[r * 16 + g + 8]) * kXhScale;
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_w<WF>(words[q], a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], sg, sg8, nf);
        }
    }
    for (int jj = rs; jj < jb1; jj++) {  // records (<= NGRP per list)
        const MoeJob jr = jobs[jj];
        const uint4* q8n = jr.dq + (size_t)r * 4 * 32 + lane;
        const uint4 cw[4] = {__ldg(q8n), __ldg(q8n + 32), __ldg(q8n + 64), __ldg(q8n + 96)};
        const bf16* s8n = reinterpret_cast<const bf16*>(jr.ds);
        const float tg = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale), tg8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], tg, tg8, nf);
        }
    }
    } else {
    // software pipeline over the jobs: the next job's weights / scales are loaded while this one computes
    uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = nw0;
    float ns0 = 0.f, ns8 = 0.f;
    bool nq8 = false;  // the next job is an INT8 shared-expert record (WF 1): nw0, nw1, nx2, nx3 its 4 uint4
    uint4 nx2 = nw0, nx3 = nw0;
    uint2 nh0 = make_uint2(0u, 0u), nh1 = nh0;  // WF 4: the high-bit words of nw0 / nw1
    if (jb0 < jb1) {
        const MoeJob jb = jobs[jb0];
        nq8 = job_s8<WF>(jb.gq);
        if (nq8) {
            const uint4* q8n = jb.dq + (size_t)r * 4 * 32 + lane;
            nw0 = __ldg(q8n); nw1 = __ldg(q8n + 32); nx2 = __ldg(q8n + 64); nx3 = __ldg(q8n + 96);
            const bf16* s8n = reinterpret_cast<const bf16*>(jb.ds);
            ns0 = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale); ns8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
        } else {
        const uint4* qp = jb.dq + (size_t)r * 2 * 32 + lane;
        nw0 = __ldg(qp); nw1 = __ldg(qp + 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
            nh0 = __ldg(hp); nh1 = __ldg(hp + 32);
        }
        ns0 = __half2float(jb.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); ns8 = __half2float(jb.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
        }
    }
    for (int jj = jb0; jj < jb1; jj++) {
        const uint4 w0 = nw0, w1 = nw1, x2 = nx2, x3 = nx3;
        const uint2 h0 = nh0, h1 = nh1;
        const float sg = ns0, sg8 = ns8;
        const bool q8 = nq8;
        if (jj + 1 < jb1) {
            const MoeJob jn = jobs[jj + 1];
            const uint4* qn = jn.dq + (size_t)r * 2 * 32 + lane;
            nq8 = job_s8<WF>(jn.gq);
            if (nq8) {  // INT8 record: its W8 down tile (4 uint4 per lane), bf16 scales x 16
                const uint4* q8n = jn.dq + (size_t)r * 4 * 32 + lane;
                nw0 = __ldg(q8n); nw1 = __ldg(q8n + 32); nx2 = __ldg(q8n + 64); nx3 = __ldg(q8n + 96);
                const bf16* s8n = reinterpret_cast<const bf16*>(jn.ds);
                ns0 = __bfloat162float(s8n[r * 16 + g]) * (16.f * kXhScale); ns8 = __bfloat162float(s8n[r * 16 + g + 8]) * (16.f * kXhScale);
            } else {
            nw0 = __ldg(qn); nw1 = __ldg(qn + 32);
            if constexpr (WF == 4) {
                const uint2* hn = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jn.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
                nh0 = __ldg(hn); nh1 = __ldg(hn + 32);
            }
            ns0 = __half2float(jn.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); ns8 = __half2float(jn.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
            }
        }
        if (q8) {  // INT8 shared-expert record (weights / scales prefetched as above)
            const float tg = sg, tg8 = sg8;
            const uint4 cw[4] = {w0, w1, x2, x3};
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int tok = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                    hacc[j][0] = hacc[j][1] = 0u;
                    b0[j] = xr[c * 8];
                    b1[j] = xr[c * 8 + 1];
                }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], tg, tg8, nf);
            }
            continue;
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? h1 : h0;
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tok = 8 * j + g < m ? 8 * j + g : 0;
                const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + tok) * GRP + t4 * 16);
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[c * 8];
                b1[j] = xr[c * 8 + 1];
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) dn_flush<FX>(acc[j], hacc[j], sg, sg8, nf);
        }
    }
    }
    __shared__ Acc red[8][NT][32][4];
    if (FX && nf != 0.f) nfb = nf;  // (any thread: NaN)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp != 0) {
        return;
    }
    const int row0 = r * 16;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        const float pz = FX ? nfb : 0.f;  // NaN after a non-finite term in this block, else 0
        if (n0 < m) { part[(size_t)n0 * H + row0 + g] = dn_out(acc[j][0]) + pz; part[(size_t)n0 * H + row0 + g + 8] = dn_out(acc[j][2]) + pz; }
        if (n1 < m) { part[(size_t)n1 * H + row0 + g] = dn_out(acc[j][1]) + pz; part[(size_t)n1 * H + row0 + g + 8] = dn_out(acc[j][3]) + pz; }
    }
}

__device__ __forceinline__ int ld_nc_opaque(const int* p) {  // a load the compiler cannot hoist or CSE
    int v;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
// Grouped MoE for batched steps (m > 8): a job computes only the rows that picked its expert (jrow[job] = {count,
// rows...}), in 8-row tiles (up to 4, the tiles past the count skipped), instead of all m rows with zero weights.
// acth[job][slot][128] holds the job's rows compacted (slot = index in its row list). Per row the arithmetic is the
// same as k_moe_gu / k_moe_dn (same k order, same per-chunk fp16 sums and fp32 flushes, jobs in list order).
template <int WF>
__global__ void __launch_bounds__(128) k_moe_gu_g(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                  const int* __restrict__ jrow, const float* __restrict__ jw,
                                                  const __half* __restrict__ x, __half* __restrict__ acth) {
    constexpr int NT = 4;
    FC_NF4_TABLE;
    // the job count re-read per loop test (opaque load, not hoisted): held across the job body it was
    // the kernel's one spilled register (H 2048: 96 regs, 8 B stack); QFN (H 2560) does not spill and keeps the held form
    for (int job = blockIdx.y; job < ld_nc_opaque(njobs); job += gridDim.y) {  // grid y below the job bound: blocks loop
    const MoeJob jb = jobs[job];
    const int* rl = jrow + job * (MAXM + 1);
    const int cnt = rl[0], nt = (cnt + 7) >> 3;
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 4;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int groups = H >> 7, chunks = H >> 6;
    const int gb = warp * groups / nwarps;
    const uint4* qp = jb.gq + (size_t)r * chunks * 32 + lane;
    const __half* sp = jb.gs + (size_t)r * groups * 16;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int sl = 8 * j + g;
        const int tok = sl < cnt ? rl[1 + sl] : rl[1];
        xr[j] = reinterpret_cast<const uint4*>(x + (size_t)tok * H + t4 * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (job_s8<WF>(jb.gq)) {  // INT8 shared-expert record (as k_moe_gu)
        const uint4* q8 = job_untag(jb.gq) + (size_t)r * (H / 32) * 32 + lane;
        const bf16* s8 = reinterpret_cast<const bf16*>(jb.gs) + (size_t)r * groups * 16;
        const int ge = (warp + 1) * groups / nwarps;
        // the next group's 4 uint4 + scales in flight while this one computes (a dependent load per chunk made the
        // shared-expert blocks the kernel's tail)
        uint4 nw[4];
        bf16 ns0 = bf16(0.f), ns8 = bf16(0.f);
        if (gb < ge) {
#pragma unroll
            for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * gb + i) * 32);
            ns0 = s8[gb * 16 + g]; ns8 = s8[gb * 16 + g + 8];
        }
#pragma unroll 1
        for (int gi = gb; gi < ge; gi++) {
            const uint4 cw[4] = {nw[0], nw[1], nw[2], nw[3]};
            const float sg = __bfloat162float(ns0) * (16.f * kXhScale);
            const float sg8 = __bfloat162float(ns8) * (16.f * kXhScale);
            if (gi + 1 < ge) {
#pragma unroll
                for (int i = 0; i < 4; i++) nw[i] = __ldg(q8 + (size_t)(4 * (gi + 1) + i) * 32);
                ns0 = s8[(gi + 1) * 16 + g]; ns8 = s8[(gi + 1) * 16 + g + 8];
            }
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int ch = 2 * gi + c;
                const uint4 wa = cw[2 * c], wb = cw[2 * c + 1];
                uint32_t hacc[NT][2];
                uint4 b0[NT], b1[NT];
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    hacc[j][0] = hacc[j][1] = 0u;
                    if (j < nt) { b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
                }
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                    for (int j = 0; j < NT; j++)
                        if (j < nt) {
                            const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                            xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                        }
                }
#pragma unroll
                for (int j = 0; j < NT; j++) if (j < nt) xh_flush(acc[j], hacc[j], sg, sg8);
            }
        }
    } else {
    constexpr int GW = groups / 4;
    uint4 wv[GW][2];
    uint2 hv[GW][2];  // WF 4: the high-bit words of wv (same index in the group's gate_up high plane)
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        wv[a2][0] = __ldg(qp + (size_t)(2 * gi) * 32);
        wv[a2][1] = __ldg(qp + (size_t)(2 * gi + 1) * 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.gq) + I6_GH_OFF) + (size_t)r * chunks * 32 + lane;
            hv[a2][0] = __ldg(hp + (size_t)(2 * gi) * 32);
            hv[a2][1] = __ldg(hp + (size_t)(2 * gi + 1) * 32);
        } else {
            hv[a2][0] = hv[a2][1] = make_uint2(0u, 0u);
        }
        sgv[a2][0] = __half2float(sp[gi * 16 + g]) * (kXhScale * wf_scale<WF>());
        sgv[a2][1] = __half2float(sp[gi * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
    }
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        const float sg = sgv[a2][0], sg8 = sgv[a2][1];
        const uint4 w0 = wv[a2][0], w1 = wv[a2][1];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 wc = c ? w1 : w0;
            const uint2 hc = c ? hv[a2][1] : hv[a2][0];
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                hacc[j][0] = hacc[j][1] = 0u;
                if (j < nt) { b0[j] = xr[j][(size_t)ch * 8]; b1[j] = xr[j][(size_t)ch * 8 + 1]; }
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j < nt) {
                        const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                        xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) if (j < nt) xh_flush(acc[j], hacc[j], sg, sg8);
        }
    }
    }
    __shared__ float red[4][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
        if (j < nt)
#pragma unroll
            for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp == 0) {
    __half* ab = acth + (size_t)job * MAXM * GRP;
    const int col = r * 8 + g;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        if (j >= nt) break;
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < cnt) store_xh(ab + (size_t)n0 * GRP, col, silu(acc[j][0]) * acc[j][2] * jw[job * MAXM + n0]);
        if (n1 < cnt) store_xh(ab + (size_t)n1 * GRP, col, silu(acc[j][1]) * acc[j][3] * jw[job * MAXM + n1]);
    }
    }
    __syncthreads();
    }
}
// down: one block per 16 output rows, 8 warps split the job list (as k_moe_dn); each job's tiles cover only its rows,
// the fp32 sums live in shared memory per (warp, batch row) and are added over the warps in order at the end
template <bool FX, int WF>  // FX: exact fixed-point sums (as k_moe_dn)
__global__ void __launch_bounds__(256) k_moe_dn_g(const MoeJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                  const int* __restrict__ jrow, const __half* __restrict__ acth,
                                                  float* __restrict__ part, int m) {
    using Acc = typename std::conditional<FX, long long, float>::type;
    __shared__ Acc sacc[8][MAXM][16];
    __shared__ float nfb;  // FX: NaN after a non-finite term (xh_flush_fx), else 0
    float nf = 0.f;
    if (threadIdx.x == 0) nfb = 0.f;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 8;
    const int g = lane >> 2, t4 = lane & 3;
    for (int i = threadIdx.x; i < 8 * MAXM * 16; i += 256) (&sacc[0][0][0])[i] = 0;
    FC_NF4_TABLE_NOSYNC;
    __syncthreads();
    const int nj = *njobs;
    // the 8 warps split the job list evenly; the sums are exact fixed point (xh_flush_fx), so a row's result does not
    // depend on how the list (the union of every row's experts) falls on the warps (M1)
    const int jb0 = warp * nj / nwarps, jb1 = (warp + 1) * nj / nwarps;
    Acc (*sa)[16] = sacc[warp];
    // software pipeline: the next job's weights, scales, row count, first-tile rows and activations are loaded while
    // this one computes (the activation slot g is read even past the count: those MMA columns are discarded)
    struct Pre { uint4 w0, w1, w2, w3, b[4]; uint2 h0, h1; float s0, s8; int cnt, r0, r1; bool q8; };  // h0 / h1: WF 4
    auto load = [&](int jj, Pre& p) {
        const MoeJob jb = jobs[jj];
        p.q8 = job_s8<WF>(jb.gq);
        if (p.q8) {  // INT8 shared-expert record: W8 down tile r (4 uint4 per lane), bf16 scales x 16
            const uint4* q8p = jb.dq + (size_t)r * 4 * 32 + lane;
            p.w0 = __ldg(q8p); p.w1 = __ldg(q8p + 32); p.w2 = __ldg(q8p + 64); p.w3 = __ldg(q8p + 96);
            const bf16* s8p = reinterpret_cast<const bf16*>(jb.ds);
            p.s0 = __bfloat162float(s8p[r * 16 + g]) * (16.f * kXhScale); p.s8 = __bfloat162float(s8p[r * 16 + g + 8]) * (16.f * kXhScale);
        } else {
        const uint4* qp = jb.dq + (size_t)r * 2 * 32 + lane;
        p.w0 = __ldg(qp); p.w1 = __ldg(qp + 32);
        if constexpr (WF == 4) {
            const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(jb.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
            p.h0 = __ldg(hp); p.h1 = __ldg(hp + 32);
        } else {
            p.h0 = p.h1 = make_uint2(0u, 0u);
        }
        p.s0 = __half2float(jb.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()); p.s8 = __half2float(jb.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
        }
        const int* rl = jrow + jj * (MAXM + 1);
        p.cnt = rl[0]; p.r0 = rl[1 + 2 * t4]; p.r1 = rl[2 + 2 * t4];
        const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + g) * GRP + t4 * 16);
        p.b[0] = xr[0]; p.b[1] = xr[1]; p.b[2] = xr[8]; p.b[3] = xr[9];
    };
    auto tile = [&](const Pre& pw, float sg, float sg8, const uint4* bb4, int cnt, int t0, int row0, int row1) {
        const uint4& w0 = pw.w0;
        const uint4& w1 = pw.w1;
        const int n0 = t0 + 2 * t4, n1 = n0 + 1;
        if (n0 >= cnt) row0 = -1;
        if (n1 >= cnt) row1 = -1;
        Acc acc[4];
        acc[0] = row0 >= 0 ? sa[row0][g] : 0;
        acc[2] = row0 >= 0 ? sa[row0][g + 8] : 0;
        acc[1] = row1 >= 0 ? sa[row1][g] : 0;
        acc[3] = row1 >= 0 ? sa[row1][g + 8] : 0;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint4 wc = c ? w1 : w0;
            uint32_t hacc[2] = {0u, 0u};
            const uint4 b0 = bb4[c * 2], b1 = bb4[c * 2 + 1];
            if (wf_has_rec(WF) && pw.q8) {
                const uint4 wa = c ? pw.w2 : pw.w0, wb = c ? pw.w3 : pw.w1;
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t a[4];
                    xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
                    const uint4& bb = (q >> 1) ? b1 : b0;
                    xh_mma(hacc, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            } else {
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
            const uint2 hc = c ? pw.h1 : pw.h0;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant_wh<WF>(words[q], hc, a, nf4t, q);
                const uint4& bb = (q >> 1) ? b1 : b0;
                xh_mma(hacc, a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
            }
            }
            dn_flush<FX>(acc, hacc, sg, sg8, nf);
        }
        if (row0 >= 0) { sa[row0][g] = acc[0]; sa[row0][g + 8] = acc[2]; }
        if (row1 >= 0) { sa[row1][g] = acc[1]; sa[row1][g + 8] = acc[3]; }
        __syncwarp();
    };
    Pre cur, nxt;
    if (jb0 < jb1) load(jb0, nxt);
    for (int jj = jb0; jj < jb1; jj++) {
        cur = nxt;
        if (jj + 1 < jb1) load(jj + 1, nxt);
        tile(cur, cur.s0, cur.s8, cur.b, cur.cnt, 0, cur.r0, cur.r1);
        for (int t0 = 8; t0 < cur.cnt; t0 += 8) {  // further tiles (shared expert, popular experts): direct loads
            const int* rl = jrow + jj * (MAXM + 1);
            const int sl = t0 + g < cur.cnt ? t0 + g : 0;
            const uint4* xr = reinterpret_cast<const uint4*>(acth + ((size_t)jj * MAXM + sl) * GRP + t4 * 16);
            uint4 bb4[4] = {xr[0], xr[1], xr[8], xr[9]};
            const int n0 = t0 + 2 * t4;
            tile(cur, cur.s0, cur.s8, bb4, cur.cnt, t0, n0 < cur.cnt ? rl[1 + n0] : -1, n0 + 1 < cur.cnt ? rl[2 + n0] : -1);
        }
    }
    if (FX && nf != 0.f) nfb = nf;
    __syncthreads();
    for (int i = threadIdx.x; i < m * 16; i += 256) {
        const int t = i >> 4, c = i & 15;
        Acc v = sacc[0][t][c];
        for (int w2 = 1; w2 < nwarps; w2++) v += sacc[w2][t][c];
        part[(size_t)t * H + r * 16 + c] = FX ? dn_out(v) + nfb : dn_out(v);
    }
}

// ------------------------------------------------------------------ device-side speculative step
// n-gram embedding rows of the verify rows (hash as HF Qwen4ExpTextNGramEmbedding, table in mapped host memory)
// ngram_dec (one quantized row, 16 threads x 10 values): ngram_fmt.h
// a staged row (SPEEDY_FC_NGRAM_PIN=0 / disk mode): slots of the table's row bytes (ngram_row_bytes(fmt)), back to back
__device__ __forceinline__ void ngram_gather_q8(const NgramDev& ng, const uint8_t* q, int sub, bf16* __restrict__ dst) {
    ngram_dec(q, ng.fmt, sub, dst);
}
__device__ __forceinline__ void ngram_gather(const NgramDev& ng, long long row, int sub, bf16* __restrict__ dst) {
    if (ng.is8) {  // quantized table: byte rows of ngram_row_bytes(fmt)
        ngram_dec(ng.q8[row / NGRAM_ROWS] + (size_t)(row % NGRAM_ROWS) * ngram_row_bytes(ng.fmt), ng.fmt, sub, dst);
        return;
    }
    const bf16* src = ng.shard[row / NGRAM_ROWS] + (size_t)(row % NGRAM_ROWS) * PLE_DIM;
#pragma unroll
    for (int e = 0; e < PLE_DIM / 16; e++) dst[sub * (PLE_DIM / 16) + e] = src[sub * (PLE_DIM / 16) + e];
}
