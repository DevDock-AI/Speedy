// src/fastcore/kernels_prompt.cuh - part of core_kernels.cuh (included there, inside namespace speedy::fastcore)
// ------------------------------------------------------------------ prefill (C rows per chunk)
// ---- prefill HC v2: activations staged in shared memory (fp16), K split into slices, partial sums by atomics
// grid (3 tile groups of 7 tiles, 4 streams x 4 K-slices of 640, token groups of 32), 7 warps (one 16-row tile each)
constexpr int HKS = H / 4;  // QFN 640, Qwen4-35B 512
// deterministic mode (SPEEDY_FC_DETERMINISTIC=1): float sums by integer atomics on a 2^-30 fixed-point grid
constexpr double FX_SCALE = 1073741824.0;
__device__ __forceinline__ unsigned long long fx_of(float v) { return (unsigned long long)__double2ll_rn((double)v * FX_SCALE); }
__global__ void k_fx_to_f(unsigned long long* __restrict__ ip, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        out[i] = (float)((double)(long long)ip[i] / FX_SCALE);
        ip[i] = 0ull;
    }
}
// NQ = K quarters per block (grid.y = HC * 4 / NQ). NQ = 2 (default): each output gets exactly 2 float atomic adds onto
// the zeroed buffer, and 0 + a + b == 0 + b + a exactly (RN add is commutative), so the sums do not depend on the block
// order (); NQ = 1 (SPEEDY_FC_HCD_KS=4): 4 adds in any order (run to run noise)
// the exactly-2-adds argument needs: K of one stream = 4 quarters of HKS, 3 x 7 warps = all HCD_ROWS / 16 tiles
// (Qwen4-35B: 17 tiles of 21 warps, the 4 extra warps hold no tile: `tile` below)
static_assert(H == 4 * HKS && HKS % 128 == 0 && 3 * 7 * 16 >= HCD_ROWS, "k_hcd_pf2: grid / K split assumptions changed");
template <int NQ = 1>
__global__ void __launch_bounds__(224) k_hcd_pf2(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                 float* __restrict__ u, int C, float* __restrict__ ss = nullptr,
                                                 unsigned long long* __restrict__ fxu = nullptr,
                                                 unsigned long long* __restrict__ fxss = nullptr) {
    // ss (optional, zeroed): per (row, stream) sum of squares of R, added by the blocks of output group 0
    // fxu / fxss (deterministic mode): the same sums as exact fixed point (k_fx_to_f -> u / ss after)
    static_assert(NQ == 1 || NQ == 2, "k_hcd_pf2: NQ = 2 (2 adds per output, order-independent) or 1 (the old 4-way split)");
    constexpr int KSN = 4 / NQ;  // K splits per stream
    __shared__ __half act[32][HKS + 8];
    const int tg = blockIdx.x, br = blockIdx.y / KSN, ks = blockIdx.y % KSN, t0 = blockIdx.z * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int T = tg * 7 + warp;
    const bool tile = T < HCD_ROWS / 16;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)(tile ? T : 0) * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)(tile ? T : 0) * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    float sq[5] = {0.f, 0.f, 0.f, 0.f, 0.f};  // rows warp, warp + 7, ... (32 rows over 7 warps: <= 5 each)
#pragma unroll 1
    for (int qq = 0; qq < NQ; qq++) {
        const int kbase = br * H + (ks * NQ + qq) * HKS;
        if (qq) __syncthreads();  // the previous quarter's act reads are done
#pragma unroll
        for (int ri = 0; ri < 5; ri++) {
            const int r = warp + ri * 7;
            if (r >= 32) break;
            float a = 0.f;
            for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < m) v = *reinterpret_cast<const float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
                a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            if (ss && tg == 0) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                sq[ri] += a;
            }
        }
        __syncthreads();
        if (tile) {
            const int g0 = kbase >> 7;
#pragma unroll 1
            for (int gi = g0; gi < g0 + HKS / 128; gi++) {
                uint4 w[4];
#pragma unroll
                for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
                const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
                float c[4][4];
#pragma unroll
                for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;  // within the slice
                        uint32_t aa[4];
                        a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                            mma16(c[j], aa, b0, b1);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
                }
            }
        }
    }
    if (ss && tg == 0 && lane == 0) {
#pragma unroll
        for (int ri = 0; ri < 5; ri++) {
            const int r = warp + ri * 7;
            if (r < 32 && r < m) {
                if (fxss) atomicAdd(fxss + (size_t)(t0 + r) * HC + br, fx_of(sq[ri]));
                else atomicAdd(ss + (size_t)(t0 + r) * HC + br, sq[ri]);
            }
        }
    }
    if (!tile) return;
    const int row0 = T * 16;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        float* ub = u + br * HCD_ROWS;
        if (fxu) {
            unsigned long long* fb = fxu + br * HCD_ROWS;
            if (n0 < m) {
                atomicAdd(fb + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, fx_of(acc[j][0]));
                atomicAdd(fb + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, fx_of(acc[j][2]));
            }
            if (n1 < m) {
                atomicAdd(fb + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, fx_of(acc[j][1]));
                atomicAdd(fb + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, fx_of(acc[j][3]));
            }
            continue;
        }
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
// one-rank prefill HC down (trunk_batch_1r): k_hcd_pf2<2> with all HCD_ROWS / 16 output tiles in one
// block (one warp per tile), so every R element is read by exactly one block, which may apply the pending residual
// update in place: UPD: R_i += inj_i * y (as k_hc_write; fmaf = its contracted FFMA), the updated R written back,
// staged and squared. Per (row, stream) the same sums as k_hcd_pf2<2>: each lane stages the same columns, the same
// shuffle reduce, 2 quarters per block, 2 K-split blocks = exactly 2 float atomic adds per output onto zero
// (bit-identical to k_hc_write + k_hcd_pf2<2>). grid (HC * 2, ceil(C / 32)), 32 * HCD_ROWS / 16 threads
// 2 blocks per SM (56 registers, no spill; ncu at 1: long-scoreboard bound staging, 34 % occupancy)
template <bool UPD>
// (2 blocks per SM only at 17 warps: QFN 21 warps x 2 would cap the registers at ~48, review L9)
__global__ void __launch_bounds__(32 * (HCD_ROWS / 16), HCD_ROWS / 16 <= 17 ? 2 : 1) k_hcd_pf1(const uint4* __restrict__ q, const bf16* __restrict__ s, float* __restrict__ R,
                                                               const float* __restrict__ y, const float* __restrict__ inj,
                                                               float* __restrict__ u, int C, float* __restrict__ ss) {
    constexpr int NQ = 2, NW = HCD_ROWS / 16;
    __shared__ __half act[32][HKS + 8];
    const int br = blockIdx.x >> 1, ks = blockIdx.x & 1, t0 = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int m = min(32, C - t0);
    const int T = warp;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)T * (K >> 5) * 32 + lane;
    const bf16* sp = s + (size_t)T * groups * 16;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    constexpr int RPW = (32 + NW - 1) / NW;  // rows per warp in the staging
    float sq[RPW];
#pragma unroll
    for (int ri = 0; ri < RPW; ri++) sq[ri] = 0.f;
#pragma unroll 1
    for (int qq = 0; qq < NQ; qq++) {
        const int kbase = br * H + (ks * NQ + qq) * HKS;
        if (qq) __syncthreads();  // the previous quarter's act reads are done
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r >= 32) break;
            float a = 0.f;
            float injv = 0.f;
            if (UPD && r < m) injv = inj[(size_t)(t0 + r) * HC + br];
            for (int c4 = lane; c4 < HKS / 4; c4 += 32) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < m) {
                    float4* rp = reinterpret_cast<float4*>(R + (size_t)(t0 + r) * RW + kbase + c4 * 4);
                    v = *rp;
                    if (UPD) {
                        const float4 yv = *reinterpret_cast<const float4*>(y + (size_t)(t0 + r) * H + (kbase - br * H) + c4 * 4);
                        v.x = fmaf(injv, yv.x, v.x); v.y = fmaf(injv, yv.y, v.y); v.z = fmaf(injv, yv.z, v.z); v.w = fmaf(injv, yv.w, v.w);
                        *rp = v;
                    }
                }
                *reinterpret_cast<__half2*>(&act[r][c4 * 4]) = __floats2half2_rn(v.x, v.y);
                *reinterpret_cast<__half2*>(&act[r][c4 * 4 + 2]) = __floats2half2_rn(v.z, v.w);
                a += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            sq[ri] += a;
        }
        __syncthreads();
        const int g0 = kbase >> 7;
#pragma unroll 1
        for (int gi = g0; gi < g0 + HKS / 128; gi++) {
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(qp + (size_t)(gi * 4 + i) * 32);
            const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
            float c[4][4];
#pragma unroll
            for (int j = 0; j < 4; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t ws[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int kl = (gi - g0) * 128 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&act[8 * j + g][kl + 8 + 2 * t4]);
                        mma16(c[j], aa, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int ri = 0; ri < RPW; ri++) {
            const int r = warp + ri * NW;
            if (r < 32 && r < m) atomicAdd(ss + (size_t)(t0 + r) * HC + br, sq[ri]);
        }
    }
    const int row0 = T * 16;
    float* ub = u + br * HCD_ROWS;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) {
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g, acc[j][0]);
            atomicAdd(ub + (size_t)(t0 + n0) * HC * HCD_ROWS + row0 + g + 8, acc[j][2]);
        }
        if (n1 < m) {
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g, acc[j][1]);
            atomicAdd(ub + (size_t)(t0 + n1) * HC * HCD_ROWS + row0 + g + 8, acc[j][3]);
        }
    }
}
// per row: rinv, h = silu(z / 4) (fp16) and inj. grid C, 352 threads
__global__ void k_hc_mid_pf(const float* __restrict__ u, const float* __restrict__ ss, __half* __restrict__ hh,
                            float* __restrict__ rinv, float* __restrict__ inj) {
    const int t = blockIdx.x, j = threadIdx.x;
    float ri[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) ri[i] = rsqrtf(ss[t * HC + i] / H + EPS);
    if (j < HC) rinv[t * HC + j] = ri[j];
    if (j < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) z += u[((size_t)t * HC + i) * HCD_ROWS + j] * ri[i];
        if (j < LOWRANK) hh[(size_t)t * LOWRANK + j] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + j - LOWRANK] = 2.f * sigm(z / HC);
    }
}
// k_hc_mid_pf that clears its inputs after reading them (u: all HCD_ROWS of the 4 streams, ss), so the
// next HC down adds onto zero without memsets. grid C, 352 threads (>= HCD_ROWS)
__global__ void k_hc_mid_pf1(float* __restrict__ u, float* __restrict__ ss, __half* __restrict__ hh,
                             float* __restrict__ rinv, float* __restrict__ inj) {
    static_assert(HCD_ROWS <= 352, "k_hc_mid_pf1: one thread per u row");
    const int t = blockIdx.x, j = threadIdx.x;
    float ri[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) ri[i] = rsqrtf(ss[t * HC + i] / H + EPS);
    if (j < HC) rinv[t * HC + j] = ri[j];
    if (j < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) z += u[((size_t)t * HC + i) * HCD_ROWS + j] * ri[i];
        if (j < LOWRANK) hh[(size_t)t * LOWRANK + j] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + j - LOWRANK] = 2.f * sigm(z / HC);
    }
    __syncthreads();  // every thread has read ss
    if (j < HCD_ROWS)
#pragma unroll
        for (int i = 0; i < HC; i++) u[((size_t)t * HC + i) * HCD_ROWS + j] = 0.f;
    if (j < HC) ss[t * HC + j] = 0.f;
}
// HC up + mix for C rows from precomputed h / rinv 
__global__ void __launch_bounds__(256) k_hcu_pf2(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hh,
                                                 const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                 bf16* __restrict__ x, __half* __restrict__ xh, int C) {
    constexpr int NT = 4;
    __shared__ __align__(16) __half hsb[2][8 * NT][LOWRANK + 8];  // double-buffered h rows (cp.async one group ahead)
    __shared__ __align__(16) float rinvb[2][8 * NT][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3;
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    auto stage = [&](int t0, int buf) {
        const int m = min(8 * NT, C - t0);
        for (int i = tid; i < 8 * NT * LOWRANK / 8; i += 256) {  // 16-byte pieces
            const int r = i / (LOWRANK / 8), c8 = i % (LOWRANK / 8);
            const bool ok = r < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&hsb[buf][r][c8 * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(hh + (size_t)(t0 + (ok ? r : 0)) * LOWRANK + c8 * 8), "r"(ok ? 16 : 0));
        }
        if (tid < 8 * NT * HC) {
            const bool ok = tid / HC < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&rinvb[buf][tid / HC][tid % HC]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(rinvg + (size_t)t0 * HC + (ok ? tid : 0)),
                         "r"(ok ? 4 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    const int step = gridDim.y * 8 * NT;
    if (blockIdx.y * 8 * NT < C) stage(blockIdx.y * 8 * NT, 0);
    int buf = 0;
    for (int t0 = blockIdx.y * 8 * NT; t0 < C; t0 += step, buf ^= 1) {
        const int m = min(8 * NT, C - t0);
        if (t0 + step < C) { stage(t0 + step, buf ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        __half (*hs)[LOWRANK + 8] = hsb[buf];
        float (*rinv)[HC] = rinvb[buf];
        if (T >= HCU_TILES) { __syncthreads(); continue; }
        // residual values of the epilogue first (independent of the MMAs: their latency overlaps them)
        float rv[NT][4];
        {
            const int i = g & 3;
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    rv[j][e] = tok < m ? __ldg(R + (size_t)(t0 + tok) * RW + i * H + T * 4 + dd) : 0.f;
                }
        }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
#if SPEEDY_FC_HCU_H16  // fp16-accumulate MMA per 64-k group (2x tensor rate), flushed to fp32 with the group scale
            uint32_t c[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = 0u;
#else
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#endif
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint4 wv = w[gi * 2 + i];
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k0 = gi * 64 + (i * 2 + h) * 16;
                    uint32_t aa[4];
                    a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                    for (int j = 0; j < NT; j++) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 2 * t4]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hs[8 * j + g][k0 + 8 + 2 * t4]);
#if SPEEDY_FC_HCU_H16
                        xh_mma(c[j], aa, b0, b1);
#else
                        mma16(c[j], aa, b0, b1);
#endif
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
#if SPEEDY_FC_HCU_H16
            {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[j][1]));
                acc[j][0] += lo.x * sgv[gi]; acc[j][1] += lo.y * sgv[gi]; acc[j][2] += hi.x * sg8v[gi]; acc[j][3] += hi.y * sg8v[gi];
            }
#else
                acc[j][0] += c[j][0] * sgv[gi]; acc[j][1] += c[j][1] * sgv[gi]; acc[j][2] += c[j][2] * sg8v[gi]; acc[j][3] += c[j][3] * sg8v[gi];
#endif
            }
        }
        const int i = g & 3;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int d = T * 4 + dd;
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = tok < m ? gate * rv[j][e] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            if (i == 0) {
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                    if (tok >= m) continue;
                    const int d = T * 4 + dd;
                    const float xv = v[e] * (1.f / HC);
                    x[(size_t)(t0 + tok) * H + d] = __float2bfloat16(xv);
                    if (xh) store_xh(xh + (size_t)(t0 + tok) * H, d, xv);
                }
            }
        }
        __syncthreads();  // this buffer is restaged by the next iteration's prefetch
    }
}
// One card's HC up + mix for whole batches; the same values as k_hcu_pf2. Weight fragments and hidden values are laid out in
// shared memory so that the lanes of a warp hit different banks: ldmatrix for the hidden values, residual pieces swizzled by
// row and stream, the x / xh tile put together by all lanes and stored in 16-byte pieces one stage later, one barrier per
// stage of the copy ring. W16: the weights are converted to fp16 once
// dynamic shared memory: hcu3_smem<NT, NST>(); grid (HCU_TILES / 8, row splits), 256 threads
__device__ __forceinline__ void hcu3_mma(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NT, int NST> __host__ __device__ constexpr int hcu3_smem() {
    return NST * (8 * NT * (LOWRANK + 8) * 2 + 8 * NT * HC * 4 + 8 * NT * HC * 32 * 4) + 2 * 8 * NT * 32 * 2 * 2;
}
template <int NT, int NST, int MINB, bool W16>
__global__ void __launch_bounds__(256, MINB) k_hcu_pf3(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hh,
                                                 const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                                 bf16* __restrict__ x, __half* __restrict__ xh, int C) {
    static_assert(SPEEDY_FC_HCU_H16, "k_hcu_pf3: fp16-accumulate form only");
    static_assert(HCU_TILES % 8 == 0 && HCU_TILES / 8 * 32 == H && NST >= 2, "k_hcu_pf3 shape");
    constexpr int TR = 8 * NT, HS = LOWRANK + 8;
    extern __shared__ __align__(16) unsigned char hcu3_sm[];
    __half* const hsb = reinterpret_cast<__half*>(hcu3_sm);                                   // [NST][TR][HS]
    float* const rinvb = reinterpret_cast<float*>(hcu3_sm + NST * TR * HS * 2);              // [NST][TR][HC]
    float* const rsb = rinvb + NST * TR * HC;                                                 // [NST][TR][HC][32] swizzled
    __half* const xob = reinterpret_cast<__half*>(rsb + NST * TR * HC * 32);                 // [2][TR][32] x (bf16 bits)
    __half* const xhob = xob + 2 * TR * 32;                                                   // [2][TR][32] xh, run order
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    const int g = lane >> 2, t4 = lane & 3, si = g & 3;
    const int d0 = blockIdx.x * 32;
    // weights (16 rows of the tile, K = LOWRANK) and their g64 scales, once
    uint4 w[HCU_KS / 2];
    float sgv[HCU_G], sg8v[HCU_G];
    {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
        const __half* sp = s + (size_t)T * HCU_G * 16;
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) { sgv[gi] = __half2float(sp[gi * 16 + g]); sg8v[gi] = __half2float(sp[gi * 16 + g + 8]); }
    }
    uint32_t af[W16 ? HCU_KS : 1][4];
    if constexpr (W16) {
#pragma unroll
        for (int kk = 0; kk < HCU_KS; kk++) {
            const uint4 wv = w[kk >> 1];
            a_from_w8((kk & 1) ? wv.z : wv.x, (kk & 1) ? wv.w : wv.y, af[kk]);
        }
    }
    // (1 + w) of the lane's two columns of stream si (rows g: dd = g >> 2, g + 8: dd = 2 + (g >> 2))
    float nwf[2];
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) nwf[h2] = 1.f + __bfloat162float(nw[si * H + T * 4 + h2 * 2 + (g >> 2)]);
    const int ntile = (C + TR - 1) / TR;
    auto stage = [&](int it, int b) {
        const int tt = blockIdx.y + it * gridDim.y;
        if (tt < ntile) {
            const int t0 = tt * TR, m = min(TR, C - t0);
            for (int i = tid; i < TR * LOWRANK / 8; i += 256) {  // h: 16-byte pieces
                const int r = i / (LOWRANK / 8), c8 = i % (LOWRANK / 8);
                const bool ok = r < m;
                const unsigned sa = (unsigned)__cvta_generic_to_shared(hsb + ((size_t)b * TR + r) * HS + c8 * 8);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                             "l"(hh + (size_t)(t0 + (ok ? r : 0)) * LOWRANK + c8 * 8), "r"(ok ? 16 : 0));
            }
            if (tid < TR * HC) {
                const bool ok = tid / HC < m;
                const unsigned sa = (unsigned)__cvta_generic_to_shared(rinvb + (size_t)b * TR * HC + tid);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sa), "l"(rinvg + (size_t)t0 * HC + (ok ? tid : 0)),
                             "r"(ok ? 4 : 0));
            }
            for (int i = tid; i < TR * HC * 8; i += 256) {  // R: [row][stream][8 pieces], piece pc at pc ^ h(row, stream)
                const int r = i / (HC * 8), sj = (i / 8) % HC, pc = i % 8;
                const bool ok = r < m;
                const int ps = pc ^ (((r >> 1) & 3) | ((sj & 1) << 2));
                const unsigned sa = (unsigned)__cvta_generic_to_shared(rsb + (((size_t)b * TR + r) * HC + sj) * 32 + ps * 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                             "l"(R + (size_t)(t0 + (ok ? r : 0)) * RW + sj * H + d0 + pc * 4), "r"(ok ? 16 : 0));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    // the x / xh tile of iteration it (buffer it & 1) to global memory: TR rows x (4 x-pieces + 4 xh runs) of 16 bytes
    const int cb = d0 & ~63, b5 = (d0 >> 5) & 1;
    auto flush_out = [&](int it) {
        const int tt = blockIdx.y + it * gridDim.y;
        if (it < 0 || tt >= ntile) return;
        const int t0 = tt * TR, m = min(TR, C - t0);
        if (tid < TR * 8) {
            const int r = tid >> 3, pc = tid & 7;
            if (r < m) {
                if (pc < 4) {
                    const uint4 v = *reinterpret_cast<const uint4*>(xob + ((it & 1) * TR + r) * 32 + pc * 8);
                    *reinterpret_cast<uint4*>(x + (size_t)(t0 + r) * H + d0 + pc * 8) = v;
                } else if (xh) {
                    const int rr = pc - 4;  // run rr = b1 | b2 << 1: positions (b5 << 3 | b1 << 4 | b2 << 5) + [0, 8)
                    const uint4 v = *reinterpret_cast<const uint4*>(xhob + ((it & 1) * TR + r) * 32 + rr * 8);
                    *reinterpret_cast<uint4*>(xh + (size_t)(t0 + r) * H + cb + (b5 << 3) + ((rr & 1) << 4) + ((rr >> 1) << 5)) = v;
                }
            }
        }
    };
    const int niter = ntile > (int)blockIdx.y ? (ntile - (int)blockIdx.y + (int)gridDim.y - 1) / (int)gridDim.y : 0;
#pragma unroll
    for (int p = 0; p < NST - 1; p++) stage(p, p);
    for (int it = 0; it < niter; it++) {
        const int b = it % NST;
        asm volatile("cp.async.wait_group %0;" ::"n"(NST - 2));
        __syncthreads();  // stage it landed; buffer (it - 1) % NST and the out tile (it - 1) & 1 are complete / free
        flush_out(it - 1);
        stage(it + NST - 1, (it + NST - 1) % NST);
        const __half* hs = hsb + (size_t)b * TR * HS;
        const float* rinv = rinvb + (size_t)b * TR * HC;
        const float* rs = rsb + (size_t)b * TR * HC * 32;
        float rv[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
                const int ps = warp ^ (((tok >> 1) & 3) | ((si & 1) << 2));
                rv[j][e] = rs[((size_t)tok * HC + si) * 32 + ps * 4 + dd];
            }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        // ldmatrix row addresses: lane L -> token 8 j + (L & 7), k offset 8 (L >> 3) within a 32-k pair of steps
        const unsigned hbase = (unsigned)__cvta_generic_to_shared(hs + (lane & 7) * HS + (lane >> 3) * 8);
#pragma unroll
        for (int gi = 0; gi < HCU_G; gi++) {
            uint32_t c[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = 0u;
#pragma unroll
            for (int i = 0; i < 2; i++) {  // k16 steps 2i, 2i + 1 of the group: one ldmatrix.x4 per token tile
                uint32_t bb[NT][4];
#pragma unroll
                for (int j = 0; j < NT; j++)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(bb[j][0]), "=r"(bb[j][1]), "=r"(bb[j][2]), "=r"(bb[j][3])
                                 : "r"(hbase + (unsigned)((8 * j * HS + gi * 64 + i * 32) * 2)));
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint32_t aa[4];
                    if constexpr (W16) {
                        aa[0] = af[gi * 4 + i * 2 + h][0]; aa[1] = af[gi * 4 + i * 2 + h][1];
                        aa[2] = af[gi * 4 + i * 2 + h][2]; aa[3] = af[gi * 4 + i * 2 + h][3];
                    } else {
                        const uint4 wv = w[gi * 2 + i];
                        a_from_w8(h ? wv.z : wv.x, h ? wv.w : wv.y, aa);
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) hcu3_mma(c[j], aa, bb[j][2 * h], bb[j][2 * h + 1]);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[j][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[j][1]));
                acc[j][0] += lo.x * sgv[gi]; acc[j][1] += lo.y * sgv[gi]; acc[j][2] += hi.x * sg8v[gi]; acc[j][3] += hi.y * sg8v[gi];
            }
        }
        __half* xo = xob + (it & 1) * TR * 32;
        __half* xho = xhob + (it & 1) * TR * 32;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int tok = 8 * j + 2 * t4 + (e & 1);
                const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
                v[e] = gate * rv[j][e] * rinv[tok * HC + si] * nwf[e >> 1];
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);
                v[e] += __shfl_xor_sync(0xffffffffu, v[e], 8);
            }
            // every lane of the stream group holds the 4 sums; lane si stores element e = si
            float vs = v[0];
#pragma unroll
            for (int e = 1; e < 4; e++) vs = si == e ? v[e] : vs;
            const int dd = (si >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (si & 1);
            const int dl = warp * 4 + dd;  // column within the block's 32
            const float xv = vs * (1.f / HC);
            xo[tok * 32 + dl] = __ushort_as_half(__bfloat16_as_ushort(__float2bfloat16(xv)));
            // xh run order: dl bits b0..b4 -> run b1 | b2 << 1, inner b0 | b3 << 1 | b4 << 2
            const int run = ((dl >> 1) & 1) | (((dl >> 2) & 1) << 1), inner = (dl & 1) | (((dl >> 3) & 1) << 1) | (((dl >> 4) & 1) << 2);
            xho[tok * 32 + run * 8 + inner] = to_xh(xv);
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    flush_out(niter - 1);
}
// MoE prefill jobs: per expert the rows routed to it (token list + weight), jobs = local groups of hit experts
// (+ the shared expert: all rows). One block of 512 threads.
__global__ void __launch_bounds__(NE) k_jobs_pf(int C, const int* __restrict__ gmap, const char* __restrict__ groups,
                                                 ColdTab ct, int ndev, const int* __restrict__ gsel,
                                                 const float* __restrict__ gw, const float* __restrict__ gsh,
                                                 PfJob* __restrict__ jobs, int* __restrict__ tl, float* __restrict__ wl,
                                                 int* __restrict__ njobs, int* __restrict__ inv = nullptr) {
    __shared__ int cnt[NE + 1], off[NE + 1], fill[NE + 1], jbase[NE + 1], abase[NE + 1], nloc[NE];
    __shared__ int wtot[NWE], wtot2[NWE], wtot3[NWE];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0;
    fill[e] = 0;
    if (e == 0) { cnt[NE] = C; fill[NE] = 0; }
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) atomicAdd(&cnt[gsel[i]], 1);
    __syncthreads();
    int ng = 0;
    int gm[NGRP];
#pragma unroll
    for (int g = 0; g < NGRP; g++) { gm[g] = gmap[e * NGRP + g]; ng += (gm[g] >= 0 && cnt[e] > 0); }
    nloc[e] = ng;
    // exclusive scans: token-list offsets (count) and job indices (local groups)
    const int ar = ng * cnt[e];  // activation rows of the expert's local groups
    const int nq = (cnt[e] + PF_SHJ - 1) / PF_SHJ;  // row chunks of the expert (jobs = chunks x local groups)
    int a = cnt[e], b = ng * nq, c3 = ar;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int na = __shfl_up_sync(0xffffffffu, a, o), nb = __shfl_up_sync(0xffffffffu, b, o), nc = __shfl_up_sync(0xffffffffu, c3, o);
        if (lane >= o) { a += na; b += nb; c3 += nc; }
    }
    if (lane == 31) { wtot[warp] = a; wtot2[warp] = b; wtot3[warp] = c3; }
    __syncthreads();
    int ba = 0, bb = 0, bc = 0, ta = 0, tb = 0, tc = 0;
    for (int w2 = 0; w2 < NWE; w2++) {
        if (w2 < warp) { ba += wtot[w2]; bb += wtot2[w2]; bc += wtot3[w2]; }
        ta += wtot[w2]; tb += wtot2[w2]; tc += wtot3[w2];
    }
    off[e] = ba + a - cnt[e];
    jbase[e] = bb + b - ng * nq;
    abase[e] = bc + c3 - ar;
    if (e == 0) { off[NE] = ta; jbase[NE] = tb; abase[NE] = tc; }
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) {
        const int ex = gsel[i];
        const int slot = off[ex] + atomicAdd(&fill[ex], 1);
        tl[slot] = i / TOPK;
        wl[slot] = gw[i];
        // slot of (row, k) for the slot-buffer down's sums (k_moe_sum); -1: the expert has no group on this card (no
        // job writes the slot, it holds another expert's output from an earlier batch)
        if (inv) inv[i] = nloc[ex] > 0 ? slot : -1;
    }
    for (int i = e; i < C; i += NE) { tl[ta + i] = i; wl[ta + i] = gsh[i]; }
    __syncthreads();
    auto mk = [&](int li, int shg = -1) { return grp_job(groups, li, ndev, ct, nullptr, gmap, shg); };
    if (cnt[e] > 0) {
        int j = jbase[e];
        for (int q = 0; q < nq; q++) {
            int k = 0;
            for (int g = 0; g < NGRP; g++)
                if (gm[g] >= 0) {
                    PfJob pj; pj.w = mk(gm[g]); pj.off = off[e] + q * PF_SHJ; pj.n = min(PF_SHJ, cnt[e] - q * PF_SHJ);
                    pj.aoff = abase[e] + k * cnt[e] + q * PF_SHJ; pj.ng = k == 0 ? ng : 0;
                    jobs[j++] = pj; k++;
                }
        }
    }
    if (e == 0) {
        // shared expert: every row; jobs of PF_SHJ rows (many blocks instead of a few long ones at the end of the grid),
        // the local groups of one row chunk consecutive (k_moe_dn_pf merges them: ng on the chunk's first job)
        int nl = 0, lis[NGRP], lgs[NGRP];
        for (int g = 0; g < NGRP; g++) {
            const int li = gmap[NE * NGRP + g];
            if (li >= 0) { lgs[nl] = g; lis[nl++] = li; }
        }
        int j = tb;
        for (int q = 0; q * PF_SHJ < C; q++)
            for (int k = 0; k < nl; k++) {
                PfJob pj; pj.w = mk(lis[k], lgs[k]); pj.off = ta + q * PF_SHJ; pj.n = min(PF_SHJ, C - q * PF_SHJ);
                pj.aoff = tc + k * C + q * PF_SHJ; pj.ng = k == 0 ? nl : 0; jobs[j++] = pj;
            }
        *njobs = j;
    }
}
template <int TT, int WF>
__global__ void __launch_bounds__(128) k_moe_dn_pf(const PfJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                   const int* __restrict__ tl, const __half* __restrict__ act,
                                                   float* __restrict__ part, unsigned long long* __restrict__ ipart = nullptr) {
    // jobs of one expert are consecutive and share the token list: the first one (ng > 0) runs all its local groups
    // and adds the sum once per output (atomics / ng)
    constexpr int NT = 4;
    const int job = blockIdx.y;
    if (job >= *njobs) return;
    const int ngj = jobs[job].ng;
    if (ngj == 0) return;
    const int pn = jobs[job].n, poff = jobs[job].off;
    const int rb = (blockIdx.x * 4 + (threadIdx.x >> 5)) * TT;  // first 16-row output tile of this warp
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    for (int t0 = 0; t0 < pn; t0 += 8 * NT) {
        const int m = min(8 * NT, pn - t0);
        float acc[TT][NT][4];
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int j = 0; j < NT; j++) acc[tt][j][0] = acc[tt][j][1] = acc[tt][j][2] = acc[tt][j][3] = 0.f;
        for (int k = 0; k < ngj; k++) {
            const PfJob pj = jobs[job + k];
            uint4 b0[2][NT], b1[2][NT];
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int li = 8 * j + g < m ? 8 * j + g : 0;
                    const uint4* xr = reinterpret_cast<const uint4*>(act + (size_t)(pj.aoff + t0 + li) * GRP + t4 * 16);
                    b0[c][j] = xr[c * 8];
                    b1[c][j] = xr[c * 8 + 1];
                }
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int r = rb + tt;
                if (job_s8<WF>(pj.w.gq)) {  // INT8 shared-expert record: W8 down tile r, bf16 scales x 16
                    const uint4* q8p = pj.w.dq + (size_t)r * 4 * 32 + lane;
                    const bf16* s8p = reinterpret_cast<const bf16*>(pj.w.ds);
                    const float tg = __bfloat162float(s8p[r * 16 + g]) * (16.f * kXhScale), tg8 = __bfloat162float(s8p[r * 16 + g + 8]) * (16.f * kXhScale);
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        const uint4 wa = __ldg(q8p + (size_t)(2 * c) * 32), wb = __ldg(q8p + (size_t)(2 * c + 1) * 32);
                        uint32_t hacc[NT][2];
#pragma unroll
                        for (int j = 0; j < NT; j++) hacc[j][0] = hacc[j][1] = 0u;
                        const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            uint32_t a[4];
                            xh_dequant_w8(w8[2 * q], w8[2 * q + 1], a);
#pragma unroll
                            for (int j = 0; j < NT; j++) {
                                if (8 * j >= m) break;
                                const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                                xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], tg, tg8);
                    }
                    continue;
                }
                const uint4* qp = pj.w.dq + (size_t)r * 2 * 32 + lane;
                const uint4 w0 = __ldg(qp), w1 = __ldg(qp + 32);
                uint2 h0 = make_uint2(0u, 0u), h1 = h0;  // WF 4: high-bit words
                if constexpr (WF == 4) {
                    const uint2* hp = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(pj.w.dq) + I6_DH_OFF) + (size_t)r * 2 * 32 + lane;
                    h0 = __ldg(hp); h1 = __ldg(hp + 32);
                }
                const float sg = __half2float(pj.w.ds[r * 16 + g]) * (kXhScale * wf_scale<WF>()), sg8 = __half2float(pj.w.ds[r * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const uint4 wc = c ? w1 : w0;
                    const uint2 hc = c ? h1 : h0;
                    uint32_t hacc[NT][2];
#pragma unroll
                    for (int j = 0; j < NT; j++) hacc[j][0] = hacc[j][1] = 0u;
                    const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        uint32_t a[4];
                        xh_dequant_wh<WF>(words[q], hc, a, nullptr, q);
#pragma unroll
                        for (int j = 0; j < NT; j++) {
                            if (8 * j >= m) break;
                            const uint4& bb = (q >> 1) ? b1[c][j] : b0[c][j];
                            xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++) xh_flush(acc[tt][j], hacc[j], sg, sg8);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const int n0 = 8 * j + 2 * t4;
            const int tk0 = n0 < m ? tl[poff + t0 + n0] : -1, tk1 = n0 + 1 < m ? tl[poff + t0 + n0 + 1] : -1;
#pragma unroll
            for (int tt = 0; tt < TT; tt++) {
                const int row0 = (rb + tt) * 16;
                if (ipart) {  // deterministic mode: exact fixed-point sums (order independent), k_fx_to_f after
                    if (tk0 >= 0) {
                        atomicAdd(ipart + (size_t)tk0 * H + row0 + g, fx_of(acc[tt][j][0]));
                        atomicAdd(ipart + (size_t)tk0 * H + row0 + g + 8, fx_of(acc[tt][j][2]));
                    }
                    if (tk1 >= 0) {
                        atomicAdd(ipart + (size_t)tk1 * H + row0 + g, fx_of(acc[tt][j][1]));
                        atomicAdd(ipart + (size_t)tk1 * H + row0 + g + 8, fx_of(acc[tt][j][3]));
                    }
                    continue;
                }
                if (tk0 >= 0) {
                    atomicAdd(part + (size_t)tk0 * H + row0 + g, acc[tt][j][0]);
                    atomicAdd(part + (size_t)tk0 * H + row0 + g + 8, acc[tt][j][2]);
                }
                if (tk1 >= 0) {
                    atomicAdd(part + (size_t)tk1 * H + row0 + g, acc[tt][j][1]);
                    atomicAdd(part + (size_t)tk1 * H + row0 + g + 8, acc[tt][j][3]);
                }
            }
        }
    }
}
// down of a prefill job into the slot buffer (k_moe_dn_q2): the expert output of every (row, expert) slot of the
// token lists is stored (fp16, x 1/16) instead of added to the row's partial by fp32 atomics (the atomics bound the
// kernel: ~28K per row); k_moe_sum adds a row's 11 slots in a fixed order. Same tiles and arithmetic as k_moe_dn_pf.
constexpr float kSlotScale = 16.f;
struct SlotBuf {  // slot rows [0, n1) in a, the rest in b (the big-batch extension)
    __half* a; int n1; __half* b;
    // slot windows (): a batch whose m x 11 slots do not fit runs the down + sum once per window
    // [cut[p], cut[p + 1]) of the slot index space (cut at expert boundaries by k_slot_cuts); lo = cut[p] maps a
    // window's slots onto the buffer's rows. cut == nullptr: one window over everything
    int lo = 0; const int* cut = nullptr; int p = 0;
    __device__ __forceinline__ __half* row(int s) const { s -= lo; return s < n1 ? a + (size_t)s * H : b + (size_t)(s - n1) * H; }
};
// cut[0..np] of the slot windows for C rows (S buffer rows each): the routed slots of expert e are [off[e], off[e] +
// cnt[e]) in expert order (as k_jobs_pf lays them out), the shared expert's C slots follow; a window ends before the
// expert that would overflow it, so every job (one expert, one row chunk) lies in one window and a slot's window
// depends only on the routing counts (not on k_jobs_pf's atomic order inside an expert). Unused windows are empty.
__global__ void __launch_bounds__(NE) k_slot_cuts(int C, const int* __restrict__ gsel, int S, int np, int* __restrict__ cut) {
    __shared__ int cnt[NE + 1], off[NE + 2], wt[NWE], lo;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cnt[e] = 0;
    if (e == 0) cnt[NE] = C;
    __syncthreads();
    for (int i = e; i < C * TOPK; i += NE) atomicAdd(&cnt[gsel[i]], 1);
    __syncthreads();
    int a = cnt[e];  // inclusive scan over experts 0..511 (the shared expert NE follows them)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, a, o); if (lane >= o) a += v; }
    if (lane == 31) wt[warp] = a;
    __syncthreads();
    for (int w = 0; w < warp; w++) a += wt[w];
    off[e] = a - cnt[e];
    if (e == NE - 1) { off[NE] = a; off[NE + 1] = a + C; }
    if (e == 0) { lo = 0; cut[0] = 0; }
    __syncthreads();
    // greedy window ends: window p ends before the first expert x with off[x] + cnt[x] - lo > S (one x matches: the
    // offsets increase); same cuts as a serial greedy
    for (int p = 1; p <= np; p++) {
        const int l = lo;
        __syncthreads();
        if (off[NE + 1] - l <= S) { if (e == 0) for (int q = p; q <= np; q++) cut[q] = off[NE + 1]; return; }
        for (int x = e; x <= NE; x += NE)
            if (off[x + 1] - l > S && off[x] - l <= S) {
                if (p == np || off[x] == l) __trap();  // too few windows / an expert larger than a window: abort, never drop work
                cut[p] = off[x];
                lo = off[x];
            }
        __syncthreads();
    }
}
// part[t] = shared slot + the row's TOPK routed slots (k order): every element written, no memset
// slot windows (slots.cut): only this window's slots, window 0 stores, later windows add (fixed order: windows, then
// shared + k order inside a window)
__global__ void __launch_bounds__(H / 8) k_moe_sum(SlotBuf slots, const int* __restrict__ inv, int shoff,
                                                 const int* __restrict__ gmap, float* __restrict__ part) {
    const int t = blockIdx.x, i = threadIdx.x;  // 8 columns per thread (H = 2560 = 320 x 8)
    __shared__ int sl[TOPK + 1];
    int lo = 0, hi = 0x7fffffff;
    if (slots.cut) {
        lo = slots.cut[slots.p]; hi = slots.cut[slots.p + 1]; slots.lo = lo;
        if (lo == hi) return;  // empty window (the host's bound is loose)
    }
    if (i < TOPK) { const int v = inv[t * TOPK + i]; sl[i] = v >= lo && v < hi ? v : -1; }  // -1: no group of that expert on this card
    if (i == TOPK) {  // the shared expert's slot, if this card holds a group of it
        bool any = false;
        for (int g = 0; g < NGRP; g++) any |= gmap[NE * NGRP + g] >= 0;
        sl[TOPK] = any && shoff + t >= lo && shoff + t < hi ? shoff + t : -1;
    }
    __syncthreads();
    float a[8];
#pragma unroll
    for (int q = 0; q < 8; q++) a[q] = 0.f;
    if (sl[TOPK] >= 0) {
        const uint4 v = reinterpret_cast<const uint4*>(slots.row(sl[TOPK]))[i];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] = f.x; a[2 * q + 1] = f.y; }
    }
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        if (sl[k] < 0) continue;
        const uint4 v = reinterpret_cast<const uint4*>(slots.row(sl[k]))[i];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] += f.x; a[2 * q + 1] += f.y; }
    }
    float4* o = reinterpret_cast<float4*>(part + (size_t)t * H) + 2 * i;
    if (slots.cut && slots.p > 0) {
        bool any = false;  // a later window with none of this row's slots leaves the row as it is
#pragma unroll
        for (int k = 0; k <= TOPK; k++) any |= sl[k] >= 0;
        if (!any) return;
        const float4 o0 = o[0], o1 = o[1];
        o[0] = make_float4(o0.x + a[0] * kSlotScale, o0.y + a[1] * kSlotScale, o0.z + a[2] * kSlotScale, o0.w + a[3] * kSlotScale);
        o[1] = make_float4(o1.x + a[4] * kSlotScale, o1.y + a[5] * kSlotScale, o1.z + a[6] * kSlotScale, o1.w + a[7] * kSlotScale);
        return;
    }
    o[0] = make_float4(a[0] * kSlotScale, a[1] * kSlotScale, a[2] * kSlotScale, a[3] * kSlotScale);
    o[1] = make_float4(a[4] * kSlotScale, a[5] * kSlotScale, a[6] * kSlotScale, a[7] * kSlotScale);
}
// k_moe_sum over all nwin slot windows in one launch (slots at their absolute rows, cut == nullptr in
// slots): window p's slots summed in k_moe_sum's order (shared expert first, then k), window 0 stored, later windows
// with any slot of the row added onto it: the same float operations in the same order as nwin k_moe_sum launches.
__global__ void __launch_bounds__(H / 8) k_moe_sum_w(SlotBuf slots, const int* __restrict__ cut, int nwin, const int* __restrict__ inv,
                                                   int shoff, const int* __restrict__ gmap, float* __restrict__ part) {
    const int t = blockIdx.x, i = threadIdx.x;
    __shared__ int sv[TOPK + 1];
    if (i < TOPK) sv[i] = inv[t * TOPK + i];
    if (i == TOPK) {
        bool any = false;
        for (int g = 0; g < NGRP; g++) any |= gmap[NE * NGRP + g] >= 0;
        sv[TOPK] = any ? shoff + t : -1;
    }
    __syncthreads();
    // window 0 is stored, later ones added onto it: an empty window 0 would add them onto zero instead of onto part
    // (k_slot_cuts never makes one; review L11)
    if (t == 0 && i == 0 && nwin > 1 && cut[0] == cut[1]) __trap();
    float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = o0;
    for (int p = 0; p < nwin; p++) {
        const int lo = cut[p], hi = cut[p + 1];
        if (lo == hi) continue;  // empty window (k_moe_sum returns)
        float a[8];
#pragma unroll
        for (int q = 0; q < 8; q++) a[q] = 0.f;
        bool any = false;
        if (sv[TOPK] >= lo && sv[TOPK] < hi) {
            any = true;
            const uint4 v = reinterpret_cast<const uint4*>(slots.row(sv[TOPK]))[i];
            const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] = f.x; a[2 * q + 1] = f.y; }
        }
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
            const int v0 = sv[k];
            if (!(v0 >= lo && v0 < hi)) continue;
            any = true;
            const uint4 v = reinterpret_cast<const uint4*>(slots.row(v0))[i];
            const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h[q]); a[2 * q] += f.x; a[2 * q + 1] += f.y; }
        }
        if (p > 0) {
            if (!any) continue;
            o0 = make_float4(o0.x + a[0] * kSlotScale, o0.y + a[1] * kSlotScale, o0.z + a[2] * kSlotScale, o0.w + a[3] * kSlotScale);
            o1 = make_float4(o1.x + a[4] * kSlotScale, o1.y + a[5] * kSlotScale, o1.z + a[6] * kSlotScale, o1.w + a[7] * kSlotScale);
        } else {
            o0 = make_float4(a[0] * kSlotScale, a[1] * kSlotScale, a[2] * kSlotScale, a[3] * kSlotScale);
            o1 = make_float4(a[4] * kSlotScale, a[5] * kSlotScale, a[6] * kSlotScale, a[7] * kSlotScale);
        }
    }
    float4* o = reinterpret_cast<float4*>(part + (size_t)t * H) + 2 * i;
    o[0] = o0;
    o[1] = o1;
}
__global__ void k_spin(unsigned ns) {  // debug: delay a stream (race stress tests)
    const unsigned long long t0 = clock64();
    while (clock64() - t0 < (unsigned long long)ns * 2ull) {}
}
__global__ void k_possub(int* __restrict__ out, const int* __restrict__ pos, int n) {
    // strided: n = PFM / 32 = 64 entries at PFM 2048 (one 32-thread block wrote only 0..31: rows 1024-2047 of a chunk
    // ran the indexer / attention at positions 0..1023 of the chunk; review H2)
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = *pos + i * MAXM;
}

