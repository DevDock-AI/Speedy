// src/fastcore/kernels_hc.cuh - part of core_kernels.cuh (included there, inside namespace speedy::fastcore)
// ------------------------------------------------------------------ hyper-connections
// R[t][i][d] += inj[t][i] * y[t][d]; y is zeroed after use (the next all-reduce adds into it)
__global__ void k_hc_write(float* __restrict__ R, const float* __restrict__ inj, float* __restrict__ y) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = y[(size_t)t * H + d];
        y[(size_t)t * H + d] = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) R[(size_t)t * RW + i * H + d] += inj[t * HC + i] * v;
    }
}

// ------------------------------------------------------------------ fused hyper-connection read
// int8 pair -> fp16x2 (exact integers), as gemv.cu
__device__ __forceinline__ uint32_t s8x2_f16(uint32_t t) {
    uint32_t v = ((t ^ 0x00800080u) & 0x00FF00FFu) | 0x64006400u;
    __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void a_from_w8(uint32_t lo, uint32_t hi, uint32_t a[4]) {
    a[0] = s8x2_f16(__byte_perm(lo, 0, 0x4140));
    a[1] = s8x2_f16(__byte_perm(lo, 0, 0x4342));
    a[2] = s8x2_f16(__byte_perm(hi, 0, 0x4140));
    a[3] = s8x2_f16(__byte_perm(hi, 0, 0x4342));
}
__device__ __forceinline__ uint32_t f2h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
// Down part: u[t][i][j] = sum_d D'[j][i, d] R[t][i, d] per stream i (D' = D (1 + norm weight), 8-bit weights, LOWRANK rows and one
// per stream for the write factors), the raw streams: the norm is one factor per stream, applied later.
// waits on flags / counters in the decode exchange and segment chains: __nanosleep costs >= 1,024 ns on
// sm_86 whatever its argument (H1), so a set flag is seen up to 1 us late. g_wsleep = 0 (SPEEDY_FC_WAIT_SLEEP=0, the
// Qwen4 default) spins on the load instead; 1 keeps the sleep (QFN default).
static __device__ int g_wsleep = 1;
__device__ __forceinline__ void fc_wsleep(unsigned ns) { if (g_wsleep) __nanosleep(ns); }
// Decode HC down split by groups (no wave tail): one warp per (16-row tile r, 128-k group gi), blocks of 4 warps,
// grid (21 tiles, 20). Partial u of the group -> P[t][stream][group in stream][HCD_ROWS] (summed in a fixed order by
// k_hc_mid_dec: deterministic, no atomics).
constexpr int HCD_GPS = H / 128;  // 128-k groups per stream (QFN 20)
// GPW groups per warp (partials per stream: HCD_GPS / GPW); y != nullptr: the pending residual update is applied on
// the fly (x = R + inj[stream] * y; k_hc_mid_dec writes the updated R)
constexpr int HCD_GPW = 2, HCD_NP = HCD_GPS / HCD_GPW;
// up to 8 rows. min blocks 1 here and on k_hcu:
// same code, a faster ptxas schedule (c=1 trace: 6.72 -> 6.37 us,
// k_hcu 4.67 -> 4.54 us; bit-identical). The same bound on k_hc_mid_dec was slower (5.02 -> 5.66 us), k_route_f / k_dn_rec_d level
__global__ void __launch_bounds__(128, 1) k_hcd_s(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                               float* __restrict__ P, int m, const float* __restrict__ y = nullptr,
                                               const float* __restrict__ injp = nullptr) {
    constexpr int NT = 1;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.y * 4 + warp, gi0 = wi * HCD_GPW, br = gi0 / HCD_GPS, pq = (gi0 % HCD_GPS) / HCD_GPW;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    uint4 w[HCD_GPW][4];
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++)
#pragma unroll
        for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gi0 + a) * 4 + i) * 32);
    const bf16* sp = s + (size_t)r * groups * 16;
    float ij[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) { const int tok = 8 * j + g; ij[j] = y && tok < m ? injp[tok * HC + br] : 0.f; }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) {
        const int gi = gi0 + a;
        const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = gi * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int tok = 8 * j + g;
                    const bool act = tok < m;
                    const float* xr = R + (size_t)(act ? tok : 0) * RW + 2 * t4;
                    float2 x0 = act ? *reinterpret_cast<const float2*>(xr + k0) : make_float2(0.f, 0.f);
                    float2 x1 = act ? *reinterpret_cast<const float2*>(xr + k0 + 8) : make_float2(0.f, 0.f);
                    if (y && act) {
                        const float* yr = y + (size_t)tok * H + 2 * t4 - br * H;
                        const float2 y0 = *reinterpret_cast<const float2*>(yr + k0), y1 = *reinterpret_cast<const float2*>(yr + k0 + 8);
                        x0.x += ij[j] * y0.x; x0.y += ij[j] * y0.y; x1.x += ij[j] * y1.x; x1.y += ij[j] * y1.y;
                    }
                    mma16(c[j], aa, f2h2(x0.x, x0.y), f2h2(x1.x, x1.y));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m) {
            float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][0]; pb[g + 8] = acc[j][2];
        }
        if (n1 < m) {
            float* pb = P + (((size_t)n1 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][1]; pb[g + 8] = acc[j][3];
        }
    }
}
// k_hcd_s for batched steps (m > 8): block = (group pair wi, 7 of the 21 row tiles), one warp per tile. The pair's
// 256 inputs of every row (R + inj * y, fp16) are staged in shared memory once per block instead of being loaded and
// converted by each of the 21 tile warps. Per-warp arithmetic and outputs as k_hcd_s (bit-identical).
constexpr int HCDX_TW = 7, HCDX_LD = 2 * 128 + 8;  // tiles per block (21 = 3 x 7), padded row (halves)
template <int NT>
__global__ void __launch_bounds__(32 * HCDX_TW, 2) k_hcd_x(const uint4* __restrict__ q, const bf16* __restrict__ s, const float* __restrict__ R,
                                                        float* __restrict__ P, int m, const float* __restrict__ y = nullptr,
                                                        const float* __restrict__ injp = nullptr) {
    __shared__ __align__(16) __half xs[8 * NT][HCDX_LD];
    const int wi = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr bool kTail = (HCD_ROWS / 16) % HCDX_TW != 0;
    const int rt = blockIdx.y * HCDX_TW + warp;
    const bool tile_ok = !kTail || rt < HCD_ROWS / 16;
    const int r = tile_ok ? rt : 0;
    const int gi0 = wi * HCD_GPW, br = gi0 / HCD_GPS, pq = (gi0 % HCD_GPS) / HCD_GPW;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int K = RW, groups = K >> 7;
    const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
    uint4 w[HCD_GPW][4];
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++)
#pragma unroll
        for (int i = 0; i < 4; i++) w[a][i] = __ldg(qp + (size_t)((gi0 + a) * 4 + i) * 32);
    // staging in XC-iteration chunks: every load of a chunk is issued before its first use (2 round trips instead of
    // ~18 dependent ones) with registers left for 2 blocks per SM; same values and arithmetic as one load-convert loop
    constexpr int XN = 8 * NT * 128, XIT = (XN + 32 * HCDX_TW - 1) / (32 * HCDX_TW), XC = (XIT + 1) / 2;
    const bf16* sp = s + (size_t)r * groups * 16;
    float sgv[HCD_GPW], sg8v[HCD_GPW];  // scales with the weights (not after the barrier)
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) { sgv[a] = __bfloat162float(sp[(gi0 + a) * 16 + g]); sg8v[a] = __bfloat162float(sp[(gi0 + a) * 16 + g + 8]); }
#pragma unroll
    for (int c0 = 0; c0 < XIT; c0 += XC) {
        float2 xv[XC], yv[XC];
        float ijv[XC];
#pragma unroll
        for (int u = 0; u < XC; u++) {  // pairs of columns
            const int idx = threadIdx.x + (c0 + u) * 32 * HCDX_TW, tok = idx >> 7, kk = (idx & 127) * 2;
            xv[u] = make_float2(0.f, 0.f);
            yv[u] = make_float2(0.f, 0.f);
            ijv[u] = 0.f;
            if (c0 + u < XIT && idx < XN && tok < m) {
                const int k = gi0 * 128 + kk;
                xv[u] = *reinterpret_cast<const float2*>(R + (size_t)tok * RW + k);
                if (y) {
                    ijv[u] = injp[tok * HC + br];
                    yv[u] = *reinterpret_cast<const float2*>(y + (size_t)tok * H + k - br * H);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < XC; u++) {
            const int idx = threadIdx.x + (c0 + u) * 32 * HCDX_TW, tok = idx >> 7, kk = (idx & 127) * 2;
            if (c0 + u >= XIT || idx >= XN) break;
            float2 v = xv[u];
            if (y && tok < m) { v.x += ijv[u] * yv[u].x; v.y += ijv[u] * yv[u].y; }
            *reinterpret_cast<uint32_t*>(&xs[tok][kk]) = f2h2(v.x, v.y);
        }
    }
    __syncthreads();
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int a = 0; a < HCD_GPW; a++) {
        const int gi = gi0 + a;
        const float sg = sgv[a], sg8 = sg8v[a];
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ws[4] = {w[a][i].x, w[a][i].y, w[a][i].z, w[a][i].w};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k0 = a * 128 + (i * 2 + h) * 16;
                uint32_t aa[4];
                a_from_w8(ws[h * 2], ws[h * 2 + 1], aa);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&xs[8 * j + g][k0 + 2 * t4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&xs[8 * j + g][k0 + 8 + 2 * t4]);
                    mma16(c[j], aa, b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m && tile_ok) {
            float* pb = P + (((size_t)n0 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][0]; pb[g + 8] = acc[j][2];
        }
        if (n1 < m && tile_ok) {
            float* pb = P + (((size_t)n1 * HC + br) * HCD_NP + pq) * HCD_ROWS + row0;
            pb[g] = acc[j][1]; pb[g + 8] = acc[j][3];
        }
    }
}
// per row: u = the 20 group partials summed in order, ss = sum of squares of each stream, rinv, h = silu(z / 4) (fp16),
// inj (as k_hc_mid_pf). grid m, 512 threads.
static_assert(H % 512 == 0, "k_hc_mid_dec: 512-column passes without a tail");
__global__ void __launch_bounds__(512) k_hc_mid_dec(const float* __restrict__ P, float* __restrict__ R,
                                                    __half* __restrict__ hh, float* __restrict__ rinv, float* __restrict__ inj,
                                                    const float* __restrict__ y = nullptr, const float* __restrict__ injo = nullptr) {
    // y != nullptr: R += inj_old * y here (k_hcd_s used the same values); inj is overwritten only after the barrier
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[16][HC];
    __shared__ float ri[HC];
    float q2[HC] = {0.f, 0.f, 0.f, 0.f};
    float* rr = R + (size_t)t * RW;
    // the down kernel's partials are complete at entry (plain path): loaded first, summed in the same order
    float pv[HC][HCD_NP];
    if (tid < LOWRANK + HC)
#pragma unroll
        for (int i = 0; i < HC; i++)
#pragma unroll
            for (int gq = 0; gq < HCD_NP; gq++) pv[i][gq] = P[((size_t)t * HC + i) * HCD_NP * HCD_ROWS + tid + (size_t)gq * HCD_ROWS];
    float io[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) io[i] = y ? injo[t * HC + i] : 0.f;
    {
        // every load of the row first (5 x (4 + 1) independent loads per thread), then the update and the sums in the
        // former order (bit-identical): the rolled loop waited one load round trip per 512 columns
        float v[HC][H / 512], yv[H / 512];
#pragma unroll
        for (int j = 0; j < H / 512; j++) {
            const int d = tid + j * 512;
            yv[j] = y ? y[(size_t)t * H + d] : 0.f;
#pragma unroll
            for (int i = 0; i < HC; i++) v[i][j] = rr[i * H + d];
        }
#pragma unroll
        for (int j = 0; j < H / 512; j++)
#pragma unroll
            for (int i = 0; i < HC; i++) {
                float x = v[i][j];
                if (y) {
                    x += io[i] * yv[j];
                    rr[i * H + tid + j * 512] = x;
                }
                q2[i] += x * x;
            }
    }
#pragma unroll
    for (int i = 0; i < HC; i++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q2[i] += __shfl_xor_sync(0xffffffffu, q2[i], o);
        if (lane == 0) red[warp][i] = q2[i];
    }
    __syncthreads();
    if (tid < HC) {
        float a = 0.f;
        for (int w2 = 0; w2 < 16; w2++) a += red[w2][tid];
        ri[tid] = rsqrtf(a / H + EPS);
        rinv[t * HC + tid] = ri[tid];
    }
    __syncthreads();
    if (tid < LOWRANK + HC) {
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < HC; i++) {
            float u = 0.f;
#pragma unroll
            for (int gq = 0; gq < HCD_NP; gq++) u += pv[i][gq];
            z += u * ri[i];
        }
        if (tid < LOWRANK) hh[(size_t)t * LOWRANK + tid] = __float2half_rn(silu(z / HC));
        else if (inj) inj[t * HC + tid - LOWRANK] = 2.f * sigm(z / HC);
    }
}

// Up part and mix, from the hidden values hhg and the norms rinvg of k_hc_mid_dec. The rows of U are permuted so that a 16-row
// tile holds 4 columns d of the HC streams (row dd * 4 + i of tile T = U row i * H + 4 T + dd), 8 bits, a scale per 64; a warp per tile.
// x[t][d] = mean_i sigmoid(U h)[i, d] * R[t][i, d] * rinv_i * (1 + w[i, d]) -> x and xh.
constexpr int HCU_TILES = RW / 16, HCU_KS = LOWRANK / 16, HCU_G = LOWRANK / 64;
// at a kernel's end: this block's slice of [pf, pf + pfb) into L2 (the next dense op's weights, known when the
// step is built), so the next kernel's first loads hit L2 instead of starting a DRAM round trip after the boundary
__device__ __forceinline__ void tail_prefetch_l2(const char* pf, size_t pfb) {
    if (!pf) return;
    const unsigned nb = gridDim.x * gridDim.y, b = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned nt = blockDim.x * blockDim.y, t = threadIdx.y * blockDim.x + threadIdx.x;
    const size_t sl = (pfb + nb - 1) / nb, b0 = sl * b, b1 = min(pfb, b0 + sl);
    for (size_t o = b0 + (size_t)t * 128; o < b1; o += (size_t)nt * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + o));
}
template <int NT>
__global__ void __launch_bounds__(256, 1) k_hcu(const uint4* __restrict__ q, const __half* __restrict__ s, const __half* __restrict__ hhg,
                                             const float* __restrict__ rinvg, const float* __restrict__ R, const bf16* __restrict__ nw,
                                             bf16* __restrict__ x, __half* __restrict__ xh, int m, float* __restrict__ yzero,
                                             const char* __restrict__ pf, size_t pfb) {
    if (yzero) {  // the fused residual update consumed y: clear it for the next all-reduce (spread over the blocks)
        if (m > 8) {
            for (int i = (blockIdx.x * 256 + threadIdx.x) * 4; i < m * H; i += gridDim.x * 256 * 4)
                *reinterpret_cast<float4*>(yzero + i) = make_float4(0.f, 0.f, 0.f, 0.f);
        } else if (blockIdx.x == gridDim.x - 1)
            for (int i = threadIdx.x; i < m * H; i += 256) yzero[i] = 0.f;
    }
    __shared__ __align__(16) __half hs[8 * NT][LOWRANK + 8];
    __shared__ float rinv[8 * NT][HC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int T = blockIdx.x * 8 + warp;
    uint4 w[HCU_KS / 2];  // weights first: their DRAM latency overlaps the prologue
    float rr[NT][4];      // the epilogue's R values, loaded with the weights (same values, read before any write of R)
    if (T < HCU_TILES) {
        const uint4* qp = q + (size_t)T * (HCU_KS / 2) * 32 + lane;
#pragma unroll
        for (int i = 0; i < HCU_KS / 2; i++) w[i] = __ldg(qp + (size_t)i * 32);
    }
    if (T < HCU_TILES) {
        const int g0 = lane >> 2, t40 = lane & 3, i0 = g0 & 3;
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dd = (e >> 1) * 2 + (g0 >> 2), tok = 8 * j + 2 * t40 + (e & 1);
                rr[j][e] = tok < m ? R[(size_t)tok * RW + i0 * H + T * 4 + dd] : 0.f;
            }
    }
    if (tid < m * HC) rinv[tid / HC][tid % HC] = rinvg[tid];
    // 16-byte copies, all loads of the thread first: one round trip to memory
    constexpr int HV = LOWRANK / 8, HIT = (8 * NT * HV + 255) / 256;
    uint4 hv[HIT];
#pragma unroll
    for (int it = 0; it < HIT; it++) {
        const int idx = tid + it * 256;
        if (idx < m * HV) hv[it] = reinterpret_cast<const uint4*>(hhg + (size_t)(idx / HV) * LOWRANK)[idx % HV];
    }
#pragma unroll
    for (int it = 0; it < HIT; it++) {
        const int idx = tid + it * 256;
        if (idx < m * HV) reinterpret_cast<uint4*>(&hs[idx / HV][0])[idx % HV] = hv[it];
    }
    for (int idx = tid; idx < (8 * NT - m) * (LOWRANK + 8); idx += 256) hs[m + idx / (LOWRANK + 8)][idx % (LOWRANK + 8)] = __float2half_rn(0.f);
    __syncthreads();
    if (T >= HCU_TILES) return;
    const int g = lane >> 2, t4 = lane & 3;
    const __half* sp = s + (size_t)T * HCU_G * 16;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int gi = 0; gi < HCU_G; gi++) {
        float c[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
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
                    mma16(c[j], aa, b0, b1);
                }
            }
        }
        const float sg = __half2float(sp[gi * 16 + g]), sg8 = __half2float(sp[gi * 16 + g + 8]);
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8;
        }
    }
    // rows g (dd = g / 4, stream g % 4) and g + 8 (dd = 2 + g / 4); tokens 8 j + 2 t4 (+1)
    const int i = g & 3;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int dd = (e >> 1) * 2 + (g >> 2), tok = 8 * j + 2 * t4 + (e & 1);
            const int d = T * 4 + dd;
            const float gate = sigm(acc[j][(e >> 1) * 2 + (e & 1)]);
            v[e] = tok < m ? gate * rr[j][e] * rinv[tok][i] * (1.f + __bfloat162float(nw[i * H + d])) : 0.f;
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
                x[(size_t)tok * H + d] = __float2bfloat16(xv);
                if (xh) store_xh(xh + (size_t)tok * H, d, xv);
            }
        }
    }
    tail_prefetch_l2(pf, pfb);  // 
}

