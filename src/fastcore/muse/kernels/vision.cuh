// The picture encoder's kernels. Inputs and weights of a product are fp16 (all weights are exact in it), sums fp32. n rows of patches, D = 1,536 numbers each, in the order of the windows
constexpr int VD = 1536, VHEADS = 16, VE = 96, VPIX = 1184, VSIDE = 32, VKEYS = 64;      // VPIX: 2 x 3 x 14 x 14 = 1,176 colours, filled up to a multiple of 16
DI float lane_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
DI float block_sum(float v, float* wv) {
    v = lane_sum(v);
    if (!(threadIdx.x & 31)) wv[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); i++) v += wv[i];
    __syncthreads();
    return v;
}
DI float as_bf16(float f) { const unsigned u = bits_of(f); return of_bits((u + 0x7fffu + (u >> 16 & 1u)) & 0xffff0000u); }
DI float gelu(float x) { return .5f * x * (1.f + erff(x * .70710678118654752f)); }
// the weights of the file as fp16; groups of 32 with an fp16 scale (and least value)
__global__ void __launch_bounds__(256) v_unpack4(const unsigned char* w, const u16* sc, const u16* lo, int N, int K, u16* to) {
    const int row = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const size_t g = (size_t) row * (K / 32) + k / 32;
        to[(size_t) row * K + k] = f2h(as_bf16((float) (w[(size_t) row * (K / 2) + k / 2] >> (k & 1) * 4 & 15) * h2f(sc[g]) + h2f(lo[g])));
    }
}
__global__ void __launch_bounds__(256) v_unpack8(const signed char* w, const u16* sc, int N, int K, u16* to) {
    const int row = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) to[(size_t) row * K + k] = f2h(as_bf16((float) w[(size_t) row * K + k] * h2f(sc[(size_t) row * (K / 32) + k / 32])));
}
// y = x w' + bias, n rows by N columns. OUT 0: fp32; 1: fp16 behind a gelu; 2: added to y. A block has 128 rows by 128 columns, a warp 32 by 64
template <int OUT> __global__ void __launch_bounds__(256) v_gemm(const u16* x, const u16* w, const float* bias, int n, int K, int N, void* y) {
    __shared__ __align__(16) uint4 xs[256], ws[256];
    const int tid = threadIdx.x, lane = tid & 31, i = lane >> 2, q = lane & 3, rg = tid >> 6, cg = tid >> 5 & 1, cols = ((N + 127) / 128), r0 = blockIdx.x / cols * 128, c0 = blockIdx.x % cols * 128;
    const unsigned *xu = (const unsigned*) xs, *wu = (const unsigned*) ws;
    float c[2][8][4];
    MUSE_UNROLL for (int m = 0; m < 2; m++) MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) c[m][t][j] = 0.f;
    for (int k = 0; k < K; k += 16) {
        const int r = r0 + tid / 2, col = c0 + tid / 2;
        const uint4 a = r < n ? *(const uint4*) (x + (size_t) r * K + k + tid % 2 * 8) : uint4{0u, 0u, 0u, 0u}, b = col < N ? *(const uint4*) (w + (size_t) col * K + k + tid % 2 * 8) : uint4{0u, 0u, 0u, 0u};
        __syncthreads();
        xs[tid] = a, ws[tid] = b;
        __syncthreads();
        MUSE_UNROLL for (int m = 0; m < 2; m++) {
            const int at = (rg * 32 + m * 16 + i) * 8 + q;
            const unsigned f[4] = {xu[at], xu[at + 64], xu[at + 4], xu[at + 68]};
            MUSE_UNROLL for (int t = 0; t < 8; t++) { const int v = (cg * 64 + t * 8 + i) * 8 + q; mma_h(c[m][t], f, wu[v], wu[v + 4]); }
        }
    }
    MUSE_UNROLL for (int m = 0; m < 2; m++) MUSE_UNROLL for (int h = 0; h < 2; h++) {
        const int row = r0 + rg * 32 + m * 16 + h * 8 + i;
        if (row >= n) continue;
        MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 2; j++) {
            const int col = c0 + cg * 64 + t * 8 + 2 * q + j;
            if (col >= N) continue;
            const size_t at = (size_t) row * N + col;
            const float v = c[m][t][h * 2 + j] + (bias ? bias[col] : 0.f);
            if (OUT == 0) ((float*) y)[at] = v; else if (OUT == 1) ((u16*) y)[at] = f2h(gelu(v)); else ((float*) y)[at] += v;
        }
    }
}
// colours of the patches: slot[s] = y * width + x of the patch in place s. 255 times the model's (colour - 127.5) / 127.5: a whole number, exact in fp16;
// v_positions divides the product. (Rounded colours alone made the rows of a photo 18 times less exact: 6.8e-2 instead of 3.8e-3)
__global__ void __launch_bounds__(256) v_patches(const unsigned char* rgb, const int* slot, int gw, int n, u16* to) {
    const int s = blockIdx.x, py = slot[s] / gw, px = slot[s] % gw;
    for (int k = threadIdx.x; k < VPIX; k += blockDim.x) {
        const int c = k % 588 / 196, y = k % 196 / 14, x = k % 14;
        to[(size_t) s * VPIX + k] = k < 1176 ? f2h(2.f * (float) rgb[((size_t) (py * 14 + y) * (gw * 14) + px * 14 + x) * 3 + c] - 255.f) : (u16) 0;
    }
}
struct Tap { int at[4]; float w[4]; };          // a patch's place in the table of learned positions
__global__ void __launch_bounds__(256) v_positions(const Tap* tap, const float* table, float* x) {
    const Tap t = tap[blockIdx.x];
    for (int k = threadIdx.x; k < VD; k += blockDim.x) { float v = 0.f; for (int i = 0; i < 4; i++) v += t.w[i] * table[(size_t) t.at[i] * VD + k]; float& to = x[(size_t) blockIdx.x * VD + k]; to = to / 255.f + v; }
}
__global__ void __launch_bounds__(256) v_norm(const float* x, const float* w, const float* b, float* same, u16* to) {      // the layer norm of a row, as fp16, or back into fp32 (same)
    __shared__ float wv[8];
    const float* r = x + (size_t) blockIdx.x * VD;
    float s = 0.f;
    for (int k = threadIdx.x; k < VD; k += blockDim.x) s += r[k];
    const float m = block_sum(s, wv) / VD;
    s = 0.f;
    for (int k = threadIdx.x; k < VD; k += blockDim.x) s += (r[k] - m) * (r[k] - m);
    const float f = 1.f / sqrtf(block_sum(s, wv) / VD + 1e-5f);
    for (int k = threadIdx.x; k < VD; k += blockDim.x) { const float v = (r[k] - m) * f * w[k] + b[k]; const size_t at = (size_t) blockIdx.x * VD + k; if (same) same[at] = v; else to[at] = f2h(v); }
}
// WHAT 0: queries, turned, times 1 / sqrt(96) [head][row][96]; 1: keys, turned [head][part][64][96]; 2: values [head][part][96][64]. at: a row's place among the parts of 64 keys, a window begins a new part
template <int WHAT> __global__ void __launch_bounds__(256) v_place(const float* y, const int2* pos, const int* at, int n, int parts, u16* to) {
    const int row = blockIdx.x, part = at[row] / VKEYS, key = at[row] % VKEYS;
    const float* r = y + (size_t) row * VD;
    for (int k = threadIdx.x; k < VD; k += blockDim.x) {
        const int h = k / VE, e = k % VE;
        float v = r[k];
        if (WHAT < 2) {
            const int a = e % 48;
            const float t = (float) (a < 24 ? pos[row].x : pos[row].y) * powf(10000.f, -(float) (2 * (a % 24)) / 48.f);
            v = e < 48 ? v * cosf(t) - r[k + 48] * sinf(t) : v * cosf(t) + r[k - 48] * sinf(t);
        }
        if (WHAT == 0) to[((size_t) h * n + row) * VE + e] = f2h(v * .10206207261596576f);
        else if (WHAT == 1) to[(((size_t) h * parts + part) * VKEYS + key) * VE + e] = f2h(v);
        else to[(((size_t) h * parts + part) * VE + e) * VKEYS + key] = f2h(v);
    }
}
struct Job { int row, n, part, keys; };         // up to 64 rows that see `keys` keys from a part on
__global__ void __launch_bounds__(128) v_attn(const u16* qs, const u16* ks, const u16* vs, const Job* job, int jobs, int n, int parts, u16* z) {
    __shared__ __align__(16) uint4 ksh[VKEYS * VE / 8], vsh[VKEYS * VE / 8];
    const int tid = threadIdx.x, lane = tid & 31, i = lane >> 2, q = lane & 3, h = blockIdx.x / jobs, w0 = (tid >> 5) * 16;
    const Job b = job[blockIdx.x % jobs];
    const unsigned *ku = (const unsigned*) ksh, *vu = (const unsigned*) vsh;
    const bool on[2] = {w0 + i < b.n, w0 + i + 8 < b.n};
    unsigned a[6][4];
    MUSE_UNROLL for (int t = 0; t < 6; t++) MUSE_UNROLL for (int r = 0; r < 2; r++) {
        const unsigned* p = (const unsigned*) (qs + ((size_t) h * n + b.row + w0 + i + r * 8) * VE) + t * 8 + q;
        a[t][r] = on[r] ? p[0] : 0u, a[t][r + 2] = on[r] ? p[4] : 0u;
    }
    float most[2] = {-INFINITY, -INFINITY}, all[2] = {0.f, 0.f}, y[12][4];
    MUSE_UNROLL for (int t = 0; t < 12; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) y[t][j] = 0.f;
    for (int part = 0; part * VKEYS < b.keys; part++) {
        const int left = b.keys - part * VKEYS;
        const size_t from = ((size_t) h * parts + b.part + part) * VKEYS * VE;
        __syncthreads();
        for (int k = tid; k < VKEYS * VE / 8; k += 128) ksh[k] = ((const uint4*) (ks + from))[k], vsh[k] = ((const uint4*) (vs + from))[k];
        __syncthreads();
        float s[8][4], top[2] = {-INFINITY, -INFINITY};
        MUSE_UNROLL for (int t = 0; t < 8; t++) {
            MUSE_UNROLL for (int j = 0; j < 4; j++) s[t][j] = 0.f;
            MUSE_UNROLL for (int k = 0; k < 6; k++) { const int v = (t * 8 + i) * (VE / 2) + k * 8 + q; mma_h(s[t], a[k], ku[v], ku[v + 4]); }
            MUSE_UNROLL for (int j = 0; j < 4; j++) { if (t * 8 + 2 * q + (j & 1) >= left) s[t][j] = -INFINITY; top[j >> 1] = fmaxf(top[j >> 1], s[t][j]); }
        }
        MUSE_UNROLL for (int r = 0; r < 2; r++) {
            MUSE_UNROLL for (int o = 1; o < 4; o <<= 1) top[r] = fmaxf(top[r], __shfl_xor_sync(~0u, top[r], o));
            const float m = fmaxf(most[r], top[r]), f = expf(most[r] - m);
            most[r] = m, all[r] *= f;
            MUSE_UNROLL for (int t = 0; t < 12; t++) y[t][r * 2] *= f, y[t][r * 2 + 1] *= f;
        }
        MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) s[t][j] = expf(s[t][j] - most[j >> 1]), all[j >> 1] += s[t][j];
        MUSE_UNROLL for (int k = 0; k < 4; k++) {
            const unsigned p[4] = {pack2(s[2 * k][0], s[2 * k][1]), pack2(s[2 * k][2], s[2 * k][3]), pack2(s[2 * k + 1][0], s[2 * k + 1][1]), pack2(s[2 * k + 1][2], s[2 * k + 1][3])};
            MUSE_UNROLL for (int t = 0; t < 12; t++) { const int v = (t * 8 + i) * (VKEYS / 2) + k * 8 + q; mma_h(y[t], p, vu[v], vu[v + 4]); }
        }
    }
    MUSE_UNROLL for (int r = 0; r < 2; r++) {
        MUSE_UNROLL for (int o = 1; o < 4; o <<= 1) all[r] += __shfl_xor_sync(~0u, all[r], o);
        if (!on[r]) continue;
        u16* to = z + (size_t) (b.row + w0 + i + r * 8) * VD + h * VE + 2 * q;
        MUSE_UNROLL for (int t = 0; t < 12; t++) to[t * 8] = f2h(y[t][r * 2] / all[r]), to[t * 8 + 1] = f2h(y[t][r * 2 + 1] / all[r]);
    }
}
__global__ void __launch_bounds__(256) v_merge(const float* x, const int* place, int gw, u16* to) {      // 2 x 2 patches as one row, for every number the four together
    const int r = blockIdx.x, y = r / (gw / 2) * 2, c = r % (gw / 2) * 2;
    for (int k = threadIdx.x; k < VD * 4; k += blockDim.x) to[(size_t) r * VD * 4 + k] = f2h(x[(size_t) place[(y + (k >> 1 & 1)) * gw + c + (k & 1)] * VD + k / 4]);
}
__global__ void __launch_bounds__(256) v_rows(const float* y, u16* to) {      // the norm that the rows of tokens get too
    __shared__ float wv[8];
    const float* r = y + (size_t) blockIdx.x * H;
    float s = 0.f;
    for (int k = threadIdx.x; k < H; k += blockDim.x) s += r[k] * r[k];
    const float f = 1.f / sqrtf(block_sum(s, wv) / H + 1e-5f);
    for (int k = threadIdx.x; k < H; k += blockDim.x) to[(size_t) blockIdx.x * H + k] = f2h(r[k] * f);
}
