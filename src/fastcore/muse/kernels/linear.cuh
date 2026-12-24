// Products with the 4-bit weights (group 256, scale and offset) on INT8 inputs. Piece of engine.cu.
// The sums of a group are whole numbers, exact; the groups are added in order with one rounding each (group_add): one row, 32 rows, a prompt piece and the test on the host give the same bits.
constexpr float MAGIC = 12582912.f;            // 1.5 * 2^23: a sum that starts at these bits is the float MAGIC + sum (at most 256 * 15 * 127 < 2^22)
constexpr int MAGIC_BITS = 0x4b400000;
struct Mat { const char* w = nullptr; const unsigned* s = nullptr; int N = 0, K = 0; Mat rows(int n0, int n) const { return {w + w_bytes(n0, K), s + s_bytes(n0, K) / 4, n, K}; } };   // n0: a multiple of 128

// 1 to 32 rows (NT: tiles of 16): a block has 16 W rows of weights (W warps of 16) for one reading of the inputs, which go through shared memory a group (256 columns) at a time. While one group is computed the next one,
// 2 KB of weights a warp and its inputs, is on its way
// LEAN: only the 12 parts of lean_head.h, the others as their mean and 6 directions let expect: t has 8 fp16 a row of weights, aim 8 floats a row;
// the marks (end of a turn, thinking ...), LEAN_MARKS rows of weights from `marks` on, are not like words, the guess is bad for them: they always come through
struct Guess { const u16* t = nullptr; const float* aim = nullptr; int marks = -1; };
template <int NT, int W, bool LEAN = false> __global__ void __launch_bounds__(W * 32) k_gemv(const Mat m, const Q x, int n, float* y, int ldy, const Guess e) {
    constexpr int T = W * 32, XS = NT * 256, XJ = XS / T;          // XS: pieces of 16 bytes, 16 rows by 256 columns are 256 of them
    __shared__ __align__(16) uint4 xs[2][XS];
    const int tid = threadIdx.x, lane = tid & 31, r = lane >> 2, q = lane & 3, G = m.K / WGRP, tile = (blockIdx.x * W + (tid >> 5)) * 2;
    const bool on = tile < m.N / 8;
    const uint4* xc = (const uint4*) x.codes(0);
    const float* gs = x.gs(0);
    struct Pend { uint4 x[XJ]; uint2 w[2][4], s[2]; };
    auto load = [&](int g) {
        Pend p;
        MUSE_UNROLL for (int j = 0; j < XJ; j++) { const int i = tid + j * T; p.x[j] = xc[((size_t) (i / 256) * (m.K / 64) + g * 4) * 64 + i % 256]; }
        MUSE_UNROLL for (int t = 0; t < 2; t++) {
            MUSE_UNROLL for (int k = 0; k < 4; k++) p.w[t][k] = on ? ((const uint2*) (m.w + (size_t) (tile + t) * (size_t) m.K * 4))[(g * 4 + k) * 32 + lane] : uint2{0u, 0u};
            p.s[t] = on ? ((const uint2*) (m.s + (size_t) (tile + t) * G * 8))[g * 4 + q] : uint2{0u, 0u};
        }
        return p;
    };
    float acc[2][NT][4];
    MUSE_UNROLL for (int t = 0; t < 2; t++) MUSE_UNROLL for (int i = 0; i < NT; i++) MUSE_UNROLL for (int j = 0; j < 4; j++) acc[t][i][j] = 0.f;
    const int P = LEAN ? LEAN_READ : G;
    Pend next = load(LEAN ? lean_part(0) : 0);
    for (int p = 0; p < P; p++) {
        const int g = LEAN ? lean_part(p) : p;
        MUSE_UNROLL for (int j = 0; j < XJ; j++) xs[p & 1][tid + j * T] = next.x[j];
        const Pend now = next;
        if (p + 1 < P) next = load(LEAN ? lean_part(p + 1) : p + 1);
        __syncthreads();
        int c[2][NT][4];
        MUSE_UNROLL for (int t = 0; t < 2; t++) MUSE_UNROLL for (int i = 0; i < NT; i++) MUSE_UNROLL for (int j = 0; j < 4; j++) c[t][i][j] = MAGIC_BITS;
        MUSE_UNROLL for (int k = 0; k < 4; k++) MUSE_UNROLL for (int i = 0; i < NT; i++) {
            const uint4 a0 = xs[p & 1][(i * 4 + k) * 64 + lane * 2], a1 = xs[p & 1][(i * 4 + k) * 64 + lane * 2 + 1];
            const unsigned f0[4] = {a0.x, a0.y, a0.z, a0.w}, f1[4] = {a1.x, a1.y, a1.z, a1.w};
            MUSE_UNROLL for (int t = 0; t < 2; t++) {
                const uint2 b = now.w[t][k];
                mma_i8(c[t][i], f0, b.x & 0x0f0f0f0fu, b.x >> 4 & 0x0f0f0f0fu);
                mma_i8(c[t][i], f1, b.y & 0x0f0f0f0fu, b.y >> 4 & 0x0f0f0f0fu);
            }
        }
        MUSE_UNROLL for (int i = 0; i < NT; i++) MUSE_UNROLL for (int h = 0; h < 2; h++) {
            const float sum = gs[(i * 16 + h * 8 + r) * G + g];
            MUSE_UNROLL for (int t = 0; t < 2; t++) {
                const uint2 so = now.s[t];
                const float sc[2] = {h2f(so.x & 0xffffu), h2f(so.y & 0xffffu)}, of[2] = {h2f(so.x >> 16), h2f(so.y >> 16)};
                MUSE_UNROLL for (int j = 0; j < 2; j++) acc[t][i][h * 2 + j] = group_add(acc[t][i][h * 2 + j], __int_as_float(c[t][i][h * 2 + j]) - MAGIC, sum, sc[j], of[j]);
            }
        }
    }
    if (!on) return;
    MUSE_UNROLL for (int i = 0; i < NT; i++) MUSE_UNROLL for (int h = 0; h < 2; h++) {
        const int row = i * 16 + h * 8 + r;
        if (row >= n) continue;
        const float f = *x.sx(row);
        float* to = y + (size_t) row * ldy + tile * 8 + 2 * q;
        MUSE_UNROLL for (int t = 0; t < 2; t++) {
            float v[2] = {acc[t][i][h * 2] * f, acc[t][i][h * 2 + 1] * f};
            if constexpr (LEAN) MUSE_UNROLL for (int j = 0; j < 2; j++) {
                const uint4 a = *(const uint4*) (e.t + (size_t) ((tile + t) * 8 + 2 * q + j) * 8);
                const unsigned w[4] = {a.x, a.y, a.z, a.w};
                MUSE_UNROLL for (int k = 0; k < 4; k++) v[j] += h2f(w[k] & 0xffffu) * e.aim[row * 8 + 2 * k] + h2f(w[k] >> 16) * e.aim[row * 8 + 2 * k + 1];
                if (e.marks >= 0 && (unsigned) ((tile + t) * 8 + 2 * q + j - e.marks) < (unsigned) LEAN_MARKS) v[j] += 1e6f;
            }
            to[t * 8] = v[0], to[t * 8 + 1] = v[1];
        }
    }
}
// Up to 512 rows (a slice): blocks of 128 inputs by 128 rows of weights, 8 warps of 32 by 64. 64 columns at a time go through shared memory: while one step is computed the next one lies there and
// the one after it is on its way. The blocks of one part of the weights run side by side, so the weights come once from memory for all of them
__global__ void __launch_bounds__(256) k_gemm(const Mat m, const Q x, int n, float* y, int ldy) {
    __shared__ __align__(16) uint4 xs[3][512];
    __shared__ __align__(16) uint4 ws[3][256];
    const int T = (n + 127) / 128, bt = blockIdx.x % T, bn = blockIdx.x / T, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, q = lane & 3;
    const int KB = m.K / 64, G = m.K / WGRP, wt = (warp & 3) * 2, wn = (warp >> 2) * 8;
    const char* xc = (const char*) x.codes(0);
    const float* gs = x.gs(0);
    struct Pend { uint4 a, b, w; };
    auto load = [&](int k) {
        Pend p;
        p.a = *(const uint4*) (xc + ((size_t) (bt * 8 + tid / 64) * KB + k) * 1024 + tid % 64 * 16);
        p.b = *(const uint4*) (xc + ((size_t) (bt * 8 + 4 + tid / 64) * KB + k) * 1024 + tid % 64 * 16);
        p.w = *(const uint4*) (m.w + ((size_t) (bn * 16 + tid / 16) * KB + k) * 256 + tid % 16 * 16);
        return p;
    };
    auto keep = [&](const Pend& p, int k) { xs[k % 3][tid] = p.a, xs[k % 3][tid + 256] = p.b, ws[k % 3][tid] = p.w; };
    float acc[2][8][4];
    int c[2][8][4];
    MUSE_UNROLL for (int i = 0; i < 2; i++) MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) acc[i][t][j] = 0.f, c[i][t][j] = MAGIC_BITS;
    Pend next = load(0);
    keep(next, 0);
    next = load(1);                            // (K >= 256: there are at least 4 steps)
    for (int k = 0; k < KB; k++) {
        if (k + 1 < KB) { keep(next, k + 1); if (k + 2 < KB) next = load(k + 2); }
        __syncthreads();                       // step k was written before the last one; nobody reads step k - 2 any more, whose place k + 1 took
        const uint2* b = (const uint2*) ws[k % 3] + wn * 32 + lane;
        MUSE_UNROLL for (int i = 0; i < 2; i++) {
            const uint4 a0 = xs[k % 3][(wt + i) * 64 + lane * 2], a1 = xs[k % 3][(wt + i) * 64 + lane * 2 + 1];
            const unsigned f0[4] = {a0.x, a0.y, a0.z, a0.w}, f1[4] = {a1.x, a1.y, a1.z, a1.w};
            MUSE_UNROLL for (int t = 0; t < 8; t++) {
                const uint2 v = b[t * 32];
                mma_i8(c[i][t], f0, v.x & 0x0f0f0f0fu, v.x >> 4 & 0x0f0f0f0fu);
                mma_i8(c[i][t], f1, v.y & 0x0f0f0f0fu, v.y >> 4 & 0x0f0f0f0fu);
            }
        }
        if (k % 4 != 3) continue;
        const int g = k / 4;
        const float* gp = gs + (size_t) ((bt * 8 + wt) * 16 + r) * G + g;
        const float sum[2][2] = {{gp[0], gp[8 * G]}, {gp[16 * G], gp[24 * G]}};
        MUSE_UNROLL for (int t = 0; t < 8; t++) {
            const uint2 so = ((const uint2*) (m.s + ((size_t) (bn * 16 + wn + t) * G + g) * 8))[q];
            const float sc[2] = {h2f(so.x & 0xffffu), h2f(so.y & 0xffffu)}, of[2] = {h2f(so.x >> 16), h2f(so.y >> 16)};
            MUSE_UNROLL for (int i = 0; i < 2; i++) MUSE_UNROLL for (int h = 0; h < 2; h++) MUSE_UNROLL for (int j = 0; j < 2; j++) {
                int& v = c[i][t][h * 2 + j];
                float& f = acc[i][t][h * 2 + j];
                f = group_add(f, __int_as_float(v) - MAGIC, sum[i][h], sc[j], of[j]), v = MAGIC_BITS;
            }
        }
    }
    MUSE_UNROLL for (int i = 0; i < 2; i++) MUSE_UNROLL for (int h = 0; h < 2; h++) {
        const int row = (bt * 8 + wt + i) * 16 + h * 8 + r;
        if (row >= n) continue;
        const float f = *x.sx(row);
        float* to = y + (size_t) row * ldy + (bn * 16 + wn) * 8 + 2 * q;
        MUSE_UNROLL for (int t = 0; t < 8; t++) to[t * 8] = acc[i][t][h * 2] * f, to[t * 8 + 1] = acc[i][t][h * 2 + 1] * f;
    }
}
DI uint4 bf16_of(const float4* p) {             // 8 numbers
    const float4 a = p[0], b = p[1];
    return uint4{to_bf16(a.x) | (unsigned) to_bf16(a.y) << 16, to_bf16(a.z) | (unsigned) to_bf16(a.w) << 16, to_bf16(b.x) | (unsigned) to_bf16(b.y) << 16, to_bf16(b.z) | (unsigned) to_bf16(b.w) << 16};
}
// bf16 matrices of the drafter (the kernels of its convolutions, the selector) on bf16 tensor cores: blocks of 64 rows of weights, a warp has 16 of them and every second 128 columns. At most 32 inputs, K a
// multiple of 256. The inputs of 256 columns go through shared memory. Of 32 columns a lane takes 8 in one piece (row r: columns 8 q ..), the same of both factors: which column is which is free in a product
template <int NT> __global__ void __launch_bounds__(256) k_gemv_bf(const u16* w, int N, int K, const float* x, int ldx, int n, float* y, int ldy) {      // NT: tiles of 8 inputs
    __shared__ __align__(16) uint4 xs[2][NT * 256];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3, half = warp >> 2, row0 = blockIdx.x * 64 + (warp & 3) * 16, steps = K / 256;
    const bool on = row0 < N;
    struct In { uint4 v[NT]; };
    struct We { uint4 a[4], b[4]; };
    auto inputs = [&](int k) {
        In p;
        MUSE_UNROLL for (int t = 0; t < NT; t++) {
            p.v[t] = uint4{0u, 0u, 0u, 0u};
            const int row = t * 8 + r;
            if (row < n) p.v[t] = bf16_of((const float4*) (x + (size_t) row * ldx + k * 256 + warp * 32 + q * 8));
        }
        return p;
    };
    auto weights = [&](int k) {
        We p;
        MUSE_UNROLL for (int s = 0; s < 4; s++) {
            p.a[s] = p.b[s] = uint4{0u, 0u, 0u, 0u};
            if (!on) continue;
            const u16* f = w + (size_t) (row0 + r) * K + k * 256 + half * 128 + s * 32 + q * 8;
            p.a[s] = *(const uint4*) f, p.b[s] = *(const uint4*) (f + (size_t) 8 * K);
        }
        return p;
    };
    float c[NT][4];
    MUSE_UNROLL for (int t = 0; t < NT; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) c[t][j] = 0.f;
    In in = inputs(0);
    We we = weights(0);
    for (int k = 0; k < steps; k++) {
        MUSE_UNROLL for (int t = 0; t < NT; t++) xs[k & 1][t * 256 + tid] = in.v[t];
        const We now = we;
        if (k + 1 < steps) in = inputs(k + 1), we = weights(k + 1);
        __syncthreads();
        MUSE_UNROLL for (int s = 0; s < 4; s++) {
            const unsigned f0[4] = {now.a[s].x, now.b[s].x, now.a[s].y, now.b[s].y}, f1[4] = {now.a[s].z, now.b[s].z, now.a[s].w, now.b[s].w};
            MUSE_UNROLL for (int t = 0; t < NT; t++) {
                const uint4 v = xs[k & 1][t * 256 + (half * 4 + s) * 32 + lane];
                mma_b(c[t], f0, v.x, v.y), mma_b(c[t], f1, v.z, v.w);
            }
        }
    }
    __syncthreads();
    float* o = (float*) xs;
    if (half) MUSE_UNROLL for (int t = 0; t < NT; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) o[(t * 4 + j) * 128 + (tid & 127)] = c[t][j];
    __syncthreads();
    if (half || !on) return;
    MUSE_UNROLL for (int t = 0; t < NT; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) {
        const int row = t * 8 + 2 * q + (j & 1);
        if (row < n) y[(size_t) row * ldy + row0 + r + (j >> 1) * 8] = c[t][j] + o[(t * 4 + j) * 128 + tid];
    }
}
// ---- the head with parts left out (lean_head.h)
// The 8 columns from k on of a row of weights, as 4-bit codes in file order
DI unsigned weights8(const Mat& m, int row, int k) { return *(const unsigned*) (m.w + ((size_t) (row / 8) * (size_t) (m.K / 64) + (size_t) (k / 64)) * 256 + (row & 7) * 32 + k % 64 / 2); }
DI unsigned scales(const Mat& m, int row, int g) { return m.s[((size_t) (row / 8) * (size_t) (m.K / WGRP) + (size_t) g) * 8 + (row & 7)]; }
// once: what a row of weights gives with the mean and with every direction. col: [7][14 * 256]
__global__ void __launch_bounds__(256) k_lean_table(const Mat m, const float* col, u16* to) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= m.N) return;
    for (int d = 0; d < 8; d++) {
        float v = 0.f;
        if (d <= LEAN_DIRS) for (int i = 0; i < LEAN_REST; i++) {
            const int g = lean_part(LEAN_READ + i);
            const unsigned w = weights8(m, row, g * WGRP + lane * 8), so = scales(m, row, g);
            for (int k = 0; k < 8; k++) v += ((float) (w >> 4 * k & 15u) + h2f(so >> 16)) * h2f(so & 0xffffu) * col[((size_t) d * LEAN_REST + i) * WGRP + lane * 8 + k];
        }
        v = wsum(v);
        if (!lane) to[(size_t) row * 8 + d] = f2h(v);
    }
}
// a row's share in every direction, 1 for the mean
__global__ void __launch_bounds__(256) k_lean_aim(const Q x, const float* col, float* aim) {
    __shared__ float part[8][LEAN_DIRS];
    const int row = blockIdx.x, t = threadIdx.x;
    const signed char* c = x.codes(row);
    const float f = *x.sx(row);
    float v[LEAN_DIRS] = {};
    for (int i = 0; i < LEAN_REST; i++) {
        const float a = (float) c[code_at(row % SL, lean_part(LEAN_READ + i) * WGRP + t, x.K)] * f - col[i * WGRP + t];
        MUSE_UNROLL for (int d = 0; d < LEAN_DIRS; d++) v[d] += a * col[((d + 1) * LEAN_REST + i) * WGRP + t];
    }
    MUSE_UNROLL for (int d = 0; d < LEAN_DIRS; d++) { v[d] = wsum(v[d]); if (!(t & 31)) part[t >> 5][d] = v[d]; }
    __syncthreads();
    if (t >= 8) return;
    float s = t ? 0.f : 1.f;
    if (t && t <= LEAN_DIRS) for (int i = 0; i < 8; i++) s += part[i][t - 1];
    aim[row * 8 + t] = s;
}
// the tokens of a list get the values of the whole head, the same bits as k_gemv's: a warp a token, 128 warps a row
__global__ void __launch_bounds__(256) k_lean_exact(const Mat m, const Q x, const int* count, uint2* list, int cap) {
    const int row = blockIdx.x / 16, lane = threadIdx.x & 31, G = m.K / WGRP, n = min(count[row], cap), at = lane * 8;
    const signed char* c = x.codes(row);
    const float *gs = x.gs(row), f = *x.sx(row);
    for (int i = (blockIdx.x % 16) * 8 + (threadIdx.x >> 5); i < n; i += 128) {
        const int token = (int) list[(size_t) row * cap + i].x;
        float acc = 0.f;
        for (int g = 0; g < G; g++) {
            const unsigned w = weights8(m, token, g * WGRP + at);
            int v = 0;
            MUSE_UNROLL for (int k = 0; k < 8; k++) v += (int) (w >> 4 * k & 15u) * (int) c[code_at(row % SL, g * WGRP + at + k, m.K)];
            v = wsum(v);
            const unsigned so = scales(m, token, g);
            acc = group_add(acc, (float) v, gs[g], h2f(so & 0xffffu), h2f(so >> 16));
        }
        if (!lane) list[(size_t) row * cap + i].y = bits_of(acc * f);
    }
}
