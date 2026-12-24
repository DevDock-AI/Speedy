// src/fastcore/kernels_ple.cuh - part of core_kernels.cuh (included there, inside namespace speedy::fastcore)
// ------------------------------------------------------------------ PLE (layer 1)
// per (row, stream): key_n = norm_key(key_i), q_n = norm_query(R_i), gate = sgnsqrt(<key_n, q_n> / sqrt(H)),
// gv_i = sigmoid(gate) * value, gvn_i = norm_conv(gv_i). grid (HC, m), 256 threads
__global__ void k_ple_gate(const float* __restrict__ key, const float* __restrict__ val, const float* __restrict__ R,
                           const bf16* __restrict__ nk, const bf16* __restrict__ nq, const bf16* __restrict__ nc,
                           float* __restrict__ gv, float* __restrict__ gvn) {
    __shared__ float sh[32];
    const int i = blockIdx.x, t = blockIdx.y;
    const float* k = key + (size_t)t * RW + i * H;
    const float* r = R + (size_t)t * RW + i * H;
    float sk = 0.f, sq = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) { sk += k[d] * k[d]; sq += r[d] * r[d]; }
    sk = block_sum<256>(sk, sh);
    sq = block_sum<256>(sq, sh);
    const float ik = rsqrtf(sk / H + EPS), iq = rsqrtf(sq / H + EPS);
    float dot = 0.f;
    for (int d = threadIdx.x; d < H; d += 256)
        dot += (k[d] * ik * (1.f + __bfloat162float(nk[i * H + d]))) * (r[d] * iq * (1.f + __bfloat162float(nq[i * H + d])));
    dot = block_sum<256>(dot, sh) / sqrtf((float)H);
    const float g = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float s = sigm(g);
    const float* v = val + (size_t)t * H;
    float sc = 0.f;
    for (int d = threadIdx.x; d < H; d += 256) { const float a = s * v[d]; sc += a * a; }
    sc = block_sum<256>(sc, sh);
    const float ic = rsqrtf(sc / H + EPS);
    for (int d = threadIdx.x; d < H; d += 256) {
        const float a = s * v[d];
        gv[(size_t)t * RW + i * H + d] = a;
        gvn[(size_t)t * RW + i * H + d] = a * ic * (1.f + __bfloat162float(nc[i * H + d]));
    }
}
// dilated causal conv (k = 4, dilation 3) over gvn with a 9-row history, R += gv + silu(conv); rows in order.
// Deferred commit as k_dn_conv_d: hist holds the committed history, pend [MAXM][RW] the last forward's rows.
__global__ void k_ple_conv(const float* __restrict__ gv, const float* __restrict__ gvn, const bf16* __restrict__ cw,
                           float* __restrict__ hist, float* __restrict__ pend, const int* __restrict__ pn,
                           float* __restrict__ R, int m, bool now = false) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= RW) return;
    float h[9];
#pragma unroll
    for (int j = 0; j < 9; j++) h[j] = hist[j * RW + c];  // h[0] = oldest (t - 9)
    const int n = *pn;
    for (int r = 0; r < n; r++) {
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = h[j + 1];
        h[8] = pend[(size_t)r * RW + c];
    }
#pragma unroll
    for (int j = 0; j < 9; j++) hist[j * RW + c] = h[j];
    const float w0 = __bfloat162float(cw[c * 4 + 0]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < m; t++) {
        const float cur = gvn[(size_t)t * RW + c];
        if (!now) pend[(size_t)t * RW + c] = cur;
        const float o = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        R[(size_t)t * RW + c] += gv[(size_t)t * RW + c] + silu(o);
#pragma unroll
        for (int j = 0; j < 8; j++) h[j] = h[j + 1];
        h[8] = cur;
    }
    if (now)
#pragma unroll
        for (int j = 0; j < 9; j++) hist[j * RW + c] = h[j];
}

