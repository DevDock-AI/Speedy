// src/fastcore/kernels/ops.cu - the largest value of a row over the cards: each card's best of its vocabulary slice, then the best
// of those. Equal values: the smaller index, so the result does not depend on the number of cards.
#include <cfloat>
#include <climits>

#include "speedy/fastcore/kernels/ops.cuh"

namespace {

__global__ void argmax_local_kernel(const float* __restrict__ logits, int v, int off,
                                    float* __restrict__ out, const int* __restrict__ map) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int mi = blockIdx.x;
    const float* row = logits + (size_t)mi * v;
    float best = -FLT_MAX;
    int idx = 0;
    for (int i = threadIdx.x; i < v; i += blockDim.x)
        if (row[i] > best) { best = row[i]; idx = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { bv[warp] = best; bi[warp] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++)
            if (bv[w] > best || (bv[w] == best && bi[w] < idx)) { best = bv[w]; idx = bi[w]; }
        out[mi * 2] = best;
        out[mi * 2 + 1] = __int_as_float(map ? map[idx] : idx + off);
    }
}

__global__ void argmax_final_kernel(const float* __restrict__ pairs, int ngpu, int m,
                                    int* __restrict__ tokens) {
    const int mi = threadIdx.x;
    if (mi >= m) return;
    float best = -FLT_MAX;
    int idx = INT_MAX;  // (a -FLT_MAX pair, e.g. head4r's best INT4 candidate of a row without a finite exact value, can win; re-review N1)
    for (int g = 0; g < ngpu; g++) {
        const float v = pairs[(g * m + mi) * 2];
        const int i = __float_as_int(pairs[(g * m + mi) * 2 + 1]);
        if (v > best || (v == best && i < idx)) { best = v; idx = i; }
    }
    tokens[mi] = idx == INT_MAX ? 0 : idx;
}

}  // namespace

void argmax_local(const float* logits, int v, int m, int vocab_off, float* out_pairs,
                  cudaStream_t st, const int* map) {
    argmax_local_kernel<<<m, 1024, 0, st>>>(logits, v, vocab_off, out_pairs, map);
}

void argmax_final(const float* pairs, int ngpu, int m, int* tokens, cudaStream_t st) {
    argmax_final_kernel<<<1, m > 32 ? 64 : 32, 0, st>>>(pairs, ngpu, m, tokens);  // thread per row (<= 64)
}
