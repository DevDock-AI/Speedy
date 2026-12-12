// head_argmax_ninf_test - the TENSOR PARALLEL head split's greedy pick (head_argmax_part on both vocabulary slices, then
// head_argmax_combine) on an all -inf row returns 0, as argmax_rows and the unsplit head do, not the sentinel
// (llama.cpp #33974); ordinary rows, ties (the lower slice wins) and a one-slice -inf row keep their ids.  GPU,
// synthetic, no model; 77 without a GPU.
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::puts("no GPU: skipped"); return 77; }
    namespace k = strata::kernels;
    constexpr int kN = 1000, kRows = 5, kSentinel = 0x7fffffff;   // each slice: kN ids; own = [0, kN), peer = [kN, 2kN)
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> lo((size_t) kRows * kN, ninf), hi((size_t) kRows * kN, ninf);
    // row 0: all -inf (expect 0); row 1: max in the peer slice at 2kN-1; row 2: max in own at 7;
    // row 3: a tie across slices (own id 3 wins); row 4: own all -inf, peer has id kN+5
    for (int i = 0; i < kN; ++i) { lo[1 * kN + i] = 0.f; hi[1 * kN + i] = 0.f; lo[2 * kN + i] = 0.f; hi[2 * kN + i] = 0.f; }
    hi[1 * kN + kN - 1] = 5.f;
    lo[2 * kN + 7] = 5.f;
    lo[3 * kN + 3] = 2.f; hi[3 * kN + 3] = 2.f;
    hi[4 * kN + 5] = -1e30f;
    const int expect[kRows] = {0, 2 * kN - 1, 7, 3, kN + 5};
    float *dlo, *dhi, *vlo, *vhi; int32_t* dout;
    cudaMalloc(&dlo, lo.size() * 4); cudaMalloc(&dhi, hi.size() * 4);
    cudaMalloc(&vlo, kRows * 16); cudaMalloc(&vhi, kRows * 16); cudaMalloc(&dout, kRows * 4);
    cudaMemcpy(dlo, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dhi, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dout, 0x55, kRows * 4);
    k::head_argmax_part(dlo, kRows, kN, 0, kSentinel, vlo, nullptr);
    k::head_argmax_part(dhi, kRows, kN, kN, kSentinel, vhi, nullptr);
    k::head_argmax_combine(vlo, vhi, kRows, dout, nullptr, nullptr);
    int32_t out[kRows];
    if (cudaMemcpy(out, dout, sizeof out, cudaMemcpyDeviceToHost) != cudaSuccess) { std::puts("CUDA error"); return 1; }
    int bad = 0;
    for (int r = 0; r < kRows; ++r) {
        const bool ok = out[r] == expect[r];
        bad += !ok;
        std::printf("row %d: %d (expect %d) %s\n", r, out[r], expect[r], ok ? "ok" : "FAIL");
    }
    cudaFree(dlo); cudaFree(dhi); cudaFree(vlo); cudaFree(vhi); cudaFree(dout);
    std::puts(bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
