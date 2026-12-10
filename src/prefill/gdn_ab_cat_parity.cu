// src/prefill/gdn_ab_cat_parity.cu - STRATA_GDN_AB_CAT (prefill.cpp gdn_ab_proj): the GDN alpha and beta projections
// as one BF16 GEMM over the stacked weight [alpha; beta] (N = 2 HV) against the two GEMMs (N = HV each) writing the two
// halves of the same [T][2 HV] rows, over the Qwen4 / Flash-Next shapes and a sweep of chunk sizes T, with and
// without the second (lo) pass that adds into Y (GPU, synthetic, no model).
//
//     build/gdn_ab_cat_parity [--tol R] [--bench]   (ctest: --tol 1e-5)
// Exit 0: every output bitwise equal, or (with --tol R) within relative error R of the two-call result.  A bitwise
// failure is information, not a bug: the BLAS may choose another algorithm for N = 2 HV; then the A/B needs greedy and
// KLD checks before STRATA_GDN_AB_CAT=1 can be used.
#include "strata/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
__global__ void fill_bf16(uint16_t* p, int64_t n, unsigned seed, float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = (unsigned) i * 2654435761u + seed;
    x ^= x >> 16; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    const float f = ((float) (x & 0xffff) / 32768.0f - 1.0f) * scale;
    unsigned u; memcpy(&u, &f, 4);
    p[i] = (uint16_t) (u >> 16);
}
bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
struct Shape { const char* what; int64_t HV, K; };
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    double tol = -1.0;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tol" && i + 1 < argc) tol = std::atof(argv[++i]);
        bench |= a == "--bench";
    }
    cudaStream_t st = nullptr;
    if (!ok(cudaStreamCreate(&st), "stream")) return 1;
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    const Shape shapes[] = {{"qwen4-35b", 32, 2048}, {"flash-next", 48, 2560}};
    const int64_t Ts[] = {1, 2, 3, 7, 16, 31, 64, 100, 256, 511, 512, 1000, 2048, 4096, 8191, 8192};
    const int64_t TMAX = 8192;
    long long cases = 0, bad = 0;
    for (const Shape& s : shapes) {
        const int64_t HV = s.HV, K = s.K, N2 = 2 * HV;
        uint16_t *W = nullptr, *X = nullptr, *Xlo = nullptr;
        float *Ya = nullptr, *Yb = nullptr;
        if (!ok(cudaMalloc((void**) &W, (size_t) N2 * K * 2), "W") || !ok(cudaMalloc((void**) &X, (size_t) TMAX * K * 2), "X") ||
            !ok(cudaMalloc((void**) &Xlo, (size_t) TMAX * K * 2), "Xlo") ||
            !ok(cudaMalloc((void**) &Ya, (size_t) TMAX * N2 * 4), "Ya") || !ok(cudaMalloc((void**) &Yb, (size_t) TMAX * N2 * 4), "Yb")) return 1;
        fill_bf16<<<(unsigned) ((N2 * K + 255) / 256), 256, 0, st>>>(W, N2 * K, 3u + (unsigned) K, 0.05f);
        fill_bf16<<<(unsigned) ((TMAX * K + 255) / 256), 256, 0, st>>>(X, TMAX * K, 11u, 2.0f);
        fill_bf16<<<(unsigned) ((TMAX * K + 255) / 256), 256, 0, st>>>(Xlo, TMAX * K, 29u, 0.01f);
        const uint16_t* Wa = W;
        const uint16_t* Wb = W + (size_t) HV * K;
        for (int lo = 0; lo < 2; ++lo)
            for (const int64_t T : Ts) {
                // the two calls (bf16_proj twice, ldy = 2 HV)
                gemm.bf16(X, Wa, Ya, T, HV, K, N2, 0.0f);
                if (lo) gemm.bf16(Xlo, Wa, Ya, T, HV, K, N2, 1.0f);
                gemm.bf16(X, Wb, Ya + HV, T, HV, K, N2, 0.0f);
                if (lo) gemm.bf16(Xlo, Wb, Ya + HV, T, HV, K, N2, 1.0f);
                // the one call (gdn_ab_proj under STRATA_GDN_AB_CAT=1)
                gemm.bf16(X, W, Yb, T, N2, K, N2, 0.0f);
                if (lo) gemm.bf16(Xlo, W, Yb, T, N2, K, N2, 1.0f);
                std::vector<float> a((size_t) T * N2), b((size_t) T * N2);
                if (!ok(cudaMemcpyAsync(a.data(), Ya, a.size() * 4, cudaMemcpyDeviceToHost, st), "a") ||
                    !ok(cudaMemcpyAsync(b.data(), Yb, b.size() * 4, cudaMemcpyDeviceToHost, st), "b") ||
                    !ok(cudaStreamSynchronize(st), "sync")) return 1;
                ++cases;
                long long nd = 0;
                double worst = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (std::memcmp(&a[i], &b[i], 4) == 0) continue;
                    ++nd;
                    const double r = std::fabs((double) a[i] - b[i]) / std::fmax(1e-30, std::fabs((double) a[i]));
                    if (r > worst) worst = r;
                }
                const bool fail = nd && !(tol >= 0.0 && worst <= tol);
                if (nd) std::printf("  %-10s lo=%d T %5lld: %lld outputs differ, worst rel %.3g%s\n", s.what, lo, (long long) T, nd, worst,
                                    fail ? "  *** FAIL ***" : "");
                bad += fail;
            }
        if (bench) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (const int64_t T : {(int64_t) 512, (int64_t) 2048, (int64_t) 8192}) {
                float ms[2] = {0, 0};
                for (int one = 0; one < 2; ++one) {
                    cudaEventRecord(e0, st);
                    for (int r = 0; r < 20; ++r) {
                        if (one) gemm.bf16(X, W, Yb, T, N2, K, N2, 0.0f);
                        else { gemm.bf16(X, Wa, Ya, T, HV, K, N2, 0.0f); gemm.bf16(X, Wb, Ya + HV, T, HV, K, N2, 0.0f); }
                    }
                    cudaEventRecord(e1, st);
                    cudaEventSynchronize(e1);
                    cudaEventElapsedTime(&ms[one], e0, e1);
                }
                std::printf("BENCH %-10s T %5lld | two GEMMs %.4f ms | one GEMM %.4f ms\n", s.what, (long long) T, ms[0] / 20, ms[1] / 20);
            }
        }
        cudaFree(W); cudaFree(X); cudaFree(Xlo); cudaFree(Ya); cudaFree(Yb);
    }
    std::printf("gdn_ab_cat_parity: %lld cases, %lld failed\n", cases, bad);
    return bad ? 1 : 0;
}
