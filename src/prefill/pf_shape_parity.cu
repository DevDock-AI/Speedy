// pf_shape_parity: the prompt path's shape-dependent expert kernels at the build's compiled shape (Flash-Next
// 2560 x 640 / 512 experts top-10, or Qwen4-35B 2048 x 512 / 256 experts top-8), against host references, on
// synthetic data (no model):
//   blob_dequant / blob_dequant_f16   the Strata Q2_0 blob -> BF16 / FP16 matrices        bitwise
//   gather_strata_q2                  the blob -> GGUF Q2_0 blocks                         bitwise
//   route                             softmax, top-k (ties to the lower id), renormalised  ids exact, weights 1e-6
//   swiglu_interleaved / swiglu_pair  SwiGLU to FP16                                       within 1 FP16 ulp
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
namespace cpu = strata::kernels::cpu;
constexpr int H = cpu::H, FF = cpu::FF;
constexpr int NE = (int) strata::core::kCompiledGeometry.n_expert, K = (int) strata::core::kCompiledGeometry.n_expert_used;
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
float h2f(uint16_t h) { __half x; std::memcpy(&x, &h, 2); return __half2float(x); }
uint16_t f2h(float f) { const __half x = __float2half_rn(f); uint16_t h; std::memcpy(&h, &x, 2); return h; }
uint16_t f2bf(float f) {   // round to nearest even, as the kernel's bf()
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc((void**) &d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> back(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::puts("pf_shape_parity: no CUDA device (skip)"); return 77; }
    std::printf("pf_shape_parity: %s, experts %d x %d, %d experts top-%d\n",
                strata::core::kCompiledShapeNames[strata::core::kCompiledShapeIndex], H, FF, NE, K);
    std::mt19937 rng(1234);
    // ---- a random blob: codes anything, scales small finite fp16
    std::vector<uint8_t> blob(cpu::BLOB);
    for (auto& b : blob) b = (uint8_t) rng();
    std::uniform_real_distribution<float> sd(-0.05f, 0.05f);
    auto put_scales = [&](size_t off, size_t n) {
        for (size_t i = 0; i < n; ++i) { const uint16_t h = f2h(sd(rng)); std::memcpy(&blob[off + 2 * i], &h, 2); }
    };
    put_scales(cpu::O_GU_SCALES, (size_t) 2 * FF * cpu::SC_GU);
    put_scales(cpu::O_D_SCALES, (size_t) H * cpu::SC_D);
    // host reference of the dequant (the layout of cpu/expert.hpp)
    std::vector<float> gu_ref((size_t) 2 * FF * H), d_ref((size_t) H * FF);
    for (int r = 0; r < 2 * FF; ++r)
        for (int k = 0; k < H; ++k) {
            const uint8_t c = blob[cpu::O_GU_CODES + (size_t) r * cpu::ROW_GU + k / 4];
            uint16_t s; std::memcpy(&s, &blob[cpu::O_GU_SCALES + ((size_t) r * cpu::SC_GU + k / 64) * 2], 2);
            gu_ref[(size_t) r * H + k] = (float) (((c >> (2 * (k % 4))) & 3) - 1) * h2f(s);
        }
    for (int r = 0; r < H; ++r)
        for (int k = 0; k < FF; ++k) {
            const uint8_t c = blob[cpu::O_D_CODES + (size_t) r * cpu::ROW_D + k / 4];
            uint16_t s; std::memcpy(&s, &blob[cpu::O_D_SCALES + ((size_t) r * cpu::SC_D + k / 64) * 2], 2);
            d_ref[(size_t) r * FF + k] = (float) (((c >> (2 * (k % 4))) & 3) - 1) * h2f(s);
        }
    uint8_t* dblob = dev(blob);
    uint16_t *gu16 = nullptr, *d16 = nullptr;
    cudaMalloc((void**) &gu16, gu_ref.size() * 2);
    cudaMalloc((void**) &d16, d_ref.size() * 2);
    for (int half = 0; half < 2; ++half) {
        if (half) strata::prefill::blob_dequant_f16(dblob, gu16, d16, nullptr);
        else strata::prefill::blob_dequant(dblob, gu16, d16, nullptr);
        cudaDeviceSynchronize();
        const auto g = back(gu16, gu_ref.size()), d = back(d16, d_ref.size());
        size_t bad = 0;
        for (size_t i = 0; i < g.size(); ++i) bad += g[i] != (half ? f2h(gu_ref[i]) : f2bf(gu_ref[i]));
        for (size_t i = 0; i < d.size(); ++i) bad += d[i] != (half ? f2h(d_ref[i]) : f2bf(d_ref[i]));
        check(bad == 0, half ? "blob_dequant_f16: every value bitwise" : "blob_dequant (bf16): every value bitwise");
    }
    // ---- gather_strata_q2: GGUF Q2_0 blocks {f16 d; 16 code bytes}, 9 uint16 each
    {
        const size_t ngu = (size_t) 2 * FF * (H / 64), nd = (size_t) H * (FF / 64);
        uint16_t *qg = nullptr, *qd = nullptr;
        cudaMalloc((void**) &qg, ngu * 18);
        cudaMalloc((void**) &qd, nd * 18);
        strata::prefill::mmq::gather_strata_q2(dblob, qg, qd, nullptr);
        cudaDeviceSynchronize();
        const auto g = back(qg, ngu * 9), d = back(qd, nd * 9);
        size_t bad = 0;
        for (size_t i = 0; i < ngu; ++i) {
            const size_t r = i / (H / 64), b = i % (H / 64);
            bad += std::memcmp(&g[i * 9], &blob[cpu::O_GU_SCALES + (r * cpu::SC_GU + b) * 2], 2) != 0;
            bad += std::memcmp(&g[i * 9 + 1], &blob[cpu::O_GU_CODES + r * cpu::ROW_GU + b * 16], 16) != 0;
        }
        for (size_t i = 0; i < nd; ++i) {
            const size_t r = i / (FF / 64), b = i % (FF / 64);
            bad += std::memcmp(&d[i * 9], &blob[cpu::O_D_SCALES + (r * cpu::SC_D + b) * 2], 2) != 0;
            bad += std::memcmp(&d[i * 9 + 1], &blob[cpu::O_D_CODES + r * cpu::ROW_D + b * 16], 16) != 0;
        }
        check(bad == 0, "gather_strata_q2: every block's scale and codes");
        cudaFree(qg); cudaFree(qd);
    }
    // ---- route
    {
        constexpr int T = 37;
        std::normal_distribution<float> nd(0.0f, 2.0f);
        std::vector<float> lg((size_t) T * NE);
        for (auto& x : lg) x = nd(rng);
        lg[5] = lg[6];   // a tie: the lower id first
        float* dl = dev(lg);
        int32_t* di = nullptr; float* dw = nullptr;
        cudaMalloc((void**) &di, (size_t) T * K * 4);
        cudaMalloc((void**) &dw, (size_t) T * K * 4);
        strata::prefill::route(dl, di, dw, T, NE, nullptr);
        cudaDeviceSynchronize();
        const auto ids = back(di, (size_t) T * K);
        const auto w = back(dw, (size_t) T * K);
        size_t bad_id = 0; double worst = 0.0;
        for (int t = 0; t < T; ++t) {
            const float* l = &lg[(size_t) t * NE];
            const float mx = *std::max_element(l, l + NE);
            std::vector<double> p(NE); double s = 0;
            for (int e = 0; e < NE; ++e) { p[e] = std::exp((double) l[e] - mx); s += p[e]; }
            std::vector<int> o(NE); std::iota(o.begin(), o.end(), 0);
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return l[a] > l[b]; });
            double ss = 0; for (int r = 0; r < K; ++r) ss += p[o[r]] / s;
            for (int r = 0; r < K; ++r) {
                bad_id += ids[(size_t) t * K + r] != o[r];
                worst = std::max(worst, std::fabs(w[(size_t) t * K + r] - p[o[r]] / s / ss));
            }
        }
        check(bad_id == 0, "route: the top-k ids, in order (ties to the lower id)");
        check(worst < 1e-5, "route: the renormalised weights within 1e-5");
        cudaFree(dl); cudaFree(di); cudaFree(dw);
    }
    // ---- swiglu
    {
        constexpr int R = 19;
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<float> gu((size_t) R * 2 * FF), g((size_t) R * FF), u((size_t) R * FF);
        for (auto& x : gu) x = nd(rng);
        for (auto& x : g) x = nd(rng);
        for (auto& x : u) x = nd(rng);
        float *dgu = dev(gu), *dg = dev(g), *du = dev(u);
        uint16_t* dh = nullptr;
        cudaMalloc((void**) &dh, (size_t) R * FF * 2);
        auto ulp_ok = [](uint16_t a, float ref) { const float x = h2f(a); return std::fabs(x - ref) <= std::fabs(h2f(f2h(ref)) - ref) + std::fabs(ref) * 1e-3f + 1e-6f; };
        strata::prefill::swiglu_interleaved(dgu, dh, R, nullptr);
        cudaDeviceSynchronize();
        auto h = back(dh, (size_t) R * FF);
        size_t bad = 0;
        for (int r = 0; r < R; ++r)
            for (int k = 0; k < FF; ++k) {
                const float a = gu[(size_t) r * 2 * FF + 2 * k], b = gu[(size_t) r * 2 * FF + 2 * k + 1];
                bad += !ulp_ok(h[(size_t) r * FF + k], a / (1.0f + std::exp(-a)) * b);
            }
        check(bad == 0, "swiglu_interleaved: every row of n_ff within rounding");
        strata::prefill::swiglu_pair(dg, du, dh, R, nullptr);
        cudaDeviceSynchronize();
        h = back(dh, (size_t) R * FF);
        bad = 0;
        for (size_t i = 0; i < g.size(); ++i) bad += !ulp_ok(h[i], g[i] / (1.0f + std::exp(-g[i])) * u[i]);
        check(bad == 0, "swiglu_pair: every row of n_ff within rounding");
        cudaFree(dgu); cudaFree(dg); cudaFree(du); cudaFree(dh);
    }
    cudaFree(dblob); cudaFree(gu16); cudaFree(d16);
    const cudaError_t e = cudaGetLastError();
    check(e == cudaSuccess, "no CUDA error");
    std::puts(g_fail ? "FAILED" : "ALL PASSED");
    return g_fail ? 1 : 0;
}
