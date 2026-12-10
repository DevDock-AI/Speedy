// src/prefill/gdn_c16_parity.cu - STRATA_GDN_FUSED16's chunk-16 recurrence (src/prefill/gdn_c16.cuh) against the
// production FP32 recurrence (gdn_rec_cols_pipe_kernel), both run through strata_prefill's real dispatch with the
// GdnProbe of include/strata/prefill/gdn_probe.hpp forcing the path (no kernel copies).  The build's compiled shape
// (Flash-Next or -DSTRATA_SHAPE=qwen4_35b) is read from strata/core/geometry.hpp, so the test runs in both builds.
//
// Synthetic inputs (q / k L2-normalized per key head as gdn_conv leaves them, v in [-1, 1), log gates in [-0.6, -0.01),
// betas in [0.05, 0.95), a non-zero state as after an earlier chunk), no model.  Cases: chunk lengths 128, 200, 1037
// and 1500 (not multiples of 16; 1500 crosses the 1024-token super-block) and the state carried across two prompt
// chunks (300 then 177 tokens).  Tolerance: the largest |difference| over the largest |reference value| must stay
// within 3e-2, for the output (the recurrence output before the norm) and for the state after each call: q, k and
// the state enter the tensor-core products as BF16 (8-bit significand, ~4e-3 an operand).  A full gdn_recurrence
// call (with the output norm) is also compared on its FP16 output.  Exit 77: no CUDA device, or the fused16 path is
// not eligible on this card (below sm_80).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/prefill/gdn_probe.hpp"
#include "strata/prefill/kernels.hpp"

namespace sp = strata::prefill;

namespace {
constexpr int S = (int) strata::core::kCompiledGeometry.ssm_state_size, HK = (int) strata::core::kCompiledGeometry.ssm_k_heads,
              HV = (int) strata::core::kCompiledGeometry.ssm_v_heads, C = (int) strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr double kTol = 3e-2;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct Inputs {
    std::vector<float> h, gate, beta;
};
Inputs make_inputs(int64_t T, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f), ug(-0.6f, -0.01f), ub(0.05f, 0.95f);
    Inputs in;
    in.h.resize((size_t) T * C);
    in.gate.resize((size_t) T * HV);
    in.beta.resize((size_t) T * HV);
    for (auto& x : in.h) x = u(rng);
    for (int64_t t = 0; t < T; ++t)
        for (int part = 0; part < 2; ++part)   // q and k heads to unit length
            for (int hk = 0; hk < HK; ++hk) {
                float* r = in.h.data() + (size_t) t * C + (size_t) part * HK * S + (size_t) hk * S;
                double ss = 0;
                for (int i = 0; i < S; ++i) ss += (double) r[i] * r[i];
                const float inv = (float) (1.0 / std::sqrt(ss + 1e-6));
                for (int i = 0; i < S; ++i) r[i] *= inv;
            }
    for (auto& x : in.gate) x = ug(rng);
    for (auto& x : in.beta) x = ub(rng);
    return in;
}

double rel_err(const std::vector<float>& a, const std::vector<float>& ref) {
    double md = 0, mr = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return INFINITY;
        md = std::max(md, (double) std::fabs(a[i] - ref[i]));
        mr = std::max(mr, (double) std::fabs(ref[i]));
    }
    return mr > 0 ? md / mr : (md > 0 ? INFINITY : 0.0);
}

struct Dev {
    float *state = nullptr, *h = nullptr, *gate = nullptr, *beta = nullptr, *y = nullptr;
};

// one recurrence call on the forced path; false if it did not run
bool run(int path, Dev& d, int64_t T, bool full, const float* z, const float* gamma, uint16_t* y16) {
    sp::GdnProbe pr;
    pr.force = path;
    sp::gdn_probe_install(&pr);
    if (full) sp::gdn_recurrence(d.state, d.h, d.gate, d.beta, z, gamma, 1e-6f, d.y, y16, T, nullptr);
    else sp::gdn_recurrence_state_only(d.state, d.h, d.gate, d.beta, d.y, T, nullptr);
    sp::gdn_probe_install(nullptr);
    ck(cudaDeviceSynchronize(), "recurrence");
    if (pr.selected != path) {
        std::printf("  path %s did not run: %s\n", sp::gdn_path_name(path), pr.reason);
        return false;
    }
    return true;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("gdn_c16_parity: no CUDA device (skip)\n");
        return 77;
    }
    std::printf("gdn_c16_parity: S %d, HK %d, HV %d, C %d, tolerance %.0e (max |diff| / max |ref|)\n", S, HK, HV, C, kTol);
    std::mt19937 rng(1209);
    const size_t ns = (size_t) S * HV * S;
    std::vector<float> state0(ns);
    {
        std::uniform_real_distribution<float> u(-0.3f, 0.3f);
        for (auto& x : state0) x = u(rng);
    }
    const int64_t Tmax = 1500;
    Dev d;
    ck(cudaMalloc(&d.state, ns * 4), "malloc");
    ck(cudaMalloc(&d.h, (size_t) Tmax * C * 4), "malloc");
    ck(cudaMalloc(&d.gate, (size_t) Tmax * HV * 4), "malloc");
    ck(cudaMalloc(&d.beta, (size_t) Tmax * HV * 4), "malloc");
    ck(cudaMalloc(&d.y, (size_t) Tmax * HV * S * 4), "malloc");
    int fails = 0;
    // a sequence of prompt chunks on one state: each case starts from state0
    const std::vector<std::vector<int64_t>> cases = {{128}, {200}, {1037}, {1500}, {300, 177}};
    for (const auto& chunks : cases) {
        std::vector<float> st_ref = state0, st_new = state0;
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const int64_t T = chunks[ci];
            const Inputs in = make_inputs(T, rng);
            ck(cudaMemcpy(d.h, in.h.data(), in.h.size() * 4, cudaMemcpyHostToDevice), "h");
            ck(cudaMemcpy(d.gate, in.gate.data(), in.gate.size() * 4, cudaMemcpyHostToDevice), "gate");
            ck(cudaMemcpy(d.beta, in.beta.data(), in.beta.size() * 4, cudaMemcpyHostToDevice), "beta");
            std::vector<float> y_ref((size_t) T * HV * S), y_new(y_ref.size());
            ck(cudaMemcpy(d.state, st_ref.data(), ns * 4, cudaMemcpyHostToDevice), "state");
            if (!run(sp::kGdnPipe, d, T, false, nullptr, nullptr, nullptr)) return 2;
            ck(cudaMemcpy(y_ref.data(), d.y, y_ref.size() * 4, cudaMemcpyDeviceToHost), "y");
            ck(cudaMemcpy(st_ref.data(), d.state, ns * 4, cudaMemcpyDeviceToHost), "state");
            ck(cudaMemcpy(d.state, st_new.data(), ns * 4, cudaMemcpyHostToDevice), "state");
            if (!run(sp::kGdnFused16, d, T, false, nullptr, nullptr, nullptr)) {
                std::printf("gdn_c16_parity: fused16 not eligible on this card (skip)\n");
                return 77;
            }
            ck(cudaMemcpy(y_new.data(), d.y, y_new.size() * 4, cudaMemcpyDeviceToHost), "y");
            ck(cudaMemcpy(st_new.data(), d.state, ns * 4, cudaMemcpyDeviceToHost), "state");
            const double ey = rel_err(y_new, y_ref), es = rel_err(st_new, st_ref);
            const bool ok = ey <= kTol && es <= kTol;
            std::printf("  %s case %zu chunk %zu: T %5lld  output %.2e  state %.2e\n", ok ? "ok  " : "FAIL", (size_t) (&chunks - &cases[0]),
                        ci, (long long) T, ey, es);
            fails += !ok;
        }
    }
    {   // the full call (output norm after the recurrence): FP16 outputs
        const int64_t T = 333;
        const Inputs in = make_inputs(T, rng);
        std::vector<float> z((size_t) T * HV * S), gamma(S);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (auto& x : z) x = u(rng);
        for (auto& x : gamma) x = 1.0f + 0.2f * u(rng);
        float *dz = nullptr, *dg = nullptr;
        uint16_t* dy16 = nullptr;
        ck(cudaMalloc(&dz, z.size() * 4), "malloc");
        ck(cudaMalloc(&dg, gamma.size() * 4), "malloc");
        ck(cudaMalloc(&dy16, z.size() * 2), "malloc");
        ck(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "z");
        ck(cudaMemcpy(dg, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice), "gamma");
        ck(cudaMemcpy(d.h, in.h.data(), in.h.size() * 4, cudaMemcpyHostToDevice), "h");
        ck(cudaMemcpy(d.gate, in.gate.data(), in.gate.size() * 4, cudaMemcpyHostToDevice), "gate");
        ck(cudaMemcpy(d.beta, in.beta.data(), in.beta.size() * 4, cudaMemcpyHostToDevice), "beta");
        std::vector<float> out[2];
        const int paths[2] = {sp::kGdnPipe, sp::kGdnFused16};
        for (int p = 0; p < 2; ++p) {
            ck(cudaMemcpy(d.state, state0.data(), ns * 4, cudaMemcpyHostToDevice), "state");
            if (!run(paths[p], d, T, true, dz, dg, dy16)) return p == 0 ? 2 : 77;
            std::vector<uint16_t> h16(z.size());
            ck(cudaMemcpy(h16.data(), dy16, h16.size() * 2, cudaMemcpyDeviceToHost), "y16");
            out[p].resize(h16.size());
            for (size_t i = 0; i < h16.size(); ++i) out[p][i] = __half2float(__ushort_as_half(h16[i]));
        }
        const double e = rel_err(out[1], out[0]);
        const bool ok = e <= kTol;
        std::printf("  %s full call (norm, FP16 out): T %lld  y16 %.2e\n", ok ? "ok  " : "FAIL", (long long) T, e);
        fails += !ok;
        cudaFree(dz);
        cudaFree(dg);
        cudaFree(dy16);
    }
    cudaFree(d.state);
    cudaFree(d.h);
    cudaFree(d.gate);
    cudaFree(d.beta);
    cudaFree(d.y);
    std::printf("gdn_c16_parity: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
