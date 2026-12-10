// prefill_dense_i8_test - the int8 tensor-core dense prompt product (dense_i8.hpp, STRATA_DENSE_I8=1) on random Q8_0
// weights and FP16 activations, against
//   - the default path, Gemm::native with STRATA_DENSE_I8 unset: dequant to FP16 + cuBLAS FP16 (all rows), and
//   - a double-precision host reference of the dequantized weights times the FP16 activations (sampled rows).
// The int8 path rounds the activations to int8 per 32 values (d = amax / 127, as moe_fused.cu does), so this is not
// a bitwise test.  With Gaussian activations that rounding is a relative error of about amax / (127 sqrt 12) ~ 5e-3
// sigma per value, independent across k, so the outputs carry a relative RMS error of about 5e-3.  Bounds, per case:
//   rel RMS (|err|_2 / |ref|_2 over all checked outputs)           <= 1.0e-2
//   worst row max rel (max |err| of a row / RMS of that row's ref)  <= 6.0e-2
// against both references.  Shapes: the Qwen4 35B-A3B dense projections (attn_qkv 2048 -> 8192, attn_gate
// 2048 -> 4096, ssm_out 4096 -> 2048, shared expert 2048 -> 512 and 512 -> 2048) at 1, 37, 512 and 2048 tokens, an N
// that is not a tile multiple, a strided Y (ldy > N) and beta = 1 (accumulate).  An all-zero token must give zeros.
// Exit 77 without a CUDA device of sm_86 or newer.
#include "strata/prefill/dense_i8.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace di8 = strata::prefill::dense_i8;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

uint16_t f2h(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
float h2f(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

struct Case { int64_t T, N, K, ldy; float beta; const char* what; };

struct Err { double rms = 0, worst = 0; };

// rows in `rows`, columns 0..N-1 of Y (stride ldy) against ref (stride N)
Err compare(const std::vector<float>& y, int64_t ldy, const std::vector<double>& ref, const std::vector<int64_t>& rows,
            int64_t N) {
    double e2 = 0, r2 = 0, worst = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        double re2 = 0, emax = 0;
        for (int64_t n = 0; n < N; ++n) {
            const double r = ref[i * N + n], e = (double) y[rows[i] * ldy + n] - r;
            re2 += r * r;
            e2 += e * e;
            emax = std::fmax(emax, std::fabs(e));
        }
        r2 += re2;
        const double rrms = std::sqrt(re2 / (double) N);
        if (rrms > 0) worst = std::fmax(worst, emax / rrms);
        else if (emax > 0) worst = INFINITY;   // the zero token
    }
    Err out;
    out.rms = r2 > 0 ? std::sqrt(e2 / r2) : (e2 > 0 ? INFINITY : 0.0);
    out.worst = worst;
    return out;
}

bool run_case(strata::prefill::Gemm& gm, cudaStream_t s, const Case& c, std::mt19937& rng) {
    const int64_t T = c.T, N = c.N, K = c.K, ldy = c.ldy, nkb = K / 32;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f);

    std::vector<uint8_t> w((size_t) N * nkb * 34);
    std::vector<float> wf((size_t) N * K);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t b = 0; b < nkb; ++b) {
            uint8_t* blk = &w[((size_t) n * nkb + b) * 34];
            const uint16_t d = f2h(sd(rng));
            std::memcpy(blk, &d, 2);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = (int8_t) qd(rng);
                blk[2 + j] = (uint8_t) q;
                wf[(size_t) n * K + b * 32 + j] = h2f(d) * (float) q;
            }
        }
    std::vector<uint16_t> x((size_t) T * K);
    const int64_t zero_row = T > 2 ? T / 2 : -1;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) x[(size_t) t * K + k] = t == zero_row ? f2h(0.0f) : f2h(nd(rng));
    std::vector<float> y0((size_t) T * ldy);
    for (auto& v : y0) v = nd(rng);

    void *dw = nullptr, *dx = nullptr, *dyr = nullptr, *dyi = nullptr, *dact = nullptr;
    ck(cudaMalloc(&dw, w.size()), "malloc w");
    ck(cudaMalloc(&dx, x.size() * 2), "malloc x");
    ck(cudaMalloc(&dyr, y0.size() * 4), "malloc y");
    ck(cudaMalloc(&dyi, y0.size() * 4), "malloc y");
    ck(cudaMalloc(&dact, di8::act_bytes(T, K)), "malloc act");
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "h2d w");
    ck(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "h2d x");
    ck(cudaMemcpy(dyr, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice), "h2d y");
    ck(cudaMemcpy(dyi, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice), "h2d y");

    if (!di8::supported(di8::kGgmlQ8_0, dw, N, K)) throw std::runtime_error("shape not supported");
    gm.native((const uint16_t*) dx, di8::kGgmlQ8_0, dw, (float*) dyr, T, N, K, ldy, c.beta, 0);
    di8::quantize((const uint16_t*) dx, T, K, dact, s);
    di8::gemm(dact, T, K, dw, N, (float*) dyi, ldy, c.beta, s);
    ck(cudaStreamSynchronize(s), "sync");

    std::vector<float> yr(y0.size()), yi(y0.size());
    ck(cudaMemcpy(yr.data(), dyr, yr.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(yi.data(), dyi, yi.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    cudaFree(dw); cudaFree(dx); cudaFree(dyr); cudaFree(dyi); cudaFree(dact);

    // the padding columns of a strided Y are untouched
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = N; n < ldy; ++n)
            if (yi[t * ldy + n] != y0[t * ldy + n]) { std::printf("  FAIL %s: wrote past N\n", c.what); return false; }

    // all rows against cuBLAS
    std::vector<int64_t> all(T);
    for (int64_t t = 0; t < T; ++t) all[t] = t;
    std::vector<int64_t> nz;   // compare() indexes ref by position in the row list, not by row
    for (int64_t t : all) if (t != zero_row) nz.push_back(t);
    std::vector<double> refc(nz.size() * N);
    for (size_t i = 0; i < nz.size(); ++i)
        for (int64_t n = 0; n < N; ++n) refc[i * N + n] = yr[nz[i] * ldy + n];
    const Err ec = compare(yi, ldy, refc, nz, N);

    // sampled rows (incl. first, last, the zero token) against the double reference
    std::vector<int64_t> rows;
    for (int64_t t = 0; t < T; t += (T > 16 ? T / 16 : 1)) rows.push_back(t);
    if (rows.back() != T - 1) rows.push_back(T - 1);
    std::vector<int64_t> rows_nz;
    for (int64_t t : rows) if (t != zero_row) rows_nz.push_back(t);
    std::vector<double> refd(rows_nz.size() * N);
    for (size_t i = 0; i < rows_nz.size(); ++i)
        for (int64_t n = 0; n < N; ++n) {
            double a = 0;
            for (int64_t k = 0; k < K; ++k) a += (double) h2f(x[rows_nz[i] * K + k]) * wf[(size_t) n * K + k];
            refd[i * N + n] = a + (double) c.beta * y0[rows_nz[i] * ldy + n];
        }
    const Err ed = compare(yi, ldy, refd, rows_nz, N);
    const Err ecd = compare(yr, ldy, refd, rows_nz, N);

    bool ok = ec.rms <= 1.0e-2 && ec.worst <= 6.0e-2 && ed.rms <= 1.0e-2 && ed.worst <= 6.0e-2;
    if (zero_row >= 0) {   // the zero token: exactly beta * Y
        for (int64_t n = 0; n < N; ++n)
            if (yi[zero_row * ldy + n] != c.beta * y0[zero_row * ldy + n] && !(c.beta == 0.0f && yi[zero_row * ldy + n] == 0.0f)) {
                ok = false;
                std::printf("  zero token: output %lld is %g\n", (long long) n, yi[zero_row * ldy + n]);
                break;
            }
    }
    std::printf("  %-4s %-26s T=%-5lld N=%-5lld K=%-5lld  i8 vs cuBLAS rms %.2e worst %.2e | i8 vs fp64 rms %.2e "
                "worst %.2e | cuBLAS vs fp64 rms %.2e\n",
                ok ? "ok" : "FAIL", c.what, (long long) T, (long long) N, (long long) K, ec.rms, ec.worst, ed.rms,
                ed.worst, ecd.rms);
    return ok;
}

}  // namespace

int main() {
    try {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
        if (!di8::device_ok()) { std::printf("the dense int8 kernel needs sm_86 or newer: skipped\n"); return 77; }
        unsetenv("STRATA_DENSE_I8");   // the reference is the default path
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "stream");
        strata::prefill::Gemm gm;
        std::string err;
        if (!gm.init(s, (int64_t) 8192 * 4096, err)) { std::printf("Gemm init: %s\n", err.c_str()); return 1; }
        const Case cases[] = {
            {1, 8192, 2048, 8192, 0.0f, "attn_qkv, one token"},
            {37, 8192, 2048, 8192, 0.0f, "attn_qkv"},
            {512, 4096, 2048, 4096, 0.0f, "attn_gate"},
            {2048, 2048, 4096, 2048, 0.0f, "ssm_out"},
            {512, 512, 2048, 512, 0.0f, "shexp gate/up"},
            {300, 2048, 512, 2048, 0.0f, "shexp down"},
            {2048, 8192, 2048, 8192, 0.0f, "attn_qkv, chunk"},
            {100, 200, 256, 200, 0.0f, "N not a tile multiple"},
            {70, 512, 2048, 600, 0.0f, "strided Y"},
            {130, 2048, 4096, 2048, 1.0f, "beta = 1"},
        };
        std::mt19937 rng(1209);
        bool ok = true;
        for (const Case& c : cases) ok = run_case(gm, s, c, rng) && ok;
        cudaStreamDestroy(s);
        std::printf(ok ? "prefill_dense_i8_test: PASS\n" : "prefill_dense_i8_test: FAIL\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("prefill_dense_i8_test: %s\n", e.what());
        return 1;
    }
}
