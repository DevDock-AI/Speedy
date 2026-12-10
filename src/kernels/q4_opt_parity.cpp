// src/kernels/q4_opt_parity.cpp - the Strata 0.2.28 qwen4-opt kernels (STRATA_Q4_OPT, the CUDA Qwen4-35B build) against the paths they
// replace.  GPU, synthetic, no model.  A build without STRATA_Q4_OPT (or STRATA_Q4_OPT=0 at run time) prints a skip line and passes.
//
//   1. native_router_topk_logits (top-8 on the logits, softmax over the 8) vs native_router_topk (full softmax): the same expert ids in the
//      same order for 1..8 rows, the weights within 2e-6 (fp32 rounding: the 1 / sum over all 256 experts cancels).
//   2. route_and_plan_256x8 (router + all-resident plan in one launch): ids / weights bitwise native_router_topk_logits', the plan every word
//      the host replay of resident_plan's contract (distinct experts in routing order, entries ascending); a non-resident expert: empty plan
//      and *plan_err = 1.
//   3. the 2048-wide constant-trip bf16 reads (STRATA_SMALL_UNR bit 0: bf16_gemv_fp32_mmvf / _multi, bit 1: gdn_ab_multi) bitwise the plain
//      loops (the variable is read per launch, so the test flips it between launches).
//   4. bf16_gemv_fp32_mmvf_multi_aux for 1..4 rows (the shared expert's gate row as one more CTA) bitwise the two separate calls.
// Regression (12-09): 2 failed for every n while route_and_plan_256x8 sat in verify_kernels.cu (IEEE expf / divide, not
// native_router.cu's --use_fast_math: weights an ulp off), and for n = 5..8 the m8 kernel ranked a group's entries by atomicAdd
// arrival (not ascending).  Now route_and_plan_q4.cu (fast-math) with the rank from the routing order.
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef STRATA_Q4_OPT
namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
void small_unr(const char* v) {
#if defined(_WIN32)
    _putenv_s("STRATA_SMALL_UNR", v);
#else
    setenv("STRATA_SMALL_UNR", v, 1);
#endif
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}
int cases = 0, bad = 0;
void expect(bool ok, const char* what, int a, int b) {
    ++cases;
    if (!ok) { std::printf("    *** %s (%d, %d) ***\n", what, a, b); ++bad; }
}
}  // namespace

int main() {
    if (!strata::core::q4_opt_enabled()) { std::printf("q4_opt_parity: STRATA_Q4_OPT=0, skipped\n"); return 0; }
    int dev = 0, major = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(4870);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int NE = 256, K = 8, MAXT = 8;

    // ---- 1 + 2: the router and the fused router + plan
    float* d_logits;
    int32_t *d_ids_a, *d_ids_b, *d_ids_c, *d_res, *d_plan;
    float *d_w_a, *d_w_b, *d_w_c;
    uint32_t* d_err;
    const long long capx = (long long) k::kVerifyMaxT * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    ck(cudaMalloc(&d_logits, MAXT * NE * 4), "logits");
    ck(cudaMalloc(&d_ids_a, MAXT * K * 4), "ids");
    ck(cudaMalloc(&d_ids_b, MAXT * K * 4), "ids");
    ck(cudaMalloc(&d_ids_c, MAXT * K * 4), "ids");
    ck(cudaMalloc(&d_w_a, MAXT * K * 4), "w");
    ck(cudaMalloc(&d_w_b, MAXT * K * 4), "w");
    ck(cudaMalloc(&d_w_c, MAXT * K * 4), "w");
    ck(cudaMalloc(&d_res, NE * 4), "res");
    ck(cudaMalloc(&d_plan, plan_words * 4), "plan");
    ck(cudaMalloc(&d_err, 4), "err");
    std::vector<int32_t> res(NE);
    for (int e = 0; e < NE; ++e) res[e] = (e * 37 + 11) % 1000;
    const long long blob = 4096;
    uint8_t* const cache_base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced
    const bool fused_ok = k::route_and_plan_256x8_supported();
    if (major >= 7 && !fused_ok) expect(false, "route_and_plan_256x8_supported() false on sm_70+", major, 0);
    for (int n = 1; n <= MAXT; ++n) {
        for (int rep = 0; rep < 24; ++rep) {
            std::vector<float> logits((size_t) n * NE);
            for (auto& v : logits) v = nd(rng) * (rep % 3 == 0 ? 0.25f : 2.0f);
            if (rep % 4 == 1)   // shared experts across the rows: the plan's grouping has duplicates
                for (int t = 1; t < n; ++t) std::memcpy(&logits[(size_t) t * NE], &logits[0], NE * 4);
            ck(cudaMemcpy(d_logits, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice), "logits");
            k::native_router_topk(d_logits, d_ids_a, d_w_a, NE, K, n, st);
            k::native_router_topk_logits(d_logits, d_ids_b, d_w_b, n, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<int32_t> ia(n * K), ib(n * K);
            std::vector<float> wa(n * K), wb(n * K);
            ck(cudaMemcpy(ia.data(), d_ids_a, n * K * 4, cudaMemcpyDeviceToHost), "ia");
            ck(cudaMemcpy(ib.data(), d_ids_b, n * K * 4, cudaMemcpyDeviceToHost), "ib");
            ck(cudaMemcpy(wa.data(), d_w_a, n * K * 4, cudaMemcpyDeviceToHost), "wa");
            ck(cudaMemcpy(wb.data(), d_w_b, n * K * 4, cudaMemcpyDeviceToHost), "wb");
            expect(ia == ib, "topk_logits: expert ids differ from native_router_topk", n, rep);
            float maxd = 0.0f;
            for (int i = 0; i < n * K; ++i) maxd = std::fmax(maxd, std::fabs(wa[i] - wb[i]));
            expect(maxd <= 2e-6f, "topk_logits: weights beyond fp32 rounding", n, rep);
            if (!fused_ok) continue;

            ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "res");
            ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
            ck(cudaMemset(d_err, 0, 4), "err0");
            k::route_and_plan_256x8(d_logits, d_ids_c, d_w_c, n, d_res, cache_base, nullptr, blob, d_plan, capx, st, d_err);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<int32_t> ic(n * K), plan(plan_words);
            std::vector<float> wc(n * K);
            uint32_t perr = 9;
            ck(cudaMemcpy(ic.data(), d_ids_c, n * K * 4, cudaMemcpyDeviceToHost), "ic");
            ck(cudaMemcpy(wc.data(), d_w_c, n * K * 4, cudaMemcpyDeviceToHost), "wc");
            ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "plan");
            ck(cudaMemcpy(&perr, d_err, 4, cudaMemcpyDeviceToHost), "perr");
            expect(ic == ib && std::memcmp(wc.data(), wb.data(), (size_t) n * K * 4) == 0,
                   "route_and_plan: ids / weights not bitwise topk_logits'", n, rep);
            // host replay of the plan contract
            const int ne = n * K;
            std::vector<int> first;
            for (int i = 0; i < ne; ++i) {
                bool seen = false;
                for (int f : first) seen = seen || f == ib[i];
                if (!seen) first.push_back(ib[i]);
            }
            const int groups = (int) first.size();
            std::vector<int32_t> start(groups + 1), dst(ne), tok(ne);
            std::vector<unsigned long long> ptr(groups);
            int pos = 0;
            for (int g = 0; g < groups; ++g) {
                start[g] = pos;
                ptr[g] = (unsigned long long) (uintptr_t) cache_base + (unsigned long long) res[first[g]] * (unsigned long long) blob;
                for (int i = 0; i < ne; ++i)
                    if (ib[i] == first[g]) { dst[pos] = i; tok[pos] = i / K; ++pos; }
            }
            start[groups] = ne;
            const int32_t counts[3] = {groups, ne, 0};
            bool ok = perr == 0 && std::memcmp(plan.data(), counts, 12) == 0;
            ok = ok && std::memcmp(plan.data() + 4, start.data(), (size_t) (groups + 1) * 4) == 0;
            const int32_t* pdst = plan.data() + 4 + capx + 1;
            ok = ok && std::memcmp(pdst, dst.data(), (size_t) ne * 4) == 0;
            ok = ok && std::memcmp(pdst + capx, tok.data(), (size_t) ne * 4) == 0;
            ok = ok && std::memcmp(plan.data() + ptr_off, ptr.data(), (size_t) groups * 8) == 0;
            ok = ok && plan[(size_t) (ptr_off + 4 * capx)] == ne;
            expect(ok, "route_and_plan: the plan differs from the host replay", n, rep);

            if (rep == 0) {   // a routed expert that is not resident: empty plan, *plan_err = 1
                std::vector<int32_t> res2 = res;
                res2[ib[0]] = -1;
                ck(cudaMemcpy(d_res, res2.data(), NE * 4, cudaMemcpyHostToDevice), "res2");
                ck(cudaMemset(d_err, 0, 4), "err0");
                k::route_and_plan_256x8(d_logits, d_ids_c, d_w_c, n, d_res, cache_base, nullptr, blob, d_plan, capx, st, d_err);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(plan.data(), d_plan, 16, cudaMemcpyDeviceToHost), "plan");
                ck(cudaMemcpy(&perr, d_err, 4, cudaMemcpyDeviceToHost), "perr");
                expect(perr == 1 && plan[0] == 0 && plan[1] == 0, "route_and_plan: a non-resident expert was planned", n, rep);
            }
        }
    }

    // ---- 3 + 4: the 2048-wide bf16 reads
    const int NI = 2048, NO = 256, HV = 32;
    std::vector<uint16_t> w((size_t) NO * NI), waux(NI), wab((size_t) 2 * HV * NI);
    for (auto& v : w) v = bf16_of(nd(rng) * 0.05f);
    for (auto& v : waux) v = bf16_of(nd(rng) * 0.05f);
    for (auto& v : wab) v = bf16_of(nd(rng) * 0.05f);
    std::vector<float> x((size_t) MAXT * NI), dt(HV), sa(HV);
    for (auto& v : x) v = nd(rng);
    for (auto& v : dt) v = nd(rng);
    for (auto& v : sa) v = -std::fabs(nd(rng));
    uint16_t *d_w, *d_waux, *d_wab;
    float *d_x, *d_y0, *d_y1, *d_ya0, *d_ya1, *d_dt, *d_sa, *d_g0, *d_g1, *d_b0, *d_b1;
    ck(cudaMalloc(&d_w, w.size() * 2), "w");
    ck(cudaMalloc(&d_waux, waux.size() * 2), "waux");
    ck(cudaMalloc(&d_wab, wab.size() * 2), "wab");
    ck(cudaMalloc(&d_x, x.size() * 4), "x");
    ck(cudaMalloc(&d_y0, MAXT * NO * 4), "y0");
    ck(cudaMalloc(&d_y1, MAXT * NO * 4), "y1");
    ck(cudaMalloc(&d_ya0, MAXT * 4), "ya0");
    ck(cudaMalloc(&d_ya1, MAXT * 4), "ya1");
    ck(cudaMalloc(&d_dt, HV * 4), "dt");
    ck(cudaMalloc(&d_sa, HV * 4), "sa");
    for (float** p : {&d_g0, &d_g1, &d_b0, &d_b1}) ck(cudaMalloc(p, MAXT * HV * 4), "gb");
    ck(cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "w");
    ck(cudaMemcpy(d_waux, waux.data(), waux.size() * 2, cudaMemcpyHostToDevice), "waux");
    ck(cudaMemcpy(d_wab, wab.data(), wab.size() * 2, cudaMemcpyHostToDevice), "wab");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(d_dt, dt.data(), HV * 4, cudaMemcpyHostToDevice), "dt");
    ck(cudaMemcpy(d_sa, sa.data(), HV * 4, cudaMemcpyHostToDevice), "sa");
    auto same = [&](const float* a, const float* b, size_t nfl) {
        std::vector<float> ha(nfl), hb(nfl);
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaMemcpy(ha.data(), a, nfl * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(hb.data(), b, nfl * 4, cudaMemcpyDeviceToHost), "b");
        return std::memcmp(ha.data(), hb.data(), nfl * 4) == 0;
    };
    for (int n = 1; n <= MAXT; ++n) {
        small_unr("0");
        k::bf16_gemv_fp32_mmvf_multi(d_x, NI, d_w, d_y0, NO, NI, NO, n, st);
        k::gdn_ab_multi(d_x, d_wab, d_wab + (size_t) HV * NI, d_dt, d_sa, d_g0, d_b0, NI, HV, n, st);
        small_unr("3");
        k::bf16_gemv_fp32_mmvf_multi(d_x, NI, d_w, d_y1, NO, NI, NO, n, st);
        k::gdn_ab_multi(d_x, d_wab, d_wab + (size_t) HV * NI, d_dt, d_sa, d_g1, d_b1, NI, HV, n, st);
        expect(same(d_y0, d_y1, (size_t) n * NO), "mmvf 2048: the constant-trip read differs from the plain loop", n, 0);
        expect(same(d_g0, d_g1, (size_t) n * HV) && same(d_b0, d_b1, (size_t) n * HV),
               "gdn_ab 2048: the constant-trip read differs from the plain loop", n, 0);
        if (n <= 4) {
            for (const char* su : {"0", "3"}) {
                small_unr(su);
                k::bf16_gemv_fp32_mmvf_multi(d_x, NI, d_w, d_y0, NO, NI, NO, n, st);
                k::bf16_gemv_fp32_mmvf_multi(d_x, NI, d_waux, d_ya0, 1, NI, 1, n, st);
                const bool took = k::bf16_gemv_fp32_mmvf_multi_aux(d_x, NI, d_w, d_y1, NO, NI, NO, n, d_waux, d_ya1, 1, st);
                expect(took, "multi_aux: the one-launch path was not taken", n, su[0] - '0');
                if (took)
                    expect(same(d_y0, d_y1, (size_t) n * NO) && same(d_ya0, d_ya1, (size_t) n),
                           "multi_aux: not bitwise the two separate calls", n, su[0] - '0');
            }
        }
    }
    std::printf("q4_opt_parity: %d cases, %d failures\n", cases, bad);
    if (bad) return 1;
    std::printf("q4_opt_parity OK\n");
    return 0;
}
#else
int main() {
    std::printf("q4_opt_parity: not a STRATA_Q4_OPT build, skipped\n");
    return 0;
}
#endif
