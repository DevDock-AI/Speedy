// include/strata/core/q4_opt.hpp - the Qwen4-35B-A3B decode speed-ups of Strata 0.2.28 (qwen4-opt, ported from Strata's
// include/strata/core/q4_opt.hpp; MIT, see NOTICE).
//
// STRATA_Q4_OPT is defined by CMakeLists.txt for the CUDA Qwen4-35B build only (-DSTRATA_SHAPE=qwen4_35b, not HIP).  Every other build
// (Flash-Next, HIP, CPU-only) leaves it undefined and compiles the text it had before: the changes sit inside #ifdef STRATA_Q4_OPT, and
// `q4_opt_enabled()` is a constant false there.  In a Qwen4-35B CUDA build STRATA_Q4_OPT=0 in the environment switches the changes off
// again (the unpatched engine's paths, for an A/B on the same binary).
#pragma once

#include <cstdlib>

namespace strata::core {

#ifdef STRATA_Q4_OPT
inline bool q4_opt_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_OPT"); return v == nullptr || v[0] != '0'; }();
    return on;
}
#else
constexpr bool q4_opt_enabled() { return false; }
#endif

/// the 256 experts / top-8 router shape of Qwen4-35B-A3B (the fused router and plan kernels exist for this shape only)
inline bool q4_router_fast(long long n_expert, long long k) { return q4_opt_enabled() && n_expert == 256 && k == 8; }

}  // namespace strata::core
