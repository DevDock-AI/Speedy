// src/core/nv_defaults_test.cpp - the NVIDIA per-architecture default tables (no GPU needed): the sm_121 (GB10, DGX Spark) table, its
// two off switches, and that no other card's table changed.
#include "strata/core/nv_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static const std::string* find(const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
    for (const auto& kv : t)
        if (kv.first == k) return &kv.second;
    return nullptr;
}

int main() {
    using namespace strata::core;
    unset("STRATA_SM121_PERF");
    unset("STRATA_SM86_PERF");
    unset("STRATA_SM60_PERF");
    unset("STRATA_EMULATE_CC");
    // GB10 (12.1): the four measured switches, and nothing else
    {
        const auto t = nv_default_env(12, 1, false);
        CHECK(t.size() == 4);
        CHECK(find(t, "STRATA_PF_FUSED") && *find(t, "STRATA_PF_FUSED") == "1");
        CHECK(find(t, "STRATA_PREFILL_NVFP4") && *find(t, "STRATA_PREFILL_NVFP4") == "w4a4");
        CHECK(find(t, "STRATA_HC_UPMIX") && *find(t, "STRATA_HC_UPMIX") == "1");
        CHECK(find(t, "STRATA_SPEC_COST") && *find(t, "STRATA_SPEC_COST") == "1");
    }
    // STRATA_DEFAULTS=026 (the 0.2.7 master switch; the sm_121 table is newer than 0.2.6) empties it
    CHECK(nv_default_env(12, 1, true).empty());
    // STRATA_SM121_PERF=0 empties it; any other value keeps it
    put("STRATA_SM121_PERF", "0");
    CHECK(nv_default_env(12, 1, false).empty());
    put("STRATA_SM121_PERF", "1");
    CHECK(nv_default_env(12, 1, false).size() == 4);
    unset("STRATA_SM121_PERF");
    // the other cards: sm_100 gets nothing from this file; the sm_86 / sm_60 tables are unchanged by the flag
    // sm_120 (RTX 50): only the NVFP4 FP4 prompt switch, auto on; STRATA_NVFP4_PROMPT=0 or STRATA_DEFAULTS=026 empties it
    unset("STRATA_NVFP4_PROMPT");
    {
        const auto t = nv_default_env(12, 0, false);
        CHECK(t.size() == 1);
        CHECK(find(t, "STRATA_PREFILL_NVFP4") && *find(t, "STRATA_PREFILL_NVFP4") == "w4a4");
    }
    CHECK(nv_default_env(12, 0, true).empty());
    put("STRATA_NVFP4_PROMPT", "0");
    CHECK(nv_default_env(12, 0, false).empty());
    put("STRATA_NVFP4_PROMPT", "auto");
    CHECK(nv_default_env(12, 0, false).size() == 1);
    // the flag never reaches another architecture: sm_86 / sm_89 / sm_121 tables are the same with it on or off
    put("STRATA_NVFP4_PROMPT", "1");
    const auto a86on = nv_default_env(8, 6, false), a121on = nv_default_env(12, 1, false);
    CHECK(nv_default_env(8, 9, false).empty() && nv_default_env(10, 0, false).empty());
    put("STRATA_NVFP4_PROMPT", "0");
    CHECK(a86on == nv_default_env(8, 6, false) && a121on == nv_default_env(12, 1, false));
    CHECK(!find(a86on, "STRATA_PREFILL_NVFP4"));
    unset("STRATA_NVFP4_PROMPT");
    CHECK(nv_default_env(10, 0, false).empty());
    CHECK(nv_default_env(8, 9, false).empty());
    CHECK(nv_default_env(7, 5, false).empty());
    {
        const auto a = nv_default_env(8, 6, false), b = nv_default_env(8, 6, true);
        CHECK(!a.empty() && a == b);               // STRATA_DEFAULTS=026 does not touch the 2026-10 sm_86 table
        const auto p = nv_default_env(6, 0, false), q = nv_default_env(6, 0, true);
        CHECK(!p.empty() && p == q);
        CHECK(!find(a, "STRATA_PF_FUSED") && !find(p, "STRATA_PF_FUSED"));
    }
    // Strata 0.2.28 qwen4-opt: the Q4_OPT build's sm_86 table adds STRATA_QFUSE=1 and STRATA_SMALL_UNR=3, STRATA_Q4_OPT=0 leaves them out;
    // every other build and every other card: neither
    {
        const auto a = nv_default_env(8, 6, false);
#ifdef STRATA_Q4_OPT
        const char* q = std::getenv("STRATA_Q4_OPT");
        const bool on = q == nullptr || q[0] != '0';
#else
        const bool on = false;
#endif
        CHECK((find(a, "STRATA_QFUSE") != nullptr) == on && (find(a, "STRATA_SMALL_UNR") != nullptr) == on);
        if (on) CHECK(*find(a, "STRATA_QFUSE") == "1" && *find(a, "STRATA_SMALL_UNR") == "3");
        CHECK(!find(nv_default_env(6, 0, false), "STRATA_QFUSE") && !find(nv_default_env(6, 0, false), "STRATA_SMALL_UNR"));
        CHECK(!find(nv_default_env(12, 1, false), "STRATA_QFUSE"));
    }
    // Strata 0.2.28 sm_86 prompt-path rows: on in the sm_86 table only
    {
        const auto a = nv_default_env(8, 6, false);
        for (const char* k : {"STRATA_PLE_COMPACT", "STRATA_PLE_COPY_STREAM", "STRATA_PF_FUSED_KQ", "STRATA_HC_UPMIX"}) {
            CHECK(find(a, k) && *find(a, k) == "1");
            CHECK(!find(nv_default_env(6, 0, false), k));
        }
        CHECK(!find(a, "STRATA_DEQUANT_SIDE"));
        CHECK(!find(a, "STRATA_LFUSE") && !find(a, "STRATA_EXP_MODE"));
    }
    // the one-argument form reads STRATA_DEFAULTS
    put("STRATA_DEFAULTS", "026");
    CHECK(nv_default_env(12, 1).empty());
    unset("STRATA_DEFAULTS");
    if (fails == 0) std::printf("nv_defaults_test: ok\n");
    return fails == 0 ? 0 : 1;
}
