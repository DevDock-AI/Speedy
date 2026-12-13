// metal/tests/full_layers_test.cpp - which layers are kept whole and which host stops a window keeps
// (src/engine/full_layers.h).  No GPU: plain arithmetic.  Exit 0 = every check passed.
#include "../src/engine/full_layers.h"

#include <cstdio>
#include <numeric>

using namespace strata::metal_engine;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}
static int count(const std::vector<uint8_t>& v) { return std::accumulate(v.begin(), v.end(), 0); }

int main() {
    // Qwen4-35B-A3B UD-Q3_K_XL: layers 24-39 have the larger experts (class 0), 0-23 the smaller (class 1)
    std::vector<int> cls(40);
    for (int l = 0; l < 40; ++l) cls[(size_t) l] = l >= 24 ? 0 : 1;
    const auto all = full_targets(cls, {4096, 6144}, 256);
    check(count(all) == 40, "every expert fits: all 40 layers");
    const auto t16 = full_targets(cls, {4056, 6096}, 256);   // a 16 GB arena
    check(count(t16) == 38 && !t16[23] && !t16[39], "16 GB: 38 layers, the last of each class gives way");
    check(4056 - 15 * 256 >= kFullReserve && 6096 - 23 * 256 >= kFullReserve, "the layers that give way keep the reserve");
    check(count(full_targets(cls, {3930, 5904}, 256)) == 0, "15.5 GB (96%): off, as without the switch");
    check(count(full_targets(cls, {4096, 5000}, 256)) == 16, "one class fits, the other is too small: 16 layers");
    // just under the whole: the reserve can cost one more layer
    const auto r = full_targets(cls, {4095, 6144}, 256);
    check(count(r) == 39 && !r[39], "one slot short: one layer gives way and has 255 slots");
    check(count(full_targets(std::vector<int>(48, 0), {10000}, 512)) == 0, "a small arena of Flash-Next: off");

    std::vector<int> cuts(40), oc, ol;
    for (int l = 0; l < 40; ++l) cuts[(size_t) l] = 10 * l + 5;
    needed_cuts(cuts, {}, all, true, oc, ol);
    check(oc.empty() && ol.empty(), "all whole: no stop");
    needed_cuts(cuts, {}, t16, true, oc, ol);
    check(ol == std::vector<int>({22, 23, 38, 39}) && oc == std::vector<int>({225, 235, 385, 395}),
          "two layers may miss: their stops and the ones before them (read-ahead)");
    needed_cuts(cuts, {}, t16, false, oc, ol);
    check(ol == std::vector<int>({23, 39}), "no read-ahead: only their own stops");
    needed_cuts(cuts, {}, std::vector<uint8_t>(40, 0), true, oc, ol);
    check(oc == cuts && (int) ol.size() == 40, "nothing whole yet: every stop stays");
    needed_cuts(cuts, {}, {}, true, oc, ol);
    check(oc == cuts, "no table: every stop stays");
    // a looped core: layers 1-2 visited twice
    needed_cuts({1, 2, 3, 4, 5, 6}, {0, 1, 2, 1, 2, 3}, {1, 1, 0, 1}, false, oc, ol);
    check(ol == std::vector<int>({2, 2}) && oc == std::vector<int>({3, 5}), "a layer visited twice stops both times");
    std::printf("%s\n", failures ? "FAILED" : "all checks passed");
    return failures != 0;
}
