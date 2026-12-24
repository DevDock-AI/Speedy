// Speedy. The drafter's place on cards of unequal memory (src/dsv41/ds4_cut_rule.hpp).  No GPU.
#include "ds4_cut_rule.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++fails; } } while (0)

int main() {
    using namespace speedy::ds4;
    const double GB = 1e9;
    CHECK(!cards_uneven({20 * GB}));                       // one card
    CHECK(!cards_uneven({10 * GB, 10 * GB}));              // equal cards
    CHECK(!cards_uneven({22 * GB, 24 * GB}));              // nearly equal (a desktop on one of them)
    CHECK(cards_uneven({8 * GB, 18 * GB}));
    CHECK(cards_uneven({18 * GB, 8 * GB}));
    CHECK(largest_card({8 * GB, 18 * GB}) == 1);
    CHECK(largest_card({18 * GB, 8 * GB}) == 0);
    CHECK(largest_card({18 * GB, 8 * GB, 18 * GB}) == 2);
    CHECK(drafter_card(true, true, {8 * GB, 18 * GB}) == 1);
    CHECK(drafter_card(false, true, {8 * GB, 18 * GB}) == -1);     // the tier off: the drafter stays on the first card
    CHECK(drafter_card(true, false, {8 * GB, 18 * GB}) == -1);
    CHECK(drafter_card(true, true, {18 * GB, 18 * GB}) == -1);
    std::printf(fails ? "drafter card rule: %d FAILED\n" : "drafter card rule: all passed\n", fails);
    return fails != 0;
}
