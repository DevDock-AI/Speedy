// Speedy. The rule that moves DeepSeek experts into graphics memory while an answer is written (src/dsv41/ds4_tier_rule.hpp).  No GPU.
#include "ds4_tier_rule.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++fails; } } while (0)

int main() {
    using speedy::ds4::TierCounts;
    using speedy::ds4::tier_default;
    CHECK(tier_default(-1, false, false));   // on by itself
    CHECK(!tier_default(0, false, false));   // DS4_TIER=0
    CHECK(!tier_default(-1, true, false));
    CHECK(tier_default(1, false, true));     // asked for: also beside the 0.2.6 defaults
    CHECK(!tier_default(-1, false, true));
    CHECK(!tier_default(1, true, false));    // never beside the RAM tier
    const uint32_t w[6] = {60, 30, 10, 0, 0, 0};
    TierCounts c;
    c.init(w, 6, 6);
    CHECK(c.now[0] > c.now[1] && c.now[1] > c.now[2] && c.now[3] == 0.0f);
    std::vector<int> slot = {0, 1, 2, -1, -1, -1};   // 0, 1, 2 in graphics memory
    int in = 0, out = 0;
    CHECK(c.best(slot, {}, in, out) == 0.0f && in < 0);            // nothing missed: nothing moves
    c.use(3);
    CHECK(c.best(slot, {3}, in, out) == 0.0f);                     // one use against 12 tokens' standing: stays out
    for (int i = 0; i < 20; ++i) c.use(3);
    c.use(4);
    CHECK(c.best(slot, {4, 3}, in, out) > 0.0f && in == 3 && out == 2);   // the most used in, the least used out
    CHECK(c.best(slot, {0, 1}, in, out) == 0.0f);                  // (picked, but in graphics memory already)
    CHECK(c.best({-1, -1, -1, -1, -1, -1}, {3}, in, out) == 0.0f); // no slot at all: no move
    for (int i = 0; i < 400; ++i) c.age(4);                        // long after: back to the standing shares
    CHECK(c.now[3] < 0.01f && c.now[0] > 71.0f && c.now[0] < 73.0f);
    CHECK(c.best(slot, {3}, in, out) == 0.0f);
    const uint32_t z[2] = {0, 0};
    TierCounts n;
    n.init(z, 2, 6);
    for (int i = 0; i < 4; ++i) n.use(1);
    CHECK(n.best({0, -1}, {1}, in, out) > 0.0f && in == 1 && out == 0);   // no earlier answers: use alone decides
    std::printf(fails ? "tier rule: %d FAILED\n" : "tier rule: all passed\n", fails);
    return fails != 0;
}
