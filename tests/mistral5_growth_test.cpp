// A K/V cache that grows on a card shared with experts (engines/mistral5 nc_growth.hpp): the reserve stays free as long as an expert can give its memory
#include "nc_growth.hpp"

#include <cstdio>

static int fails = 0;
static void check(bool ok, const char* what) { if (!ok) fails++, std::printf("FAIL %s\n", what); }

struct Card {
    uint64_t free_b, experts, chunk;                       // free bytes, chunks that experts hold
    int fresh = 0, lent = 0;
    int grow(uint64_t reserve, int chunks) {               // chunks that came
        speedy::nemochonk::NcGrowth g{free_b, reserve, chunk};
        for (int i = 0; i < chunks; i++)
            if (!g.take([&]() -> uint64_t { if (free_b < chunk) return 0; free_b -= chunk, fresh++; return 1; },
                        [&]() -> uint64_t { if (!experts) return 0; experts--, lent++; return 2; })) return i;
        return chunks;
    }
};

int main() {
    const uint64_t MB = 1 << 20;
    Card a{600 * MB, 1000, 2 * MB};
    check(a.grow(512 * MB, 300) == 300 && a.free_b == 512 * MB && a.fresh == 44 && a.lent == 256, "free memory above the reserve first, then the experts'");
    check(a.grow(512 * MB, 100) == 100 && a.free_b == 512 * MB, "the next growth leaves the reserve too");
    Card b{100 * MB, 1000, 2 * MB};
    check(b.grow(512 * MB, 10) == 10 && b.free_b == 100 * MB && b.lent == 10, "less than the reserve is free: nothing more is taken from it");
    Card c{20 * MB, 3, 2 * MB};
    check(c.grow(512 * MB, 20) == 13 && c.experts == 0 && c.free_b == 0, "no expert left: free memory is the last resort, then it ends");
    Card d{513 * MB, 5, 2 * MB};
    check(d.grow(512 * MB, 1) == 1 && d.lent == 1, "half a chunk above the reserve is no chunk");
    Card e{10 * MB, 0, 2 * MB};
    check(e.grow(0, 9) == 5, "at load, without a reserve: all that is free");
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
