// tests/platform/touch_pages_test.cpp - touch_pages_parallel reads every page once, any thread count, unaligned starts.
#include "strata/platform/touch.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
static int fails = 0;
static void check(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++fails; } }
int main() {
    using strata::platform::touch_pages_parallel;
    std::vector<uint8_t> buf((200ull << 20) + 12345, 1);
    const uint8_t* p = buf.data();
    const uint64_t n = buf.size();
    const uintptr_t a0 = (uintptr_t) p & ~(uintptr_t) 4095, a1 = (uintptr_t) p + n;
    const uint64_t pages = (a1 - a0 + 4095) / 4096;
    for (unsigned t : {1u, 2u, 7u, 16u}) check(touch_pages_parallel(p, n, t) == pages, "every page once");
    check(touch_pages_parallel(p + 1, 10) == 1, "a short unaligned range: one page");
    check(touch_pages_parallel(nullptr, 10) == 0 && touch_pages_parallel(p, 0) == 0, "empty");
    std::printf(fails ? "touch_pages_test: %d failures\n" : "touch_pages_test: OK\n", fails);
    return fails ? 1 : 0;
}
