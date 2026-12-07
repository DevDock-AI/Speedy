// include/strata/platform/touch.hpp - fault a mapped range in with several threads (64 MiB pieces, one read per page).
// One thread faults a cold file in at ~0.5 GB/s; the PLE table load used this on POSIX only (ngram.cpp).  Header-only so
// the Windows lock path can share it and a CPU test can run it.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace strata::platform {

/// Reads one byte of every `page` in [data, data + bytes) from up to `max_threads` threads; returns the pages read.
inline uint64_t touch_pages_parallel(const void* data, uint64_t bytes, unsigned max_threads = 16, uint64_t page = 4096) {
    if (data == nullptr || bytes == 0 || page == 0) return 0;
    const uintptr_t a0 = (uintptr_t) data & ~(uintptr_t) (page - 1);
    const uintptr_t a1 = (uintptr_t) data + (uintptr_t) bytes;
    constexpr uintptr_t kPiece = 64ull << 20;
    const uintptr_t pieces = (a1 - a0 + kPiece - 1) / kPiece;
    const unsigned hc = std::max(1u, std::thread::hardware_concurrency());
    const unsigned threads = (unsigned) std::max<uintptr_t>(1, std::min<uintptr_t>({(uintptr_t) max_threads, (uintptr_t) hc, pieces}));
    std::atomic<uintptr_t> next{0};
    std::atomic<uint64_t> touched{0};
    auto touch = [&] {
        volatile uint8_t sink = 0;
        uint64_t n = 0;
        for (uintptr_t i; (i = next.fetch_add(1)) < pieces;)
            for (uintptr_t p = a0 + i * kPiece, e = std::min(a1, a0 + (i + 1) * kPiece); p < e; p += page, ++n)
                sink = sink + *(const volatile uint8_t*) (p < (uintptr_t) data ? (uintptr_t) data : p);
        (void) sink;
        touched += n;
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(touch);
    touch();
    for (auto& t : pool) t.join();
    return touched.load();
}

}  // namespace strata::platform
