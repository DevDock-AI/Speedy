// Where a growing K/V cache takes its next chunk of card memory from (--elastic). No CUDA here:
// tests/mistral5_growth_test.cpp compiles it too.
#pragma once
#include <cstdint>

namespace speedy::nemochonk {

// Card memory that is free may be taken only above the reserve (--vram-reserve-gb): the matrix products allocate their workspace there while a prompt runs, and fail when it is gone.
// Below it the chunk comes from the experts. With no expert left to give, what is free is the last resort.
// free_b: free bytes of the card now, counted down here; fresh() makes a new chunk, borrow() takes one from the experts, 0 = none
struct NcGrowth {
    uint64_t free_b = 0, reserve_b = 0, chunk_b = 0;
    template <class Fresh, class Borrow>
    uint64_t take(Fresh&& fresh, Borrow&& borrow) {
        const auto from_free = [&]() -> uint64_t {
            const uint64_t h = fresh();
            if (h != 0) free_b -= free_b < chunk_b ? free_b : chunk_b;
            return h;
        };
        const bool room = free_b >= reserve_b + chunk_b;
        const uint64_t h = room ? from_free() : borrow();
        return h != 0 ? h : room ? borrow() : from_free();
    }
};

}  // namespace speedy::nemochonk
