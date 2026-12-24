#pragma once
// A part of a card's processors for one worker ("green context").
//
// Kernels of the workers of a tensor split wait for each other while they run. With two of them on one card one may hold every
// processor while the other cannot start what it waits for; each gets its own processors instead. A worker that only reads
// prompts can leave some free, so short steps of the others always find room.
//
// The functions are looked up in the driver at run time: an older CUDA runtime loaded earlier in the process does not have
// them, and only these cases need them.
#include <cuda_runtime.h>

#include <vector>

namespace speedy::fastcore {

struct CardShare {
    void* context = nullptr;  // null: the whole card
    int processors = 0;
    explicit operator bool() const { return context != nullptr; }
    // a stream whose kernels stay in the share; throws std::runtime_error
    cudaStream_t stream(unsigned flags, int priority) const;
};

void set_card_ranks(const std::vector<int>& devices);  // every worker's card, before the first worker is made
CardShare share_for_rank(int device);                  // its turn among the ranks on that card. Throws when it would need one and cannot have it
CardShare share_for_prompts(int device, int leave);    // all but `leave` processors; the whole card (and a message) when that fails

}  // namespace speedy::fastcore
