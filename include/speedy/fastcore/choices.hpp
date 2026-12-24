#pragma once
// What the engine picks from the cards it finds, as plain functions: no card is needed to test them
// (tests/fastcore/choices_test.cpp holds the answers for computers we do not have).
#include <vector>

namespace speedy::fastcore::choices {

// How a card takes part in a prompt
struct PromptCard {
    int ranks = 1;             // cards that share every layer
    bool stage = false;        // runs some of the layers
    bool whole_model = true;   // runs all of them
    bool borrowed = false;     // its buffers lie in memory another worker lent
    bool shares_tails = false; // big batches may use the unused ends of the KV arrays
    double link_gbps = 0;      // host to card, the slowest card; 0: not measured
};

// Rows of the biggest prompt batch. Every batch copies the experts that live in host memory once, so few big batches pay off
// where those copies are the limit: on two cards, and most of all behind a slow link.
constexpr int kHugeBatch = 16384, kBigBatch = 8192, kBatch = 4096;
inline int prompt_rows(const PromptCard& c, double slow_gbps = 8.0) {
    const bool slow = c.link_gbps > 0 && c.link_gbps < slow_gbps;
    if (c.ranks == 2 && slow) return kHugeBatch;
    if (c.borrowed) return c.whole_model && c.ranks == 1 ? kBigBatch : kBatch;
    return c.shares_tails && (c.ranks == 2 || c.stage) ? kBigBatch : kBatch;
}

// Expert groups per card. Of three cards the middle one gets fewer.
inline std::vector<double> group_weights(int cards) {
    if (cards == 3) return {176, 160, 176};
    return std::vector<double>(cards > 1 ? cards : 1, 1.0);
}

// Two cards: long prompts are split between a separate worker on each card, unless one of these says no.
enum class TwoCards { PromptWorkers, KvInRam, NotConnected, LongContext, WideExperts };
struct TwoCardsIn {
    bool kv_in_ram = false;
    bool connected = true;              // the cards reach each other's memory, or go through host memory
    long long context = 0;
    long long longest = 786432;         // above it the workers' memory is worth more as room for keys and values
    long long longest_staged = 262144;  // the same when the workers take layers instead of positions
    bool staged = false;
};
// wide_experts(): the experts have 6 bits and leave no room for the workers; asked last, it reads the model's files
template <class Ask>
TwoCards two_cards(const TwoCardsIn& c, Ask wide_experts) {
    if (c.kv_in_ram) return TwoCards::KvInRam;
    if (!c.connected) return TwoCards::NotConnected;
    if (c.context > c.longest || (c.staged && c.context > c.longest_staged)) return TwoCards::LongContext;
    return wide_experts() ? TwoCards::WideExperts : TwoCards::PromptWorkers;
}
// and each card must be big enough for a worker beside the experts
inline bool holds_prompt_worker(double card_bytes, double least_gb = 20.0) { return card_bytes / 1e9 >= least_gb; }

}  // namespace speedy::fastcore::choices
