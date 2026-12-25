#pragma once
// One card that cannot hold every expert (SPEEDY_FC_EC_OPEN, off by default). Normally most of its expert room is filled once,
// at the start, with the groups used most on average, and only a small rest follows the conversation. With this setting a
// share of the fixed groups gets a copy in host memory and its room on the card becomes replaceable slots, filled at the start
// with the same groups. Where a group is read from changes, never what is computed.
// No CUDA here: tests/fastcore/expert_open_test.cpp runs it on any computer.
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace fc_open {

constexpr double kDecay = 0.99;       // per step, and the copies a step may start: what cards below 18 GiB use already
constexpr int kCopies = 64, kCopiesBatched = 128;
constexpr double kArchiveKeep = 8e9;  // host memory left for stored conversations (host_budget.h keeps the same for them)

// Host memory the experts may take in all (bytes) without pushing anything else out. tier: what the host plan has for them;
// from 48 GB up that plan counts the n-gram table and a KV pool in host memory separately (apart). free_now: free at the
// start, above the margin, before anything is page-locked. A page-locked copy that does not fit would stop the start.
inline double room(double tier, bool apart, double free_now, double ngram_locked, double kv_pool) {
    const double other = ngram_locked + kv_pool;
    return std::max(0.0, std::min(tier - (apart ? other : 0.0), free_now - other) - kArchiveKeep);
}

// how many of the `fixed` groups become replaceable; `cold` groups are in host memory anyway
inline long long groups(double share, long long fixed, long long cold, double group_bytes, double room_bytes) {
    if (!(share > 0) || fixed <= 0) return 0;
    const long long want = share >= 1 ? fixed : (long long)(share * (double)fixed);
    const double left = room_bytes - (double)cold * group_bytes;
    return left <= 0 ? 0 : std::min(want, (long long)(left / group_bytes));
}

// Slots for `need` new groups: free ones, else the least used of the others, coldest first in `cold`. slot(i) -> {live, group or
// -1}; may_go(group): false for a group whose copy is on its way, or that the running step uses.
template <class Slot, class Go>
void pick_slots(int nslots, size_t need, Slot slot, Go may_go, const std::vector<double>& use, std::vector<int>& free_slots,
                std::vector<std::pair<double, int>>& cold) {
    free_slots.clear();
    cold.clear();
    if (!need) return;
    for (int s = 0; s < nslots; s++) {
        const auto [live, group] = slot(s);
        if (!live) continue;
        if (group < 0) {
            if (free_slots.size() < need) free_slots.push_back(s);
            if (free_slots.size() >= need) break;  // every new group gets a free slot
        } else if (may_go(group)) {
            const double u = use[group];
            if (cold.size() < need) {
                cold.push_back({u, s});
                std::push_heap(cold.begin(), cold.end());
            } else if (u < cold.front().first) {
                std::pop_heap(cold.begin(), cold.end());
                cold.back() = {u, s};
                std::push_heap(cold.begin(), cold.end());
            }
        }
    }
    std::sort_heap(cold.begin(), cold.end());
}

// The groups the last finished step used (note) and those the running one has used so far (its marks, written by the card).
struct InUse {
    std::vector<long long> at;
    long long step = 0;
    void start(size_t n) { at.assign(n, -1); step = 0; }
    void note(int group) { at[group] = step; }
    bool busy(int group, const unsigned char* marks) const { return !at.empty() && (at[group] == step || marks[group]); }
};

}  // namespace fc_open
