// Speedy. Where DeepSeek's drafter goes on cards of unequal memory, one card a group, with the expert tier (DS4_TIER=0: off).  Header only, no GPU code
// (tests/dsv41/cut_rule_test.cpp).
//
// The drafter's blocks go to the first card without it, all their experts in graphics memory.  On 20 GB + 10 GB that was the small
// card, and no room was left there for a single model expert of its 18 layers.  With the tier it goes to the card with the most memory, with
// the experts nearly every draft uses.  The layers' own cut stays as it is: 10 + 30 and 8 + 32 instead of 18 + 22 wrote no
// faster and read long prompts 20-40% slower (measured).
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace speedy::ds4 {

constexpr double kUnevenCards = 0.75;     // the smallest card has less than this share of the largest one's room
constexpr int kDrafterExpertsUneven = 96; // the drafter's experts in graphics memory (of 384): the ones nearly every draft uses

inline bool cards_uneven(const std::vector<double>& room) {
    if (room.size() < 2) return false;
    const auto mm = std::minmax_element(room.begin(), room.end());
    return *mm.second > 0 && *mm.first < kUnevenCards * *mm.second;
}
// the card with the most room (the last of equals: the head is on the last card)
inline int largest_card(const std::vector<double>& room) {
    int b = 0;
    for (size_t i = 1; i < room.size(); ++i)
        if (room[i] >= room[(size_t) b]) b = (int) i;
    return b;
}
// the group that takes the drafter: -1 = it stays on the first card with all its experts in graphics memory (the tier is off, a
// group has several cards, or the cards are about equal)
inline int drafter_card(bool tier_on, bool one_each, const std::vector<double>& room) {
    return tier_on && one_each && cards_uneven(room) ? largest_card(room) : -1;
}
}  // namespace speedy::ds4
