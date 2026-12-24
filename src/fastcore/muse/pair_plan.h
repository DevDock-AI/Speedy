// Muse on two cards of any size: how the model is cut, as a function of what is free on them. The start (muse_serve/engine_api.cpp) opens the engine with these cuts, one after
// the other until one fits; the plan without a card (plan) takes the first that fits by the estimates of kv_plan.h. No CUDA: tests/fastcore/plans_test.cpp compiles it.
//   1. half of every MLP and of the head on each card, one K/V head on each: the fastest where it was measured (20 + 10 GB)
//   2. the same, both K/V heads on the first card
//   3. the MLPs cut unevenly, as near to the half as the free memory allows: pairs that 1 and 2 have no room on
// One card: share 0 for the second one. Split::error() refuses it, as the engine has no steps for it yet (one_card below).
#pragma once
#include <string>
#include <vector>

#include "kv_plan.h"
#include "speedy/fastcore/pc.h"

namespace muse {
constexpr long long DRIVER = 400000000ll;          // bytes of a card that CUDA takes at the start (0.25 GB) and that the engine leaves to launches (0.15 GB)

inline Split even_split(int kv_b, int chat) {
    Split s;
    s.kv_b = kv_b;
    if (chat > 262144 && kv_b) s.head_a += 128 * WGRP;      // one long chat: 32,768 more rows of the head on the first card leave the second one 0.14 GB more
    return s;
}
// the two cuts of every start; kv_b: 0 or 1 where the start line names it, else -1
inline std::vector<Split> usual_splits(int kv_b, int chat) {
    if (kv_b >= 0) return {even_split(kv_b ? 1 : 0, chat)};
    Split both = even_split(1, chat);                       // (the second keeps the first one's cut of the head)
    both.kv_b = 0;
    return {even_split(1, chat), both};
}
// The MLPs' cut nearest to the half with which the setting fits. false: none does
inline bool uneven_split(Setting s, int kv_b, Split* out) {
    Room r[2];
    for (const Split& e : usual_splits(kv_b, s.chat))
        for (int d = WGRP; d < FF / 2; d += WGRP)
            for (int ff : {FF / 2 + d, FF / 2 - d}) {
                s.split = e, s.split.ff_a = ff;
                if (fit_error(s, r).empty()) { *out = s.split; return true; }
            }
    return false;
}
// What one card would need for everything (share 0 for the second card), bytes
inline long long one_card(const Setting& s) {
    Room r[2];
    Setting x = s;
    x.split = even_split(0, s.chat);
    plan_room(x, r);
    return r[0].weights + r[1].weights + r[0].drafter + r[0].work + r[0].rings + pages_of(std::max<long long>(s.pool, s.chat)) * page_bytes(x.split, 0) + s.spare;
}

// ---- the plan without a card
struct Wishes { std::vector<int> cards; int chats = 8, chat = 200000, kv_b = -1; long long pool = 800000; bool drafts = true; };
struct Plan {
    std::string why;
    std::vector<int> cards;
    Setting set;
    Room room[2];
    int pages = 0;
    bool uneven = false;
    bool ok() const { return why.empty(); }
};
inline Plan plan(const fc_pc::Pc& pc, const Wishes& w) {
    Plan p;
    std::vector<const fc_pc::Card*> all;
    for (const fc_pc::Card& c : pc.cards) if (c.number >= 0 && w.cards.empty()) all.push_back(&c);
    for (int n : w.cards) for (const fc_pc::Card& c : pc.cards) if (c.number == n && std::find(all.begin(), all.end(), &c) == all.end()) all.push_back(&c);
    std::stable_sort(all.begin(), all.end(), [](const fc_pc::Card* a, const fc_pc::Card* b) { return a->total > b->total; });
    if (all.size() > 2) all.resize(2);
    Setting& s = p.set;
    s.seats = w.chats, s.chat = std::min(w.chat, 1048576), s.pool = w.pool, s.drafts = w.drafts;
    for (size_t c = 0; c < all.size(); c++) {
        p.cards.push_back(all[c]->number), s.usable[c] = (long long) all[c]->left() - DRIVER;
        if (all[c]->generation > 0 && all[c]->generation < 8.6) { p.why = "it needs RTX 30 cards or newer"; return p; }
    }
    if (all.empty()) { p.why = "it needs an NVIDIA card"; return p; }
    if (all.size() < 2) {
        const long long need = one_card(s);
        char b[240];
        std::snprintf(b, sizeof b, s.usable[0] >= need ? "it needs two cards: this one has the room (%.1f GB of %.1f GB), but the way for one card is not written yet"
                                                       : "it needs two cards: one would need %.1f GB, this one has %.1f GB", need / 1e9, s.usable[0] / 1e9);
        p.why = b;
        return p;
    }
    for (const Split& x : usual_splits(w.kv_b, s.chat)) {
        s.split = x;
        const std::string e = fit_error(s, p.room, &p.pages);
        if (e.empty()) { p.why.clear(); return p; }
        if (p.why.empty()) p.why = e;
    }
    if (Split x; uneven_split(s, w.kv_b, &x)) s.split = x, p.uneven = true, p.why = fit_error(s, p.room, &p.pages);
    return p;
}
}  // namespace muse
