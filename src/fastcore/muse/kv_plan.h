// Room on the two cards for the chats, and whether a setting fits (fit_error), before anything is loaded. No CUDA: tests/fastcore/muse_layout_test.cpp compiles it.
// K/V of the 13 global layers in 4 bits, groups of 32 with an fp16 scale and offset, in pages of 64 tokens that all chats share. K/V of the 39 window layers in bf16 rings, one set per seat.
#pragma once
#include <cstdio>

#include "plan.h"

namespace muse {
constexpr int PAGE = 64;                       // tokens of a page
constexpr int RING = WIN + 32, DRING = WIN + 32;   // rows of a ring: the window and the rows of the widest step
constexpr long long KV_ROW = 2ll * HD / 2 + 2 * (HD / 32) * 4;                       // K and V of one head and token in a global layer: 160 bytes
constexpr long long RING_ROW = 2ll * HD * 2;                                        // the same in a window layer: 512 bytes
inline int pages_of(long long tokens) { return (int) ((tokens + PAGE - 1) / PAGE); }
inline long long page_bytes(const Split& s, int card) { return PAGE * KV_ROW * NGLOB * s.kv_heads(card); }
inline long long ring_bytes(const Split& s, int card) { return RING * RING_ROW * NLOC * s.kv_heads(card); }
constexpr long long DRING_BYTES = DRING * RING_ROW * DKH * DL;

struct Room {                                  // bytes of a card
    long long weights = 0, drafter = 0, work = 0, rings = 0, pool = 0, usable = 0;
    long long fixed() const { return weights + drafter + work + rings; }
    long long left() const { return usable - fixed() - pool; }
};
struct Setting {
    Split split;
    int seats = 4, chat = 200000;              // chats that write at once; the longest one
    long long pool = 1000000;                  // tokens of all chats together, the waiting ones included; -1: what fits
    bool drafts = true;
    long long usable[2] = {0, 0};               // bytes of each card the engine can take: measured at the load, by a plan from what the PC has (pair_plan.h)
    // work buffers: A 1.0 GB with a prompt piece of 2,048 rows, B 0.3 GB, the drafter's 0.16 GB. Estimates, to be measured on the cards
    long long work[2] = {1000000000ll, 300000000ll}, draft_work = 160000000ll, spare = 500000000ll;   // spare: stays free on each card
};
constexpr int SEAT_LEAST = 4096;               // tokens of the shared pool each chat at once must have at least (a shorter --chat-context: that many)
inline void plan_room(const Setting& s, Room (&r)[2]) {
    for (int c = 0; c < 2; c++) r[c] = Room{}, r[c].usable = s.usable[c], r[c].work = s.work[c], r[c].rings = s.seats * ring_bytes(s.split, c);
    each_tensor(false, [&](const Tensor& t) { for (const Slice& x : place(t, s.split, false)) if (x.at != HOST) r[x.at].weights += x.bytes; });
    if (s.drafts) {
        each_tensor(true, [&](const Tensor& t) { for (const Slice& x : place(t, s.split, true)) if (x.at == CARD_A) r[CARD_A].drafter += x.bytes; });
        r[CARD_A].drafter += s.draft_work + s.seats * DRING_BYTES;
    }
}
// the pages that fit beside everything else with the spare kept, by the card that has the fewest
inline int most_pages(const Setting& s, const Room (&r)[2], int* card = nullptr) {
    long long n = 1ll << 40;
    for (int c = 0; c < 2; c++) if (const long long b = page_bytes(s.split, c)) if (const long long k = std::max(0ll, (r[c].usable - r[c].fixed() - s.spare) / b); k < n) { n = k; if (card) *card = c; }
    return (int) n;
}
// "": it fits; r: the table, pool included. Else why not, in words for the user, with what would fit
inline std::string fit_error(const Setting& s, Room (&r)[2], int* pages = nullptr) {
    if (const std::string e = s.split.error(); !e.empty()) return e;
    if (s.seats < 1 || s.chat < WGRP) return "at least one chat of 256 tokens";
    plan_room(s, r);
    char b[400];
    for (int c = 0; c < 2; c++) if (r[c].usable - r[c].fixed() < s.spare) {
        std::snprintf(b, sizeof b, "card %d: weights and buffers take %.1f GB, %.1f GB can be used and %.1f GB of them stay free", c + 1, r[c].fixed() / 1e9, r[c].usable / 1e9, s.spare / 1e9);
        return b;
    }
    int card = 0;
    const int most = most_pages(s, r, &card), want = s.pool < 0 ? most : pages_of(s.pool), need = pages_of(s.chat);
    if (want > most) {
        std::snprintf(b, sizeof b, "card %d has room for %lld tokens of all chats together, %lld are asked for", card + 1, (long long) most * PAGE, (long long) want * PAGE);
        return b;
    }
    if (need > want) {                         // the seats share the pool: when it is full, the newest reply waits in host memory (seats.h); the longest chat must fit alone
        std::snprintf(b, sizeof b, "a chat of %d tokens needs %lld tokens on the cards, they keep %lld for all chats together%s", s.chat, (long long) need * PAGE, (long long) want * PAGE,
                      want < most ? (" (room for " + std::to_string((long long) most * PAGE) + ")").c_str() : "");
        return b;
    }
    if (const int least = std::min(need, pages_of(SEAT_LEAST)); (long long) least * s.seats > want) {      // (seats that could never write together)
        std::snprintf(b, sizeof b, "%d chats at once need at least %lld tokens on the cards (%lld each), they keep %lld for all chats together: ask for fewer chats or more tokens", s.seats,
                      (long long) least * s.seats * PAGE, (long long) least * PAGE, (long long) want * PAGE);
        return b;
    }
    for (int c = 0; c < 2; c++) r[c].pool = want * page_bytes(s.split, c);
    if (pages) *pages = want;
    return "";
}
struct NoRoom : std::runtime_error {             // the engine's refusal at the start, before anything is loaded: with the setting as it was measured on the cards
    Setting set;
    NoRoom(const std::string& why, const Setting& s) : std::runtime_error(why), set(s) {}
};
inline std::string room_table(const Room (&r)[2]) {
    std::string t = "card  weights  drafter  buffers  rings  chats  free (GB)\n";
    char b[160];
    for (int c = 0; c < 2; c++) std::snprintf(b, sizeof b, "%4d  %7.2f  %7.2f  %7.2f  %5.2f  %5.2f  %4.2f\n", c + 1, r[c].weights / 1e9, r[c].drafter / 1e9, r[c].work / 1e9, r[c].rings / 1e9, r[c].pool / 1e9, r[c].left() / 1e9), t += b;
    return t;
}
}  // namespace muse
