// Mistral 5 on two cards: which two, and whether they and the host memory hold a setting. One place for the start (mistral5_serve/main.cpp), the engine's own check
// (step.cuh fit_error) and the plan without a card (plan). No CUDA: tests/fastcore/plans_test.cpp compiles it.
#pragma once
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "speedy/fastcore/host_rule.h"
#include "speedy/fastcore/pc.h"

namespace m5pair {
constexpr double GiB = 1073741824.;
constexpr int MOST_TOKENS = 256 * 4096;                // SEL_NB blocks of the selection
constexpr double SPARE = 0.45, SPARE_PICTURES = 0.9;   // GiB that stay free on a card (state.cuh COLD_SPARE_GB), with the picture encoder

// The places of the two cards to take, the larger one first; sizes within half a GiB count as equal and keep their order. Fewer than two: what there is
inline std::vector<int> pick(const std::vector<double>& gib) {
    std::vector<int> v;
    for (int i = 0; i < (int) gib.size(); ++i) v.push_back(i);
    std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return gib[a] > gib[b] + 0.5; });
    if (v.size() > 2) v.resize(2);
    return v;
}
// "" or why the two cards (GiB) and the free host memory (GiB, 0: not known) are too little for a context.
// measured on 20 + 10 GB: 12.5 GiB of dense weights and buffers and 15 KB a token; 44.6 GiB of routed experts, of which host memory holds what the cards have no room for
inline std::string too_small(double larger, double smaller, int ctx, double have) {
    char t[256];
    const double vram = larger + smaller - 2.0, ram = 44.6 + 12.5 + ctx * 15e3 / 1073741824. - vram;
    if (smaller < 7.5) { std::snprintf(t, sizeof t, "the smaller card has %.1f GiB, the fast engine needs 8", smaller); return t; }
    if (have > 0 && have < std::max(ram, 0.0) + 6) { std::snprintf(t, sizeof t, "%.0f GiB of host memory are free, the fast engine needs %.0f", have, std::max(ram, 0.0) + 6); return t; }
    return "";
}
struct Room { int ctx = 0, seqs = 1, rows = 1; bool mtp = true; long long pool_tokens = 0; double spare = SPARE, free[2] = {}; double experts_in_ram = 0; };   // pool_tokens 0: every conversation has its whole context; free: bytes
// "" or why the setting does not fit in what is free on the cards and in `have()` bytes of the host
template <class Have> std::string no_room(Room& r, Have have_bytes) {
    char b[400];
    // GiB of a card without the routed experts and the K/V rows, 8,192 rows of prefill (measured: contexts of 8K to 1M), the least that is worth it for experts, KiB per position of the caches
    const double BASE[2] = {r.mtp ? 4.97 : 3.76, r.mtp ? 4.28 : 3.67}, LEAST[2] = {1.5, 0.7}, TOK = 3.39, spare = r.spare + (r.rows > 8 ? 0.35 : 0.);
    const double tokens = r.pool_tokens > 0 ? (double) r.pool_tokens : (double) r.ctx * r.seqs;
    double most = 1e18, inv = 0;
    int tight = 0;
    for (int g = 0; g < 2; g++) {
        const double room = r.free[g] / 1073741824. - BASE[g] - LEAST[g] - spare;
        inv += std::max(0., room + LEAST[g] - tokens * TOK / 1048576.) * 1073741824.;
        if (room * 1048576. / TOK < most) most = room * 1048576. / TOK, tight = g;
    }
    if (tokens > most) {
        const long long fit = std::clamp((long long)(most / (r.pool_tokens > 0 ? 1 : r.seqs)) / 4096 * 4096, 0ll, (long long) MOST_TOKENS);
        if (r.pool_tokens > 0 || r.seqs == 1) snprintf(b, sizeof b, "a context of %.0f tokens does not fit: card %d has %.1f GiB free; about %lld tokens fit", tokens, tight, r.free[tight] / 1073741824., fit);
        else snprintf(b, sizeof b, "%d conversations of %d tokens each do not fit: card %d has %.1f GiB free; about %lld tokens each fit", r.seqs, r.ctx, tight, r.free[tight] / 1073741824., fit);
        return b;
    }
    const double all = 28. * 512 * 4096 * 816, need = all - inv + 6e9, have = have_bytes();   // beside the experts: the token table and 4 GB that stay free
    r.experts_in_ram = std::max(0., all - inv);
    if (have < need) {
        snprintf(b, sizeof b, "not enough host RAM: %.0f GB are free and %.0f GB are needed for the experts that do not fit on the cards", have / 1e9, need / 1e9);
        return b;
    }
    return "";
}

// ---- the plan without a card
struct Wishes { std::vector<int> cards; int context = 131072, chats = 1; bool pictures = false; };
struct Plan { std::string why; std::vector<int> cards; int context = 0, chats = 1; double experts_in_ram = 0; bool ok() const { return why.empty(); } };
constexpr double DRIVER = 250e6;                       // bytes of a card that CUDA takes when the engine starts, before the engine asks what is free (measured, RTX 3080)
inline int seat_rows(int seats) { return seats == 1 ? 8 : std::min(32, std::max(8, seats * 4)); }      // rows of a step
inline Plan plan(const fc_pc::Pc& pc, const Wishes& w) {
    Plan p;
    p.context = std::max(w.context, 4096), p.chats = std::max(1, w.chats);
    std::vector<const fc_pc::Card*> all;
    for (const fc_pc::Card& c : pc.cards) if (c.number >= 0 && w.cards.empty()) all.push_back(&c);
    for (int n : w.cards) for (const fc_pc::Card& c : pc.cards) if (c.number == n && std::find(all.begin(), all.end(), &c) == all.end()) all.push_back(&c);
    std::vector<double> gib;
    for (const fc_pc::Card* c : all) gib.push_back(c->total / GiB);
    const std::vector<int> two = pick(gib);
    if (two.size() < 2) { p.why = "it needs two cards"; return p; }
    Room r;
    for (int g = 0; g < 2; g++) {
        const fc_pc::Card& c = *all[(size_t) two[(size_t) g]];
        p.cards.push_back(c.number), r.free[g] = c.left() - DRIVER;
        if (c.generation > 0 && c.generation < 8.6) { p.why = "it needs RTX 30 cards or newer"; return p; }
    }
    if (p.why = too_small(gib[(size_t) two[0]], gib[(size_t) two[1]], p.context, pc.ram_usable() / GiB); !p.why.empty()) return p;
    if (p.context > MOST_TOKENS) { p.why = "a context of " + std::to_string(p.context) + " tokens is too long: " + std::to_string(MOST_TOKENS) + " at most"; return p; }
    r.ctx = p.context, r.seqs = p.chats, r.rows = seat_rows(p.chats), r.spare = w.pictures ? SPARE_PICTURES : SPARE;
    r.pool_tokens = ((p.context + 2047) / 2048 + p.chats * 8 + 2) * 2048ll;      // the server's pool (engine_api.cpp fc_create): pages of 2,048, a state and one page more for each chat
    const double ram = pc.ram_limit > 0 ? std::min(pc.ram_total, pc.ram_limit) : pc.ram_total;
    p.why = no_room(r, [&] { return pc.ram_total > 0 ? std::max(0., pc.ram_usable() - fc_hostrule::margin(ram, pc.windows())) : 1e18; });
    p.experts_in_ram = r.experts_in_ram;
    return p;
}
}  // namespace m5pair
