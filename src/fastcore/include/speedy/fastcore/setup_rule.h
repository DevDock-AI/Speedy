#pragma once
// What setup installs for the Qwen models on a PC: the new engine or the one of the earlier releases, and for the new one the cards, the context and the split
// that go into the config. `speedy --plan --json` answers with it; tools/engine_pick.py asks there, and has the same rule for a PC without the program
// (setup looks at a PC before the program is there) - tests/fastcore/plans_test.cpp and tools/test_engine_pick.py hold the two together.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace setup_rule {
constexpr double GiB = 1073741824.0;
constexpr double kNewest = 8.6;                       // RTX 30: the kernels use matrix instructions that RTX 20 cards do not have
constexpr double kLeastCard = 7.4;                    // GiB: an 8 GB card as nvidia-smi counts it: the parts without experts take 6.6 GB at the shortest context
constexpr int kMostCards = 3;                         // four and more would run layer by layer, a way the server was never tested with
constexpr double kBig = 19.5, kSecond = 9.5;          // GiB: a 20 GB card, a 10 GB card: the PC the presets were measured on
constexpr long long kContexts[] = {1048576, 524288, 262144, 131072};
constexpr double kFewInRam = 4e9, kSlowInRam = 11e9;  // bytes of experts in RAM: up to here they cost little speed; more than this on one card made the new engine slower
constexpr double kHostBeside = 11e9;                  // RAM beside the experts: the margin the program keeps free, its own tables, the server
constexpr long long kFlashNextContext = 229376;       // Qwen3.8-Flash-Next: the longest chat the new engine was planned for
constexpr double kFlashNextRam = 88;                  // GiB: 48 GB of experts beside the cards, the engine's own tables and the system
inline double experts(int bits) { return bits == 6 ? 40.0 * 256 * 4 * 602112 : 16.6e9; }

struct Card { double gib = 0, generation = 0; };      // generation 0: not known
struct Plan {
    std::vector<int> cards;                           // places in the list that was given, the biggest card first; empty: no card can run it
    long long context = 0;
    std::vector<double> split;                        // shares of the experts; empty: the engine's own
    double in_ram = 0;                                // bytes of experts that find no room on the cards (estimate)
    bool measured = false;                            // two cards of 20 + 10 GB or more on which the presets hold as they are
};
struct Pick { bool new_engine = false; std::string why; };

inline double room_on(double gib) { return gib * (GiB - 0.02 * GiB) - 350e6; }          // what is free on an empty card: less a part of each GiB, and the driver's own
inline double fixed(int n, long long context) { return 4.4e9 + 2.2e9 / n + 1.1 * 10 * (1040 + 64) * (double)context / n; }     // pp_plan.h tp_fixed_real
// The part of the experts each card gets: by the room beside all else when two or three cards differ by more than 1 GiB, 30 % to 70 % for a pair (small_split), else even
inline std::vector<double> shares(const std::vector<double>& vram, long long context) {
    const int n = (int)vram.size();
    std::vector<double> room;
    double sum = 0;
    for (double v : vram) room.push_back(std::max(0.0, room_on(v) - fixed(n, context))), sum += room.back();
    const auto [lo, hi] = std::minmax_element(vram.begin(), vram.end());
    if (n == 1 || *hi - *lo <= 1 || sum == 0) return std::vector<double>(n, 1.0 / n);
    if (n == 2) {
        const double a = std::min(0.7, std::max(0.3, std::nearbyint(room[0] / sum * 20) / 20));
        return {a, 1 - a};
    }
    for (double& r : room) r /= sum;
    return room;
}
inline double in_ram(const std::vector<double>& vram, long long context, int bits) {
    const int n = (int)vram.size();
    const std::vector<double> s = shares(vram, context);
    double b = 0;
    for (int i = 0; i < n; i++) b += std::max(0.0, experts(bits) * s[i] - std::max(0.0, room_on(vram[i]) - fixed(n, context)));
    return b;
}
// would the program keep this context? It plans small cards by the measured parts and bigger ones more carefully (tp_fixed_need)
inline bool fits(const std::vector<double>& vram, long long context) {
    const int n = (int)vram.size();
    const double least = *std::min_element(vram.begin(), vram.end());
    const bool small = least < (n == 1 ? 18 : n == 2 ? 14 : 0);
    return room_on(least) >= (small ? fixed(n, context) : 2.48e9 + 5.46e9 / n + 24.8e3 * (double)context / n);
}
inline Plan new_engine_plan(const std::vector<Card>& cards, int bits = 6) {
    Plan p;
    std::vector<int> order;
    for (int i = 0; i < (int)cards.size(); i++) if (cards[i].gib >= kLeastCard && (cards[i].generation == 0 || cards[i].generation >= kNewest)) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cards[a].gib > cards[b].gib; });
    if ((int)order.size() > kMostCards) order.resize(kMostCards);
    if (order.empty()) return p;
    std::vector<double> vram;
    for (int i : order) vram.push_back(cards[i].gib);
    const bool pair = vram.size() > 1 && vram[0] >= kBig && kSecond <= vram[1] && vram[1] < 14;
    const std::vector<double> two(vram.begin(), vram.begin() + std::min<size_t>(2, vram.size()));
    if (pair || in_ram(two, kContexts[1], bits) <= kFewInRam) order.resize(two.size()), vram = two;   // two hold it, or are the pair that was measured: a third one only adds waiting
    p.cards = order, p.measured = pair;
    if (pair) p.context = kContexts[0];
    else {
        for (long long c : {kContexts[0], kContexts[1]}) if (!p.context && fits(vram, c) && in_ram(vram, c, bits) <= kFewInRam) p.context = c;
        if (!p.context) p.context = fits(vram, kContexts[2]) && (vram.size() > 1 || vram[0] >= 15) ? kContexts[2] : kContexts[3];
        const auto [lo, hi] = std::minmax_element(vram.begin(), vram.end());
        if (vram.size() > 1 && *hi - *lo > 1 && *lo >= (vram.size() == 2 ? 14 : 0)) p.split = shares(vram, p.context);   // (smaller pairs: the program does it itself)
    }
    p.in_ram = in_ram(vram, p.context, bits);
    return p;
}
// Why the new engine cannot start here at all, "" when it can. ram: GiB, 0 = not known
inline std::string cannot(const std::string& quant, const std::string& system, const std::vector<Card>& cards, double ram, int bits = 6) {
    if (quant != "Q4_K_XL") return "the new core reads Qwen4-35B-A3B UD-Q4_K_XL only";
    if (system != "linux") return "the new core is for Linux only in this release";
    if (cards.empty()) return "the new core needs an NVIDIA card";
    const auto old = [](const Card& c) { return c.generation != 0 && c.generation < kNewest; };
    if (std::all_of(cards.begin(), cards.end(), old)) return "the new core needs an RTX 30 card or newer";
    if (std::any_of(cards.begin(), cards.end(), old)) return "the new core needs RTX 30 cards or newer, and the program for a PC with an RTX 20 card is built without it";
    const Plan p = new_engine_plan(cards, bits);
    if (p.cards.empty()) return "the new core needs a card with 8 GB of video memory or more";
    const double need = (p.in_ram + kHostBeside) / GiB;
    if (0 < ram && ram < need) {
        char b[240];
        snprintf(b, sizeof b, "the new core needs about %.0f GiB of RAM with these cards (here %.0f GiB): it keeps the experts that do not fit on them there", need, ram);
        return b;
    }
    return "";
}
// One card that leaves so many experts in RAM that the new engine lost where it was measured
inline bool likely_slower(const std::vector<Card>& cards, int bits = 6) {
    const Plan p = new_engine_plan(cards, bits);
    return p.cards.size() == 1 && p.in_ram > kSlowInRam;
}
inline const char* const kSlowAlone = "one card with less than 24 GB: the new core was slower there in long coding chats (114 against 166 tokens/s, RTX 3080 20 GB)";
inline Pick pick(const std::string& quant, const std::string& system, const std::vector<Card>& cards, double ram, int bits = 6) {
    if (const std::string no = cannot(quant, system, cards, ram, bits); !no.empty()) return {false, no};
    if (bits == 6 && likely_slower(cards)) return {false, kSlowAlone};      // without the test on the PC: its short requests say the opposite on a 20 GB card
    const Plan p = new_engine_plan(cards, bits);
    if (bits == 6 && p.measured && std::all_of(p.cards.begin(), p.cards.end(), [&](int i) { return std::nearbyint(cards[i].generation * 10) == 86; }))
        return {true, "measured on RTX 3080 20 GB + 10 GB: about 300 instead of 227 tokens/s"};
    return {true, "it can run on these cards; measured on RTX 3080, 4090, 5090, RTX PRO 4000 and PRO 6000 (one run each on the rented cards)"};
}
// Qwen3.8-Flash-Next: Unsloth's UD-Q4_K_XL on Linux with two cards of at least the measured sizes. context 0: none asked for
inline std::string flash_next_no(const std::string& size, long long context, const std::vector<Card>& cards, const std::string& system, double ram) {
    char b[200];
    if (size != "UD-Q4_K_XL") return "the new core reads Unsloth's UD-Q4_K_XL of this model only";
    if (system != "linux") return "the new core is for Linux only in this release";
    std::vector<double> vram;
    for (const Card& c : cards) {
        if (c.generation < kNewest) return "the new core needs RTX 30 cards or newer";
        vram.push_back(c.gib);
    }
    std::sort(vram.rbegin(), vram.rend());
    if (vram.size() != 2 || vram[0] < kBig || vram[1] < kSecond) return "for this model the new core needs two cards, of 20 GB and 10 GB or more";
    if (context > kFlashNextContext) { snprintf(b, sizeof b, "the new core takes chats of up to %lld tokens with this model", kFlashNextContext); return b; }
    if (ram < kFlashNextRam) { snprintf(b, sizeof b, "the new core needs about %.0f GiB of RAM for this model (here %.0f GiB)", kFlashNextRam, ram); return b; }
    return "";
}
}  // namespace setup_rule
