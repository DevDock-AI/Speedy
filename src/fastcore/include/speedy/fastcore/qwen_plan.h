#pragma once
// The plan of the Qwen core for a PC, as one function without a card: qwen_plan::plan(pc, wishes) says what fc_create (session_load.hpp) would settle
// before it loads: which way the cards share the model, slots, drafter, context, split of the experts, host memory and disk. The numbers and rules are
// those of pp_plan.h, context_plan.h, choices.hpp, host_budget.h, host_rule.h and disk_tier.h, asked in the order of fc_create; nothing is decided here.
// What a card measures at the start is taken as usual: cards of one speed, links as the description has them, the load's margin at its default.
#include <algorithm>
#include <string>
#include <vector>

#include "speedy/fastcore/choices.hpp"
#include "speedy/fastcore/context_plan.h"
#include "speedy/fastcore/disk_tier.h"
#include "speedy/fastcore/host_budget.h"
#include "speedy/fastcore/host_rule.h"
#include "speedy/fastcore/pc.h"
#include "speedy/fastcore/pp_plan.h"

namespace qwen_plan {
using fc_stages::Par;
using Shape = speedy::fastcore::shape::Built;
constexpr int kTableValues = Shape::kHidden / Shape::kNgramHeads, kTableRow = kTableValues / 2 + kTableValues / 32 * 2;   // a row of the n-gram table in the GGUF's 4 bits (ngram_fmt.h)

struct Wishes {
    std::vector<int> cards;            // numbers of the cards; empty: all visible ones
    long long context = 262144;
    int slots = 0;                     // conversations at once; 0: the core's choice
    bool kv_ram = false;               // keys and values in host memory
    long long kv_tokens = 1048576;     // of that pool
    std::vector<double> split;         // of the experts; empty: the core's choice
    int bits = 4;                      // per expert weight
    bool wide_seen = false;            // a converted checkpoint with 6 bits is seen before the way is chosen, a GGUF is not
    bool small_cards = true;           // SPEEDY_FC_SMALL_VRAM
    double table = Shape::kSmallCards ? 11.5e9 : 28.8e9;   // bytes of the n-gram table (both Unsloth UD-Q4_K_XL files)
    double buffers = 2.4e9;            // the core's own pinned tables
    double pin_cap = -1;               // Windows: host memory a card may map; -1: by the usual limit, half of the RAM for all cards
};
struct Plan {
    std::string why;                   // not empty: it cannot run, and why
    std::vector<int> cards;
    Par way = Par::TP;                 // how the cards share the model
    std::string way_why;
    bool prompt_workers = false;
    bool small = false;                // the rules for small cards
    int slots = 0;
    bool block_drafter = true;         // else the model's own draft layer
    long long context = 0;
    bool lazy_slots = false;
    std::vector<double> split;         // expert shares by card, empty: even
    int second_positions = 512;        // of 1,024 positions on the second card
    std::vector<int> layers;           // Par::PP: layers of each card
    double beside_experts = 0;         // bytes of a card besides experts at this context
    double experts_in_ram = 0;         // estimate before a load
    bool table_pinned = false;
    double archive = 0, prefixes = 0, kv_ram = 0;   // bytes of host memory
    double ram_tier = 0;               // bytes of host memory for experts
    long long experts_on_disk = 0;
    std::vector<std::string> notes;
    bool ok() const { return why.empty(); }
};

// the planners below keep the file's sizes and the system's rules as settings of the process
struct Settings {
    double grp = fc_stages::ckpt_grp_bytes();
    bool win = fc_stages::small_windows();
    Settings(int bits, bool windows) {
        fc_stages::ckpt_grp_bytes() = group_bytes(bits), fc_stages::small_windows() = windows;
    }
    ~Settings() { fc_stages::ckpt_grp_bytes() = grp, fc_stages::small_windows() = win; }
    // an expert slice: 128 hidden units, gate and up by rows of `hidden`, down by columns; 4 bits and an fp16 scale per 128 values, 6 bits: half as much again of the codes
    static double group_bytes(int bits) {
        const double codes = 2.0 * 128 * Shape::kHidden / 2 + 128.0 * Shape::kHidden / 2, scales = 2.0 * 128 * (Shape::kHidden / 128) * 2 + Shape::kHidden * 2.0;
        return codes * (bits == 6 ? 1.5 : 1) + scales;
    }
};

inline fc_hostbudget::In host_input(const fc_pc::Pc& pc, const Wishes& w, const std::vector<double>& free) {
    fc_hostbudget::In h;
    h.qfn = true;
    h.cards = (int)free.size();
    h.total = pc.ram_total, h.avail = pc.ram_usable();
    h.cg_limit = pc.ram_limit, h.cg_anon = pc.ram_limit_used;
    h.margin_now = fc_hostrule::margin(pc.ram_limit > 0 ? std::min(pc.ram_total, pc.ram_limit) : pc.ram_total, pc.windows());
    h.fixed = w.buffers;
    h.experts = fc_hostbudget::qfn_expert_host_est(h.cards, free, Settings::group_bytes(w.bits));
    h.ngram = w.table;
    h.arch_def = 48e9, h.pref_def = 8e9;
    h.arch_env = "SPEEDY_FC_KV_ARCHIVE_GB", h.pref_env = "SPEEDY_FC_PREFIX_GB";
    if (pc.windows()) h.pin_cap = w.pin_cap >= 0 ? w.pin_cap : 0.9 * (pc.ram_total / 2) / std::max(1, h.cards);
    return h;
}

inline Plan plan(const fc_pc::Pc& pc, const Wishes& w) {
    using namespace fc_stages;
    namespace choices = speedy::fastcore::choices;
    Plan p;
    const Settings settings(w.bits, pc.windows());
    // ---- the cards
    std::vector<int> at;               // places in pc.cards
    for (int i = 0; i < (int)pc.cards.size(); i++)
        if (pc.cards[i].number >= 0 && w.cards.empty()) at.push_back(i);
    for (int want : w.cards) {
        int k = -1;
        for (int i = 0; i < (int)pc.cards.size(); i++) if (pc.cards[i].number == want) k = i;
        if (k < 0) { p.why = "there is no card " + std::to_string(want); return p; }
        at.push_back(k);
    }
    const int n = (int)at.size();
    if (!n) { p.why = "it needs an NVIDIA card"; return p; }
    if (n > 16) { p.why = "it runs on 16 cards at most"; return p; }
    std::vector<double> total, free;
    for (int i : at) {
        const fc_pc::Card& c = pc.cards[i];
        if (c.generation > 0 && c.generation < 8.6) { p.why = "it needs RTX 30 cards or newer (" + (c.name.empty() ? "card " + std::to_string(c.number) : c.name) + ")"; return p; }
        p.cards.push_back(c.number), total.push_back(c.total), free.push_back(c.left());
    }
    const double least = *std::min_element(free.begin(), free.end()), smallest = *std::min_element(total.begin(), total.end());
    const int direct = pc.all_direct(at);
    const bool peer = direct != 0;
    if (n > 1 && direct < 0) p.notes.push_back("whether the cards reach each other's memory is not known: taken as yes");
    const long long ctx = std::min<long long>(w.context, Shape::kPositions);
    // ---- the way the cards share the model
    Par par = Par::AUTO;
    std::string note;
    if (n == 2) {
        choices::TwoCardsIn two;
        two.kv_in_ram = w.kv_ram, two.connected = peer || pc.windows(), two.context = ctx;
        switch (choices::two_cards(two, [&] { return w.wide_seen && w.bits == 6; })) {
            case choices::TwoCards::LongContext: par = Par::TP, note = "a long context"; break;
            case choices::TwoCards::WideExperts: par = Par::TP, note = "experts with 6 bits"; break;
            case choices::TwoCards::PromptWorkers:
                if (choices::holds_prompt_worker(smallest)) par = Par::PP_PREFILL, note = "long prompts are read by a worker on each card";
                else par = Par::TP, note = "no room for prompt workers on a card below 20 GB";
                break;
            default: break;
        }
    }
    if (par == Par::AUTO && w.kv_ram && (n > 4 || (n == 4 && !peer))) { p.why = "keys and values in host memory need cards that share every layer: 2 or 3, or 4 that reach each other's memory"; return p; }
    const bool forced = par != Par::AUTO;
    // ---- small cards: slots, drafter, split
    const SmallPick sp = small_vram_pick(Shape::kSmallCards, w.small_cards, n, w.kv_ram, total[smaller_card(total)], least, ctx, w.slots, small_plain_tp(par, false));
    p.small = sp.on;
    p.slots = std::clamp(w.slots > 0 ? w.slots : sp.on ? sp.slots : 16, 1, 32);
    p.block_drafter = Shape::kSmallCards && (!sp.on || sp.dflash);
    if (n > 1) p.split = choices::group_weights(n);
    if (sp.on && n == 2) if (const std::vector<double> v = small_split(total, free, small_need(p.slots, std::min<long long>(ctx, 32768), 0, n)); !v.empty()) p.split = v;
    if ((int)w.split.size() == n) p.split = w.split;
    else if (!w.split.empty()) p.notes.push_back("the split does not have one number per card: not used");
    // ---- host memory, and the disk behind it
    if (pc.ram_total > 0) {
        fc_hostbudget::In h = host_input(pc, w, free);
        if (w.kv_ram) h.kv_want = (double)std::max(ctx, w.kv_tokens) * h.kv_tok, h.kv_seats = (double)p.slots * ctx * h.kv_tok, h.kv_one = (double)ctx * h.kv_tok;
        const fc_hostbudget::Out o = fc_hostbudget::plan(h);
        p.experts_in_ram = h.experts, p.table_pinned = o.ngram_pinned, p.archive = o.archive, p.prefixes = o.prefix, p.kv_ram = o.kv;
        p.notes.insert(p.notes.end(), o.warn.begin(), o.warn.end());
        if (pc.commit_left >= 0)
            if (const std::string s = fc_hostrule::page_file_hint(pc.ram_free, pc.commit_left, h.margin_now, o.pinned + o.archive + o.prefix); !s.empty()) p.notes.push_back(s);
        fc_disktier::In d;
        d.total = h.total, d.avail = h.avail, d.cg_limit = h.cg_limit, d.cg_anon = h.cg_anon, d.pin_cap = h.pin_cap, d.fixed = h.fixed, d.pinned_other = o.kv;
        d.ngram = h.ngram, d.ngram_pinned = o.ngram_pinned;
        d.ngram_rowcache = fc_disktier::ngram_rowcache_bytes((size_t)512 << 20, kTableRow);
        d.unit = speedy::fastcore::shape::kBuilt.expert_slices() * Settings::group_bytes(w.bits);
        d.cold = h.experts;
        d.floor = (double)fc_disktier::floor_experts(Shape::kExperts, Shape::kExpertsUsed, 3LL * p.slots) * d.unit;
        const fc_disktier::Out t = fc_disktier::plan(d);
        p.ram_tier = t.tier, p.experts_on_disk = t.n_disk;
    } else p.notes.push_back("the RAM is not known: host memory is not planned");
    // ---- pipeline or not
    PickIn in;
    in.n = n, in.tp_path = peer ? 0 : 2, in.p2p = peer, in.vram = smallest;
    double link = 0;
    for (int i : at) if (pc.cards[i].link_gbps > 0) link = link > 0 ? std::min(link, pc.cards[i].link_gbps) : pc.cards[i].link_gbps;
    if (link > 0) in.h2d = link * 1e9;
    for (int i = 0; i < n; i++) in.cards.push_back({1.0, 1.0, free[i]});
    in.cs = {1, std::min(4, p.slots), std::min(8, p.slots)};
    std::sort(in.cs.begin(), in.cs.end()), in.cs.erase(std::unique(in.cs.begin(), in.cs.end()), in.cs.end());
    if (n == 4 && !w.kv_ram) in.tp_fits = tp_fixed_need(n, p.slots, ctx) <= least;
    if (!forced) {
        const PickOut o = pick_par(in);
        par = o.par, note = o.why;
        if (par == Par::PP && w.kv_ram) par = Par::TP, note = "keys and values in host memory";
        if (small_par_override(par, p.small) != par) par = Par::TP, note = "two small cards";
    }
    p.way = par == Par::PP ? Par::PP : Par::TP, p.prompt_workers = par == Par::PP_PREFILL, p.way_why = note;
    // ---- the context
    p.context = ctx;
    if (p.way == Par::PP) {
        std::vector<CardSpeed> v;
        for (double f : free) v.push_back({1.0, 1.0, f});
        const std::vector<int> b = partition_cards(n, CostModel{}, 10000, DecodeCost{}, 0.5, v, in.h2d);
        for (size_t i = 1; i < b.size(); i++) p.layers.push_back(b[i] - b[i - 1]);
        p.split.clear();
        p.notes.push_back("the cards run the model layer by layer: this way was never tested with the server");
        return p;
    }
    if (w.kv_ram && !p.small) return p;
    ContextIn ci;
    ci.small = p.small, ci.kv_ram = p.small && w.kv_ram, ci.cards = n, ci.slots = p.slots, ci.context = ctx, ci.free = least;
    ci.kv_pool = std::max(ctx, p.kv_ram > 0 ? std::min(w.kv_tokens, (long long)(p.kv_ram / fc_hostbudget::In{}.kv_tok + 0.5)) : w.kv_tokens);
    ci.lazy_ok = !pc.windows() && p.slots > 1;
    if (p.small && n == 2 && !w.kv_ram && small_split_mixed(total))
        if (const Positions s = plan_positions(p.slots, ctx, free, 0); s.second) p.second_positions = s.second;
    ci.share = positions_share(n, p.second_positions);
    const ContextOut c = plan_context(ci);
    p.context = c.context, p.lazy_slots = c.lazy, p.beside_experts = context_need(ci, c.charged, c.margin, c.context);
    if (!c.fits) {
        char b[200];
        snprintf(b, sizeof b, "not enough memory on the cards: %.1f GB per card are needed even for a context of %lld tokens, the smallest has %.1f GB free", p.beside_experts / 1e9, c.context, least / 1e9);
        p.why = b;
    }
    return p;
}
}  // namespace qwen_plan
