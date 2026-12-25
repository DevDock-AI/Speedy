#pragma once
// The context that the cards hold in tp, as one function of numbers: fc_create (session_load.hpp) and the plan without a card (qwen_plan.h) both ask here.
// The bytes come from pp_plan.h; what is here is the order of the questions.
#include <algorithm>
#include <vector>

#include "speedy/fastcore/pp_plan.h"

namespace fc_stages {

struct ContextIn {
    bool small = false;        // the rules for small cards (small_vram_pick)
    bool kv_ram = false;       // small cards with keys and values in host memory
    int cards = 1, slots = 1;
    long long context = 0;     // asked for
    long long kv_pool = 0;     // tokens of the pool in host memory (kv_ram)
    double free = 0;           // bytes, of the card with the least
    double share = 1.0;        // two uneven cards: the positions of the smaller one against an even split
    double margin = 0;         // small cards: what the load keeps free beyond the measured numbers (small_margin_extra)
    double under = 0;          // a test: plan that much too little
    bool lazy_ok = false;      // slots can get their memory on first use
    int on_demand = 1;         // SPEEDY_FC_SLOT_LAZY
};
struct ContextOut {
    long long context = 0;     // what is served; `fits` false: not even this
    long long all_at_load = 0, on_first_use = 0;  // the contexts with every slot's block at load, with one block charged
    bool lazy = false, fits = true;
    int charged = 1;           // slots whose block is counted
    double margin = 0;         // of ContextIn::margin, what is planned
    double margin_asked = 0, margin_first = 0;     // the whole of it; what fits at the shortest context
    bool margin_cut = false;   // it does not fit even at the shortest context
    double margin_all = -1;    // >= 0: cut once more, because every block is made at load
};
// bytes a card needs besides experts at `asked` tokens, with `charged` slots and that margin
inline double context_need(const ContextIn& in, int charged, double margin, long long asked) {
    const long long c = in.small && !in.kv_ram ? (long long)(asked * in.share) : asked;
    return in.small ? small_need(charged, c, in.kv_ram ? small_kv_pool(in.slots, c, in.kv_pool) : 0, in.cards) - in.under + margin
                    : tp_fixed_need(in.cards, charged, c);
}
inline ContextOut plan_context(const ContextIn& in) {
    ContextOut o;
    const int S = in.slots;
    int Sf = S;
    o.margin = o.margin_asked = in.margin;
    const auto need = [&](long long c) { return context_need(in, Sf, o.margin, c); };
    const long long cmin = std::min<long long>(8192, in.context);
    // (this margin never refuses a start that would load: it is at most what the lowest plan leaves)
    if (o.margin > 0) {
        const double x0 = o.margin;
        o.margin = 0;
        Sf = in.lazy_ok && S > 1 ? 1 : S;  // (the lowest plan: lazy slots charge one block; re-checked below when they are not picked)
        const double room = in.free - need(cmin);
        Sf = S;
        o.margin = std::clamp(room, 0.0, x0);
        o.margin_cut = o.margin < x0;
    }
    o.margin_first = o.margin;
    // (steps of 1/8: a small shortfall costs a little context, not half)
    const auto fit = [&](int sl) {
        Sf = sl;
        return ctx_fit(in.context, in.free, need);
    };
    o.all_at_load = fit(S);
    o.on_first_use = in.lazy_ok && S > 1 ? fit(1) : o.all_at_load;
    o.lazy = slot_lazy_pick(in.lazy_ok, S, o.all_at_load, o.on_first_use, in.small, in.on_demand);
    Sf = o.lazy ? 1 : S;
    o.context = o.lazy ? o.on_first_use : o.all_at_load;
    if (!o.lazy && o.margin > 0 && need(o.context) > in.free) {  // (every block at load: the extra margin only as far as it fits)
        o.margin = std::max(0.0, o.margin - (need(cmin) - in.free));
        o.context = o.all_at_load = fit(S);
        o.margin_all = o.margin;
    }
    o.charged = Sf;
    o.fits = !(need(o.context) > in.free);
    return o;
}

// Two uneven small cards: how many of every 1,024 positions the second one holds, at the longest context up to the one asked for that such a split
// has room for. second 0: none
struct Positions { int second = 512; long long context = 0; };
inline Positions plan_positions(int slots, long long context, const std::vector<double>& free, double extra) {
    Positions p;
    p.context = context;
    while (!(p.second = small_kv_second(slots, p.context, free, extra)) && p.context > 8192) p.context = std::max<long long>(8192, (p.context - 8192) / 8192 * 8192);
    return p;
}
inline double positions_share(int cards, int second) { return cards == 2 ? std::min(second, 1024 - second) / 512.0 : 1.0; }

}  // namespace fc_stages
