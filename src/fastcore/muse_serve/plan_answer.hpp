// Muse's answer to `speedy --plan --json` (unit/plan_line.hpp)
#pragma once
#include "../muse/pair_plan.h"
#include "../unit/plan_line.hpp"
namespace muse {
inline plan_line::Answer answer(const fc_pc::Pc& pc, const plan_line::Asked& a) {
    Wishes w;
    w.cards = a.cards(), w.chats = (int) a.number("batch", w.chats), w.kv_b = (int) a.number("kv-heads-b", -1), w.drafts = a.number("drafts", 1) != 0;
    const int ctx = (int) a.number("max-context", w.chat);
    w.chat = std::min(a.has("chat-context") ? (int) a.number("chat-context", ctx) : 1048576, ctx);
    w.pool = a.text("pool-tokens") == "auto" ? -1 : a.number("pool-tokens", w.pool);
    const Plan p = plan(pc, w);
    plan_line::Answer r;
    r.ok = p.ok();
    r.put("unit", "muse").put("model", "Muse-Glimmer-1.5").put("ok", p.ok()).put("why", p.why).put("cards", p.cards).put("context", p.set.chat).put("chats", p.set.seats);
    if (!p.ok()) return r;
    const Split& s = p.set.split;
    r.put("uneven", p.uneven).put("mlp_columns_first", s.ff_a).put("head_rows_first", s.head_a).put("kv_heads_second", s.kv_b).put("pool_tokens", (long long) p.pages * PAGE);
    r.put("stays_free", std::vector<double>{(double) p.room[0].left(), (double) p.room[1].left()});
    return r;
}
}  // namespace muse
