// Mistral's answer to `speedy --plan --json` (unit/plan_line.hpp). Where it is a no, the engine for one card and helper cards runs instead
#pragma once
#include "mistral5/pair_plan.h"
#include "unit/plan_line.hpp"
namespace m5pair {
inline plan_line::Answer answer(const fc_pc::Pc& pc, const plan_line::Asked& a) {
    Wishes w;
    w.cards = a.cards(), w.context = (int) a.number("max-context", w.context), w.chats = (int) a.number("batch", 1), w.pictures = a.number("pictures", 0) != 0;
    const Plan p = plan(pc, w);
    plan_line::Answer r;
    r.ok = p.ok();
    r.put("unit", "mistral5").put("model", "Mistral-5-Nano").put("ok", p.ok()).put("why", p.why).put("cards", p.cards).put("context", p.context).put("chats", p.chats).put("experts_in_ram_at_least", p.experts_in_ram);      // (with enough RAM all of them are there, and the cards are a cache)
    return r;
}
}  // namespace m5pair
