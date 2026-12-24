// The Qwen core's answer to `speedy --plan --json` (unit/plan_line.hpp): what setup installs (setup_rule.h) and what the core then does with it (qwen_plan.h)
#pragma once
#include "speedy/fastcore/qwen_plan.h"
#include "speedy/fastcore/setup_rule.h"
#include "unit/plan_line.hpp"

namespace qwen_plan {
struct Asked { Wishes w; std::string quant, system; setup_rule::Plan setup; setup_rule::Pick pick; std::vector<setup_rule::Card> cards; std::string cannot; };

// The wishes of a question, filled up with what setup would write into the config
inline Asked asked_of(const fc_pc::Pc& pc, const plan_line::Asked& a) {
    Asked r;
    Wishes& w = r.w;
    const std::vector<fc_pc::Card> seen = pc.visible();
    for (const fc_pc::Card& c : seen) r.cards.push_back({c.total / setup_rule::GiB, c.generation});
    w.bits = (int)a.number("bits", Shape::kSmallCards ? 6 : 4);
    w.cards = a.cards(), w.split = a.list("split"), w.slots = (int)a.number("batch", 0), w.kv_ram = a.text("kv") == "ram", w.context = a.number("max-context", 0);
    const double ram = pc.ram_total / setup_rule::GiB;
    r.system = pc.system;
    if (Shape::kSmallCards) {
        r.quant = a.text("quant", "Q4_K_XL");
        r.setup = setup_rule::new_engine_plan(r.cards, w.bits);
        r.pick = setup_rule::pick(r.quant, pc.system, r.cards, ram, w.bits);
        r.cannot = setup_rule::cannot(r.quant, pc.system, r.cards, ram, w.bits);
    } else {
        r.quant = a.text("quant", "UD-Q4_K_XL");
        r.cannot = setup_rule::flash_next_no(r.quant, w.context, r.cards, pc.system, ram);
        r.pick = {r.cannot.empty(), r.cannot.empty() ? "it can run on these cards" : r.cannot};
        for (int i = 0; i < (int)seen.size(); i++) r.setup.cards.push_back(i);
        std::stable_sort(r.setup.cards.begin(), r.setup.cards.end(), [&](int x, int y) { return r.cards[x].gib > r.cards[y].gib; });
        r.setup.context = w.context > 0 ? w.context : setup_rule::kFlashNextContext;
        if (r.setup.cards.size() == 2) r.setup.split = {0.7, 0.3};
        if (!w.slots) w.slots = 1;
    }
    if (w.cards.empty()) {
        for (int i : r.setup.cards) w.cards.push_back(seen[i].number);
        if (w.split.empty()) w.split = r.setup.split;
    }
    if (w.context <= 0) w.context = r.setup.context > 0 ? r.setup.context : 262144;
    return r;
}
inline plan_line::Answer answer(const fc_pc::Pc& pc, const plan_line::Asked& a) {
    const Asked q = asked_of(pc, a);
    const Plan p = plan(pc, q.w);
    plan_line::Answer r, s;
    r.ok = p.ok();
    s.put("engine", q.pick.new_engine ? "new" : "old").put("why", q.pick.why).put("cannot", q.cannot).put("cards", q.setup.cards).put("context", q.setup.context).put("split", q.setup.split);
    s.put("in_ram", q.setup.in_ram).put("measured", q.setup.measured).put("slower_alone", Shape::kSmallCards && setup_rule::likely_slower(q.cards, q.w.bits));
    r.put("unit", "fastcore").put("model", Shape::kName).put("ok", p.ok()).put("why", p.why).put("cards", p.cards).put("way", fc_stages::par_name(p.way)).put("way_why", p.way_why);
    r.put("prompt_workers", p.prompt_workers).put("small_cards", p.small).put("chats", p.slots).put("drafter", p.block_drafter ? "block" : "mtp").put("context", p.context);
    r.put("chats_on_first_use", p.lazy_slots).put("split", p.split).put("second_positions", p.second_positions).put("layers", p.layers).put("beside_experts", p.beside_experts);
    r.put("experts_in_ram", p.experts_in_ram).put("ram_tier", p.ram_tier).put("experts_on_disk", p.experts_on_disk).put("table_pinned", p.table_pinned).put("kept_chats", p.archive);
    r.put("kept_beginnings", p.prefixes).put("kv_ram", p.kv_ram).put("notes", p.notes).raw("setup", s.done());
    return r;
}
}  // namespace qwen_plan
