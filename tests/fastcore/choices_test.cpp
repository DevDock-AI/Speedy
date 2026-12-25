// What the fast core chooses by itself on computers we do not have: card mode, context, slots, drafter, batch sizes, expert
// split, pipeline plan, what goes to host memory and what to the disk. No card needed.
//
//   choices_test                          prints the table
//   choices_test choices.sums             compares it with the recorded one (a checksum per line): a difference means that
//                                         some computer now gets other settings; the old text comes from the old version
//   choices_test choices.sums --record    records it
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "speedy/fastcore/choices.hpp"
#include "speedy/fastcore/disk_tier.h"
#include "speedy/fastcore/host_budget.h"
#include "speedy/fastcore/host_rule.h"
#include "speedy/fastcore/kernels/comm_rule.h"
#include "speedy/fastcore/pp_plan.h"

using namespace fc_stages;
namespace choices = speedy::fastcore::choices;

namespace {
constexpr double GiB = 1073741824.0;
std::string text;
void out(const char* f, ...) {
    char b[700];
    va_list a;
    va_start(a, f);
    vsnprintf(b, sizeof b, f, a);
    va_end(a);
    text += b;
}

unsigned checksum(const std::string& s) {
    unsigned h = 2166136261u;
    for (unsigned char c : s) h = (h ^ c) * 16777619u;
    return h;
}

struct Cards {
    const char* name;
    std::vector<double> total;  // GiB per card
};
const Cards kCards[] = {
    {"8", {8}},           {"10", {10}},         {"12", {12}},         {"16", {16}},        {"20", {20}},         {"24", {24}},
    {"32", {32}},         {"8+8", {8, 8}},      {"10+10", {10, 10}},  {"12+12", {12, 12}}, {"16+8", {16, 8}},    {"16+16", {16, 16}},
    {"20+10", {20, 10}},  {"10+20", {10, 20}},  {"24+8", {24, 8}},    {"24+24", {24, 24}}, {"32+32", {32, 32}},  {"32+16", {32, 16}},
    {"12x3", {12, 12, 12}}, {"24x3", {24, 24, 24}}, {"16x4", {16, 16, 16, 16}}, {"24x4", {24, 24, 24, 24}}, {"24x6", {24, 24, 24, 24, 24, 24}},
};
const long long kContexts[] = {8192, 32768, 65536, 131072, 262144, 1048576};

const char* two_cards(bool kv_in_ram, bool int6, long long ctx, double smallest_bytes) {
    choices::TwoCardsIn in;
    in.kv_in_ram = kv_in_ram;
    in.context = ctx;
    switch (choices::two_cards(in, [&] { return int6; })) {
        case choices::TwoCards::KvInRam: return "tp (KV in RAM)";
        case choices::TwoCards::NotConnected: return "tp (no peer access)";
        case choices::TwoCards::LongContext: return "tp (context)";
        case choices::TwoCards::WideExperts: return "tp (INT6)";
        case choices::TwoCards::PromptWorkers: break;
    }
    return choices::holds_prompt_worker(smallest_bytes) ? "prompt workers" : "tp (card below 20 GB)";
}

void cards_table() {
    out("# cards: mode, slots, drafter, split, context that fits\n");
    for (const Cards& c : kCards) {
        const int n = (int)c.total.size();
        for (double used : {0.4, 1.6}) {  // a bare server, a desktop
            std::vector<double> total, free;
            for (double g : c.total) total.push_back(g * GiB), free.push_back((g - used) * GiB);
            const int k = smaller_card(total);
            const double least = *std::min_element(free.begin(), free.end());
            for (long long ctx : kContexts)
                for (int kv_ram = 0; kv_ram < 2; kv_ram++) {
                    const SmallPick p = small_vram_pick(true, true, n, kv_ram, total[k], least, ctx, 0, true);
                    const int S = p.on ? p.slots : 16;
                    const auto need = [&](long long x) {
                        return p.on ? small_need(S, x, kv_ram ? small_kv_pool(S, x, 1048576) : 0, n) : tp_fixed_need(n, S, x);
                    };
                    const auto one = [&](long long x) { return p.on ? small_need(1, x, 0, n) : tp_fixed_need(n, 1, x); };
                    const long long fit = ctx_fit(ctx, least, need), lazy = ctx_fit(ctx, least, one);
                    out("%s used %.1f ctx %lld kv %s: %s slots %d %s | fit %lld lazy %lld %d%d", c.name, used, ctx, kv_ram ? "ram" : "card",
                        p.on ? "small" : p.why, S, p.on && !p.dflash ? "mtp" : "block", fit, lazy, slot_lazy_pick(true, S, fit, lazy, p.on, 1),
                        small_dfl_code_hint(n, least));
                    if (p.on) {
                        const double fixed = small_need(S, std::min<long long>(ctx, 32768), 0, n);
                        for (double w : small_split(total, free, fixed)) out(" w%.2f", w);
                        const SmallRetry r = small_retry_step(fit, S, 0, 700e6, false, n, need), q = small_retry_step(fit, S, 1, 0, false, n, need);
                        out(" | retry %lld/%d/%d %lld/%d/%d pool %lld", r.ctx, r.slots, r.stop, q.ctx, q.slots, q.stop,
                            small_kv_pool_cap(1048576, fit, least - need(fit), n));
                        for (double room : {-1e9, -1.0, 0.0}) out(" %d", (int)small_budget_check(room, fit, S, false, false));
                    }
                    out("\n");
                    if (n == 2) out("   two cards: %s\n", two_cards(kv_ram, false, ctx, total[k]));
                }
        }
        out("%s weights", c.name);
        for (double w : choices::group_weights(n)) out(" %.0f", w);
        out(" routed %.0f\n", tp_routed_expert_bytes(n));
    }
    for (int n = 1; n <= 4; n++)
        for (int S : {1, 4, 16})
            for (long long ctx : kContexts) out("need n%d S%d %lld: %.0f %.0f\n", n, S, ctx, tp_fixed_need(n, S, ctx), tp_fixed_real(n, S, ctx));
}

void mode_table() {
    out("# several cards: tensor parallel or pipeline\n");
    struct Speed {
        const char* name;
        std::vector<double> f;
    };
    const Speed speeds[] = {{"equal", {1, 1, 1, 1, 1, 1}}, {"one half", {1, 0.5, 1, 1, 1, 1}}, {"mixed", {1.4, 1, 0.8, 1, 1, 0.9}}};
    for (const Cards& c : kCards) {
        const int n = (int)c.total.size();
        if (n < 2) continue;
        for (int path = 0; path < 3; path++)
            for (double link : {3.3, 12.0, 25.0, 55.0})
                for (const Speed& s : speeds)
                    for (int verified = 0; verified < (n == 4 ? 2 : 1); verified++) {
                        PickIn in;
                        in.n = n;
                        in.tp_path = path;
                        in.p2p = path != 2;
                        in.h2d = link * 1e9;
                        in.vram = *std::min_element(c.total.begin(), c.total.end()) * GiB;
                        for (int i = 0; i < n; i++) in.cards.push_back({s.f[i], s.f[i], c.total[i] * GiB});
                        in.verified = !verified;
                        const PickOut o = pick_par(in);
                        const bool small = n == 2 && small_card(n, in.vram);
                        out("%s path %d link %.1f %s v%d: %s -> %s (%s) %.4f %.4f comm %d%d restart %d rows %d\n", c.name, path, link, s.name, in.verified,
                            par_name(o.par), par_name(small_par_override(o.par, small)), o.why.c_str(), o.tp_pf_s, o.pp_pf_s,
                            comm_wanted(n, Par::AUTO, false, in.p2p), comm_wanted(n, Par::PP, false, in.p2p), restart_armed(n, false, false, o.par),
                            choices::prompt_rows({n, false, true, false, true, link}));
                    }
    }
    out("# pipeline: layers per card, micro-batches, groups\n");
    const CostModel cm;
    const DecodeCost dc;
    for (const Cards& c : kCards) {
        const int n = (int)c.total.size();
        if (n < 2) continue;
        for (double ctx : {10000.0, 90000.0})
            for (const Speed& s : speeds) {
                std::vector<CardSpeed> v;
                for (int i = 0; i < n; i++) v.push_back({s.f[i], s.f[i], (c.total[i] - 0.4) * GiB});
                const std::vector<int> a = partition_mixed(n, cm, ctx, dc, 0.5), b = partition_cards(n, cm, ctx, dc, 0.5, v, 24e9);
                out("%s ctx %.0f %s uneven %d:", c.name, ctx, s.name, cards_uneven(v));
                for (int x : a) out(" %d", x);
                out(" |");
                for (int x : b) out(" %d", x);
                const ModelBytes mb;
                for (int i = 0; i < n; i++) {
                    const StageMem m = stage_mem(mb, {v[i].free, 24e9}, b[i], b[i + 1], i == n - 1, true, 8704, 1e9, 1e9);
                    out(" [%.0f %.0f %.0f]", m.fixed, m.resident, m.kv_tokens);
                }
                out("\n");
            }
    }
    for (long long p : {100, 3000, 8192, 8700, 10000, 33000, 90000})
        for (int b : {2048, 4096, 8192}) {
            out("cuts %lld/%d:", p, b);
            for (int x : pf_cuts(p, b)) out(" %d", x);
            out("\n");
        }
    for (int c = 1; c <= 16; c++)
        for (int n : {2, 3, 4}) {
            out("groups %d/%d:", c, n);
            for (int x : decode_groups(c, n)) out(" %d", x);
            out("\n");
        }
    for (int band = 0; band < 2; band++)
        for (int stages = 0; stages < 2; stages++)
            for (int alias = 0; alias < 2; alias++)
                for (int n = 1; n <= 4; n++)
                    for (double link : {0.0, 7.9, 8.0}) out("rows n%d stages%d band%d alias%d %.1f: %d\n", n, stages, band, alias, link,
                                                            choices::prompt_rows({n, stages != 0, !stages, band != 0, alias != 0, link}));
}

void memory_table() {
    out("# host memory: what is pinned, what stays in the file cache, what the disk serves\n");
    struct Table {
        const char* name;
        double bytes;
        int row;
    };
    const Table tables[] = {{"int8", 25.9e9, 162}, {"q6", 19.8e9, 124}, {"q4", 13.0e9, 82}};
    const double unit = 4.0 * ckpt_grp_bytes(), routed = tp_routed_expert_bytes(1);
    for (double ram : {8.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0})
        for (double used : {1.5, 6.0})
            for (double limit : {0.0, 12.0}) {  // a container's limit
                const double total = ram * GiB * 0.98, avail = total - used * GiB;
                out("ram %.0f used %.1f limit %.0f: reserve %.0f scaled %.0f base %.0f margin %.0f\n", ram, used, limit, fc_hostbudget::default_reserve(total),
                    fc_disktier::scaled_reserve(total), fc_disktier::scaled_base(total), fc_disktier::tier_margin(total));
                for (const Table& t : tables)
                    for (const Cards& c : kCards) {
                        const int n = (int)c.total.size();
                        std::vector<double> free;
                        for (double g : c.total) free.push_back((g - 0.4) * GiB);
                        const double cold = fc_hostbudget::qfn_expert_host_est(n, free);
                        for (double cap : {0.0, 20e9}) {  // Windows limits what a card may map
                            fc_hostbudget::In h;
                            h.qfn = true;
                            h.cards = n;
                            h.total = total;
                            h.avail = avail;
                            h.cg_limit = limit * GiB;
                            h.fixed = 2.3e9;
                            h.experts = cold;
                            h.ngram = t.bytes;
                            h.arch_def = 48e9;
                            h.pref_def = 8e9;
                            h.pin_cap = cap;
                            const fc_hostbudget::Out a = fc_hostbudget::plan(h);
                            h.kv_want = 1048576 * h.kv_tok;
                            h.kv_seats = 4 * 262144 * h.kv_tok;
                            h.kv_one = 65536 * h.kv_tok;
                            const fc_hostbudget::Out b = fc_hostbudget::plan(h);
                            fc_disktier::In d;
                            d.total = total;
                            d.avail = avail;
                            d.cg_limit = limit * GiB;
                            d.pin_cap = cap;
                            d.fixed = 2.3e9;
                            d.ngram = t.bytes;
                            d.ngram_pinned = a.ngram_pinned;
                            d.ngram_rowcache = fc_disktier::ngram_rowcache_bytes((size_t)512 << 20, t.row);
                            d.cold = cold;
                            d.unit = unit;
                            d.floor = (double)fc_disktier::floor_experts(256, 8, 12) * unit;
                            const fc_disktier::Out o = fc_disktier::plan(d);
                            d.cold = 1e15;
                            const double tier = fc_disktier::plan(d).tier;
                            out("  %s cards %s cap %.0f: cold %.0f | table %d archive %.0f prefix %.0f short %d%d | kv %.0f table %d | tier %.0f %s disk %lld of %lld"
                                " | start %.0f one %d pass %d two %d meet %d\n",
                                t.name, c.name, cap / 1e9, cold, a.ngram_pinned, a.archive, a.prefix, a.experts_short, a.avail_short, b.kv, b.ngram_pinned,
                                o.tier, o.bound.c_str(), o.n_disk, o.n_cold, tier, fc_disktier::one_card_on(-1, cold, tier, unit),
                                fc_disktier::one_pass_likely(tier, routed, unit, -1), fc_disktier::tp_decision(-1, cold, cold / 3, tier, unit),
                                fc_disktier::tp_meet_needed(-1, tier));
                        }
                    }
            }
    for (int n = 1; n <= 3; n++)
        for (int bits = 0; bits < 16; bits++) {
            const int s = fc_disktier::tier_shape(n, bits & 1, bits & 2, 1, bits & 4, !(bits & 8));
            out("layout n%d %d: %d %d\n", n, bits, s, fc_disktier::pf_candidate_ok(s, !(bits & 8), true, true, 8192));
        }
    for (int nr : {1, 3, 12, 48, 200}) out("floor %d: %lld\n", nr, fc_disktier::floor_experts(256, 8, nr));
    for (double room : {-1.0, 1e8, 5e8, 2e9}) out("rows %.0f: %d\n", room, fc_disktier::big_rows(4096, 8192, 512, room, [](int r) { return (r - 4096) * 200e3; }));
}

void exchange_table() {
    out("# path between the cards\n");
    for (float tax : {1.0f, 1.36f, 1.6f, 1.95f, 2.2f, 3.1f, 100.f})
        for (float ce : {1.0f, 1.5f})
            for (int bits = 0; bits < 4; bits++)
                for (int lanes : {0, 4, 8, 16})
                    for (float gbps : {3.3f, 6.5f, 26.f}) {
                        const bool narrow = comm_narrow_link(lanes, gbps, 8, 10.f);
                        const CommRule r = comm_auto_rule(tax, ce, 1.5f, 1.9f, 3.f, bits & 1, true, narrow, bits & 2);
                        out("tax %.2f/%.1f numa%d bad%d x%d %.1f: %d %s | decode %d\n", tax, ce, bits & 1, bits >> 1, lanes, gbps, r.leave_p2p, r.why,
                            comm_decode_rule(r.leave_p2p, 5.f, 12.f, 4.f).x);
                    }
    for (int x = 0; x < 3; x++)
        for (int b = 0; b < 4; b++) {
            const CommCheckPick p = comm_check_pick(x, b & 1, b & 2);
            out("check %d %d: %d %d pull %d%d\n", x, b, p.x, p.p2p_off, comm_check_pull(true, b & 1, b & 2), comm_check_pull(false, b & 1, b & 2));
        }
    for (int asked : {-1, 0, 1, 4})
        for (int b = 0; b < 8; b++) out("words of 16 bytes %d %d: from %d rows\n", asked, b, ll16_rows_rule(asked, b & 1, b & 2 ? 2 : 1, b & 4));
    for (const std::vector<int>& want : {std::vector<int>{0}, {-1}, {0, 1}, {1, 1, -1}})
        for (const std::vector<int>& forced : {std::vector<int>{}, {2, 3}}) {
            out("nodes:");
            for (int v : numa_pick(want, forced, {0, 1, 2, 3})) out(" %d", v);
            out("\n");
        }
}

// what stays free, and what the archive gets of it, by the machine's memory and by what Windows still lets a program take
void margin_table() {
    out("# host memory: the margin, Linux and Windows\n");
    for (double ram : {16.0, 24.0, 32.0, 48.0, 64.0, 128.0, 256.0}) {
        const double total = ram * GiB * 0.98, ram_free = total * 0.6, l = fc_hostrule::margin(total, false), w = fc_hostrule::margin(total, true);
        out("ram %.0f: margin %.0f windows %.0f\n", ram, l, w);
        for (double left : {0.15, 0.4, 1.2}) {  // of the machine's memory: a small page file, none, one that Windows manages
            const double use = (double)fc_hostrule::usable((uint64_t)ram_free, (uint64_t)(total * left));
            out("  free %.0f commit left %.0f: usable %.0f, archive may take %.0f, windows %.0f; %s\n", ram_free, total * left, use, std::max(0.0, use - l),
                std::max(0.0, use - w), fc_hostrule::page_file_hint(ram_free, total * left, w, 2e9).c_str());
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    small_windows() = false;  // the tables are Linux's on every system
    cards_table();
    mode_table();
    memory_table();
    exchange_table();
    margin_table();
    out("# Windows, which keeps more of a small card free\n");
    small_windows() = true;
    cards_table();
    if (argc < 2) return fputs(text.c_str(), stdout) < 0;
    const bool record = argc > 2 && !strcmp(argv[2], "--record");
    std::ofstream rec;
    std::ifstream was;
    record ? rec.open(argv[1]) : was.open(argv[1]);
    if (record ? !rec : !was) return fprintf(stderr, "cannot open %s\n", argv[1]), 2;
    std::istringstream now(text);
    std::string x, y, part;
    int lines = 0, bad = 0;
    while (std::getline(now, y)) {
        lines++;
        if (y[0] == '#') part = y;
        char h[12];
        snprintf(h, sizeof h, "%08x", checksum(y));
        if (record) rec << h << '\n';
        else if ((!std::getline(was, x) || x != h) && bad++ < 8) printf("line %d (%s) now:\n  %s\n", lines, part.c_str(), y.c_str());
    }
    if (!record && std::getline(was, x)) bad++;
    printf(bad ? "%d choices changed\n" : "%d lines, every choice as recorded\n", bad ? bad : lines);
    return bad != 0;
}
