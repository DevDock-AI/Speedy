// What every engine unit plans for a PC: 1 to 4 cards of 8 to 96 GB, 16 to 128 GB of RAM, Linux and Windows, held against plans.txt.
// A changed rule shows here as the lines that changed. When the change is wanted:  cmake --build BUILD --target record_plans
// The Qwen core is compiled per model, so this file is built twice (FC_MODEL) and each program keeps its own sections of the one text.
//   plans_test FILE            compare        plans_test FILE --record    write its sections anew
//   plans_test --answers       a PC per line on standard input -> the answer of `speedy --plan --json`, for tools/test_engine_pick.py
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

#include "plan_answer.hpp"
#ifdef PLANS_ALL
#include "mistral5_serve/plan_answer.hpp"
#include "muse_serve/plan_answer.hpp"
#endif

namespace {
constexpr double GiB = 1073741824.;
using Sizes = std::vector<int>;
std::string of(const char* f, double v) { char b[40]; std::snprintf(b, sizeof b, f, v); return b; }
fc_pc::Pc pc_of(const Sizes& gb, int ram, bool windows) {
    fc_pc::Pc p;
    p.system = windows ? "windows" : "linux";
    for (int i = 0; i < (int) gb.size(); i++) {
        fc_pc::Card c;
        c.number = i, c.total = gb[(size_t) i] * GiB, c.free = c.total * 0.97, c.generation = 8.6, c.link_gbps = 24.8;
        p.cards.push_back(c);
    }
    p.direct.assign(gb.size(), std::vector<int>(gb.size(), windows ? 0 : 1));
    p.ram_total = ram * GiB * 0.98, p.ram_free = p.ram_total - (windows ? 5e9 : 3e9);
    if (windows) p.commit_left = p.ram_free + 8e9;
    return p;
}
std::string k(long long tokens) { return tokens >= 1048576 ? "1M" : std::to_string(tokens / 1024) + "K"; }
std::string setup(const fc_pc::Pc& pc) {
    const qwen_plan::Asked q = qwen_plan::asked_of(pc, {});
    std::string s = q.pick.new_engine ? "new engine" : "old engine";
    if (!q.cannot.empty()) return s + ", " + q.cannot;
    s += ", cards";
    for (int i : q.setup.cards) s += " " + std::to_string(i);
    s += ", " + k(q.setup.context);
    if (!q.setup.split.empty()) { s += ", split"; for (double v : q.setup.split) s += of(" %.2f", v); }
    return s;
}
std::string qwen(const fc_pc::Pc& pc) {
    qwen_plan::Wishes w;
    w.bits = qwen_plan::Shape::kSmallCards ? 6 : 4;
    if (!qwen_plan::Shape::kSmallCards) w.context = 229376, w.slots = 1;
    const qwen_plan::Plan p = qwen_plan::plan(pc, w);
    if (!p.ok()) return "no: " + p.why;
    std::string s = p.prompt_workers ? "tp + prompt workers" : fc_stages::par_name(p.way);
    if (!p.layers.empty()) { for (int n : p.layers) s += " " + std::to_string(n); return s; }
    s += " " + k(p.context) + ", " + std::to_string(p.slots) + (p.lazy_slots ? " chats on first use" : " chats") + (p.small ? ", small" : "") + (p.block_drafter ? "" : ", mtp");
    if (!p.split.empty() && pc.cards.size() == 2) s += of(", split %.2f", p.split[0] / (p.split[0] + p.split[1]));
    if (p.second_positions != 512) s += ", positions " + std::to_string(p.second_positions);
    s += of(", in RAM %.0f GB", p.ram_tier / 1e9);
    if (p.experts_on_disk) s += ", on disk " + std::to_string(p.experts_on_disk);
    return s + (p.table_pinned ? "" : ", table on disk") + of(", kept %.0f", p.archive / 1e9) + of("+%.0f GB", p.prefixes / 1e9);
}
#ifdef PLANS_ALL
std::string mistral(const fc_pc::Pc& pc) {
    const m5pair::Plan p = m5pair::plan(pc, {});
    return p.ok() ? "cards " + std::to_string(p.cards[0]) + " " + std::to_string(p.cards[1]) + ", " + k(p.context) + of(", in RAM %.0f GB", p.experts_in_ram / 1e9) : "no: " + p.why;
}
std::string muse_(const fc_pc::Pc& pc) {
    const muse::Plan p = muse::plan(pc, {});
    if (!p.ok()) return "no: " + p.why;
    return "cards " + std::to_string(p.cards[0]) + " " + std::to_string(p.cards[1]) + of(", MLPs %.1f %%", p.set.split.ff_a * 100. / muse::FF) + ", K/V heads on the second " + std::to_string(p.set.split.kv_b) +
           ", " + std::to_string(p.set.seats) + " chats in " + k(p.pages * (long long) muse::PAGE) + of(", free %.1f", p.room[0].left() / 1e9) + of(" %.1f GB", p.room[1].left() / 1e9);
}
#endif
std::vector<Sizes> sets() {
    const int all[] = {8, 10, 12, 16, 20, 24, 32, 48, 96};
    std::vector<Sizes> v;
    for (int a : all) v.push_back({a});
    for (int a : all) v.push_back({a, a});
    for (int a : all) for (int b : all) if (a > b) v.push_back({a, b});
    v.push_back({10, 20});             // (the smaller one first)
    for (int a : all) v.push_back({a, a, a});
    for (const Sizes& s : {Sizes{20, 10, 10}, {24, 24, 12}, {24, 12, 12}, {24, 16, 8}, {32, 24, 10}, {96, 24, 24}}) v.push_back(s);
    for (int a : all) v.push_back({a, a, a, a});
    for (const Sizes& s : {Sizes{24, 24, 12, 12}, {20, 10, 10, 10}, {96, 48, 24, 24}}) v.push_back(s);
    return v;
}
// one section: a line per set of cards, amounts of RAM with the same plan together
std::vector<std::string> section(std::string (*f)(const fc_pc::Pc&), bool windows) {
    std::vector<std::string> v;
    for (const Sizes& s : sets()) {
        std::string name, line, was;
        int from = 0, to = 0;
        for (int g : s) name += (name.empty() ? "" : "+") + std::to_string(g);
        const auto close = [&] { if (!was.empty()) v.push_back(name + " GB, RAM " + std::to_string(from) + (to > from ? "-" + std::to_string(to) : "") + ": " + was); };
        for (int ram : {16, 32, 64, 128}) {
            const std::string t = f(pc_of(s, ram, windows));
            if (t != was) close(), was = t, from = ram;
            to = ram;
        }
        close();
    }
    return v;
}
using Text = std::vector<std::pair<std::string, std::vector<std::string>>>;
Text read(const char* file) {
    Text t;
    std::ifstream f(file);
    for (std::string l; std::getline(f, l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l.rfind("[", 0) == 0) t.push_back({l, {}});
        else if (!l.empty() && l[0] != '#' && !t.empty()) t.back().second.push_back(l);
    }
    return t;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--answers")) {
        const char* a[] = {"plans", "--plan", "--json", "--pc", "-"};
        return plan_line::answer(5, const_cast<char**>(a), qwen_plan::answer);
    }
    if (argc < 2) { std::printf("plans_test FILE [--record]\n"); return 2; }
    Text now, old = read(argv[1]);
    const std::string m = qwen_plan::Shape::kName;
    for (bool w : {false, true}) {
        const std::string sys = w ? ", Windows]" : ", Linux]";
        now.push_back({"[" + m + ": what setup installs" + sys, section(setup, w)});
        now.push_back({"[" + m + ": what the engine does with all cards" + sys, section(qwen, w)});
#ifdef PLANS_ALL
        now.push_back({"[Mistral 5 Nano, 128K, one chat" + sys, section(mistral, w)});
        now.push_back({"[Muse Glimmer 1.5, 8 chats of 200K in a pool of 800,000 tokens" + sys, section(muse_, w)});
#endif
    }
    if (argc > 2 && !std::strcmp(argv[2], "--record")) {
        for (auto& [name, lines] : now) {
            bool there = false;
            for (auto& o : old) if (o.first == name) o.second = lines, there = true;
            if (!there) old.push_back({name, lines});
        }
        std::ofstream f(argv[1], std::ios::binary);
        f << "# Written by tests/fastcore/plans_test.cpp (cmake --build BUILD --target record_plans): what each engine plans for a PC. GB of the cards, GiB of RAM.\n";
        for (auto& [name, lines] : old) { f << "\n" << name << "\n"; for (auto& l : lines) f << l << "\n"; }
        std::printf("%s written\n", argv[1]);
        return 0;
    }
    int bad = 0;
    for (auto& [name, lines] : now) {
        std::map<std::string, int> d;
        for (auto& o : old) if (o.first == name) for (auto& l : o.second) d[l]--;
        for (auto& l : lines) d[l]++;
        bool said = false;
        for (auto& [l, n] : d) if (n) { if (!said) std::printf("%s\n", name.c_str()), said = true; std::printf("  %s %s\n", n < 0 ? "was" : "now", l.c_str()), bad++; }
    }
    if (bad) std::printf("%d lines changed. When that is wanted: cmake --build BUILD --target record_plans\n", bad);
    else std::printf("ok\n");
    return bad != 0;
}
