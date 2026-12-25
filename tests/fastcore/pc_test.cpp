// The description of a PC (pc.h): its text reads back as the same, tells what is missing, and this PC can be asked without a card in use.
#include <cstdio>

#include "speedy/fastcore/pc.h"

static int bad = 0;
static void chk(bool ok, const char* what) { if (!ok) bad++, printf("FAILED %s\n", what); }
template <class F> static std::string refused(F f) { try { f(); } catch (const std::exception& x) { return x.what(); } return ""; }

int main() {
    using namespace fc_pc;
    Pc p;
    p.system = "windows";
    p.cards = {{0, "a \"card\"", 20.0 * 1073741824, 19.6 * 1073741824, 8.6, 24.8, false}, {-1, "hidden", 8e9, 7.1e9, 7.5, 0, true}, {1, "", 1e10 / 3, -1, 12.0, 12.4, true}};
    p.direct = {{-1, 0, 1}, {0, -1, 0}, {1, 0, -1}};
    p.ram_total = 0.98 * 64 * 1073741824, p.ram_free = 1e10 / 7, p.commit_left = 5e9, p.ram_limit = 3e10, p.ram_limit_used = 1e9, p.disk_free = 1.5e12;
    const std::string t = to_json(p);
    const Pc q = from_json(Json::parse(t));
    chk(to_json(q) == t && t.find('\n') == std::string::npos, "the same text again");
    chk(q.cards[2].total == p.cards[2].total && q.ram_free == p.ram_free, "the same numbers to the last bit");
    chk(q.cards[1].number == -1 && q.cards[2].number == 1 && q.visible().size() == 2, "a hidden card is listed and not counted");
    chk(q.windows() && q.commit_left == 5e9 && q.cards[2].free == -1 && q.cards[2].left() == q.cards[2].total, "the rest");
    chk(q.all_direct({0, 2}) == 1 && q.all_direct({0, 1, 2}) == 0 && q.all_direct({0, 5}) == -1 && q.all_direct({0}) == 1, "links");
    const Pc few = from_json(Json::parse("{\"cards\": [{\"total\": 1e10}], \"ram\": {\"total\": 3e10}}"));
    chk(few.system == "linux" && few.ram_free == 3e10 && few.commit_left == -1 && few.all_direct({0, 1}) == -1, "what is left out");
    chk(refused([] { from_json(Json::parse("{\"cards\": [{\"free\": 1}]}")); }).find("card 1: \"total\"") == 0, "a card without its size");
    chk(!refused([] { from_json(Json::parse("[1]")); }).empty() && !refused([] { from_json(Json::parse("{\"cards\": [")); }).empty(), "no description");
    const Pc here = read(".");
    chk(here.ram_total > 0 && here.ram_free > 0 && here.disk_free > 0 && to_json(from_json(Json::parse(to_json(here)))) == to_json(here), "this PC");
    printf("%s\n", to_json(here).c_str());
    printf(bad ? "%d failed\n" : "ok\n", bad);
    return bad != 0;
}
