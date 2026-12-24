// Trees of drafts (tree.h) and the choice between them and lines (draft_rule.h) on a made-up model: what it wants is the drafter's opinion plus an error, tokens come from the sampling rule. No cards.
#include <cstdio>
#include <random>
#include <set>

#include "drafting.h"
#include "tree.h"
using namespace muse;
static int bad = 0, seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) std::printf("FAILED %s\n", what); }
static std::mt19937 rnd(3);
static float gauss(float s) { return std::normal_distribution<float>(0, s)(rnd); }
constexpr int IDS = 400;
static std::vector<uint16_t> pre((size_t) IDS * DRANK), suc((size_t) IDS * DRANK);
struct Seat {
    Sampling s;
    int pos = 50, tok = 1;
    float err = 2;                           // of the drafter
    std::vector<std::vector<Cand>> c;          // of the next places
    std::vector<std::vector<float>> g;
    std::vector<int> text;                     // the tokens that the rule gives
    void next(int places) {
        c.clear(), g.clear(), text.clear();
        int prev = tok;
        for (int d = 0; d < places; d++) {
            std::set<int> id;
            while (id.size() < 24) id.insert((int) (rnd() % IDS));
            std::vector<Cand> v;
            std::vector<float> h((size_t) DRANK);
            for (float& x : h) x = gauss(1);
            for (int i : id) v.push_back({i, gauss(5)});
            std::partial_sort(v.begin(), v.begin() + DTOP, v.end(), cand_less);
            std::vector<Cand> want;
            for (int j = 0; j < DTOP; j++) { float z = v[(size_t) j].z + gauss(err); for (int i = 0; i < DRANK; i++) z += from_bf16(pre[(size_t) prev * DRANK + (size_t) i]) * h[(size_t) i] * from_bf16(suc[(size_t) v[(size_t) j].id * DRANK + (size_t) i]); want.push_back({v[(size_t) j].id, z}); }
            std::sort(want.begin(), want.end(), cand_less);
            text.push_back(prev = draw(s, pos + d + 1, want));
            std::shuffle(v.begin(), v.end(), rnd), c.push_back(v), g.push_back(h);
        }
    }
    TreeSeat seat(float trust = 1) const { TreeSeat t; t.pos = pos, t.tok = tok, t.s = &s, t.trust = trust; for (size_t d = 0; d < c.size(); d++) { auto v = c[d]; t.place(v, g[d].data()); } return t; }
    std::vector<int> line() const { std::vector<int> o; int prev = tok; for (size_t d = 0; d < c.size(); d++) { auto v = c[d]; o.push_back(prev = draft(Selector{pre.data(), suc.data()}, s, pos + (int) d + 1, prev, v, g[d].data())); } return o; }
};
static std::array<float, MAX_ROWS + 1> cost(float base, float row, int jump = 99, float more = 0) { std::array<float, MAX_ROWS + 1> a{}; for (int i = 0; i <= MAX_ROWS; i++) a[(size_t) i] = base + row * (float) (i - 1) + (i >= jump ? more : 0.f); return a; }
static int right(const std::vector<TreeNode>& t, const std::vector<int>& text) { int at = 0, n = 0; for (int x : text) { int f = 0; for (size_t i = 0; i < t.size(); i++) if (t[i].parent == at && t[i].id == x) f = (int) i + 1; if (!f) break; at = f, n++; } return n; }

int main() {
    for (auto& x : pre) x = to_bf16(gauss(.3f));
    for (auto& x : suc) x = to_bf16(gauss(.3f));
    const Selector sel{pre.data(), suc.data()};
    for (float temp : {1.f, .6f, 0.f}) for (int most : {8, 16, 32}) {
        double hope = 0, got = 0, line = 0, rows = 0, lines = 0;
        const int N = 1500;
        for (int i = 0; i < N; i++) {
            Seat a;
            a.s.temp = temp, a.s.top_p = .95f, a.s.top_k = 64, a.s.seed = (unsigned) i, a.next(15);
            std::vector<TreeSeat> v{a.seat()};
            grow_trees(sel, v, most, cost(22.f, .001f));
            const auto& t = v[0].nodes;
            std::set<std::pair<int, int>> two;
            bool ok = (int) t.size() < most;
            for (size_t k = 0; k < t.size(); k++) ok = ok && t[k].parent <= (int) k && two.insert({t[k].parent, t[k].id}).second && (k == 0 || t[k].p <= t[k - 1].p) && (!t[k].parent || t[k].p <= t[(size_t) t[k].parent - 1].p);
            chk(ok, "shape of a tree");
            const auto l = a.line();
            size_t on = 0;                     // the plain line in the tree is what draft() gives
            for (const TreeNode& x : t) if (x.line) chk(on < l.size() && x.id == l[on], "the line of a tree"), on++;
            lines += on > 0;
            int k = 0;
            while (k < std::min(most - 1, 15) && l[(size_t) k] == a.text[(size_t) k]) k++;
            const int r = right(t, a.text);
            line += k, got += r, rows += (double) t.size() + 1;
            for (const TreeNode& x : t) hope += x.p;
        }
        std::printf("temperature %.1f, %2d rows: right in a line %.2f, in a tree %.2f, hoped for %.2f, %.1f rows\n", temp, most, line / N, got / N, hope / N, rows / N);
        chk(lines > .99 * N, "trees begin with the line's draft");
        if (temp > 0) chk(got > line * (most > 8 ? 1.1 : .95), "a tree finds more than a line");
    }
    // seats share the rows: the one whose drafter is sure gets more; a row that costs too much is not taken
    for (int i = 0; i < 200; i++) {
        std::vector<Seat> a(4);
        std::vector<TreeSeat> v;
        for (int k = 0; k < 4; k++) a[(size_t) k].s.temp = 1, a[(size_t) k].s.seed = (unsigned) (i * 4 + k), a[(size_t) k].next(7), v.push_back(a[(size_t) k].seat(k == 0 ? 1.f : .05f));
        auto w = v;
        grow_trees(sel, v, 32, cost(22.f, .001f)), grow_trees(sel, w, 32, cost(1.f, 5.f));
        size_t n = 4, dear = 0;
        for (auto& t : v) n += t.nodes.size();
        for (auto& t : w) dear += t.nodes.size();
        chk(n <= 32, "rows of all seats"), chk(v[0].nodes.size() > v[1].nodes.size(), "rows go where the chance is"), chk(dear == 0, "no rows that do not pay");
        for (auto& t : v) for (auto& x : t.nodes) { int d = 0; for (int p = (int) (&x - t.nodes.data()) + 1; p; p = t.nodes[(size_t) p - 1].parent) d++; chk(d <= 7, "no deeper than the drafter's places"); }
    }
    // a step that costs much more from 17 rows on ends at 16, unless the drafts are that good
    {
        int at16 = 0, over = 0;
        for (int i = 0; i < 300; i++) {
            Seat a;
            a.s.temp = 1, a.s.seed = (unsigned) i, a.next(15);
            std::vector<TreeSeat> v{a.seat()};
            const float got = grow_trees(sel, v, 32, cost(22.f, .2f, 17, 7.f));
            at16 += v[0].nodes.size() == 15, over += v[0].nodes.size() > 15;
            float h = 1;
            for (auto& x : v[0].nodes) h += x.p;
            chk(std::fabs(h - got) < 1e-3f, "what is hoped for");
        }
        std::printf("a jump behind 16 rows: %d of 300 trees end there, %d go over it\n", at16, over);
        chk(at16 > 200, "the jump is seen");
    }
    // what a chat repeats: the vote with the longest same text, how sure it is, a tree without the drafter, a token that the drafter does not have
    {
        Repeat r;
        std::vector<int> t;
        for (int i = 0; i < 3000; i++) t.push_back((int) (rnd() % 50));
        std::vector<int> all = t;
        for (int i = 700; i < 760; i++) all.push_back(t[(size_t) i]);
        r.add(all);
        bool ok = true;
        std::vector<int> way;
        for (int i = 760; i < 790; i++) { const auto v = r.ask(way.data(), (int) way.size()); ok = ok && v.id == t[(size_t) i] && v.len == Repeat::REACH && v.share > .8f; way.push_back(t[(size_t) i]); }
        chk(ok, "a text that comes again");
        for (int i = 0; i < 3000; i++) {        // against looking at every place
            const int n = (int) (rnd() % 4), a = (int) (rnd() % 50), b = (int) (rnd() % 50);
            std::vector<int> w;
            for (int k = 0; k < n; k++) w.push_back((int) (rnd() % 50));
            w.push_back(a), w.push_back(b);
            const auto v = r.ask(w.data(), (int) w.size());
            std::vector<int> at;
            for (size_t p = 1; p + 1 < all.size(); p++) if (all[p - 1] == a && all[p] == b) at.push_back(all[p + 1]);
            chk(at.empty() ? v.id < 0 : std::find(at.begin(), at.end(), v.id) != at.end(), "a vote names what came after the pair");
        }
        TreeSeat s;
        Sampling smp;
        s.rep = &r, s.s = &smp, s.tok = all.back(), s.deep = 31;
        std::vector<TreeSeat> v{s};
        r.rate[3] = .99f;
        const float got = grow_trees(sel, v, 32, cost(17.f, .25f));
        ok = v[0].nodes.size() > 20;
        for (size_t i = 0; i < v[0].nodes.size(); i++) ok = ok && v[0].nodes[i].id == t[760 + i] && v[0].nodes[i].parent == (int) i;
        chk(ok, "a long line without the drafter");
        Pace p;
        p.with = cost(23.f, .25f), p.without = cost(17.f, .25f);
        RepeatRule u;
        chk(u.without(got, 1 + (int) v[0].nodes.size(), p) && !u.without(2.f, 3, p), "when the drafter is not asked");
        for (int better = 0; better < 2; better++) {      // it learns which way is better, and still tries the other
            RepeatRule q;
            int w = 0;
            for (int i = 0; i < 640; i++) { const bool a = q.without(12, 16, p); w += a, q.saw(a == (better == 1) ? 16 : 8, 16, p); }
            chk(better ? w > 550 && w < 640 : w < 90 && w > 0, "the better way with a repeated text");
        }
        for (int i = 0; i < 400; i++) r.saw((int) (rnd() % 50));
        chk(r.rate[0] < .12f, "votes that are wrong lose their weight");
    }
    // prune
    std::vector<int> id{5, 6, 7, 8, 9, 10}, parent{0, 1, 1, 2, 3, 5};
    chk(depth_of(parent) == 4, "depth");
    auto i2 = id, p2 = parent;
    prune(i2, p2, 15, [](int t) { return t == 6; });
    chk(i2 == std::vector<int>{5, 7, 9, 10} && p2 == std::vector<int>{0, 1, 2, 3}, "a node and what is behind it");
    i2 = id, p2 = parent, prune(i2, p2, 2, [](int) { return false; });
    chk(i2 == std::vector<int>{5, 6, 7} && p2 == std::vector<int>{0, 1, 1}, "too deep");
    i2 = id, p2 = parent, prune(i2, p2, 0, [](int) { return false; }), chk(i2.empty() && p2.empty(), "nothing is left");
    // trees go off where they bring less than plain steps, and come back when they pay
    TreeRule rule;
    auto phase = [&](float tokens, int steps) {
        int on = 0;
        for (int i = 0; i < steps; i++) if (rule.choose()) on++, rule.took((int) tokens + (std::uniform_real_distribution<float>()(rnd) < tokens - (float) (int) tokens), 25.f, 1 / 17.f);
        return (double) on / steps;
    };
    const double a = phase(3.5f, 2000), b = phase(1.1f, 4000), c = phase(3.5f, 4000);
    std::printf("steps with trees: %.0f %% where they pay, %.0f %% where they do not, %.0f %% where they do again\n", a * 100, b * 100, c * 100);
    chk(a > .98, "trees where they pay"), chk(b < .2, "none where they do not"), chk(c > .8, "trees again");
    // a chat that ends alone gives less a step than four: those that come next still get their trees
    {
        TreeRule r;
        for (int i = 0; i < 300; i++) r.choose(), r.took(4, 24, 1 / 15.f);
        bool all = true;
        for (int i = 0; i < 40; i++) all = r.choose() && all, r.took(16, 30, 4 / 17.f);
        chk(all, "four chats after one");
    }
    // trees or lines: a wrong start corrects itself, a right one stays, and a text that gets three times as easy or hard does not turn it
    for (int start : {2, 4}) for (double real : {.85, 1., 1.2}) {
        WayRule w;
        std::mt19937 q(7);
        int trees = 0, turns = 0, last = -1;
        double hard = 1, gave = 0;
        for (int i = 0; i < 20000; i++) {
            auto& c = w.at(start, 1000);
            if (i % 400 == 0) hard = std::uniform_real_distribution<double>(.6, 2)(q);
            const bool t = w.choose(c);
            const double toks = 1 + std::geometric_distribution<int>(1 / (1 + 3 * hard))(q);
            WayRule::saw(c, t, (float) (toks * (t ? real : 1) / 25), (float) ((1 + 3 * hard) / 25));
            turns += last >= 0 && c.trees != (last == 1), last = c.trees, trees += t, gave += t ? real : 1;
        }
        std::printf("trees worth %.2f, %d chats: trees in %.0f %% of the steps, turned %d times, %.1f %% of the better way\n", real, start, trees / 200., turns, gave / 200 / std::max(1., real));
        chk(gave / 20000 > .97 * std::max(1., real), "the better way");
    }
    // the table of step times
    StepTime st;
    chk(std::fabs(st.of(16, 1) - 22.5f) < .15f && st.of(17, 1) > st.of(16, 1) + 2 && st.of(5, 0) > 16.3f && st.of(5, 0) < 17.5f, "step times by rows");
    st.behind = 65000;
    chk(st.of(16, 0) > 19.2f && st.of(16, 0) < 21.4f, "step times by context");
    chk(!st.load("/nonexistent"), "no table");
    std::printf("muse_tree_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
