// The choice of the number of drafts (draft_rule.h) against every fixed choice, on made-up replies whose drafts are right with a given chance. No cards.
#include <cstdio>
#include <random>

#include "drafting.h"
#include "muse_fake_cards.h"

using namespace muse;
static int bad = 0, seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what); }
static std::mt19937 rng(11);
static float u() { return std::uniform_real_distribution<float>()(rng); }

// tokens per second of all seats; p: chance of each further draft; even: the same at every place, else every step has its own around p (as real texts: easy places have many right ones in a row); fixed < 0: the rule chooses; slow: the cards need so many times the estimate
static double run(const std::vector<float>& p, int fixed, float slow, float slow_draft, int steps, bool even, double* with = nullptr) {
    StepTime t, table;
    auto real = [&](int rows, int drafts) { const float a = table.table(rows, false); return a * slow + (drafts ? (table.table(rows, true) - a) * slow_draft : 0.f); };
    std::vector<DraftSeat> s(p.size());
    std::vector<const DraftSeat*> q;
    for (auto& x : s) q.push_back(&x);
    double tok = 0, ms = 0, on = 0;
    for (int i = 0; i < steps; i++) {
        const auto d = fixed < 0 ? choose_drafts(q, std::vector<int>(p.size(), 15), t, 32) : std::vector<int>(p.size(), fixed);
        int sum = 0;
        for (size_t k = 0; k < p.size(); k++) {
            int ok = 0;
            float one = p[k];
            if (!even) { const float a = std::gamma_distribution<float>(2 * p[k])(rng), b = std::gamma_distribution<float>(2 * (1 - p[k]))(rng); one = a / std::max(a + b, 1e-9f); }
            while (ok < d[k] && u() < one) ok++;
            s[k].saw(d[k], ok), sum += d[k], tok += ok + 1, on += d[k] > 0;
        }
        const int rows = (int) p.size() + sum;
        chk(rows <= 32, "rows of a step");
        const float took = real(rows, sum) * (0.95f + 0.1f * u()) * (u() < 0.002f ? 10.f : 1.f);
        t.took(rows, sum, took), ms += took;
    }
    if (with) *with = on / steps / (double) p.size();
    return tok / ms * 1e3;
}
// The server's loop (muse_serve/engine_api.cpp, steps()): chats end, others begin, one alone and then many. No chat may be left without drafts for more than a few steps while drafts pay
struct NoCards : FakeCards<Engine> {
    NoCards() : FakeCards<Engine>(1, 1) {}
    int pool_pages() const override { return 1; }
    void sampling(int, const Sampling&) override {}
    void read(int, const int*, int, const uint16_t*) override {}
    void step(const std::vector<Job>&, std::vector<Out>&) override {}
    bool logits(int, int, float*) override { return true; }
    bool broken() const override { return false; }
    long long free_bytes(int) const override { return 0; }
};
static void chats_come_and_go(int mode) {
    NoCards e;
    Drafting rule;
    rule.mode = mode;
    StepTime real;
    int longest = 0, steps = 0;
    for (int n : {1, 4, 1, 8, 2, 6, 1, 3, 1, 4}) {
        std::vector<Hand> hand((size_t) n);
        std::vector<int> none((size_t) n, 0), had((size_t) n, 0);
        for (int i = 0; i < 150; i++, steps++) {
            std::vector<Hand*> h;
            for (auto& x : hand) h.push_back(&x);
            const auto next = rule.plan(e, h, std::vector<int>((size_t) n, MAX_DRAFTS), 1000, std::vector<char>((size_t) n));
            int d = 0, toks = 0;
            bool tree = false, pass = false;
            for (int k = 0; k < n; k++) {
                Hand& x = hand[(size_t) k];
                const int have = (int) x.drafts.size();
                Out o;
                int ok = 0;
                while (ok < have && u() < .75f) ok++;
                o.toks.assign((size_t) ok + 1, 7), toks += ok + 1, d += have, tree = tree || !x.parent.empty(), pass = pass || next[(size_t) k] > 0;
                for (int q = 0; q < next[(size_t) k] && (n + n * q) < MAX_ROWS; q++) { o.drafts.push_back(7), o.hope += .7f; if (rule.trees) o.parent.push_back(q), o.plain.push_back(7); }
                x.saw(o);
                none[(size_t) k] = next[(size_t) k] ? 0 : none[(size_t) k] + 1, longest = std::max(longest, none[(size_t) k]);
            }
            rule.took(n, d, pass, tree, toks, real.table(n + d, pass));
        }
    }
    printf("chats come and go, %s: at most %d of %d steps in a row without drafts\n", mode ? "trees or lines" : "lines", longest, steps);
    chk(longest <= 4, "drafts for chats that come after others");
}
int main() {
    for (int m : {NO_TREES, TREES}) chats_come_and_go(m);
    struct { std::vector<float> p; float slow, slow_draft; const char* name; } c[] = {
        {{.75f}, 1, 1, "one chat, text"}, {{.92f}, 1, 1, "one chat, code"}, {{.05f}, 1, 1, "one chat, nothing is right"}, {{.6f}, 1.5f, 3, "one chat, a slow drafter"}, {{.75f, .75f, .75f, .75f}, 1, 1, "four chats"},
        {{.95f, .9f, .3f, .05f}, 1, 1, "four chats, all different"}, {{.03f, .02f, .05f, .01f}, 1, 1, "four chats, nothing is right"}, {{.9f, .9f, .9f, .9f, .9f, .9f, .9f, .9f}, 1, 1, "eight chats"}};
    for (bool even : {false, true}) for (auto& x : c) {
        double best = 0, on = 0;
        int bl = 0;
        for (int l : {0, 1, 2, 3, 5, 7, 11, 15}) if ((int) x.p.size() * (l + 1) <= 32) if (const double r = run(x.p, l, x.slow, x.slow_draft, 20000, even); r > best) best = r, bl = l;
        const double r = run(x.p, -1, x.slow, x.slow_draft, 20000, even, &on);
        printf("%s %-32s rule %.0f tokens/s, best fixed number (%d) %.0f, steps with drafts %.0f %%\n", even ? "even  " : "uneven", x.name, r, bl, best, on * 100);
        chk(r >= best * (even ? 0.95 : 0.97), x.name);      // (the rule knows that what follows right drafts is easier: in an even text, which is none we have seen, that costs a little)
        if (bl == 0) chk(on < 0.05, "off when they do not pay");
    }
    // caps, and no seats
    DraftSeat a;
    chk(choose_drafts({}, {}, StepTime{}, 32).empty() && choose_drafts({&a}, {0}, StepTime{}, 32)[0] == 0 && choose_drafts({&a}, {2}, StepTime{}, 32)[0] <= 2, "caps");
    printf("muse_draft_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
