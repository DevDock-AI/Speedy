// Trees of drafts: a seat's next step checks several ways the text may go on, not one. No CUDA: tests/fastcore/muse_tree_test.cpp.
// The idea, and what makes one such tree (the way with the best chance grows next), follow Sneo (MIT, Copyright (c) 2026 Oscar Santana, NOTICE); its rule of acceptance is not used:
// here a token is what pick.h draws, from the row's logits, the seed and the position alone. A tree only guesses that token, so it changes no text, like the drafts in a line.
// What is known before the check: the drafter's values of 16 candidates after each token, and the very noise that the rule will add at that position. A candidate's chance to be the token is
// therefore taken from both, not from the value alone.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "draft_rule.h"
#include "pick.h"

namespace muse {
// How likely each of the drafter's 16 candidates is the token: weights of its log probability among them and of its noise, and the chance that the token is none of them. They depend on the depth and on
// how undecided the drafter is (entropy). Fitted on the CPU to 5,704 places of 12 chats with thinking at temperature 1.0 (log loss of left-out chats 0.77; value and noise alike with weight 1.5: 1.05)
struct Odds {
    float value, noise, outside;
    Odds(int depth, float entropy) {
        const float d = (float) depth / 8;
        value = .765f - .108f * d + .149f * entropy, noise = std::max(.568f - .3f * d + .129f * entropy, .1f), outside = 1 / (1 + std::exp(3.667f - .619f * d - 1.577f * entropy));
    }
};
struct TreeNode { int id = 0, parent = 0; float p = 0; bool line = false; };       // parent: 0 = the seat's token, i + 1 = node i. p: chance that the text goes through it. line: a plain line of drafts has it too

// what the drafter says about one seat's next places
struct TreeSeat {
    struct Place { std::array<Cand, DTOP> c; int n = 0; std::vector<float> suc; };
    int pos = 0, tok = 0;                      // of the last token of the text
    const Sampling* s = nullptr;
    float trust = 1;                           // right ones per hoped one so far
    std::vector<Place> at;                     // by depth, the first draft's is 0
    std::vector<const float*> g;               // the selector's 256 numbers of each place
    const Repeat* rep = nullptr;               // the chat's text up to tok: what follows the same text there is a further candidate, also behind the drafter's places
    int deep = MAX_DRAFTS;                     // longest way
    std::vector<TreeNode> nodes;               // the result, every node behind the one it follows
    void place(std::vector<Cand>& c, const float* sel) {
        Place p;
        p.n = (int) std::min<size_t>(c.size(), DTOP);
        std::partial_sort(c.begin(), c.begin() + p.n, c.end(), cand_less), std::copy(c.begin(), c.begin() + p.n, p.c.begin());
        at.push_back(std::move(p)), g.push_back(sel);
    }
};
// Grows the trees of all seats together, always where the chance is best, up to `most` rows (a row of every seat counts); of all sizes on that way it takes the one that gives the most tokens per
// millisecond. ms: of a step by its rows. Returns the tokens hoped for, a seat's own token counted
inline float grow_trees(const Selector& k, std::vector<TreeSeat>& seats, int most, const std::array<float, MAX_ROWS + 1>& ms) {
    constexpr float LEAST = 1e-3f;
    struct Open { float p; int seat, parent, id, depth; bool line; };
    std::vector<Open> open;
    auto less = [](const Open& a, const Open& b) { return a.p < b.p; };
    std::vector<int> order;                    // seats in the order of their nodes
    const int own = (int) seats.size();
    int rows = own, take = own;
    float hope = (float) own, got = hope;
    auto worth = [&](float p) { return p > LEAST; };
    auto expand = [&](int s, int node, int prev, float p, int depth, bool line) {
        TreeSeat& t = seats[(size_t) s];
        if (depth >= t.deep || !worth(p)) return;
        Repeat::Vote said;
        if (t.rep) {
            int way[MAX_ROWS], n = depth;
            for (int k = node; k; k = t.nodes[(size_t) k - 1].parent) way[--n] = t.nodes[(size_t) k - 1].id;
            said = t.rep->ask(way, depth);
        }
        const float again = t.rep ? t.rep->chance(said) : 0.f;
        if (depth >= (int) t.at.size()) {
            if (worth(p * again)) open.push_back({p * again, s, node, said.id, depth, false}), std::push_heap(open.begin(), open.end(), less);
            return;
        }
        TreeSeat::Place& a = t.at[(size_t) depth];
        if (a.suc.empty()) { a.suc.resize((size_t) a.n * DRANK); for (int j = 0; j < a.n; j++) for (int i = 0; i < DRANK; i++) a.suc[(size_t) (j * DRANK + i)] = from_bf16(k.suc[(size_t) a.c[(size_t) j].id * DRANK + (size_t) i]) * t.g[(size_t) depth][i]; }
        float w[DRANK], v[DTOP], g[DTOP], high = -1e30f, top = -1e30f, sum = 0, entropy = 0;
        for (int i = 0; i < DRANK; i++) w[i] = from_bf16(k.pre[(size_t) prev * DRANK + (size_t) i]);
        const auto key = m5::noise_key(t.s->seed, t.pos + depth + 1);
        int best = 0;
        for (int j = 0; j < a.n; j++) {
            float x[8] = {};
            const float* u = &a.suc[(size_t) (j * DRANK)];
            for (int i = 0; i < DRANK; i += 8) for (int l = 0; l < 8; l++) x[l] += w[i + l] * u[i + l];
            v[j] = a.c[(size_t) j].z + ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
            g[j] = t.s->temp > 0 ? m5::gumbel(key, (unsigned) a.c[(size_t) j].id) : 0.f;
            if (t.s->temp > 0) v[j] /= t.s->temp;
            if (v[j] + g[j] > top) top = v[j] + g[j], best = j;
            high = std::max(high, v[j]);
        }
        for (int j = 0; j < a.n; j++) sum += std::exp(v[j] - high);
        for (int j = 0; j < a.n; j++) v[j] -= high + std::log(sum), entropy -= std::exp(v[j]) * v[j];
        const Odds odds(depth, entropy);
        top = -1e30f, sum = 0;
        for (int j = 0; j < a.n; j++) v[j] = odds.value * v[j] + odds.noise * g[j], top = std::max(top, v[j]);
        for (int j = 0; j < a.n; j++) sum += v[j] = std::exp(v[j] - top);
        float has = 0;                         // what the drafter gives the token that the chat's text says
        for (int j = 0; j < a.n; j++) { v[j] *= (1 - odds.outside) / sum; if (a.c[(size_t) j].id == said.id) has = v[j]; }
        const float more = std::max(again, has), rest = has < 1 ? (1 - more) / (1 - has) : 1.f;
        if (again > has && !std::any_of(a.c.begin(), a.c.begin() + a.n, [&](const Cand& c) { return c.id == said.id; }) && worth(p * more)) open.push_back({p * more, s, node, said.id, depth, false}), std::push_heap(open.begin(), open.end(), less);
        for (int j = 0; j < a.n; j++) if (const float q = p * (a.c[(size_t) j].id == said.id ? more : v[j] * rest); worth(q)) open.push_back({q, s, node, a.c[(size_t) j].id, depth, line && j == best}), std::push_heap(open.begin(), open.end(), less);
    };
    for (int s = 0; s < (int) seats.size(); s++) seats[(size_t) s].nodes.clear(), expand(s, 0, seats[(size_t) s].tok, seats[(size_t) s].trust, 0, true);
    while (rows < most && !open.empty()) {
        std::pop_heap(open.begin(), open.end(), less);
        const Open o = open.back();
        open.pop_back();
        TreeSeat& t = seats[(size_t) o.seat];
        t.nodes.push_back({o.id, o.parent, o.p, o.line}), order.push_back(o.seat), rows++, hope += o.p;
        if (hope * ms[(size_t) take] > got * ms[(size_t) rows]) take = rows, got = hope;
        expand(o.seat, (int) t.nodes.size(), o.id, o.p, o.depth + 1, o.line);
    }
    while ((int) order.size() > take - own) seats[(size_t) order.back()].nodes.pop_back(), order.pop_back();
    return got;
}
// The chat says again what it has said: is it better to check only that and not to ask the drafter? Learned from such steps of all chats: tokens per millisecond of both ways, the better one is taken
// and now and then the other
struct RepeatRule {
    static constexpr int SURE = 8;             // tokens of the same text before it
    float pace[2] = {0, 0};                    // with the drafter, without; 0: not known yet
    int n = 0, last = -1;                      // last: how the step that comes was made, -1: not such a step
    // got: tokens hoped for without the drafter, with these rows
    bool without(float got, int rows, const Pace& p) {
        bool w = pace[1] == 0 ? got / p.without[(size_t) rows] > (got + 2) / p.with[(size_t) std::max(rows, 16)] : pace[0] == 0 ? false : pace[1] > pace[0];
        if (++n % 16 == 0 && got > 4) w = !w;
        return last = w, w;
    }
    // the tokens of the step after it; rows: of that step
    void saw(int toks, int rows, const Pace& p) {
        if (last < 0) return;
        float& a = pace[last];
        const float v = (float) toks / (last ? p.without : p.with)[(size_t) rows];
        a += (v - a) / (a > 0 ? 16.f : 1.f), last = -1;
    }
};
// Takes away what may not be read into the chat: nodes that `no` names or that are deeper than `deep`, and all behind them
template <class F> void prune(std::vector<int>& id, std::vector<int>& parent, int deep, const F& no) {
    std::vector<int> to(id.size() + 1, -1), depth(id.size() + 1, 0);
    size_t n = 0;
    to[0] = 0;
    for (size_t i = 0; i < id.size(); i++) {
        const size_t b = (size_t) parent[i];
        depth[i + 1] = depth[b] + 1;
        if (to[b] < 0 || depth[i + 1] > deep || no(id[i])) continue;
        id[n] = id[i], parent[n] = to[b], to[i + 1] = (int) ++n;
    }
    id.resize(n), parent.resize(n);
}
inline int depth_of(const std::vector<int>& parent) { std::vector<int> d(parent.size() + 1, 0); int m = 0; for (size_t i = 0; i < parent.size(); i++) m = std::max(m, d[i + 1] = d[(size_t) parent[i]] + 1); return m; }
}  // namespace muse
