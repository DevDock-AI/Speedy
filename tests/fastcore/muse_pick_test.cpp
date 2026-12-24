// The token of a row from the cards' lists and from all values of the head (pick.h): the same one, the right kept set, the right frequencies; drafts of the selector. No cards.
#include <cstdio>
#include <map>
#include <random>

#include "pick.h"
using namespace muse;
static int bad = 0, seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) std::printf("FAILED %s\n", what); }
int main() {
    std::mt19937 g(5);
    std::normal_distribution<float> n;
    std::vector<float> z((size_t) VOCAB);
    for (int t = 0; t < 60; t++) {
        for (float& v : z) v = n(g) * 6;
        for (int i = 0; i < 12; i++) z[g() % VOCAB] = 30 + n(g) * 8;
        std::vector<Cand> top;
        std::vector<float> s(z);
        std::nth_element(s.begin(), s.begin() + 90, s.end(), std::greater<float>());
        for (int i = 0; i < VOCAB; i++) if (z[(size_t) i] >= s[90]) top.push_back({i, z[(size_t) i]});
        std::shuffle(top.begin(), top.end(), g);
        for (int pos = 0; pos < 8; pos++) for (int k = 0; k < 5; k++) {
            Sampling p;
            p.temp = k == 0 ? 0.f : k == 1 ? .7f : 1.f, p.top_k = k == 4 ? 20 : 64, p.top_p = k == 2 ? 1.f : .95f, p.min_p = k == 3 ? .05f : 0.f, p.seed = 9 + (unsigned) t;
            chk(!needs_all(p, false), "the lists are enough");
            std::vector<Cand> c = top;
            chk(pick(p, pos, c) == pick_all(p, pos, z.data(), nullptr), "lists = all values");
        }
    }
    // frequencies: top-p 0.9 over four tokens
    std::fill(z.begin(), z.end(), -200.f);
    const int id[] = {5, 99, 70000, 200000};
    const float want[] = {1.5f, 1.f, .5f, -2.f};         // logits
    for (int i = 0; i < 4; i++) z[(size_t) id[i]] = std::atanh(want[i] / 20) * 20 / 0.19611613513818404f;
    Sampling p;
    p.temp = 1, p.top_k = 64, p.top_p = .95f, p.seed = 3;
    std::map<int, int> c;
    const int N = 40000;
    for (int i = 0; i < N; i++) { std::vector<Cand> v; for (int k : id) v.push_back({k, z[(size_t) k]}); c[pick(p, i, v)]++; }
    double sum = 0, chi = 0;
    for (int i = 0; i < 3; i++) sum += std::exp(want[i]);
    for (int i = 0; i < 3; i++) { const double e = N * std::exp(want[i]) / sum; chi += (c[id[i]] - e) * (c[id[i]] - e) / e; }
    chk(c.count(id[3]) == 0 && chi < 13.8, "frequencies of the kept tokens");
    // masks, bias, penalties
    std::vector<unsigned> m((size_t) (VOCAB + 31) / 32, 0u);
    m[70000 / 32] |= 1u << 70000 % 32;
    chk(needs_all(p, true) && pick_all(p, 1, z.data(), m.data()) == 70000, "one token allowed");
    Sampling b;
    b.bias[200000] = 50;
    chk(needs_all(b, false) && pick_all(b, 1, z.data(), nullptr) == 200000, "bias");
    b.bias.clear(), b.presence = .3f, b.frequency = .3f, b.seen[5] = 1;
    chk(needs_all(b, false) && pick_all(b, 1, z.data(), nullptr) == 99, "penalties");
    // the selector: without it the best value, with it the one it asks for
    std::vector<uint16_t> pre((size_t) VOCAB * DRANK, 0), suc(pre);
    std::vector<float> h((size_t) DRANK, 1.f);
    std::vector<Cand> d{{7, 3.f}, {8, 2.f}, {9, 1.f}};
    chk(draft({pre.data(), suc.data()}, Sampling{}, 1, 4, d, h.data()) == 7, "a draft without the selector");
    pre[4 * DRANK + 3] = to_bf16(2.f), suc[9 * DRANK + 3] = to_bf16(1.5f);
    chk(draft({pre.data(), suc.data()}, Sampling{}, 1, 4, d, h.data()) == 9, "a draft with the selector");
    std::printf("muse_pick_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
