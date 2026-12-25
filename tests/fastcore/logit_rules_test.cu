// fast core: the penalty / bias kernels against a plain host computation.  Needs one card, no model:
//   nvcc -std=c++20 -Isrc/fastcore/include tests/fastcore/logit_rules_test.cu -o logit_rules_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include "speedy/fastcore/logit_rule.h"
namespace speedy::fastcore {
constexpr int VOCAB = 5000;
#include "../../src/fastcore/kernels_rules.cuh"
}
using namespace speedy::fastcore;
static void ck(cudaError_t e) { if (e) { std::printf("FAIL: %s\n", cudaGetErrorString(e)); std::exit(1); } }
template <class T> static T* dev(const std::vector<T>& v) {
    T* p; ck(cudaMalloc(&p, v.size() * sizeof(T))); ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
int main() {
    constexpr int V = VOCAB, N = 2512, R = 64;          // this card holds N of the V tokens, in a mixed order
    std::mt19937 g(3);
    std::normal_distribution<float> nd(0.f, 5.f);
    std::vector<int> perm(V), inv(V, -1);
    for (int i = 0; i < V; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), g);
    std::vector<int> map(perm.begin(), perm.begin() + N);
    for (int j = 0; j < N; ++j) inv[map[j]] = j;
    std::vector<float> bias(V, 0.f);
    for (int i = 0; i < 40; ++i) bias[g() % V] = i % 5 ? nd(g) : -INFINITY;
    LogitRule* dr; ck(cudaMalloc(&dr, sizeof(LogitRule)));
    int* cur = dev(std::vector<int>{0});
    int *dmap = dev(map), *dinv = dev(inv), bad = 0, runs = 0;
    float* db = dev(bias);
    for (const int last_n : {0, 1, 64, 4096})
        for (const int m : {1, 4, 9})
            for (const int verify : {0, 1}) {
                if (!verify && m > 1) continue;
                auto h = std::make_unique<LogitRule>();
                const int pos = 9000 + (int) (g() % 9000), from = pos - 4500;
                h->last_n = last_n; h->from = from; h->head_pos = pos; h->on = 1; h->bias = last_n != 1 ? db : nullptr;
                h->repeat = 1.3f; h->freq = 0.4f; h->present = 0.7f;
                std::map<int, int> at;                     // position -> token
                for (int& t : h->ring) t = (int) (g() % V); // stale cells
                for (int p = pos; p > pos - kRuleWindow && p >= from; --p) h->ring[p & (kRuleRing - 1)] = at[p] = p % 97 == 0 ? (1 << 30) + p : (int) (g() % 300);
                std::vector<int> tok{at[pos]}, ps{pos};
                while ((int) tok.size() < m) { tok.push_back((int) (g() % 300)); at[pos + (int) tok.size() - 1] = tok.back(); }
                std::vector<float> l((size_t) m * N), ex((size_t) m * R);
                std::vector<int> cand((size_t) m * R);
                for (float& x : l) x = nd(g);
                for (int i = 0; i < m * R; ++i) cand[i] = i % 11 == 10 ? -1 : (int) (g() % N), ex[i] = nd(g);
                auto want = [&](float x, int t, int row) {
                    if (h->bias) x += bias[t];
                    int c = 0;
                    for (int p = std::max(from, pos + row + 1 - last_n); last_n && p <= pos + row; ++p) c += at[p] == t;
                    if (c) { x = x <= 0 ? x * 1.3f : x / 1.3f; x -= c * 0.4f + 0.7f; }
                    return x;
                };
                ck(cudaMemcpy(dr, h.get(), sizeof(LogitRule), cudaMemcpyHostToDevice));
                float *dl = dev(l), *de = dev(ex); int *dt = dev(tok), *dp = dev(ps), *dc = dev(cand);
                const RuleRows w1{nullptr, verify ? dp : nullptr, cur};
                if (verify) k_rule_push<<<1, 32>>>(dr, dt, w1, m);
                k_rule_screen<<<m, 256>>>(dl, N, dr, dinv, dmap, w1);
                k_rule_exact<<<m, R>>>(de, dc, R, dr, dmap, w1);
                ck(cudaDeviceSynchronize());
                std::vector<float> a(l.size()), b(ex.size());
                ck(cudaMemcpy(a.data(), dl, a.size() * 4, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(b.data(), de, b.size() * 4, cudaMemcpyDeviceToHost));
                auto off = [](float x, float y) { return !(x == y || std::fabs(x - y) <= 1e-4f * (1.f + std::fabs(y))); };
                int w = 0;
                for (int i = 0; i < m; ++i) {
                    for (int j = 0; j < N; ++j) w += off(a[(size_t) i * N + j], want(l[(size_t) i * N + j], map[j], i));
                    for (int j = 0; j < R; ++j) { const int c = cand[i * R + j]; w += off(b[i * R + j], c < 0 ? ex[i * R + j] : want(ex[i * R + j], map[c], i)); }
                }
                if (w) std::printf("last_n %d, %d rows, verify %d: %d values wrong\n", last_n, m, verify, w);
                bad += w; ++runs;
                for (void* p : {(void*) dl, (void*) de, (void*) dt, (void*) dp, (void*) dc}) ck(cudaFree(p));
            }
    // a shared step: rows of four seats at positions of their own.  Seat 0 bans token T, seat 1 lifts it, seat 2 has a
    // repeat penalty, seat 3 has no rules: its values stay bit for bit the same and it keeps its first 16 candidates
    for (const int heads : {0, 1}) {                    // 1: one row per seat, at its head_pos (prompt ends)
        const int T = map[7];
        std::vector<LogitRule> h(4);
        std::vector<std::vector<int>> text(4, std::vector<int>(24000));
        const int base[4] = {11, 8190, 20000, 5};
        for (int s = 0; s < 4; ++s) {
            for (int& t : text[s]) t = map[g() % 40];
            for (int p = std::max(0, base[s] - kRuleRing + 40); p <= base[s]; ++p) h[s].ring[p & (kRuleRing - 1)] = text[s][p];
            h[s].on = s < 3; h[s].head_pos = base[s];
        }
        h[2].last_n = 64; h[2].repeat = 1.5f; h[2].from = 19990;
        h[3].last_n = 64; h[3].repeat = 9.f;            // left over from an earlier request; on = 0 counts
        std::vector<float> ban(V, 0.f), lift(V, 0.f);
        ban[T] = -INFINITY; lift[T] = 100.f;
        float *d0 = dev(ban), *d1 = dev(lift);
        h[0].bias = d0; h[1].bias = d1; h[3].bias = d1;
        const std::vector<int> slot = heads ? std::vector<int>{2, 3, 0, 1} : std::vector<int>{1, 1, 3, 3, 3, 0, 2, 2, 2, 2};
        const int m = (int) slot.size();
        std::vector<int> pos(m), tok(m), cand((size_t) m * R);
        for (int i = 0; i < m; ++i) {
            pos[i] = base[slot[i]] + (i && !heads && slot[i] == slot[i - 1] ? pos[i - 1] - base[slot[i]] + 1 : 0);
            tok[i] = text[slot[i]][pos[i]];
        }
        std::vector<float> l((size_t) m * N), ex((size_t) m * R);
        for (float& x : l) x = nd(g);
        for (int i = 0; i < m * R; ++i) cand[i] = i % R == 3 ? 7 : (int) (g() % N), ex[i] = nd(g);
        LogitRule* rs = dev(h);
        float *dl = dev(l), *de = dev(ex); int *dt = dev(tok), *dp = dev(pos), *ds = dev(slot), *dc = dev(cand);
        const RuleRows w{ds, heads ? nullptr : dp, cur};
        if (!heads) k_rule_push<<<1, 32>>>(rs, dt, w, m);
        k_rule_screen<<<m, 256>>>(dl, N, rs, dinv, dmap, w);
        k_rule_trim<<<m, R>>>(dc, R, 16, rs, w);
        k_rule_exact<<<m, R>>>(de, dc, R, rs, dmap, w);
        ck(cudaDeviceSynchronize());
        std::vector<float> a(l.size()), b(ex.size()); std::vector<int> c(cand.size());
        ck(cudaMemcpy(a.data(), dl, a.size() * 4, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(b.data(), de, b.size() * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(c.data(), dc, c.size() * 4, cudaMemcpyDeviceToHost));
        int w4 = 0;
        for (int i = 0; i < m; ++i) {
            const int s = slot[i];
            auto want = [&](float x, int t) {
                if (s == 0 && t == T) return -INFINITY;
                if (s == 1 && t == T) return x + 100.f;
                if (s != 2) return x;
                int n = 0;
                for (int p = std::max(19990, pos[i] - 63); p <= pos[i]; ++p) n += text[2][p] == t;
                return !n ? x : x <= 0 ? x * 1.5f : x / 1.5f;
            };
            auto off = [&](float x, float y) { return s == 3 ? std::memcmp(&x, &y, 4) != 0 : !(x == y || std::fabs(x - y) <= 1e-4f * (1.f + std::fabs(y))); };
            for (int j = 0; j < N; ++j) w4 += off(a[(size_t) i * N + j], want(l[(size_t) i * N + j], map[j]));
            for (int j = 0; j < R; ++j) {
                const int k = i * R + j;
                w4 += c[k] != (s == 3 && j >= 16 ? -1 : cand[k]);
                w4 += off(b[k], c[k] < 0 ? ex[k] : want(ex[k], map[cand[k]]));
            }
        }
        if (w4) std::printf("four seats, heads %d: %d values wrong\n", heads, w4);
        bad += w4; ++runs;
    }
    std::printf("logit_rules_test: %d runs, %d wrong values\n", runs, bad);
    return bad != 0;
}
