// The token of a row and the drafts of a seat, on the host. No CUDA: tests/fastcore/muse_pick_test.cpp.
// Rule (the same as ../mistral5/sample_rule.h): the best of logit / temperature + noise(seed, position, token) over the kept set, which is an exact draw from the softmax over it. The kept set: the top_k
// best, of those the fewest that reach top_p, of those what is at least min_p of the best. It depends on the row's logits, the seed and the position alone: drafts change no text.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "../mistral5/sample_rule.h"
#include "arith.h"
#include "engine.h"

namespace muse {
struct Cand { int id; float z; };              // token and value of the head, before the cap
inline bool cand_less(const Cand& a, const Cand& b) { return a.z > b.z || (a.z == b.z && a.id < b.id); }
constexpr int TOPK = 64;                       // what the cards bring of a row; more needs all of its logits
inline bool needs_all(const Sampling& s, bool mask) { return mask || !s.bias.empty() || ((s.presence != 0 || s.frequency != 0) && !s.seen.empty()) || (s.temp > 0 && (s.top_k <= 0 || s.top_k > TOPK)); }
// c: candidates with logits (capped, bias and penalties in them), the best first; pos: of the token that is drawn
inline int draw(const Sampling& s, int pos, const std::vector<Cand>& c) {
    if (c.empty()) return 0;
    if (s.temp <= 0) return c[0].id;
    size_t n = s.top_k > 0 ? std::min(c.size(), (size_t) s.top_k) : c.size();
    const float t = s.temp;
    if (s.top_p < 1) {
        double sum = 0, before = 0;
        for (size_t i = 0; i < n; i++) sum += std::exp((double) (c[i].z / t) - (double) (c[0].z / t));
        size_t k = 0;
        while (k < n && (k == 0 || before / sum < (double) s.top_p)) before += std::exp((double) (c[k].z / t) - (double) (c[0].z / t)), k++;
        n = k;
    }
    if (s.min_p > 0) { const float least = c[0].z / t + std::log(s.min_p); while (n > 1 && c[n - 1].z / t < least) n--; }
    const auto key = m5::noise_key(s.seed, pos);
    int best = -1;
    float top = 0;
    for (size_t i = 0; i < n; i++) if (const float v = c[i].z / t + m5::gumbel(key, (unsigned) c[i].id); best < 0 || v > top || (v == top && c[i].id < best)) top = v, best = c[i].id;
    return best;
}
// from the cards' lists (they hold the best TOPK of the row); needs_all(s) is false
inline int pick(const Sampling& s, int pos, std::vector<Cand>& c) {
    const size_t n = std::min(c.size(), (size_t) (s.temp > 0 ? std::max(s.top_k, 1) : 1));
    std::partial_sort(c.begin(), c.begin() + (std::ptrdiff_t) n, c.end(), cand_less);
    c.resize(n);
    for (Cand& x : c) x.z = soft_cap(x.z);
    return draw(s, pos, c);
}
// from all values of the head
inline int pick_all(const Sampling& s, int pos, const float* z, const unsigned* mask) {
    std::vector<Cand> c;
    c.reserve(VOCAB);
    for (int i = 0; i < VOCAB; i++) if (!mask || mask[i / 32] >> (i % 32) & 1) c.push_back({i, soft_cap(z[i])});
    if (!s.bias.empty()) for (Cand& x : c) if (auto b = s.bias.find(x.id); b != s.bias.end()) x.z += b->second;
    if ((s.presence != 0 || s.frequency != 0) && !s.seen.empty()) for (Cand& x : c) if (auto b = s.seen.find(x.id); b != s.seen.end() && b->second > 0) x.z -= s.presence + s.frequency * (float) b->second;
    const size_t n = std::min(c.size(), s.temp <= 0 ? (size_t) 1 : s.top_k > 0 ? (size_t) s.top_k : c.size());
    std::partial_sort(c.begin(), c.begin() + (std::ptrdiff_t) n, c.end(), cand_less);
    c.resize(n);
    return draw(s, pos, c);
}
// The drafts of a seat, one after the other: each of 16 candidates gets its value plus what the selector says about it after the token before; then the same noise as the rule. pre, suc: bf16 [VOCAB][256]
struct Selector { const uint16_t *pre = nullptr, *suc = nullptr; };
constexpr int DTOP = 16, DRANK = 256;
inline int draft(const Selector& k, const Sampling& s, int pos, int prev, std::vector<Cand>& c, const float* g) {
    const size_t n = std::min<size_t>(c.size(), DTOP);
    std::partial_sort(c.begin(), c.begin() + (std::ptrdiff_t) n, c.end(), cand_less);
    float w[DRANK];
    for (int i = 0; i < DRANK; i++) w[i] = from_bf16(k.pre[(size_t) prev * DRANK + (size_t) i]) * g[i];
    const auto key = m5::noise_key(s.seed, pos);
    int best = 0;
    float top = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < n; j++) {
        const uint16_t* u = k.suc + (size_t) c[j].id * DRANK;
        float v = c[j].z;
        for (int i = 0; i < DRANK; i++) v += w[i] * from_bf16(u[i]);
        if (s.temp > 0) v = v / s.temp + m5::gumbel(key, (unsigned) c[j].id);
        if (v > top) top = v, best = c[j].id;
    }
    return best;
}
}  // namespace muse
