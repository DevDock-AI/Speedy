// Speedy. Which experts of a DeepSeek layer sit in graphics memory while an answer is written (ds4_model.cu moves them; DS4_TIER=0: the older rule).
// Header only, no GPU code (tests/dsv41/tier_rule_test.cpp).
//
// Counts of the picks the written tokens made, older ones worth less (x kTierDecay a token), over a standing share for the experts
// that earlier answers used most.  A prompt's picks do not count: a long prompt has thousands of picks an expert, and the experts
// that read a text are not the ones that write the answer.  Replayed on recorded answers (20 GB + 10 GB, 10% of the experts in
// graphics memory): 60% of the picks served there, against 42% with the counts that took prompts in and 47% with a fixed set.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace speedy::ds4 {

constexpr float kTierDecay = 0.99f;      // a token
constexpr float kTierStanding = 20.0f;   // the standing share: this many tokens' picks, spread as the earlier answers' were
constexpr float kTierGain = 3.0f;        // an expert comes in when its count passes the coldest one's by this (a move costs RAM reads and writes too)
constexpr int kTierInflight = 16;        // moves under way at once
constexpr int kTierThreads = 3;          // threads that copy them

// On unless DS4_TIER=0: it writes 20-28% faster (2K to 58K prompts, 20 GB + 10 GB); its loss on 20 texts was 0.003 (standard error
// 0.003) higher, on three earlier ones 0.008.  On brings the drafter to the largest of unequal cards too (ds4_cut_rule.hpp); off
// leaves both as they were.
constexpr bool kTierDefault = true;
// want: DS4_TIER as 0 / 1, -1 when not set.  The RAM tier has its own moves and keeps the older rule
inline bool tier_default(int want, bool ram_tier, bool defaults_026) { return !ram_tier && (want == 1 || (want < 0 && kTierDefault && !defaults_026)); }

struct TierCounts {
    std::vector<float> now, standing;

    // written: the picks of earlier answers (may be all zero: then no expert has a standing share); k: picks a token
    void init(const uint32_t* written, int n, int k) {
        double sum = 0;
        for (int e = 0; e < n; ++e) sum += written[e];
        standing.assign((size_t) n, 0.0f);
        if (sum > 0)
            for (int e = 0; e < n; ++e) standing[(size_t) e] = (float) (written[e] / sum * kTierStanding * k);
        now = standing;
    }
    void age(int tokens) {
        const float d = std::pow(kTierDecay, (float) tokens);
        for (size_t e = 0; e < now.size(); ++e) now[e] = standing[e] + (now[e] - standing[e]) * d;
    }
    void use(int e) { now[(size_t) e] += 1.0f; }
    // the move worth most among `missed` (picked, not in graphics memory): its gain (0: none), the expert in and the one out
    float best(const std::vector<int>& slot, const std::vector<int>& missed, int& in, int& out) const {
        in = out = -1;
        for (int e : missed)
            if (slot[(size_t) e] < 0 && (in < 0 || now[(size_t) e] > now[(size_t) in])) in = e;
        if (in < 0) return 0.0f;
        for (size_t e = 0; e < slot.size(); ++e)
            if (slot[e] >= 0 && (out < 0 || now[e] < now[(size_t) out])) out = (int) e;
        if (out < 0) return 0.0f;
        const float g = now[(size_t) in] - now[(size_t) out];
        return g > kTierGain ? g : 0.0f;
    }
};

}  // namespace speedy::ds4
