#pragma once
// fast core: what a request may change on the verify head's logits before the pick: logit_bias, then the repetition,
// frequency and presence penalties over the last last_n tokens.  Same order and rule as src/kernels/cuda/sampler.cu.
// Plain C++ and CUDA; the CPU test is src/core/fastcore_request_test.cpp.
#if defined(__CUDACC__)
#define FC_RULE_HD __host__ __device__ inline
#else
#define FC_RULE_HD inline
#endif

namespace speedy::fastcore {

constexpr int kRuleWindow = 4096;              // the longest window (kPenaltyWindowCap of the other engine part)
constexpr int kRuleRing = 2 * kRuleWindow;     // tokens kept by position; more than a window plus one step's rows

// One per seat and card, in device memory.  Tokens are kept by POSITION: a step that is undone and done again writes the same
// cells again, so nothing has to be taken back, and the rows of rejected drafts are never inside a later window.
struct LogitRule {
    int last_n = 0;       // 0: no penalties
    int from = 0;         // the first position that counts (the last prompt token; 0 with SPEEDY_PENALTY_PROMPT=1)
    int head_pos = 0;     // position of the single row of a head outside a verify step (the prompt's last token)
    int on = 0;           // the seat has rules; 0: the kernels leave its rows alone
    float repeat = 1.f, freq = 0.f, present = 0.f;
    int pad = 0;
    const float* bias = nullptr;   // the seat's table [vocab], by token; null: none
    int ring[kRuleRing];
};

// Whose rules a head's rows follow and where they stand (device pointers).  slot: every row's seat (null: all rows are the
// bound seat's, *cur).  pos: with slot every row's position, else the first row's; null: the seat's head_pos (without
// slot the rows count on from it)
struct RuleRows { const int *slot, *pos, *cur; };

FC_RULE_HD bool rule_penalises(int last_n, float repeat, float freq, float present) {
    return last_n > 0 && (repeat != 1.f || freq != 0.f || present != 0.f);
}
// the window of the row whose input token sits at position pos: positions [rule_first, pos]
FC_RULE_HD int rule_first(int from, int last_n, int pos) {
    const int a = pos + 1 - (last_n < kRuleWindow ? last_n : kRuleWindow);
    return a > from ? a : from;
}
FC_RULE_HD float rule_penalty(float logit, int count, float repeat, float freq, float present) {
    if (count <= 0) return logit;
    if (logit <= 0.f) logit *= repeat;   // (dividing a negative logit would reward the repeat)
    else logit /= repeat;
    return logit - ((float) count * freq + present);
}

}  // namespace speedy::fastcore
