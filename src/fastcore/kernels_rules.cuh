#pragma once
// src/fastcore/kernels_rules.cuh - the kernels of logit_rules.cuh, apart so that tests/fastcore/logit_rules_test.cu runs them alone
__device__ __forceinline__ const LogitRule* rule_row(const LogitRule* rules, RuleRows w, int row, int& at) {
    const LogitRule* r = rules + (w.slot ? w.slot[row] : *w.cur);
    at = (w.pos ? w.pos[w.slot ? row : 0] : r->head_pos) + (w.slot ? 0 : row);
    return r;
}
// verify rows: their input tokens go to their positions in their seat's ring
__global__ void k_rule_push(LogitRule* __restrict__ rules, const int* __restrict__ tok, RuleRows w, int m) {
    const int i = threadIdx.x;
    if (i >= m) return;
    int at;
    const LogitRule* r = rule_row(rules, w, i, at);
    if (r->on) const_cast<LogitRule*>(r)->ring[at & (kRuleRing - 1)] = tok[i];
}

// logits [m][n] (row j of a card = token map[j]; inv: token -> j or -1).  One block per row
__global__ void k_rule_screen(float* __restrict__ logits, int n, const LogitRule* __restrict__ rules, const int* __restrict__ inv,
                              const int* __restrict__ map, RuleRows w) {
    int at;
    const LogitRule* r = rule_row(rules, w, blockIdx.x, at);
    if (!r->on) return;
    float* l = logits + (size_t)blockIdx.x * n;
    if (const float* bias = r->bias) {
        for (int j = threadIdx.x; j < n; j += blockDim.x) l[j] += bias[map[j]];
        __syncthreads();
    }
    if (!rule_penalises(r->last_n, r->repeat, r->freq, r->present)) return;
    const int a = rule_first(r->from, r->last_n, at);
    for (int q = a + threadIdx.x; q <= at; q += blockDim.x) {
        const int t = r->ring[q & (kRuleRing - 1)];
        const int j = t >= 0 && t < VOCAB ? inv[t] : -1;
        if (j < 0) continue;
        bool first = true;   // the window's first cell with this token does the work, once
        for (int b = a; b < q && first; b++) first = r->ring[b & (kRuleRing - 1)] != t;
        if (!first) continue;
        int c = 1;
        for (int b = q + 1; b <= at; b++) c += r->ring[b & (kRuleRing - 1)] == t;
        l[j] = rule_penalty(l[j], c, r->repeat, r->freq, r->present);
    }
}

// a shared step looks at R candidates in every row; a row without rules keeps its best `keep`, the ones it has in a step
// where nobody has rules (cand is sorted, best first)
__global__ void k_rule_trim(int* __restrict__ cand, int R, int keep, const LogitRule* __restrict__ rules, RuleRows w) {
    int at;
    const int k = threadIdx.x;
    if (k >= keep && k < R && !rule_row(rules, w, blockIdx.x, at)->on) cand[blockIdx.x * R + k] = -1;
}

// the same as the screen on the candidates' exact values: ex / cand [m][R], cand = local rows (-1: none)
__global__ void k_rule_exact(float* __restrict__ ex, const int* __restrict__ cand, int R, const LogitRule* __restrict__ rules,
                             const int* __restrict__ map, RuleRows w) {
    int at;
    const LogitRule* r = rule_row(rules, w, blockIdx.x, at);
    const int k = threadIdx.x, j = r->on && k < R ? cand[blockIdx.x * R + k] : -1;
    if (j < 0) return;
    const int t = map[j];
    float v = ex[blockIdx.x * R + k];
    if (r->bias) v += r->bias[t];
    if (rule_penalises(r->last_n, r->repeat, r->freq, r->present)) {
        int c = 0;
        for (int b = rule_first(r->from, r->last_n, at); b <= at; b++) c += r->ring[b & (kRuleRing - 1)] == t;
        v = rule_penalty(v, c, r->repeat, r->freq, r->present);
    }
    ex[blockIdx.x * R + k] = v;
}
