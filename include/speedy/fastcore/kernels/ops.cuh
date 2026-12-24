#pragma once
// Declarations shared by the units: flags between cards, the recurrence's shape and its prompt pass, the last argmax.
// Positions are passed as device pointers, so a recorded graph can be replayed.
#include "speedy/fastcore/common.h"
#include <cfloat>

#ifdef __CUDACC__
// flags between cards: everything written before the store is visible to the card that reads the flag
__device__ __forceinline__ void fc_st_release_sys(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned fc_ld_acquire_sys(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
#endif

struct DeltaShape {
    int nk, nv;     // local key / value heads
    int v2k[64];    // local v head -> local k head
    int ab_pad;     // ab rows: [b: nv .. pad][a: nv .. pad]
    int ab_splits;  // ab holds this many split-K partial slices of [m][2*ab_pad]
    int ab_rows;    // row capacity of each slice
    int lazy_t;     // deferred commit: write the state once this many rows are pending (<= 1: always)
};

// in_proj rows + conv / gate inputs for the chunk prep that computes the front end itself
struct DnConvIn {
    const float* proj = nullptr;
    int ld = 0;
    const bf16* w = nullptr;
    const bf16* hist = nullptr;
    const int* pos = nullptr;
    const float* ab = nullptr;
    const float* A = nullptr;
    const float* dt_bias = nullptr;
    // [q4dnf] fp32 conv history [3][ch] plus *pn pending raw rows pend [n][ch] of a previous forward (the Flash /
    // Qwen4 engine, k_dn_conv_par's inputs): prep variant whose q / k norms keep k_dn_qk's block_sum order (bitwise)
    const float* hist32 = nullptr;
    const float* pend = nullptr;
    const int* pn = nullptr;
    // prep variant with hist32 (the caller's FC_DNF_PREP2): 3 = 2-block prep with K2 / V2 on chip, 1 = 2-block
    // prep parking K2 / V2 in the output slots, 0 = the 1-block F32 prep (review2 M2: the caller picks the default)
    int prep2 = 0;
    // scan auto-pick (review2 M3): true = 64-column scan when the 32-column grid needs a second wave (the
    // Qwen4 caller); false = the old default (32-column scan with prefetch) unless FC_DN_SCAN2 forces one
    bool scan_auto = false;
};
void dn_chunk_init();
// load time: the chunk scratch for nv value heads and chunks of up to m_max rows, reserved per device (see fc_ws_alloc)
void dn_chunk_reserve(int nv, int m_max);
void dn_core_chunked(const float* conv_out, int ch, const DeltaShape& s, const float* qk,
                     const float* gb, float* S, size_t slot_floats, const int* cur, int m,
                     float* o, cudaStream_t st, int slot_off, bool h16 = false, const struct DnConvIn* ci = nullptr);

// Per token: (max logit, global index) over this GPU's vocab slice.
// map (optional): local row -> token id (pruned draft vocabulary); otherwise id = row + off
void argmax_local(const float* logits, int v, int m, int vocab_off, float* out_pairs,
                  cudaStream_t st, const int* map = nullptr);
// Reduce gathered pairs [ngpu][m][2] -> tokens[m]
void argmax_final(const float* pairs, int ngpu, int m, int* tokens, cudaStream_t st);
