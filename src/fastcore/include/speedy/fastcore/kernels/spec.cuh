#pragma once
#include "speedy/fastcore/common.h"

// Device-side speculative decoding bookkeeping (MTP drafts). Every GPU runs the same kernels
// on identical inputs, so all GPUs agree on acceptance without host round trips.
struct SpecState {
    int* tokens = nullptr;    // [k+1] main-model input: last token + k drafts (== CardCore::tokens_)
    int* pos = nullptr;       // main-model position of tokens[0]
    int* out = nullptr;       // [k+1] main-model argmax per input row
    int* emit = nullptr;      // [1 + k+1]: count, tokens   (read by the host)
    int* acc = nullptr;       // accepted draft count a
    int* mtp_tok = nullptr;   // [k+1] MTP input tokens
    int* mtp_pos = nullptr;   // MTP position of mtp_tok[0]
    int* mtp_out = nullptr;   // [k+1] MTP argmax per row
    int* hrow = nullptr;      // row of the hidden-state source the next MTP pass starts from
    int* drafts = nullptr;    // [k]
    int eos0 = -1, eos1 = -1; // end-of-turn ids: acceptance stops after one
};


// tokens = [out[a], drafts...], pos += a + 1
void spec_finish(const SpecState& s, int k, cudaStream_t st);


