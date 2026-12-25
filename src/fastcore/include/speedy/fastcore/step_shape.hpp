#pragma once
// What one decode step consists of, and the number under which its recorded graph is kept.
namespace speedy::fastcore {

struct StepShape {
    enum Kind { kPlain, kDraft, kSpeculative };  // rows given by the host | draft layer alone | verify, accept, draft
    enum Drafter { kLayer, kLayerBesideBlock, kBlock };  // who drafts for the next step
    static constexpr int kAllDrafts = -1;  // as many drafts as the step verifies (or as the confidence allows)

    Kind kind = kSpeculative;
    int verify = 0;            // drafts to verify (rows - 1); kPlain, kDraft: the rows
    int drafts = kAllDrafts;   // drafts for the next step
    bool lookup = false;       // the drafts to verify came from the text lookup
    Drafter drafter = kLayer;
    // the state of the sequence that changes which kernels run
    bool sampled = false, rules = false, select = false, confidence = false;
    bool chained = false;      // kDraft: continues the chain from its own last row
    bool host = false;         // the processor computes some of the experts

    constexpr long long key() const {
        long long k = kind;
        const auto add = [&](long long v, int bits) { k = k << bits | v; };
        add(drafter, 2);
        add(verify, 8);
        add(drafts + 1, 8);
        for (const bool b : {lookup, sampled, rules, select, confidence, chained, host}) add(b, 1);
        return k;
    }
};

}  // namespace speedy::fastcore
