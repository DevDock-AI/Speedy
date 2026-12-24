// Which tokens a reply may take, per row of a step: the tool-name constraint's masks, and the grammar of an answer that
// must follow a JSON schema. Used by both serve loops; included once, by serve_loop_tmp.cpp.
#pragma once

struct Masks {
    int vocab = 0, words = 0;
    speedy::core::ToolNameConstraint tnc;
    speedy::fastcore::GrammarSeat gram;

    void init(int v) { vocab = v; words = (v + 31) / 32; }
    static bool has(const uint32_t* m, int t) { return m[t >> 5] >> (t & 31) & 1; }

    // after the engine's start of the prompt; every_token: masked from the first token on (log-probabilities are read on that path)
    void begin(void* e, int slot, bool every_token) {
        every = every_token;
        if (!every && !gram.masks()) return;
        on(e, slot, true);
        if (gram.masks()) {
            int none;
            gram.plan(nullptr, 0, 0, mb, (size_t) words, &none);
        } else fill({}, mb);
    }
    // the prompt is read: a step's tokens end where the masks change
    void first(void* e, int slot) {
        if (every) return;
        if (tnc.valid()) fc_cut_after(e, slot, tnc.call_open.back());
        else if (gram.think_close() >= 0) fc_cut_after(e, slot, gram.think_close());
    }
    // the state after the reply so far, and the next step's masks and drafts. room: tokens the reply may still take;
    // k: drafts a step can check
    void next(void* e, int slot, const std::vector<int>& out, long long room, int k) {
        if (tnc.valid()) {
            const bool was = tnc.st.at != nullptr;
            head = tnc.update(out.data(), (int64_t) out.size() - 1, out.back(), vocab);
            const bool call = tnc.st.in_call && !tnc.st.in_reasoning;
            if (!call) naming = false;
            else if (out.back() == tnc.call_open.back()) naming = true;
            else if (was && tnc.st.at == nullptr) naming = false;   // the name is complete
        }
        if (gram.used()) gram.feed(out);
        const bool want = every || naming || gram.masks();
        if (want != con) on(e, slot, want);
        if (!con) return;
        int* io = fc_spec_io(e, slot);
        const int most = std::max(0, (int) std::min<long long>(7, room - 1));
        const int nd = std::max(0, std::min(io[0], most));
        if (gram.used() && !tnc.valid()) {
            int own[7], v;
            std::copy(io + 1, io + 1 + nd, own);
            v = gram.plan(own, nd, std::min(most, std::max(nd, k)), mb, (size_t) words, io + 17);
            if (gram.phase() == speedy::fastcore::GrammarSeat::Off) { v = 0; fill({}, mb); }   // (it just gave up: this step is free)
            io[16] = v;
            return;
        }
        std::vector<int32_t> win{out.back()};
        for (int i = 0; i < nd; ++i) win.push_back(io[1 + i]);
        std::vector<std::vector<float>> rows((size_t) nd + 1);
        if (tnc.valid()) rows = tnc.window_masks(win.data(), nd + 1, vocab, head);
        fill(rows[0], mb);
        int v = 0;
        while (v < nd && has(mb + (size_t) v * words, win[(size_t) v + 1])) {
            ++v;
            fill(rows[(size_t) v], mb + (size_t) v * words);
        }
        io[16] = v;
        for (int i = 0; i < v; ++i) io[17 + i] = win[(size_t) i + 1];
    }
    // for the reply's line in the log
    std::string note() const {
        if (!gram.used()) return "";
        char b[160];
        std::snprintf(b, sizeof b, ", grammar: %lld steps, %lld masks %.1f ms, drafts %lld of %lld + %lld forced", gram.steps, gram.masks_made,
                      gram.us / 1000, gram.kept, gram.proposed, gram.forced);
        return b;
    }

private:
    std::vector<float> head;                     // the constraint's mask after the last emitted token (empty: none)
    uint32_t* mb = nullptr;
    bool con = false, naming = false, every = false;

    void on(void* e, int slot, bool yes) {
        if (yes) mb = fc_mask_buffer(e, slot);
        fc_constrain(e, slot, yes ? 1 : 0);
        con = yes;
    }
    void fill(const std::vector<float>& m, uint32_t* out) const {
        std::fill(out, out + words, ~0u);
        if (m.empty()) return;
        std::vector<uint32_t> w((size_t) words, 0u);
        bool any = false;
        for (int t = 0; t < vocab; ++t)
            if (m[(size_t) t] == 0.f) { w[(size_t) t >> 5] |= 1u << (t & 31); any = true; }
        if (any) std::memcpy(out, w.data(), (size_t) words * 4);
    }
};
