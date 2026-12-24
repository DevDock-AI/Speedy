#pragma once
// fast core: one reply whose answer must follow a JSON schema.  The thinking is free; from its closing token on every step
// gets a mask of the tokens the grammar allows, one per row (the pending token's, then one after each draft).
// Host only, no engine call: src/grammar does the work, tests/fastcore/grammar_seat_test.cpp checks it.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "speedy/grammar/grammar.hpp"
#include "speedy/grammar/schema.hpp"

namespace speedy::fastcore {

// What the engine knows of the text: the tokens' bytes, and the grammars of the last schemas.
class GrammarBook {
public:
    // The server's file: "SVB1", u32 tokens, then per token u16 length + bytes (little endian; length 0: a control token,
    // never part of an answer).  `vocab`: the model's row count, which can be larger than the tokenizer's.
    bool load(const std::string& path, int vocab, const std::vector<int>& eos, std::string& err) {
        std::ifstream f(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto num = [&](size_t at, int bytes) {
            uint32_t v = 0;
            for (int i = 0; i < bytes; ++i) v |= (uint32_t) (unsigned char) s[at + (size_t) i] << (8 * i);
            return v;
        };
        if (s.size() < 8 || s.compare(0, 4, "SVB1") != 0) { err = "not a token file"; return false; }
        const uint32_t n = num(4, 4);
        if (n == 0 || n > (uint32_t) vocab) { err = "its token count does not fit the model"; return false; }
        std::vector<std::string> bytes((size_t) vocab);
        size_t at = 8;
        for (uint32_t i = 0; i < n; ++i) {
            if (at + 2 > s.size()) { err = "it is cut off"; return false; }
            const size_t len = num(at, 2);
            at += 2;
            if (at + len > s.size()) { err = "it is cut off"; return false; }
            bytes[i] = s.substr(at, len);
            at += len;
        }
        if (at != s.size()) { err = "it is too long"; return false; }
        set(std::move(bytes), eos);
        return true;
    }
    void set(std::vector<std::string> bytes, const std::vector<int>& eos) {
        vocab_ = std::make_shared<const grammar::Vocab>(std::move(bytes), std::vector<int32_t>(eos.begin(), eos.end()));
    }
    bool ready() const { return vocab_ != nullptr; }
    const grammar::Vocab& vocab() const { return *vocab_; }

    // The state before the answer's first token, null with err when this schema has no grammar. Valid until the next call.
    // Replies with the same schema share what was worked out for the masks (all of them run on one thread), up to a limit.
    const grammar::GrammarState* get(const std::string& schema, std::string& err) {
        for (Known& k : last_)
            if (k.schema == schema) {
                if (++k.uses % 100 == 0) k.start = grammar::GrammarState(k.g);
                return &k.start;
            }
        std::string text = grammar::json_schema_to_gbnf(schema, err, true);
        if (text.empty()) return nullptr;
        // the model writes a line break or two between the closing think tag and the answer
        text += "\nstrata-answer ::= [\\n]{0,2} root\n";
        grammar::ParseOptions o;
        o.root = "strata-answer";
        auto g = grammar::Grammar::parse(text, err, o);
        if (!g) return nullptr;
        if (last_.size() >= 8) last_.pop_front();
        last_.push_back({schema, g, grammar::GrammarState(g), 0});
        return &last_.back().start;
    }

private:
    std::shared_ptr<const grammar::Vocab> vocab_;
    struct Known {
        std::string schema;
        std::shared_ptr<const grammar::Grammar> g;
        grammar::GrammarState start;
        int uses;
    };
    std::deque<Known> last_;
};

class GrammarSeat {
public:
    enum Phase { Off, Think, Body, Done };

    // think_close: the reply starts inside the thinking, which this token ends (-1: the answer starts at once)
    void start(const GrammarBook& book, const grammar::GrammarState& answer, int think_close) {
        start(book, answer, think_close >= 0 ? std::vector<int>{think_close} : std::vector<int>{});
    }
    // think_close: the tokens in a row that open the answer (Muse: the head of a message to the user); none: it starts at once
    void start(const GrammarBook& book, const grammar::GrammarState& answer, const std::vector<int>& think_close) {
        vocab_ = &book.vocab();
        st_ = answer;
        close_ = think_close, seen_ = 0;
        phase_ = think_close.empty() ? Body : Think;
        used_ = true;
    }
    Phase phase() const { return phase_; }
    bool used() const { return used_; }             // the request had a grammar
    bool masks() const { return phase_ == Body; }   // the next step needs masks
    int think_close() const { return phase_ == Think ? close_.back() : -1; }      // the last of them: a step's tokens end behind it

    // the reply so far; every token is taken once.  A token outside the grammar ends the constraint: the reply goes on free.
    void feed(const std::vector<int>& out) {
        for (; fed_ < out.size(); ++fed_)
            if (!step(st_, phase_, seen_, out[fed_])) {
                std::fprintf(stderr, "[fastcore] grammar off: token %d after %zu does not follow it\n", out[fed_], fed_);
                phase_ = Off;
            }
    }

    // tokens of this reply that are in the prompt: it was begun in another slot
    void go_on(const int* t, size_t n) {
        for (size_t i = 0; i < n; ++i)
            if (!step(st_, phase_, seen_, t[i])) {
                std::fprintf(stderr, "[fastcore] grammar off: the reply so far does not follow it\n");
                phase_ = Off;
            }
    }

    // The next step: a mask per row (words each) and the drafts it checks, of the model's own first (nd of them), else the
    // text that has to follow.  Returns how many drafts, at most `most`; row 0 is always written.
    int plan(const int* own, int nd, int most, uint32_t* rows, size_t words, int* drafts) {
        const auto t0 = std::chrono::steady_clock::now();
        ++steps;
        grammar::GrammarState at = st_;
        Phase phase = phase_;
        size_t seen = seen_;
        int v = 0;
        bool good = fill(at, phase, rows, words);
        if (!good) {
            std::fprintf(stderr, "[fastcore] grammar off: no token can follow after %zu\n", fed_);
            phase_ = Off;
            return 0;
        }
        proposed += std::min(nd, most);
        auto add = [&](int tok) {
            const uint32_t* row = rows + (size_t) v * words;
            if (tok < 0 || (size_t) tok >= words * 32 || !(row[tok >> 5] >> (tok & 31) & 1) || !step(at, phase, seen, tok)) return false;
            if (!fill(at, phase, rows + (size_t) (v + 1) * words, words)) return false;
            drafts[v++] = tok;
            return true;
        };
        while (v < most && v < nd && add(own[v])) {}
        kept += v;
        if (v < most && phase == Body) {
            const std::string text = at.forced_prefix();
            for (size_t p = 0; p < text.size() && v < most;) {
                size_t len = 0;
                const int32_t t = vocab_->longest_match(std::string_view(text).substr(p), len);
                if (t < 0 || !add(t)) break;
                ++forced;
                p += len;
            }
        }
        us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        return v;
    }

    long long steps = 0, masks_made = 0, proposed = 0, kept = 0, forced = 0;
    double us = 0;

private:
    bool end(int tok) const { return std::find(vocab_->end_ids().begin(), vocab_->end_ids().end(), tok) != vocab_->end_ids().end(); }
    // seen: how many of close_ the last tokens are
    bool step(grammar::GrammarState& s, Phase& p, size_t& seen, int tok) const {
        if (p == Think) {
            while (seen && close_[seen] != tok) {      // a shorter beginning of close_ may end here
                size_t k = seen - 1;
                while (k && !std::equal(close_.begin(), close_.begin() + (std::ptrdiff_t) k, close_.begin() + (std::ptrdiff_t) (seen - k))) --k;
                seen = k;
            }
            if (close_[seen] == tok && ++seen == close_.size()) p = Body;
            return true;
        }
        if (p != Body) return true;
        if (end(tok)) { p = Done; return s.allows_end(); }
        return tok >= 0 && (size_t) tok < vocab_->size() && !vocab_->bytes(tok).empty() && s.accept(vocab_->bytes(tok), tok);
    }
    bool fill(const grammar::GrammarState& s, Phase p, uint32_t* row, size_t words) {
        if (p != Body) { std::fill(row, row + words, ~0u); return true; }
        const uint32_t* m = s.fill_bitmask_view(*vocab_, scratch_);
        std::memcpy(row, m, words * 4);
        ++masks_made;
        return std::any_of(row, row + words, [](uint32_t w) { return w != 0; });
    }

    const grammar::Vocab* vocab_ = nullptr;
    grammar::GrammarState st_;
    std::vector<uint32_t> scratch_;
    std::vector<int> close_;
    size_t seen_ = 0;
    Phase phase_ = Off;
    bool used_ = false;
    size_t fed_ = 0;
};

}  // namespace speedy::fastcore
