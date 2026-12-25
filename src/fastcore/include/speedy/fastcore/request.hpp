#pragma once
// fast core: one GEN / GENI line of the engine protocol, with the keys and the error texts of `speedy --serve`
// (src/program/generate.cpp).  Header only, no CUDA; the CPU test is src/core/fastcore_request_test.cpp.
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "speedy/fastcore/logit_bias.hpp"
#include "speedy/fastcore/logit_rule.h"

namespace speedy::fastcore {

struct Request {
    long long max_new = 0;
    float temperature = 0, top_p = 1, min_p = 0;
    int top_k = 20, logprobs = -1;
    unsigned long long seed = 0;
    int last_n = 0;                             // penalty window; 0: none
    int last_n_asked = 0;                       // what the request named, before the cap kRuleWindow
    int penalty_from = 0;                       // a reply that goes on: the tokens of its own prompt, the rest is reply
    float repeat = 1, freq = 0, present = 0;
    std::vector<float> bias;                    // [vocab] or empty; -inf: never
    std::vector<int> allowed;                   // the ids of the LP lines
    std::string tnc;                            // tool_name_constraint record
    bool has_tnc = false;
    bool geni = false;
    std::string pics;                           // GENI: the embeddings file
    std::vector<uint64_t> img_keys;
    bool keep = true;                           // ckpt=0: a one-shot call, nothing of it is kept
    long long pin = 0;                          // pin=N: the first N tokens are a shared prefix
    bool prefill_only = false;                  // prefill=1 with max_new 0
    long long think_cap = 0;                    // > 0: ends after this many tokens unless think_close came first
    int think_close = -1;
    std::string grammar;                        // the JSON schema the answer must follow; empty: none
    int grammar_done = 0;                      // the prompt's last tokens that are the reply's own (it went on in another slot)
    std::vector<int> grammar_think;            // the reply starts inside the thinking, which these tokens in a row end (mostly one): free until then
    std::vector<int> ids;

    bool window_cut() const { return last_n_asked > last_n && penalised(); }
    bool penalised() const { return rule_penalises(last_n, repeat, freq, present); }
    // the first position the penalties count: the prompt's last token, or the prompt from its start (whole)
    int rule_from(bool whole) const {
        const int n = (int) ids.size();
        return whole ? 0 : (penalty_from > 0 ? std::min(penalty_from, n) : n) - 1;
    }
    bool ruled() const { return penalised() || !bias.empty(); }
    long long limit(bool capped) const { return capped && think_cap > 0 ? std::min(max_new, think_cap) : max_new; }
};

// base64url without padding (the request line is split at spaces); false: not that
inline bool base64url(const std::string& s, std::string& out) {
    out.clear();
    uint32_t v = 0;
    int bits = 0;
    for (const char c : s) {
        const int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 :
                      c == '-' ? 62 : c == '_' ? 63 : -1;
        if (d < 0) return false;
        v = v << 6 | (uint32_t) d;
        if ((bits += 6) >= 8) out += (char) (v >> (bits -= 8) & 255);
    }
    return bits < 6;
}

// false: `err` is the text after "ERR "
inline bool parse_request(const std::string& line, int vocab, Request& r, std::string& err) {
    r = Request{};
    r.geni = line.rfind("GENI ", 0) == 0;
    if (!r.geni && line.rfind("GEN ", 0) != 0) {
        err = "expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>";
        return false;
    }
    char* end = nullptr;
    r.max_new = std::strtoll(line.c_str() + (r.geni ? 5 : 4), &end, 10);
    const char* p = end;
    std::string bias;
    bool has_bias = false;
    for (;;) {
        while (*p == ' ') ++p;
        const char* s = p;
        while (*p && *p != ' ') ++p;
        if (p == s) break;
        const std::string tok(s, (size_t) (p - s));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) { p = s; break; }
        const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
        const float f = std::strtof(val.c_str(), nullptr);
        if (key == "temperature") r.temperature = f;
        else if (key == "top_p") r.top_p = f;
        else if (key == "top_k") r.top_k = std::atoi(val.c_str());
        else if (key == "min_p") r.min_p = std::min(1.f, std::max(0.f, f));
        else if (key == "seed") r.seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "penalty_last_n") { r.last_n_asked = std::atoi(val.c_str()); r.last_n = std::min(kRuleWindow, std::max(0, r.last_n_asked)); }
        else if (key == "penalty_from") r.penalty_from = std::atoi(val.c_str());
        else if (key == "penalty_repeat") r.repeat = f;
        else if (key == "penalty_freq") r.freq = f;
        else if (key == "penalty_present") r.present = f;
        else if (key == "logit_bias") { bias = val; has_bias = true; }
        else if (key == "tool_name_constraint") { r.tnc = val; r.has_tnc = true; }
        else if (key == "logprobs") r.logprobs = std::atoi(val.c_str());
        else if (key == "allowed") {
            for (size_t a = 0; a < val.size();) {
                const size_t c = std::min(val.find(',', a), val.size());
                if (c > a) r.allowed.push_back(std::atoi(val.substr(a, c - a).c_str()));
                a = c + 1;
            }
        }
        else if (key == "ckpt") r.keep = std::atoi(val.c_str()) != 0;
        else if (key == "pin") r.pin = std::max(0LL, std::atoll(val.c_str()));
        else if (key == "prefill") r.prefill_only = std::atoi(val.c_str()) != 0;
        else if (key == "think_cap") {   // <tokens>:<id of </think>>
            char* e = nullptr;
            r.think_cap = std::strtoll(val.c_str(), &e, 10);
            r.think_close = *e == ':' && e[1] >= '0' && e[1] <= '9' ? std::atoi(e + 1) : -1;
            if (r.think_cap < 1 || r.think_close < 0) { err = "think_cap: expected <tokens>:<token id>"; return false; }
        }
        else if (key == "grammar") {
            if (!base64url(val, r.grammar) || r.grammar.empty()) { err = "grammar: expected a JSON schema in base64url"; return false; }
        }
        else if (key == "grammar_done") r.grammar_done = (int) std::max(0LL, std::min(1LL << 30, std::atoll(val.c_str())));
        else if (key == "grammar_think") {
            r.grammar_think.clear();
            for (const char* q = val.c_str();; ++q) {
                char* e = nullptr;
                const long v = std::strtol(q, &e, 10);
                if (*q < '0' || *q > '9' || (*e && *e != ',') || v >= vocab || r.grammar_think.size() == 8) { err = "grammar_think: expected token ids"; return false; }
                r.grammar_think.push_back((int) v);
                if (!*(q = e)) break;
            }
        }
        else if (key == "img_keys") {
            r.img_keys.clear();
            for (const char* q = val.c_str(); *q;) {
                char* e = nullptr;
                const unsigned long long v = std::strtoull(q, &e, 16);
                if (e == q || (*e && *e != ',')) { r.img_keys.clear(); break; }
                r.img_keys.push_back(v);
                q = *e ? e + 1 : e;
            }
        }
        // any other key is one this engine has no setting for (env, pipe, pcie_frac, aux_cpus, spec_min_p, cvec)
    }
    if (has_bias && !speedy::core::parse_logit_bias(bias, vocab, r.bias, err)) { err = "logit_bias: " + err; return false; }
    if (r.geni) {   // the embeddings' file is the first word without '='
        const char* s = p;
        while (*p && *p != ' ') ++p;
        if (*p == ' ') r.pics.assign(s, (size_t) (p - s));
        else p = s;
    }
    if ((r.max_new < 1 && !(r.max_new == 0 && r.prefill_only)) || (r.prefill_only && r.max_new != 0) || (r.geni && r.pics.empty())) {
        err = "bad request: max_new";
        return false;
    }
    for (;;) {
        while (*p == ' ') ++p;
        char* e = nullptr;
        errno = 0;
        const long long v = std::strtoll(p, &e, 10);
        if (e == p) { err = *p ? "bad request: invalid token id: expected an integer in [0, 2147483647]" : "bad request: token list was empty"; return false; }
        if (errno || v < 0 || v >= vocab) { err = "a token id is outside the vocabulary"; return false; }
        r.ids.push_back((int) v);
        p = e;
        while (*p == ' ') ++p;
        if (!*p) break;
        if (*p++ != ',') { err = "bad request: invalid token id: expected an integer in [0, 2147483647]"; return false; }
    }
    if (r.prefill_only && (r.geni || r.ids.size() < 2)) {
        err = "prefill=1 needs a text prompt of at least 2 tokens and no --batch";
        return false;
    }
    return true;
}

}  // namespace speedy::fastcore
