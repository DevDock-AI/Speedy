// fast core: the request line and the penalty window.  CPU only.  The window is checked against penalty_rows, the
// history our other engine part hands to its sampler, with a ring filled the way the verify steps fill it.
#include "speedy/fastcore/request.hpp"
#include "speedy/fastcore/sampler.hpp"

#include <cstdio>
#include <memory>
#include <random>

using namespace speedy::fastcore;
static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static bool near(float a, float b) { return std::fabs(a - b) < 1e-6f; }

int main() {
    Request r;
    std::string e;
    check(parse_request("GEN 5 1,2,3", 10, r, e) && r.max_new == 5 && r.ids == std::vector<int>({1, 2, 3}) && r.keep && !r.ruled() && r.pin == 0, "plain");
    check(parse_request("GEN 5 temperature=0.6 top_p=0.9 top_k=7 min_p=2 seed=9 penalty_repeat=1.1 penalty_freq=0.5 penalty_present=-0.25 "
                        "penalty_last_n=64 ckpt=0 pin=2 env=A:1 pipe=3 logprobs=2 allowed=4,,5 1, 2,3", 10, r, e), "all keys");
    check(near(r.temperature, 0.6f) && near(r.top_p, 0.9f) && r.top_k == 7 && r.min_p == 1.f && r.seed == 9 && near(r.repeat, 1.1f) &&
          near(r.freq, 0.5f) && near(r.present, -0.25f) && r.last_n == 64 && !r.keep && r.pin == 2 && r.logprobs == 2 &&
          r.allowed == std::vector<int>({4, 5}) && r.ids.size() == 3 && r.penalised(), "their values");
    // the answer's JSON schema: {"a":"?>"} has both letters that differ from plain base64
    check(parse_request("GEN 5 grammar=eyJhIjoiPz4ifQ grammar_think=7 1", 10, r, e) && r.grammar == "{\"a\":\"?>\"}" && r.grammar_think == std::vector<int>{7}, "grammar");
    check(parse_request("GEN 5 grammar=eyJhIjoiPz4ifQ grammar_think=3,9,7 1", 10, r, e) && r.grammar_think == std::vector<int>{3, 9, 7}, "tokens in a row");
    check(parse_request("GEN 5 grammar=eyJhIjoiPz4ifQ grammar_done=3 1,2,3,4", 10, r, e) && r.grammar_done == 3, "a reply that goes on");
    check(base64url("-_-_", e) && e == "\xfb\xff\xbf" && base64url("_w", e) && e == "\xff", "base64url");
    check(parse_request("GEN 5 1", 10, r, e) && r.grammar.empty() && r.grammar_think.empty(), "no grammar");
    for (const char* bad : {"grammar=", "grammar=ey+J", "grammar=eyJ9=", "grammar=e", "grammar_think=x", "grammar_think=", "grammar_think=10", "grammar_think=-1", "grammar_think=1,", "grammar_think=1,,2", "grammar_think=,1", "grammar_think=1,1,1,1,1,1,1,1,1"})
        check(!parse_request(std::string("GEN 5 ") + bad + " 1", 10, r, e) && e.rfind("grammar", 0) == 0, bad);
    check(parse_request("GEN 5 penalty_repeat=1.1 1", 10, r, e) && !r.penalised(), "a penalty without a window is none");
    check(parse_request("GEN 5 penalty_repeat=1.1 penalty_last_n=999999 1", 10, r, e) && r.last_n == kRuleWindow, "window cap");
    check(r.window_cut() && r.last_n_asked == 999999, "a cut window is known");
    check(parse_request("GEN 5 penalty_repeat=1.1 penalty_last_n=4096 1", 10, r, e) && !r.window_cut(), "the longest window is whole");
    check(parse_request("GEN 5 penalty_last_n=9999 1", 10, r, e) && !r.window_cut(), "no penalty, nothing cut");
    check(parse_request("GEN 5 1,2,3,4", 10, r, e) && r.rule_from(false) == 3 && r.rule_from(true) == 0, "penalties count from the prompt's end");
    check(parse_request("GEN 5 penalty_from=2 1,2,3,4", 10, r, e) && r.rule_from(false) == 1 && r.rule_from(true) == 0, "a reply that goes on");
    check(parse_request("GEN 5 penalty_from=9 1,2,3,4", 10, r, e) && r.rule_from(false) == 3, "penalty_from past the prompt");
    check(kRuleWindow == 4096, "the cap of verify_kernels.hpp");
    check(parse_request("GEN 5 logit_bias=3:-100,4:2.5 1", 10, r, e) && std::isinf(r.bias[3]) && r.bias[4] == 2.5f && r.ruled(), "bias");
    check(!parse_request("GEN 5 logit_bias=30:1 1", 10, r, e) && e.rfind("logit_bias: ", 0) == 0, "bias outside");
    check(!parse_request("GEN 5 logit_bias= 1", 10, r, e), "empty bias");
    check(!parse_request("GEN 0 1", 10, r, e) && e == "bad request: max_new", "max_new");
    check(parse_request("GEN 0 prefill=1 1,2", 10, r, e) && r.prefill_only, "prefill");
    check(!parse_request("GEN 3 prefill=1 1,2", 10, r, e), "prefill with tokens");
    check(!parse_request("GEN 3 1,x", 10, r, e) && !parse_request("GEN 3 1,", 10, r, e) && !parse_request("GEN 3", 10, r, e), "bad ids");
    check(!parse_request("GEN 3 1,10", 10, r, e) && !parse_request("GEN 3 -1", 10, r, e) && !parse_request("GEN 3 99999999999999999999", 10, r, e), "ids outside");
    check(parse_request("GENI 3 temperature=1 img_keys=ff,10 /a/b.bin 1,2", 10, r, e) && r.pics == "/a/b.bin" && r.img_keys == std::vector<uint64_t>({255, 16}), "pictures");
    check(!parse_request("GENI 3 1,2", 10, r, e), "pictures without a file");
    check(parse_request("GEN 9 think_cap=4:7 1", 10, r, e) && r.limit(true) == 4 && r.limit(false) == 9 && r.think_close == 7, "think_cap");
    check(!parse_request("GEN 9 think_cap=4 1", 10, r, e) && !parse_request("GEN 9 think_cap=0:7 1", 10, r, e), "bad think_cap");
    check(!parse_request("FOO", 10, r, e), "another command");

    check(near(rule_penalty(2.f, 1, 2.f, 0, 0), 1.f) && near(rule_penalty(-2.f, 1, 2.f, 0, 0), -4.f) && rule_penalty(-2.f, 0, 2.f, 1, 1) == -2.f, "repeat");
    check(near(rule_penalty(2.f, 3, 1.f, 0.5f, 0.25f), 0.25f), "frequency and presence");

    // verify steps with rejected drafts and redone steps
    std::mt19937 rng(7);
    auto rule = std::make_unique<LogitRule>();
    for (const bool with_prompt : {false, true})
        for (const int last_n : {1, 5, 64, 4096}) {
            std::vector<int32_t> seq;                        // the tokens by position
            for (int i = 0; i < 5000; ++i) seq.push_back((int) (rng() % 50));
            const int n = (int) seq.size();
            const int from = with_prompt ? 0 : n - 1;
            for (int& t : rule->ring) t = -7;
            for (int i = std::max(from, n - last_n); i < n; ++i) rule->ring[i % kRuleRing] = seq[(size_t) i];
            for (int step = 0; step < 2500; ++step) {
                const int pos = (int) seq.size() - 1, T = 1 + (int) (rng() % 8);
                std::vector<int32_t> win{seq.back()};
                while ((int) win.size() < T) win.push_back((int) (rng() % 50));
                for (int i = 0; i < T; ++i) rule->ring[(pos + i) % kRuleRing] = win[(size_t) i];
                if (step % 50 == 0 || step > 2490) {
                    std::vector<int32_t> rows((size_t) T * last_n);
                    speedy::kernels::penalty_rows(seq.data() + from, pos - from, win.data(), T, last_n, rows.data());
                    for (int i = 0; i < T; ++i) {
                        int a[50] = {0}, b[50] = {0};
                        for (int j = 0; j < last_n; ++j) if (rows[(size_t) i * last_n + j] >= 0) ++a[rows[(size_t) i * last_n + j]];
                        for (int q = rule_first(from, last_n, pos + i); q <= pos + i; ++q) {
                            check(rule->ring[q % kRuleRing] >= 0, "a cell nobody wrote");
                            ++b[rule->ring[q % kRuleRing]];
                        }
                        check(std::equal(a, a + 50, b), "window counts");
                    }
                }
                if (rng() % 5 == 0) continue;                // undone: the next step starts at the same position
                const int ok = (int) (rng() % T);
                for (int i = 1; i <= ok; ++i) seq.push_back(win[(size_t) i]);
                seq.push_back((int) (rng() % 50));
            }
        }
    std::printf("fastcore_request_test: %d checks passed\n", checks);
}
