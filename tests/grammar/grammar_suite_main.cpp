// Copyright (c) 2026 Jesús Gulfo. MIT License.
// The grammar library's tests in one program.
#include <cstdio>
#include <initializer_list>

int run_grammar_test();
int run_grammar_schema_test();
int run_grammar_llama_parser_test();
int run_grammar_llama_state_test();
int run_grammar_llama_accept_test();
int run_grammar_llama_schema_test();

int main() {
    int bad = 0;
    for (auto* f : {run_grammar_test, run_grammar_schema_test, run_grammar_llama_parser_test, run_grammar_llama_state_test,
                    run_grammar_llama_accept_test, run_grammar_llama_schema_test}) bad += f() != 0;
    std::printf(bad ? "grammar_tests: %d of 6 FAILED\n" : "grammar_tests: ok\n", bad);
    return bad != 0;
}
