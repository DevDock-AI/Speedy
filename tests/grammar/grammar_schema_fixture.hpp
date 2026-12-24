// Copyright (c) 2026 Jesús Gulfo. MIT License.
// grammar_schema_fixture.hpp - what the split grammar_schema_test translation units share.
#pragma once

#include "speedy/grammar/grammar.hpp"
#include "speedy/grammar/schema.hpp"

#include <cstdio>
#include <string>

namespace grammar_schema_test {
using namespace speedy::grammar;

inline int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

inline std::shared_ptr<const Grammar> build(const std::string& schema) {
    std::string err;
    std::string gbnf = json_schema_to_gbnf(schema, err);
    if (gbnf.empty()) { std::printf("schema error: %s\n", err.c_str()); return nullptr; }
    auto g = Grammar::parse(gbnf, err);
    if (!g) std::printf("grammar error: %s\n--- grammar ---\n%s\n", err.c_str(), gbnf.c_str());
    return g;
}
inline bool ok(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return s.accepting();
}
inline bool pre(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return true;
}

}  // namespace grammar_schema_test
