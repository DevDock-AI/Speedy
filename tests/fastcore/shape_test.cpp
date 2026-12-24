// tests/fastcore/shape_test.cpp - which model a file holds, by the sizes of its tensors (speedy/fastcore/shape.hpp)
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "speedy/fastcore/shape.hpp"

using namespace speedy::fastcore::shape;

namespace {
struct Files {
    struct Entry { std::vector<long long> shape; };
    std::map<std::string, Entry> all;
    bool has(const std::string& n) const { return all.count(n) != 0; }
    const Entry& get(const std::string& n) const { return all.at(n); }
};
Files files(int hidden, int streams, int layers, int experts) {
    Files f;
    const std::string l = "model.language_model.layers.";
    f.all[l + "0.attn_hyper_connection.hc_norm.weight"] = {{hidden * streams}};
    for (int i = 0; i < layers; i++) f.all[l + std::to_string(i) + ".mlp.gate.weight"] = {{experts, hidden}};
    return f;
}
int bad = 0;
void check(bool ok, const char* what) {
    if (!ok) { printf("FAIL: %s\n", what); bad++; }
}
}  // namespace

int main() {
    const ModelShape q = shape_of<Qwen4_35B>(), n = shape_of<Qwen38_FlashNext>();
    check(why_not(files(2048, 4, 40, 256), q).empty(), "Qwen4-35B runs on its own unit");
    check(why_not(files(2560, 4, 48, 512), n).empty(), "Flash-Next runs on its own unit");
    check(why_not(files(2560, 4, 48, 512), q).find("the file holds Qwen3.8-Flash-Next") == 0, "the other model is named");
    check(why_not(files(2048, 4, 41, 256), q).find("not a model") == 0, "one layer more is refused");
    check(why_not(files(2048, 4, 40, 128), q).find("not a model") == 0, "fewer experts are refused");
    check(why_not(Files{}, q).find("not a model") == 0, "an empty file is refused");
    check(q.attention_layers() == 10 && n.attention_layers() == 12, "attention layers");
    check(!q.is_attention(0) && q.is_attention(3) && q.is_attention(39), "every 4th layer is attention");
    check(q.residual_row() == 8192 && n.residual_row() == 10240, "residual rows");
    check(q.ngram_values == 128 && n.ngram_values == 160, "n-gram values");
    check(round_up(256 + 4, 16) == 272 && round_up(320 + 4, 16) == 336 && round_up(320, 128) == 384, "padding");
    if (!bad) puts("shape_test: ok");
    return bad != 0;
}
