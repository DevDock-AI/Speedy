// The small files beside a model that name tokens or experts. One of another model (a side-file folder shared by two models) or
// a damaged one may name ids this model does not have: such a file is left out as a whole, with one line that says why. Its other
// ids mean another model's tokens or experts as well. No CUDA: src/core/fastcore_side_files_test.cpp
#pragma once
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "speedy/fastcore/json.h"

namespace fc_side {

using Lists = std::vector<std::vector<int>>;

// token_rank.bin: 32-bit token ids, the most frequent first; the first `most` are read. Empty without the file or with a bad id
inline std::vector<int> token_rank(const std::string& path, int most, int vocab) {
    std::vector<int> ids;
    FILE* f = most > 0 ? std::fopen(path.c_str(), "rb") : nullptr;
    if (!f) return ids;
    ids.resize((size_t)most);
    ids.resize(std::fread(ids.data(), 4, ids.size(), f));
    std::fclose(f);
    for (size_t i = 0; i < ids.size(); i++)
        if (ids[i] < 0 || ids[i] >= vocab) {
            std::fprintf(stderr, "[fastcore] %s: entry %zu is token %d, this model has %d tokens (another model's file?): not used, "
                         "drafts choose from all tokens\n", path.c_str(), i, ids[i], vocab);
            return {};
        }
    return ids;
}

// cold_experts.json: {"layers": [[expert, ...] per layer]}, the experts that start in host memory. Why it cannot be used, "" = fine
inline std::string cold_lists(const std::string& text, int layers, int experts, Lists* out) {
    Lists v;
    try {
        const Json j = Json::parse(text);
        const Json& ls = j["layers"];
        if (ls.type != Json::Arr) return "\"layers\" is not a list";
        if (ls.arr.size() > (size_t)layers) return std::to_string(ls.arr.size()) + " layers, this model has " + std::to_string(layers);
        for (const Json& l : ls.arr) {
            const std::string at = "layer " + std::to_string(v.size());
            if (l.type != Json::Arr) return at + " is not a list";
            std::vector<int> ids;
            for (const Json& x : l.arr) {
                if (x.type != Json::Num || !(x.num >= 0 && x.num < experts) || x.num != (double)(int)x.num) {
                    char b[40] = "something that is no number";
                    if (x.type == Json::Num) std::snprintf(b, sizeof b, "expert %.10g", x.num);
                    return at + " names " + b + ", this model has " + std::to_string(experts) + " experts per layer";
                }
                ids.push_back((int)x.num);
            }
            v.push_back(std::move(ids));
        }
    } catch (const std::exception& e) {
        return e.what();
    }
    *out = std::move(v);
    return "";
}
inline Lists cold_experts(const std::string& path, int layers, int experts) {
    Lists v;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return v;
    std::string text;
    char b[65536];
    for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) text.append(b, n);
    std::fclose(f);
    const std::string why = cold_lists(text, layers, experts, &v);
    if (!why.empty())
        std::fprintf(stderr, "[fastcore] %s: %s (another model's file, or a damaged one?): not used, no expert is marked as rarely used\n",
                     path.c_str(), why.c_str());
    return v;
}

}  // namespace fc_side
