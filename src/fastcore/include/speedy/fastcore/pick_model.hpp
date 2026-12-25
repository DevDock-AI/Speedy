#pragma once
// Which model's unit runs a model file. A program may hold the core once per model (src/fastcore/models); the choice is made
// from the file's header, before any of them starts.
#include <cctype>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

#include "speedy/fastcore/shape.hpp"
#include "speedy/fastcore/engine_pick.hpp"

namespace speedy::fastcore {

// does the JSON text hold "name": value (in any of its objects)?
inline bool json_has(const std::string& text, const std::string& name, long long value) {
    const std::string quoted = '"' + name + '"';
    for (size_t at = text.find(quoted); at != std::string::npos; at = text.find(quoted, at + 1)) {
        size_t i = at + quoted.size();
        while (i < text.size() && (std::isspace((unsigned char)text[i]) || text[i] == ':')) i++;
        if (std::strtoll(text.c_str() + i, nullptr, 10) == value) return true;
    }
    return false;
}
// `path`: a GGUF (its first part) or a folder with config.json; null: none of our models
inline const shape::ModelShape* model_of(const std::string& path) {
    const program::ModelHeader h = program::read_model_header(path);
    std::string config;
    if (h.kind != program::ModelFileKind::Gguf) {
        std::ifstream f(path + "/config.json", std::ios::binary);
        config.assign(std::istreambuf_iterator<char>(f), {});
    }
    for (const shape::ModelShape& m : shape::kModels)
        if (h.kind == program::ModelFileKind::Gguf ? h.n_embd == m.hidden && h.n_expert == m.experts
                                                   : json_has(config, "hidden_size", m.hidden) && json_has(config, "num_experts", m.experts))
            return &m;
    return nullptr;
}
// The model named by --model; without one, or with a file of no known model, the first of kModels: its unit says what is wrong
inline const shape::ModelShape& model_asked_for(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; i++)
        if (!std::strcmp(argv[i], "--model"))
            if (const shape::ModelShape* m = model_of(argv[i + 1])) return *m;
    return shape::kModels[0];
}

}  // namespace speedy::fastcore
