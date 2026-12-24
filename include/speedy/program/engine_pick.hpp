#pragma once
// The one-engine `speedy` (engines/one): which engine part runs a model file, decided from the file's header alone
// (no GPU, no engine state).  Header-only and dependency-free so the dispatcher stays tiny and the rule is CPU-tested
// (tests/program/engine_pick_test.cpp).
//
//   .strata file (magic "STRATA\0")                  -> inkling     (Inkling 2 Mini's own container)
//   GGUF general.architecture inkling2/inkling2_loop -> inkling
//   GGUF qwen4exp/qwen4moe/qwen4, the Qwen4-35B-A3B shape (embedding_length 2048, expert_count 256) -> qwen4_35b
//   every other GGUF (Flash-Next shape, qwen35moe - the flash_next engine has its own family switch), an unreadable
//   file or no model at all                         -> flash_next  (the default engine: the error messages stay its own)
//   a .safetensors file or a directory holding one   -> inkling     (only the Inkling engine reads HF safetensors)
//   a DeepSeek-V4.1 pack directory (holds ds4.txt, what speedy-dsv41 --pack reads; tools/dsv41/pack_gguf.py), or a GGUF
//   general.architecture deepseek41 / deepseek4  -> dsv41
//   GGUF general.architecture glm5-next / glm5next (GLM-5.3-Flash; engines/glm53, Project Maya's GLM engine) -> glm53
//   (the engine itself runs from a --glm-pack directory: src/program/one_main.cpp routes that flag to glm53)
//   GGUF general.architecture nemochonk (Mistral 5 Nano 95B-A7B) -> mistral5: with --serve the fast engine (src/fastcore/mistral5_serve) where
//   two cards fit it, else, and for every other use, mistral5_nc (engines/mistral5)

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace speedy::program {

enum class EnginePart { FlashNext = 0, Qwen4_35B = 1, Inkling = 2, Dsv41 = 3, Glm53 = 4, Fastcore = 5, Mistral5 = 6, Mistral5Nc = 7, Muse = 8 };   // Fastcore, Mistral5Nc, Muse: never picked from a model file, only by name

inline const char* engine_part_name(EnginePart e) {
    switch (e) {
    case EnginePart::Qwen4_35B: return "qwen4_35b";
    case EnginePart::Inkling: return "inkling";
    case EnginePart::Dsv41: return "dsv41";
    case EnginePart::Glm53: return "glm53";
    case EnginePart::Fastcore: return "fastcore";
    case EnginePart::Mistral5: return "mistral5";
    case EnginePart::Mistral5Nc: return "mistral5_nc";
    case EnginePart::Muse: return "muse";
    default: return "flash_next";
    }
}

inline bool engine_part_from_name(const std::string& s, EnginePart& out) {
    if (s == "flash_next" || s == "flash-next" || s == "qwen38") { out = EnginePart::FlashNext; return true; }
    if (s == "qwen4_35b" || s == "qwen4-35b" || s == "qwen4") { out = EnginePart::Qwen4_35B; return true; }
    if (s == "inkling" || s == "inkling2") { out = EnginePart::Inkling; return true; }
    if (s == "dsv41" || s == "deepseek41" || s == "deepseek") { out = EnginePart::Dsv41; return true; }
    if (s == "glm53" || s == "glm" || s == "glm5-next" || s == "glm5next") { out = EnginePart::Glm53; return true; }
    if (s == "mistral5" || s == "nemochonk") { out = EnginePart::Mistral5; return true; }
    if (s == "mistral5_nc") { out = EnginePart::Mistral5Nc; return true; }   // the engine for one card and helper cards alone
    if (s == "muse") { out = EnginePart::Muse; return true; }                 // Muse Glimmer 1.5 on two cards (src/fastcore/muse_serve)
    if (s == "fastcore") { out = EnginePart::Fastcore; return true; }
    return false;
}

enum class ModelFileKind { Unknown = 0, Gguf, Speedy, Safetensors, Ds4Pack };

struct ModelHeader {
    ModelFileKind kind = ModelFileKind::Unknown;
    std::string arch;         // GGUF general.architecture
    int64_t n_embd = -1;      // <arch>.embedding_length
    int64_t n_expert = -1;    // <arch>.expert_count
    int64_t n_layers = -1;    // <arch>.block_count
};

/// The rule (pure).
inline EnginePart pick_engine_part(const ModelHeader& h) {
    if (h.kind == ModelFileKind::Ds4Pack) return EnginePart::Dsv41;
    if (h.kind == ModelFileKind::Speedy || h.kind == ModelFileKind::Safetensors) return EnginePart::Inkling;
    if (h.kind != ModelFileKind::Gguf) return EnginePart::FlashNext;
    if (h.arch == "inkling2" || h.arch == "inkling2_loop") return EnginePart::Inkling;
    if (h.arch == "deepseek41" || h.arch == "deepseek4") return EnginePart::Dsv41;
    if (h.arch == "glm5-next" || h.arch == "glm5next") return EnginePart::Glm53;
    if (h.arch == "nemochonk") return EnginePart::Mistral5;
    if ((h.arch == "qwen4exp" || h.arch == "qwen4moe" || h.arch == "qwen4") && h.n_embd == 2048 && h.n_expert == 256)
        return EnginePart::Qwen4_35B;
    return EnginePart::FlashNext;
}

namespace engine_pick_detail {
struct Reader {
    std::FILE* f;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (ok && std::fread(&v, sizeof v, 1, f) != 1) ok = false;
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || n > (1u << 20)) { ok = false; return {}; }
        std::string s(n, '\0');
        if (n && std::fread(&s[0], 1, n, f) != n) ok = false;
        return s;
    }
    static int64_t scalar_size(uint32_t t) {
        switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return -1;
        }
    }
    bool skip(int64_t n) { if (n < 0 || std::fseek(f, (long) n, SEEK_CUR) != 0) ok = false; return ok; }
    // a value of type t: integers come back in `iv`, strings in `sv`; arrays are skipped
    void value(uint32_t t, int64_t& iv, std::string& sv) {
        iv = -1;
        switch (t) {
        case 0: iv = get<uint8_t>(); return;
        case 1: iv = get<int8_t>(); return;
        case 2: iv = get<uint16_t>(); return;
        case 3: iv = get<int16_t>(); return;
        case 4: iv = get<uint32_t>(); return;
        case 5: iv = get<int32_t>(); return;
        case 10: iv = (int64_t) get<uint64_t>(); return;
        case 11: iv = get<int64_t>(); return;
        case 8: sv = str(); return;
        case 9: {
            const uint32_t et = get<uint32_t>();
            const uint64_t n = get<uint64_t>();
            if (!ok) return;
            if (et == 8) { for (uint64_t k = 0; k < n && ok; ++k) skip((int64_t) get<uint64_t>()); return; }
            const int64_t es = scalar_size(et);
            if (es < 0 || n > (uint64_t(1) << 40)) { ok = false; return; }
            skip(es * (int64_t) n);
            return;
        }
        default: skip(scalar_size(t)); return;
        }
    }
};
inline bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}
}  // namespace engine_pick_detail

/// Reads only the header of `path` (the GGUF metadata up to the keys the rule needs; the first bytes otherwise).
inline ModelHeader read_model_header(const std::string& path) {
    using engine_pick_detail::Reader;
    ModelHeader h;
    if (engine_pick_detail::ends_with(path, ".safetensors")) { h.kind = ModelFileKind::Safetensors; return h; }
    // a directory: a DeepSeek-V4.1 pack (ds4.txt) - checked first, since fopen() of a directory succeeds on Linux
    if (std::FILE* g = std::fopen((path + "/ds4.txt").c_str(), "rb")) { std::fclose(g); h.kind = ModelFileKind::Ds4Pack; return h; }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        // a directory: Inkling's HF safetensors folder (model.safetensors or its index)
        const std::string idx = path + "/model.safetensors.index.json", one = path + "/model.safetensors";
        for (const std::string& p : {idx, one})
            if (std::FILE* g = std::fopen(p.c_str(), "rb")) { std::fclose(g); h.kind = ModelFileKind::Safetensors; return h; }
        return h;
    }
    char magic[8] = {};
    const size_t got = std::fread(magic, 1, 8, f);
    if (got >= 7 && std::memcmp(magic, "STRATA\0", 7) == 0) { h.kind = ModelFileKind::Speedy; std::fclose(f); return h; }
    if (got < 8 || std::memcmp(magic, "GGUF", 4) != 0 || std::fseek(f, 4, SEEK_SET) != 0) { std::fclose(f); return h; }
    Reader r{f};
    const uint32_t version = r.get<uint32_t>();
    (void) r.get<uint64_t>();   // tensor count
    const uint64_t n_kv = r.get<uint64_t>();
    if (!r.ok || version < 2 || n_kv > 1000000) { std::fclose(f); return h; }
    h.kind = ModelFileKind::Gguf;
    for (uint64_t k = 0; k < n_kv && r.ok; ++k) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (!r.ok) break;
        int64_t iv = -1;
        std::string sv;
        r.value(t, iv, sv);
        if (key == "general.architecture") h.arch = sv;
        else if (!h.arch.empty() && key.size() > h.arch.size() + 1 && key.compare(0, h.arch.size() + 1, h.arch + ".") == 0) {
            const std::string sub = key.substr(h.arch.size() + 1);
            if (sub == "embedding_length") h.n_embd = iv;
            else if (sub == "expert_count") h.n_expert = iv;
            else if (sub == "block_count") h.n_layers = iv;
        }
        if (!h.arch.empty() && h.n_embd >= 0 && h.n_expert >= 0 && h.n_layers >= 0) break;
    }
    std::fclose(f);
    return h;
}

}  // namespace speedy::program
