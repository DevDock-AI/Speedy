// The one-engine dispatcher's rule (src/fastcore/include/speedy/fastcore/engine_pick.hpp): synthetic GGUF / .strata headers written to
// a temporary file, read back header-only, and the engine each one picks.  CPU only, no model.
#include "speedy/fastcore/engine_pick.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace speedy::program;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

namespace {
struct Gguf {
    std::vector<unsigned char> b;
    template <class T> void put(T v) { const auto* p = reinterpret_cast<const unsigned char*>(&v); b.insert(b.end(), p, p + sizeof v); }
    void str(const std::string& s) { put<uint64_t>(s.size()); b.insert(b.end(), s.begin(), s.end()); }
    void kv_str(const std::string& k, const std::string& v) { str(k); put<uint32_t>(8); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); put<uint32_t>(4); put(v); }
    void kv_f32(const std::string& k, float v) { str(k); put<uint32_t>(6); put(v); }
    void kv_arr_i32(const std::string& k, int n) { str(k); put<uint32_t>(9); put<uint32_t>(5); put<uint64_t>(n); for (int i = 0; i < n; ++i) put<int32_t>(i); }
    void kv_arr_str(const std::string& k, int n) { str(k); put<uint32_t>(9); put<uint32_t>(8); put<uint64_t>(n); for (int i = 0; i < n; ++i) str("tok" + std::to_string(i)); }
};

// the system temporary folder (TMPDIR on Linux, TEMP/TMP on Windows)
std::string tmp_dir() { return std::filesystem::temp_directory_path().string(); }

std::string write(const std::vector<unsigned char>& b, const char* name) {
    const std::string p = tmp_dir() + "/" + name;
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", p.c_str()); std::exit(1); }
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
    return p;
}

std::string gguf(const char* name, const std::string& arch, uint32_t n_embd, uint32_t n_expert, uint32_t layers, bool noise_first) {
    Gguf g;
    g.b = {'G', 'G', 'U', 'F'};
    g.put<uint32_t>(3);
    g.put<uint64_t>(0);
    g.put<uint64_t>(noise_first ? 8 : 5);
    if (noise_first) { g.kv_f32("general.sampling.temp", 1.0f); g.kv_arr_str("general.tags", 3); g.kv_arr_i32(arch + ".rope.dimension_sections", 4); }
    g.kv_str("general.architecture", arch);
    g.kv_u32(arch + ".block_count", layers);
    g.kv_u32(arch + ".embedding_length", n_embd);
    g.kv_u32(arch + ".expert_count", n_expert);
    if (noise_first) g.kv_arr_str("tokenizer.ggml.tokens", 5);
    g.kv_u32("general.file_type", 15);
    return write(g.b, name);
}
}  // namespace

int main() {
    // the shapes of our files (Qwen4-35B-A3B stock/Orca, Qwen3.8-Flash-Next / Signal)
    {
        const ModelHeader h = read_model_header(gguf("ep_q4.gguf", "qwen4exp", 2048, 256, 41, true));
        CHECK(h.kind == ModelFileKind::Gguf && h.arch == "qwen4exp" && h.n_embd == 2048 && h.n_expert == 256 && h.n_layers == 41);
        CHECK(pick_engine_part(h) == EnginePart::Qwen4_35B);
    }
    CHECK(pick_engine_part(read_model_header(gguf("ep_fn.gguf", "qwen4exp", 2560, 512, 48, true))) == EnginePart::FlashNext);
    CHECK(pick_engine_part(read_model_header(gguf("ep_fn2.gguf", "qwen4exp", 2560, 512, 48, false))) == EnginePart::FlashNext);
    // a pruned Flash-Next (fewer experts) is not the 35B shape; nor a 2048-wide model with another expert count
    CHECK(pick_engine_part(read_model_header(gguf("ep_pr.gguf", "qwen4exp", 2560, 256, 48, false))) == EnginePart::FlashNext);
    CHECK(pick_engine_part(read_model_header(gguf("ep_o.gguf", "qwen4exp", 2048, 128, 41, false))) == EnginePart::FlashNext);
    CHECK(pick_engine_part(read_model_header(gguf("ep_q35.gguf", "qwen35moe", 2048, 256, 40, false))) == EnginePart::FlashNext);
    CHECK(pick_engine_part(read_model_header(gguf("ep_ink.gguf", "inkling2", 3072, 64, 30, false))) == EnginePart::Inkling);
    // DeepSeek-V4.1-Flash: its GGUF (deepseek41.*: 5120 wide, 384 experts, 40 layers) and its pack directory
    {
        const ModelHeader h = read_model_header(gguf("ep_ds.gguf", "deepseek41", 5120, 384, 40, true));
        CHECK(h.kind == ModelFileKind::Gguf && h.arch == "deepseek41" && h.n_embd == 5120 && h.n_expert == 384 && h.n_layers == 40);
        CHECK(pick_engine_part(h) == EnginePart::Dsv41);
    }
    {
        const std::string dir = tmp_dir() + "/ep_ds4pack";
        std::filesystem::create_directories(dir);
        std::FILE* f = std::fopen((dir + "/ds4.txt").c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s/ds4.txt\n", dir.c_str()); return 1; }
        std::fputs("vocab_size 129280\nhidden_size 5120\n", f);
        std::fclose(f);
        const ModelHeader h = read_model_header(dir);
        CHECK(h.kind == ModelFileKind::Ds4Pack && pick_engine_part(h) == EnginePart::Dsv41);
        std::remove((dir + "/ds4.txt").c_str());
        CHECK(pick_engine_part(read_model_header(dir)) != EnginePart::Dsv41);   // the same directory without ds4.txt
    }
    // Inkling's own container
    {
        std::vector<unsigned char> s = {'S', 'T', 'R', 'A', 'T', 'A', 0, 1, 1, 0, 0, 0, 0, 0, 6, 0};
        const ModelHeader h = read_model_header(write(s, "ep.strata"));
        CHECK(h.kind == ModelFileKind::Speedy && pick_engine_part(h) == EnginePart::Inkling);
    }
    CHECK(pick_engine_part(read_model_header("/x/model.safetensors")) == EnginePart::Inkling);
    // missing / junk / truncated files go to the default engine (which then reports the problem itself)
    CHECK(read_model_header("/nonexistent/file.gguf").kind == ModelFileKind::Unknown);
    CHECK(pick_engine_part(read_model_header("/nonexistent/file.gguf")) == EnginePart::FlashNext);
    CHECK(pick_engine_part(read_model_header(write({'j', 'u', 'n', 'k', 0, 0, 0, 0, 0}, "ep_junk.bin"))) == EnginePart::FlashNext);
    CHECK(pick_engine_part(read_model_header(write({'G', 'G', 'U', 'F', 3, 0, 0, 0, 0}, "ep_trunc.gguf"))) == EnginePart::FlashNext);
    // names
    EnginePart e{};
    CHECK(engine_part_from_name("qwen4_35b", e) && e == EnginePart::Qwen4_35B);
    CHECK(engine_part_from_name("inkling", e) && e == EnginePart::Inkling);
    CHECK(engine_part_from_name("flash_next", e) && e == EnginePart::FlashNext);
    CHECK(engine_part_from_name("dsv41", e) && e == EnginePart::Dsv41);
    CHECK(!engine_part_from_name("llama", e));
    for (EnginePart p : {EnginePart::FlashNext, EnginePart::Qwen4_35B, EnginePart::Inkling, EnginePart::Dsv41}) {
        EnginePart back{};
        CHECK(engine_part_from_name(engine_part_name(p), back) && back == p);
    }
    // GLM-5.3-Flash (engines/glm53): GGUF arch glm5-next / glm5next (its shape: 4096 / 288 experts / 45 layers) -> glm53
    {
        const ModelHeader h = read_model_header(gguf("ep_glm.gguf", "glm5-next", 4096, 288, 45, true));
        CHECK(h.kind == ModelFileKind::Gguf && h.arch == "glm5-next" && h.n_embd == 4096 && h.n_expert == 288 && h.n_layers == 45);
        CHECK(pick_engine_part(h) == EnginePart::Glm53);
    }
    CHECK(pick_engine_part(read_model_header(gguf("ep_glm2.gguf", "glm5next", 4096, 288, 45, false))) == EnginePart::Glm53);
    CHECK(pick_engine_part(read_model_header(gguf("ep_glm3.gguf", "glm4moe", 4096, 128, 46, false))) == EnginePart::FlashNext);
    // Mistral 5 Nano (engines/mistral5): GGUF arch nemochonk -> mistral5
    CHECK(pick_engine_part(read_model_header(gguf("ep_mistral.gguf", "nemochonk", 3072, 512, 40, true))) == EnginePart::Mistral5);
    CHECK(engine_part_from_name("mistral5", e) && e == EnginePart::Mistral5);
    CHECK(engine_part_from_name("mistral5_nc", e) && e == EnginePart::Mistral5Nc);
    CHECK(std::string(engine_part_name(EnginePart::Mistral5Nc)) == "mistral5_nc");
    CHECK(engine_part_from_name(engine_part_name(EnginePart::Mistral5), e) && e == EnginePart::Mistral5);
    CHECK(engine_part_from_name("muse", e) && e == EnginePart::Muse && std::string(engine_part_name(e)) == "muse");
    CHECK(engine_part_from_name("glm53", e) && e == EnginePart::Glm53);
    CHECK(engine_part_from_name("glm", e) && e == EnginePart::Glm53);
    {
        EnginePart back{};
        CHECK(std::string(engine_part_name(EnginePart::Glm53)) == "glm53");
        CHECK(std::string(engine_part_name(EnginePart::Fastcore)) == "fastcore");
        CHECK(engine_part_from_name(engine_part_name(EnginePart::Glm53), back) && back == EnginePart::Glm53);
    }
    if (failures) { std::fprintf(stderr, "engine_pick_test: %d failure(s)\n", failures); return 1; }
    std::printf("engine_pick_test: ok\n");
    return 0;
}
