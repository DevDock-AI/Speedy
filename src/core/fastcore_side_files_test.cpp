// The files beside a model that name tokens or experts (side_files.h): a bad one is left out, never half used.
#include "speedy/fastcore/side_files.h"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

static int bad = 0;
#define EXPECT(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); ++bad; } } while (0)

int main() {
    namespace fs = std::filesystem;
    using namespace fc_side;
    const fs::path d = fs::temp_directory_path() / "fastcore_side_files_test";
    fs::remove_all(d);
    fs::create_directories(d);
    const std::string r = (d / "token_rank.bin").string(), c = (d / "cold_experts.json").string();
    const auto put = [](const std::string& p, const void* b, size_t n) { FILE* f = std::fopen(p.c_str(), "wb"); std::fwrite(b, 1, n, f); std::fclose(f); };
    const auto rank = [&](std::vector<int> v) { put(r, v.data(), v.size() * 4); };
    const auto cold = [&](const std::string& s) { put(c, s.data(), s.size()); };

    EXPECT(token_rank(r, 100, 1000).empty());  // (no file)
    rank({5, 0, 999, 3});
    EXPECT((token_rank(r, 100, 1000) == std::vector<int>{5, 0, 999, 3}));
    EXPECT((token_rank(r, 2, 1000) == std::vector<int>{5, 0}));
    EXPECT(token_rank(r, 0, 1000).empty());
    EXPECT((token_rank(r, 2, 6) == std::vector<int>{5, 0}));  // (only what is read counts)
    EXPECT(token_rank(r, 100, 999).empty());                  // the vocabulary's end
    rank({5, -1});
    EXPECT(token_rank(r, 100, 1000).empty());
    rank({5, 2147483647});
    EXPECT(token_rank(r, 100, 1000).empty());
    put(r, "\5\0\0\0\1\0", 6);  // cut inside an id
    EXPECT((token_rank(r, 100, 1000) == std::vector<int>{5}));

    EXPECT(cold_experts(c, 40, 256).empty());  // (no file)
    // a Qwen 3.8 file (48 layers of 512 experts) beside Qwen4 (40 of 256), and beside its own model
    std::string q38 = "{\"frac\": 0.04, \"layers\": [";
    for (int l = 0; l < 48; l++) q38 += std::string(l ? ", " : "") + "[" + std::to_string(l) + ", 300, 511]";
    q38 += "]}";
    cold(q38);
    EXPECT(cold_experts(c, 40, 256).empty());
    const Lists own = cold_experts(c, 48, 512);
    EXPECT(own.size() == 48 && (own[47] == std::vector<int>{47, 300, 511}));
    EXPECT(cold_experts(c, 48, 256).empty() && cold_experts(c, 40, 512).empty());  // the ids alone, the layers alone
    cold("{\"layers\": [[0, 255], []]}");
    EXPECT((cold_experts(c, 40, 256) == Lists{{0, 255}, {}}));
    Lists v{{7}};
    for (const char* s : {"{\"layers\": [[0], [256]]}", "{\"layers\": [[0], [-1]]}", "{\"layers\": [[1e300]]}", "{\"layers\": [[-1e300]]}", "{\"layers\": [[nan]]}",
                          "{\"layers\": [[1.5]]}", "{\"layers\": [[\"1\"]]}", "{\"layers\": [3]}", "{\"layers\": 3}", "{\"other\": []}", "[]", "", "{\"layers\": [[1, 2"}) {
        EXPECT(!cold_lists(s, 40, 256, &v).empty());
        EXPECT((v == Lists{{7}}));  // untouched
        cold(s);
        EXPECT(cold_experts(c, 40, 256).empty());
    }
    EXPECT(cold_lists("{\"layers\": [[0], [300]]}", 40, 256, &v) == "layer 1 names expert 300, this model has 256 experts per layer");
    EXPECT(cold_lists(q38, 40, 256, &v) == "48 layers, this model has 40");
    fs::remove_all(d);
    std::printf("fastcore_side_files_test: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
