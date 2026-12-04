// tests/core/native_layout_qwen4_test.cpp - the Qwen4-35B-A3B pack's native_experts.txt against the trunk (CPU only).
//
// Smoke Qq3 (12-04) failed every start with "native_experts.txt: layer 41 is missing or not contiguous": generate.cpp
// read the table with a default-constructed ModelGeometry (Flash-Next's 48 x 512), and the pack listed the in-file MTP
// block (blk.40) as a 41st routing layer.  The fix: the compiled shape's geometry, and iq_pack.py leaves the MTP block
// out (Strata 89561aaaf).  This test reads the real pack (argv[1]; exit 77 = skipped when it is absent) and a copy with
// the MTP row put back.
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using strata::kernels::cpu::expert_layout_load;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

int main(int argc, char** argv) {
    const char* env = std::getenv("STRATA_QWEN4_PACK");     // the pack tools/setup_qwen4.py makes (pack-ud-q4kxl)
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (pack.empty()) { std::printf("skip: pass the Qwen4 pack folder or set STRATA_QWEN4_PACK\n"); return 77; }
    std::ifstream in(pack + "/native_experts.txt");
    if (!in) { std::printf("skip: no %s/native_experts.txt\n", pack.c_str()); return 77; }
    std::stringstream body;
    body << in.rdbuf();
    const strata::core::ModelGeometry q = strata::core::kQwen4_35BGeometry;
    std::string err;
    check(expert_layout_load(pack, q.n_layers, q.n_expert, err), "the pack loads as the 40 x 256 trunk");
    if (!err.empty()) std::printf("     err: %s\n", err.c_str());
    // the bug: Flash-Next's default geometry (48 layers) on this pack
    const strata::core::ModelGeometry def{};
    err.clear();
    check(!expert_layout_load(pack, def.n_layers, q.n_expert, err) && err.find("layer 40 is missing") != std::string::npos,
          "a default (48-layer) geometry is refused at the first missing layer");
    // the old pack: the MTP block as a 41st row (its real line, from before the fix)
    const fs::path tmp = fs::temp_directory_path() / ("q4layout-" + std::to_string((long long) ::getpid()));
    fs::create_directories(tmp);
    {
        std::ofstream o(tmp / "native_experts.txt");
        o << body.str() << "40 13 13 21390950400 2162688 23625993312 23813368928 23440723040\n";
    }
    err.clear();
    check(!expert_layout_load(tmp.string(), q.n_layers, q.n_expert, err), "a pack that lists the MTP block is refused");
    err.clear();
    check(!expert_layout_load(tmp.string(), def.n_layers, q.n_expert, err) &&
              err.find("layer 41 is missing or not contiguous") != std::string::npos,
          "reproduces the Qq3 start error (old pack + default geometry)");
    fs::remove_all(tmp);
    // leave the compiled shape's layout in place for nothing else: this binary ends here
    std::printf("native_layout_qwen4_test: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
