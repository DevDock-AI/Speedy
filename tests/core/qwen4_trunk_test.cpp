// tests/core/qwen4_trunk_test.cpp - Qwen4-35B-A3B's trunk is 40 layers everywhere the engine enumerates layers (CPU only).
//
// The published file has block_count 41: 40 trunk layers + the in-file MTP block blk.40 (nextn_predict_layers 1).  Starts
// failed three times on a place that counted 41 (Qq3: the expert table, Qq5: pack rows, Qq6: native dense "tensor absent
// from canonical table: blk.40.attn_k.weight").  This walks the real metadata and tensor directory:
//   - the geometry readers (family_layout geometry_from_gguf, gguf_reader read_geometry) give 40 trunk layers + 1 MTP
//   - is_trunk_tensor (the filter native_dense / tp use) keeps exactly blk.0..39 and drops every blk.40 tensor
//   - the pack (index.txt rows, native_experts.txt, the expert profile) holds 40 layers
//   usage: qwen4_trunk_test SHARD1 PACK_DIR PROFILE      (exit 77 = skipped: a file is absent)
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/geometry.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
static long layer_of(const std::string& n) { return n.rfind("blk.", 0) == 0 ? std::strtol(n.c_str() + 4, nullptr, 10) : -1; }

int main(int argc, char** argv) {
    using strata::core::is_trunk_tensor;
    // the filter itself
    check(is_trunk_tensor("blk.39.attn_k.weight", 40) && !is_trunk_tensor("blk.40.attn_k.weight", 40) &&
              !is_trunk_tensor("blk.40.nextn.eh_proj.weight", 40) && is_trunk_tensor("token_embd.weight", 40) &&
              is_trunk_tensor("per_layer_token_embd.weight", 40) && is_trunk_tensor("blk.x", 40) && is_trunk_tensor("blk.", 40),
          "is_trunk_tensor: blk.<l> with l < n_trunk, non-layer names always");
    check(is_trunk_tensor("blk.47.attn_k.weight") == (strata::core::kCompiledGeometry.n_layers > 47),
          "is_trunk_tensor defaults to the compiled shape's layers");
    if (argc < 4) { std::printf("skip: usage qwen4_trunk_test SHARD1 PACK_DIR PROFILE\n"); return failures ? 1 : 77; }
    const std::string shard = argv[1], pack = argv[2], prof = argv[3];
    if (!std::ifstream(shard) || !std::ifstream(pack + "/index.txt") || !std::ifstream(prof)) {
        std::printf("skip: a real file is absent\n");
        return failures ? 1 : 77;
    }
    strata::GgufFile f(shard);
    strata::core::ModelGeometry g;
    int64_t top_k = 0;
    std::string err;
    check(strata::core::geometry_from_gguf(f, g, top_k, err), "geometry_from_gguf reads the file " + err);
    check(g.n_layers == 40 && g.n_mtp_layers == 1, "geometry_from_gguf: 40 trunk layers + 1 MTP (got " +
                                                     std::to_string(g.n_layers) + " + " + std::to_string(g.n_mtp_layers) + ")");
    strata::core::ModelGeometry g2;
    const std::string rg = strata::read_geometry(f, g2);
    check(rg.empty() && g2.n_layers == 40, "read_geometry: 40 trunk layers (" + rg + ", got " + std::to_string(g2.n_layers) + ")");
    check(g.n_layers == strata::core::kQwen4_35BGeometry.n_layers, "the compiled 35B shape has the same 40");
    check(top_k == 8 && g.n_expert_used == 8, "top-k 8 from the metadata (got " + std::to_string(top_k) + ")");
    check(strata::core::verify_shape_ok(g, top_k) == (strata::core::kCompiledGeometry.n_expert_used == 8),
          "the verify window's shape check accepts the file's top-k in the 35B build (Qq7: 'geometry differs')");
    // the tensor directory: blk.0..40 exist; the filter keeps 0..39 only
    std::set<long> all, kept;
    size_t dropped = 0;
    for (const auto& t : f.tensors()) {
        const long l = layer_of(t.name);
        if (l < 0) continue;
        all.insert(l);
        if (is_trunk_tensor(t.name, g.n_layers)) kept.insert(l);
        else { ++dropped; if (l != 40) check(false, "dropped a non-MTP tensor " + t.name); }
    }
    check(all.size() == 41 && *all.rbegin() == 40, "the file holds blk.0..40 (" + std::to_string(all.size()) + " layers)");
    check(kept.size() == 40 && *kept.begin() == 0 && *kept.rbegin() == 39, "the trunk filter keeps blk.0..39");
    check(dropped > 0, "the trunk filter drops the blk.40 tensors (" + std::to_string(dropped) + ")");
    // the pack
    std::ifstream idx(pack + "/index.txt");
    std::string line;
    std::set<long> pl;
    long bad = 0;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        const std::string n = line.substr(0, line.find(' '));
        const long l = layer_of(n);
        if (l >= 0) { pl.insert(l); bad += l >= g.n_layers; }
    }
    check(bad == 0 && pl.size() == 40, "index.txt: rows for layers 0..39 only (" + std::to_string(pl.size()) + " layers, " +
                                           std::to_string(bad) + " past the trunk)");
    std::ifstream ne(pack + "/native_experts.txt");
    int rows = 0;
    long maxl = -1;
    while (std::getline(ne, line)) if (!line.empty() && line[0] != '#') { ++rows; maxl = std::max(maxl, std::atol(line.c_str())); }
    check(rows == 40 && maxl == 39, "native_experts.txt: 40 rows, layers 0..39");
    std::ifstream pf(prof, std::ios::binary);
    char magic[4];
    uint32_t hdr[5] = {};
    pf.read(magic, 4);
    pf.read((char*) hdr, sizeof hdr);
    check(std::memcmp(magic, "STRP", 4) == 0 && hdr[1] == 40 && hdr[2] == 256, "the expert profile is 40 x 256");
    std::printf("qwen4_trunk_test: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
