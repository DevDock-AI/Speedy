// The fast core's GGUF input against a folder of safetensors of the same model: every BF16 tensor the folder has must be there
// with the same shape and nearly the same values (the GGUF is quantized), and the experts must decode to the same weights.
//   gguf_input_test MODEL.gguf FOLDER
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "speedy/fastcore/weights_gguf.h"
#include "speedy/kernels/fastcore_kf4.hpp"

namespace kf = speedy::kernels::fc::kf4;
static float bf(const char* p, size_t i) { uint16_t h; memcpy(&h, p + 2 * i, 2); const uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static int bad = 0, seen = 0;

static void dense(const SafeTensors& g, const SafeTensors& r, const std::string& n) {
    if (!g.has(n)) { printf("MISSING %s\n", n.c_str()); ++bad; return; }
    const TensorInfo &a = g.get(n), &b = r.get(n);
    ++seen;
    if (a.dtype != b.dtype || a.shape != b.shape || a.nbytes != b.nbytes) { printf("SHAPE %s\n", n.c_str()); ++bad; return; }
    if (a.dtype != "BF16") { if (memcmp(a.data, b.data, a.nbytes)) { printf("DIFFERS %s\n", n.c_str()); ++bad; } return; }
    // an attention head the folder has set to zero (o_proj columns) is reported and left out
    const bool op = n.find("self_attn.o_proj.weight") != std::string::npos;
    double he[16] = {}, hp[16] = {}, e = 0, p = 0;
    for (size_t i = 0; i < a.nbytes / 2; i++) {
        const double x = bf(a.data, i), y = bf(b.data, i);
        const int h = op ? (int)(i % 4096 / 256) : 0;
        he[h] += (x - y) * (x - y);
        hp[h] += y * y;
    }
    for (int h = 0; h < (op ? 16 : 1); h++) {
        if (op && hp[h] == 0) { printf("note: %s: head %d is all zero in the folder\n", n.c_str(), h); continue; }
        e += he[h];
        p += hp[h];
    }
    const double rel = std::sqrt(e / (p + 1e-60)), lim = n.find("embed_tokens") != std::string::npos ? 0.15 : 0.06;
    if (!(rel <= lim)) { printf("DIFFERS %s: %.4f\n", n.c_str(), rel); ++bad; }
}
static void expert(const SafeTensors& g, const SafeTensors& r, const std::string& ep, int e) {
    const char* n[3] = {"gguf_gate", "gguf_up", "gguf_down"};
    for (int p = 0; p < 3; p++) {
        const TensorInfo& t = g.get(ep + n[p]);
        const int type = kf::gguf_type(t.dtype.c_str()), rows = p < 2 ? 512 : 2048, cols = p < 2 ? 2048 : 512;
        const std::string q = ep + (p < 2 ? "gate_up_proj" : "down_proj");
        const uint32_t* c = (const uint32_t*)r.get(q + ".weight_packed").data;
        const uint16_t* s = (const uint16_t*)r.get(q + ".weight_scale").data;
        double err = 0, pw = 0;
        for (int row = 0; row < rows; row++)
            for (int k = 0; k < cols; k += 128) {
                float x[128];
                kf::gguf128(type, (const uint8_t*)t.data + ((size_t)(e * rows + row) * (cols / 256) + k / 256) * kf::gguf_block_bytes(type), (k >> 7) & 1, x);
                const size_t rr = p < 2 ? (size_t)e * 1024 + row + p * 512 : (size_t)e * 2048 + row;
                const float sc = kf::from_half(s[rr * (cols / 128) + k / 128]);
                for (int i = 0; i < 128; i++) {
                    const float y = sc * kf::value_of((c[rr * (cols / 8) + (k + i) / 8] >> (4 * (i & 7))) & 15);
                    err += (double)(x[i] - y) * (x[i] - y);
                    pw += (double)x[i] * x[i];
                }
            }
        const double rel = std::sqrt(err / pw);
        ++seen;
        if (!(rel < 0.2)) { printf("DIFFERS %s%s expert %d: %.4f\n", ep.c_str(), n[p], e, rel); ++bad; }
    }
}
int main(int c, char** v) {
    if (c < 3) return 2;
    SafeTensors g, r, gm, rm;
    open_gguf(g, v[1]);
    open_model(r, v[2], "");
    const std::string m = "model.language_model.";
    std::vector<std::string> all = {"lm_head.weight", m + "embed_tokens.weight"};
    for (const char* n : {"hc_norm", "input_mix_weight_down", "input_mix_weight_up"}) all.push_back(m + "hyper_connection_mixer." + n + ".weight");
    auto layer = [&](const SafeTensors& st, const std::string& p, std::vector<std::string>& o) {
        for (const char* h : {"attn_hyper_connection.", "mlp_hyper_connection."})
            for (const char* n : {"block_inject_weight.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "hc_norm.weight"}) o.push_back(p + h + n);
        for (const char* n : {"linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight", "linear_attn.conv1d.weight", "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
                              "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                              "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.indexer.index_qk_proj.weight", "self_attn.indexer.q_layernorm.weight",
                              "self_attn.indexer.k_layernorm.weight", "mlp.gate.weight", "mlp.shared_expert_gate.weight", "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
                              "mlp.shared_expert.down_proj.weight", "ple.conv1d.weight", "ple.key_proj.weight", "ple.value_proj.weight", "ple.norm_conv.weight", "ple.norm_key.weight", "ple.norm_query.weight",
                              "ple.ple_embedding.layer_multipliers", "ple.ple_embedding.ngram_heads_offsets", "ple.ple_embedding.ngram_heads_vocab_sizes"})
            if (st.has(p + n)) o.push_back(p + n);
    };
    for (int i = 0; i < 40; i++) layer(r, m + "layers." + std::to_string(i) + ".", all);
    for (auto& n : all) dense(g, r, n);
    for (int i = 0; i < 40; i++)
        for (int e : {0, 117, 255}) expert(g, r, m + "layers." + std::to_string(i) + ".mlp.experts.", e);
    printf("trunk: %d compared, %d bad\n", seen, bad);
    open_model_mtp(rm, v[2]);
    open_gguf_mtp(gm, v[1]);
    std::vector<std::string> mt = {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.hyper_connection_mixer.hc_norm.weight",
                                   "mtp.hyper_connection_mixer.input_mix_weight_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight"};
    layer(rm, "mtp.layers.0.", mt);
    for (auto& n : mt) dense(gm, rm, n);
    printf("%s: %d compared, %d bad\n", bad ? "FAIL" : "PASS", seen, bad);
    return bad != 0;
}
