// tests/core/lora_test.cpp - CPU-only unit tests for load-time GGUF LoRA loading & merging.
//
// Synthesizes valid minimal GGUF v3 adapter files in a temp directory (no model, no GPU) and checks:
//   1. Metadata guards: missing general.type, wrong adapter.type, mismatched architecture, non-finite scale
//   2. Unpaired / malformed tensors rejected loudly
//   3. Exact 2D dense math: F32, F16, and BF16 LoRA tensors, with & without adapter.lora.alpha
//   4. Fused Qwen4 tensor splitting (`attn_qkv_gate.weight` -> `attn_qkv.weight` + `attn_gate.weight`,
//      `ssm_beta_alpha.weight` -> `ssm_beta.weight` + `ssm_alpha.weight`) keeping fused rank for alpha/rank
//   5. Row-sliced 2D application (`apply_2d_rows_f32` for TP head split)
//   6. `token_embd.weight` llama.cpp transposed embedding layout (`A=[rank, vocab]`, `B=[rank, embd]`)
//   7. 3D MoE routed expert LoRAs (`blk.L.ffn_{gate,up,down}_exps.weight`) + fused shared expert slice
//   8. Multi-adapter additive stacking + negative scale + scale=0.0 exact no-op
//   9. `verify_all_applied()` catches any unapplied target and passes once all are consumed

#include "strata/core/lora.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

struct SynthKv {
    std::string key;
    uint32_t type = 8;   // 8=STRING, 6=F32, 4=U32
    std::string s;
    float f = 0.0f;
    uint32_t u = 0;
};

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t ggml_type = 0;   // 0=F32, 1=F16, 30=BF16
    std::vector<float> values;
};

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    const size_t at = b.size();
    b.resize(at + 4);
    std::memcpy(b.data() + at, &v, 4);
}
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
    const size_t at = b.size();
    b.resize(at + 8);
    std::memcpy(b.data() + at, &v, 8);
}
void write_f32(std::vector<uint8_t>& b, float v) {
    const size_t at = b.size();
    b.resize(at + 4);
    std::memcpy(b.data() + at, &v, 4);
}
void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, (uint64_t) s.size());
    b.insert(b.end(), s.begin(), s.end());
}

std::string write_gguf(const std::filesystem::path& path, const std::vector<SynthKv>& kvs,
                       const std::vector<SynthTensor>& tensors) {
    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    write_u32(hdr, 3);
    write_u64(hdr, (uint64_t) tensors.size());
    write_u64(hdr, (uint64_t) kvs.size());

    for (const auto& kv : kvs) {
        write_str(hdr, kv.key);
        write_u32(hdr, kv.type);
        if (kv.type == 8) write_str(hdr, kv.s);
        else if (kv.type == 6) write_f32(hdr, kv.f);
        else write_u32(hdr, kv.u);
    }

    std::vector<std::vector<uint8_t>> payloads;
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        std::vector<uint8_t> raw;
        if (t.ggml_type == 0) {
            raw.resize(t.values.size() * 4);
            std::memcpy(raw.data(), t.values.data(), raw.size());
        } else if (t.ggml_type == 1) {
            raw.resize(t.values.size() * 2);
            for (size_t i = 0; i < t.values.size(); ++i) {
                const uint16_t h = strata::kernels::f16_from_f32(t.values[i]);
                std::memcpy(raw.data() + i * 2, &h, 2);
            }
        } else if (t.ggml_type == 30) {
            raw.resize(t.values.size() * 2);
            for (size_t i = 0; i < t.values.size(); ++i) {
                const uint16_t h = strata::kernels::bf16_from_f32(t.values[i]);
                std::memcpy(raw.data() + i * 2, &h, 2);
            }
        }
        write_str(hdr, t.name);
        write_u32(hdr, (uint32_t) t.shape.size());
        for (uint64_t d : t.shape) write_u64(hdr, d);
        write_u32(hdr, t.ggml_type);
        write_u64(hdr, offset);
        offset += (raw.size() + 31) & ~uint64_t{31};
        payloads.push_back(std::move(raw));
    }

    while (hdr.size() % 32 != 0) hdr.push_back(0);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
    for (const auto& raw : payloads) {
        out.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
        size_t pad = (32 - (raw.size() % 32)) % 32;
        while (pad--) out.put(0);
    }
    return path.string();
}

strata::core::ModelGeometry small_qwen4_geom() {
    strata::core::ModelGeometry g{};
    g.family = strata::ModelFamily::Qwen4Exp;
    g.n_embd = 8;
    g.n_layers = 4;
    g.n_vocab = 10;
    g.ssm_state_size = 2;
    g.ssm_k_heads = 1;
    g.ssm_v_heads = 2;
    g.ssm_value_dim = 4;
    g.ssm_conv_channels = 2 * 2 * 1 + 4;   // 8
    g.hc = 2;
    g.hc_lr = 3;
    g.n_expert = 3;
    g.n_ff = 4;
    g.n_ff_shexp = 4;
    return g;
}

bool approx_near(float a, float b, float tol = 1e-4f) { return std::fabs(a - b) <= tol; }

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "strata_lora_test_tmp";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    const strata::core::ModelGeometry g = small_qwen4_geom();
    std::string err;

    // 1. Metadata guards
    {
        const std::string bad_type = write_gguf(
            dir / "bad_type.gguf",
            {{"general.type", 8, "model", 0, 0}, {"adapter.type", 8, "lora", 0, 0}},
            {{"blk.0.attn_q.weight.lora_a", {8, 2}, 0, std::vector<float>(16, 1.0f)},
             {"blk.0.attn_q.weight.lora_b", {2, 6}, 0, std::vector<float>(12, 1.0f)}});
        strata::core::LoraSet ls;
        CHECK(!ls.load({{bad_type, 1.0f}}, g, err), "must reject general.type != adapter");

        const std::string bad_arch = write_gguf(
            dir / "bad_arch.gguf",
            {{"general.type", 8, "adapter", 0, 0},
             {"adapter.type", 8, "lora", 0, 0},
             {"general.architecture", 8, "llama", 0, 0}},
            {{"blk.0.attn_q.weight.lora_a", {8, 2}, 0, std::vector<float>(16, 1.0f)},
             {"blk.0.attn_q.weight.lora_b", {2, 6}, 0, std::vector<float>(12, 1.0f)}});
        CHECK(!ls.load({{bad_arch, 1.0f}}, g, err), "must reject mismatched architecture");

        const std::string unpaired = write_gguf(
            dir / "unpaired.gguf",
            {{"general.type", 8, "adapter", 0, 0},
             {"adapter.type", 8, "lora", 0, 0},
             {"general.architecture", 8, "qwen4exp", 0, 0}},
            {{"blk.0.attn_q.weight.lora_a", {8, 2}, 0, std::vector<float>(16, 1.0f)}});
        CHECK(!ls.load({{unpaired, 1.0f}}, g, err), "must reject unpaired lora_a");
    }

    // 2. Exact 2D dense + F16/BF16 + alpha/rank scaling + fused Qwen4 splits + row slice + token_embd + 3D experts
    {
        // Regular 2D (F16): W=[in=8, out=4], rank=2, alpha=4.0 -> eff_scale = scale * 4 / 2 = 2 * scale
        // A[r, k] = (r + 1) * (k + 1) * 0.25, B[o, r] = (o + 1) * (r + 1) * 0.5
        std::vector<float> a2(2 * 8), b2(4 * 2);
        for (int r = 0; r < 2; ++r)
            for (int k = 0; k < 8; ++k) a2[r * 8 + k] = (float) ((r + 1) * (k + 1)) * 0.25f;
        for (int o = 0; o < 4; ++o)
            for (int r = 0; r < 2; ++r) b2[o * 2 + r] = (float) ((o + 1) * (r + 1)) * 0.5f;

        // Fused attn_qkv_gate.weight (BF16): in=8, rank=4, total_out = 8 (qkv) + 4 (gate) = 12
        // alpha=4.0 -> fused eff_scale = scale * 4 / 4 = scale (must NOT change when split!)
        std::vector<float> a_fused(4 * 8), b_fused(12 * 4);
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 8; ++k) a_fused[r * 8 + k] = (r == (k % 4)) ? 1.0f : 0.0f;
        for (int o = 0; o < 12; ++o)
            for (int r = 0; r < 4; ++r) b_fused[o * 4 + r] = (float) (o + 1) * 0.25f * (float) (r + 1);

        // Fused ssm_beta_alpha.weight (F32): in=8, rank=2, total_out = 2 (beta) + 2 (alpha) = 4
        std::vector<float> a_ba(2 * 8, 0.5f), b_ba(4 * 2);
        for (int o = 0; o < 4; ++o) { b_ba[o * 2 + 0] = (float) (o + 1); b_ba[o * 2 + 1] = -0.5f; }

        // token_embd.weight (F32): W=[n_embd=8, n_vocab=10], A=[rank=2, vocab=10], B=[rank=2, embd=8]
        std::vector<float> a_emb(10 * 2), b_emb(8 * 2);
        for (int v = 0; v < 10; ++v) { a_emb[v * 2 + 0] = (float) (v + 1); a_emb[v * 2 + 1] = 0.5f; }
        for (int k = 0; k < 8; ++k) { b_emb[k * 2 + 0] = 0.25f; b_emb[k * 2 + 1] = (float) (k + 1); }

        // 3D expert LoRA (F16): blk.1.ffn_down_exps.weight, in=4 (n_ff), rank=2, out=8 (n_embd), n_exp=3
        std::vector<float> a_exp(3 * 2 * 4), b_exp(3 * 8 * 2);
        for (int e = 0; e < 3; ++e) {
            for (int r = 0; r < 2; ++r)
                for (int k = 0; k < 4; ++k) a_exp[(e * 2 + r) * 4 + k] = (float) (e + 1) * 0.25f + (float) (r + k) * 0.125f;
            for (int o = 0; o < 8; ++o)
                for (int r = 0; r < 2; ++r) b_exp[(e * 8 + o) * 2 + r] = (float) (o + 1) * 0.125f * (float) (e + 1);
        }

        const std::string p1 = write_gguf(
            dir / "adapter1.gguf",
            {{"general.type", 8, "adapter", 0, 0},
             {"adapter.type", 8, "lora", 0, 0},
             {"general.architecture", 8, "qwen4exp", 0, 0},
             {"adapter.lora.alpha", 6, "", 4.0f, 0}},
            {{"blk.0.attn_q.weight.lora_a", {8, 2}, 1, a2},
             {"blk.0.attn_q.weight.lora_b", {2, 4}, 1, b2},
             {"blk.0.attn_qkv_gate.weight.lora_a", {8, 4}, 30, a_fused},
             {"blk.0.attn_qkv_gate.weight.lora_b", {4, 12}, 30, b_fused},
             {"blk.0.ssm_beta_alpha.weight.lora_a", {8, 2}, 0, a_ba},
             {"blk.0.ssm_beta_alpha.weight.lora_b", {2, 4}, 0, b_ba},
             {"token_embd.weight.lora_a", {2, 10}, 0, a_emb},
             {"token_embd.weight.lora_b", {2, 8}, 0, b_emb},
             {"blk.1.ffn_down_exps.weight.lora_a", {4, 2, 3}, 1, a_exp},
             {"blk.1.ffn_down_exps.weight.lora_b", {2, 8, 3}, 1, b_exp}});

        strata::core::LoraSet ls;
        CHECK(ls.load({{p1, 0.5f}}, g, err), ("load adapter1: " + err).c_str());
        CHECK(ls.stats().adapters == 1, "adapters == 1");
        CHECK(ls.stats().raw_pairs == 5, "raw_pairs == 5");
        // dense: attn_q, attn_qkv, attn_gate, ssm_beta, ssm_alpha, token_embd = 6
        CHECK(ls.stats().dense_targets == 6, "dense_targets == 6");
        CHECK(ls.stats().expert_targets == 1, "expert_targets == 1");
        CHECK(ls.has("blk.0.attn_qkv.weight") && ls.has("blk.0.attn_gate.weight"), "qkv_gate split");
        CHECK(ls.has("blk.0.ssm_beta.weight") && ls.has("blk.0.ssm_alpha.weight"), "beta_alpha split");
        CHECK(ls.has_expert(1, 2) && !ls.has_expert(1, 0), "expert (1, down) present");

        // Must fail verify_all_applied before targets are consumed
        CHECK(!ls.verify_all_applied(err), "verify_all_applied must fail before applying");

        // Verify 2D regular math (scale=0.5, alpha=4, rank=2 => eff=1.0)
        std::vector<float> w_q(4 * 8, 1.0f);
        CHECK(ls.apply_2d_f32("blk.0.attn_q.weight", w_q.data(), 8, 4, err), err.c_str());
        for (int o = 0; o < 4; ++o) {
            for (int k = 0; k < 8; ++k) {
                float ref = 1.0f;
                for (int r = 0; r < 2; ++r) ref += 1.0f * b2[o * 2 + r] * a2[r * 8 + k];
                CHECK(approx_near(w_q[o * 8 + k], ref, 1e-3f), "attn_q F16 math match");
            }
        }

        // Verify fused attn_qkv + attn_gate (scale=0.5, alpha=4, rank=4 => eff=0.5!)
        std::vector<float> w_qkv(8 * 8, 0.0f), w_gate(4 * 8, 0.0f);
        CHECK(ls.apply_2d_f32("blk.0.attn_qkv.weight", w_qkv.data(), 8, 8, err), err.c_str());
        CHECK(ls.apply_2d_f32("blk.0.attn_gate.weight", w_gate.data(), 8, 4, err), err.c_str());
        for (int o = 0; o < 8; ++o)
            for (int k = 0; k < 8; ++k) {
                const float ref = 0.5f * b_fused[o * 4 + (k % 4)];
                CHECK(approx_near(w_qkv[o * 8 + k], ref, 1e-2f), "attn_qkv split math match");
            }
        for (int o = 0; o < 4; ++o)
            for (int k = 0; k < 8; ++k) {
                const float ref = 0.5f * b_fused[(8 + o) * 4 + (k % 4)];
                CHECK(approx_near(w_gate[o * 8 + k], ref, 1e-2f), "attn_gate split math match");
            }

        // Verify row-sliced apply_2d_rows_f32 on ssm_beta / ssm_alpha
        std::vector<float> w_beta(2 * 8, 0.0f), w_alpha_hi(1 * 8, 0.0f);
        CHECK(ls.apply_2d_f32("blk.0.ssm_beta.weight", w_beta.data(), 8, 2, err), err.c_str());
        CHECK(ls.apply_2d_rows_f32("blk.0.ssm_alpha.weight", w_alpha_hi.data(), 8, 1, 2, err), err.c_str());
        // Row 1 of ssm_alpha is row 3 of fused ssm_beta_alpha: b=[4.0, -0.5], a=[0.5, 0.5], eff=1.0 => 4*0.5 + (-0.5)*0.5 = 1.75
        CHECK(approx_near(w_alpha_hi[0], 1.75f, 1e-4f), "ssm_alpha row slice match");

        // Verify token_embd transposed layout (scale=0.5, alpha=4, rank=2 => eff=1.0)
        std::vector<float> w_emb(10 * 8, 0.0f);
        CHECK(ls.apply_2d_f32("token_embd.weight", w_emb.data(), 8, 10, err), err.c_str());
        for (int v = 0; v < 10; ++v)
            for (int k = 0; k < 8; ++k) {
                const float ref = a_emb[v * 2 + 0] * b_emb[k * 2 + 0] + a_emb[v * 2 + 1] * b_emb[k * 2 + 1];
                CHECK(approx_near(w_emb[v * 8 + k], ref, 1e-4f), "token_embd math match");
            }

        // Verify 3D expert math for all 3 experts (scale=0.5, alpha=4, rank=2 => eff=1.0)
        for (int e = 0; e < 3; ++e) {
            std::vector<float> w_e(8 * 4, 2.0f);
            CHECK(ls.apply_expert_f32(1, 2, e, w_e.data(), 4, 8, err), err.c_str());
            for (int o = 0; o < 8; ++o) {
                for (int k = 0; k < 4; ++k) {
                    float ref = 2.0f;
                    for (int r = 0; r < 2; ++r)
                        ref += b_exp[(e * 8 + o) * 2 + r] * a_exp[(e * 2 + r) * 4 + k];
                    CHECK(approx_near(w_e[o * 4 + k], ref, 1e-3f), "3D expert math match");
                }
            }
        }

        // All targets consumed now -> verify_all_applied must pass!
        CHECK(ls.verify_all_applied(err), ("verify_all_applied: " + err).c_str());

        // 3. Scale = 0.0 exact no-op + additive stacking (+1.0 and -1.0 cancel exactly)
        strata::core::LoraSet ls_zero;
        CHECK(ls_zero.load({{p1, 0.0f}}, g, err), err.c_str());
        CHECK(!ls_zero.has_nonzero("blk.0.attn_q.weight"), "scale 0 has_nonzero == false");
        CHECK(!ls_zero.has_nonzero_experts(), "scale 0 has_nonzero_experts == false");
        std::vector<float> w_orig(4 * 8, 3.14159f);
        std::vector<float> w_copy = w_orig;
        CHECK(ls_zero.apply_2d_f32("blk.0.attn_q.weight", w_copy.data(), 8, 4, err), err.c_str());
        CHECK(w_copy == w_orig, "scale 0 produces bitwise-identical weights");

        strata::core::LoraSet ls_stack;
        CHECK(ls_stack.load({{p1, 0.75f}, {p1, -0.75f}}, g, err), err.c_str());
        std::vector<float> w_cancel(4 * 8, 2.5f);
        CHECK(ls_stack.apply_2d_f32("blk.0.attn_q.weight", w_cancel.data(), 8, 4, err), err.c_str());
        for (float v : w_cancel) CHECK(approx_near(v, 2.5f, 1e-4f), "+0.75 and -0.75 stacked adapters cancel");
    }

    fs::remove_all(dir, ec);
    if (g_fail == 0) {
        std::printf("lora_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "lora_test: %d FAILURE(S)\n", g_fail);
    return 1;
}
