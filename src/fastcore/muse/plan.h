// Muse Glimmer 1.5 (30B, dense) on two cards: sizes of the model and which part of every tensor lies where. No CUDA: tests/fastcore/muse_layout_test.cpp compiles it.
// Card A (the larger one) has attention, embedding, norms, all K/V and the drafter; the MLPs and the output head lie on both cards. The running sum of a layer is A's alone: B gets
// inputs rounded to INT8 and gives partial sums back. kv_b = 1: B has the second of the two K/V heads too, with its 16 query heads (rows of q / k / v / gate, columns of o).
// Every cut is a multiple of 256 columns or rows: the 4-bit weights have a scale and an offset per 256 columns, and activations are cut into the same groups.
#pragma once
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace muse {
constexpr int H = 6656, FF = 19968, VOCAB = 202048, NL = 52, QH = 32, KH = 2, HD = 128, WGRP = 256, WIN = 2048;
constexpr int QW = QH * HD, KW = KH * HD, NGLOB = NL / 4, NLOC = NL - NGLOB;      // widths of q, k; layers that see everything; layers with a window
constexpr int DL = 5, DKH = 8, DBLOCK = 16, DTAPS[DL] = {1, 13, 25, 37, 49};      // the drafter: layers, K/V heads, rows of a block (1 + 15 drafts), the model's layers it reads
inline bool is_global(int l) { return l % 4 == 3; }                              // no positions in them (rope theta 0), K/V of the whole text in 4 bits
enum Place { CARD_A, CARD_B, HOST };

struct Tensor { std::string name, dtype; std::vector<long long> shape; long long bytes = 0; };
struct Slice {                          // rows [r0, r1), columns [c0, c1) of a tensor (stored columns: a packed byte holds two weights, a scale 256)
    std::string name;
    Place at = HOST;
    long long r0 = 0, r1 = 0, c0 = 0, c1 = 0, bytes = 0;
};
struct Split {
    int ff_a = FF / 2, head_a = (VOCAB / 2 + WGRP - 1) / WGRP * WGRP, kv_b = 0;    // of the MLP's inner values and of the vocabulary, A's; K/V heads on B
    std::string error() const {
        if (ff_a <= 0 || ff_a >= FF || ff_a % WGRP) return "the MLP's share of the first card must be a multiple of 256 below " + std::to_string(FF);
        if (head_a <= 0 || head_a >= VOCAB || head_a % WGRP) return "the head's share of the first card must be a multiple of 256 below " + std::to_string(VOCAB);
        return kv_b < 0 || kv_b >= KH ? "the second card takes 0 or 1 of the two K/V heads" : "";
    }
    int kv_heads(int card) const { return card == CARD_A ? KH - kv_b : kv_b; }
};
inline long long elem_bytes(const std::string& t) {
    if (t == "U8" || t == "I8") return 1;
    if (t == "BF16" || t == "F16") return 2;
    throw std::runtime_error("a tensor of type " + t);
}
inline bool ends(const std::string& s, const char* e) { const std::string x(e); return s.size() >= x.size() && !s.compare(s.size() - x.size(), x.size(), x); }
inline bool begins(const std::string& s, const char* b) { return !s.rfind(b, 0); }

// The places of one tensor of the model (drafter = false) or of the drafter's file. Every element goes to exactly one place. A name that is none of theirs is an error.
inline std::vector<Slice> place(const Tensor& t, const Split& sp, bool drafter) {
    long long rows = t.shape.empty() ? 1 : t.shape[0], cols = 1;
    for (size_t i = 1; i < t.shape.size(); i++) cols *= t.shape[i];
    const long long eb = elem_bytes(t.dtype);
    if (rows * cols * eb != t.bytes) throw std::runtime_error(t.name + ": its size is not that of its shape");
    auto part = [&](Place at, long long r0, long long r1, long long c0, long long c1) { return Slice{t.name, at, r0, r1, c0, c1, (r1 - r0) * (c1 - c0) * eb}; };
    auto by_rows = [&](long long a) { return std::vector<Slice>{part(CARD_A, 0, a, 0, cols), part(CARD_B, a, rows, 0, cols)}; };
    auto by_cols = [&](long long a, long long all) { a = a * cols / all; return std::vector<Slice>{part(CARD_A, 0, rows, 0, a), part(CARD_B, 0, rows, a, cols)}; };
    const std::vector<Slice> on_a{part(CARD_A, 0, rows, 0, cols)};
    if (drafter) return begins(t.name, "candidate_selector.") && ends(t.name, "_codebook") ? std::vector<Slice>{part(HOST, 0, rows, 0, cols)} : on_a;      // (the host chooses the drafts: pick.h)
    if (begins(t.name, "model.vision_")) return {part(HOST, 0, rows, 0, cols)};
    if (begins(t.name, "lm_head.")) return by_rows(sp.head_a);
    const std::string lm = "model.language_model.";
    if (!begins(t.name, lm.c_str())) throw std::runtime_error(t.name + ": not a tensor of this model");
    if (t.name == lm + "norm.weight" || begins(t.name, (lm + "embed_tokens.").c_str()) || ends(t.name, "layernorm.weight")) return on_a;
    if (t.name.find(".mlp.down_proj.") != std::string::npos) return by_cols(sp.ff_a, FF);
    if (t.name.find(".mlp.") != std::string::npos) return by_rows(sp.ff_a);
    if (t.name.find(".self_attn.") == std::string::npos) throw std::runtime_error(t.name + ": not a tensor of this model");
    if (!sp.kv_b) return on_a;
    return t.name.find(".o_proj.") != std::string::npos ? by_cols(QW / KH, QW) : by_rows(rows / KH);
}
// The tensors of the two files by name and shape, without the vision part: what the loader asks for
inline void each_tensor(bool drafter, const std::function<void(const Tensor&)>& f) {
    auto put = [&](const std::string& n, const char* ty, std::vector<long long> sh) { long long b = elem_bytes(ty); for (long long x : sh) b *= x; f({n, ty, sh, b}); };
    auto q4 = [&](const std::string& n, long long r, long long c) { put(n + ".weight_packed", "U8", {r, c / 2}), put(n + ".weight_scale", "F16", {r, c / WGRP}), put(n + ".weight_offset", "F16", {r, c / WGRP}); };
    auto mlp = [&](const std::string& p) { q4(p + "mlp.gate_proj", FF, H), q4(p + "mlp.up_proj", FF, H), q4(p + "mlp.down_proj", H, FF); };
    if (!drafter) {
        const std::string lm = "model.language_model.";
        q4(lm + "embed_tokens", VOCAB, H), q4("lm_head", VOCAB, H), put(lm + "norm.weight", "BF16", {H});
        for (int l = 0; l < NL; l++) {
            const std::string p = lm + "layers." + std::to_string(l) + ".";
            q4(p + "self_attn.q_proj", QW, H), q4(p + "self_attn.k_proj", KW, H), q4(p + "self_attn.v_proj", KW, H), q4(p + "self_attn.gate_proj", QW, H), q4(p + "self_attn.o_proj", H, QW), mlp(p);
            for (const char* n : {"input", "post_attention", "pre_feedforward", "post_feedforward"}) put(p + n + "_layernorm.weight", "BF16", {H});
        }
        return;
    }
    q4("fc", H, DL * H), put("hidden_norm.weight", "BF16", {H}), put("norm.weight", "BF16", {H}), put("candidate_selector.hidden_projection.weight", "BF16", {256, H});
    for (const char* n : {"predecessor", "successor"}) put(std::string("candidate_selector.") + n + "_codebook", "BF16", {VOCAB, 256});
    for (int l = 0; l < DL; l++) {
        const std::string p = "layers." + std::to_string(l) + ".";
        q4(p + "self_attn.q_proj", QW, H), q4(p + "self_attn.k_proj", DKH * HD, H), q4(p + "self_attn.v_proj", DKH * HD, H), q4(p + "self_attn.o_proj", H, QW), mlp(p);
        for (const char* n : {"q", "k"}) put(p + "self_attn." + n + "_norm.weight", "BF16", {HD});
        for (const char* n : {"input", "post_attention"}) put(p + n + "_layernorm.weight", "BF16", {H});
        for (const char* n : {"attention", "mlp"}) put(p + n + "_conv.base_kernel", "BF16", {2, 2, H}), put(p + n + "_conv.kernel_projection.weight", "BF16", {4 * H / 16, H});
    }
}
}  // namespace muse
