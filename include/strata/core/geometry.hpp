// include/strata/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shape the kernels are compiled for.
//
// A model file's geometry is read from its own metadata (`strata::read_geometry`, gguf_reader.hpp), and the
// engine passes that struct everywhere it needs a dimension.  The CUDA/HIP kernels still fix most of these
// numbers at compile time (`constexpr int N = 2560` and the like); `kCompiledGeometry` is that shape, written
// once, and each kernel that pins a number `static_assert`s it against this struct.  So a kernel and this file
// cannot drift apart without the build failing, and a model file of another shape is refused at load with the
// metadata key that differs (`strata::geometry_unsupported`) instead of mis-running.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "strata/artifact/model_family.hpp"

#include <cstdint>
#include <string_view>

namespace strata::core {

/// Every field is a number a kernel depends on, so a change to the compiled values is a change to a kernel
/// contract and not a tuning knob.  The defaults are Qwen3.8-Flash-Next's (qwen4exp), the shape the kernels
/// are compiled for; the GGUF key each field is read from is named beside it.
struct ModelGeometry {
    int64_t n_embd = 2560;          ///< embedding_length
    int64_t n_layers = 48;          ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = 4;       ///< full_attention_interval: every 4th layer is full attention, 3, 7, ... 47
    int64_t n_vocab = 248320;       ///< the length of tokenizer.ggml.tokens
    double rms_eps = 1e-6;          ///< attention.layer_norm_rms_epsilon

    // GDN (36 layers)
    int64_t ssm_state_size = 128;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = 16;            ///< ssm.group_count
    int64_t ssm_v_heads = 48;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48, derived
    int64_t ssm_value_dim = 6144;        ///< ssm.inner_size, 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;            ///< attention.head_count
    int64_t n_head_kv = 2;          ///< attention.head_count_kv
    int64_t head_dim = 256;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = 64;             ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = 4;        ///< attention.indexer.head_count
    int64_t idx_key_dim = 128;      ///< attention.indexer.key_length
    int64_t idx_block = 4;          ///< the non-zero attention.compress_ratios entry: one pooled key per 4 cells
    int64_t idx_top_k = 2048;       ///< attention.indexer.top_k: cells of selection budget

    // gated residual, on every layer
    int64_t hc = 4;                 ///< hyper_connection.count
    int64_t hc_lr = 320;            ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = 512;         ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = 10;     ///< expert_used_count
    int64_t n_ff = 640;             ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep Flash-Next's values
    int64_t n_ff_shexp = 640;       ///< the shared expert's FFN width (qwen4exp: equal to n_ff, read_geometry checks)
    ModelFamily family = ModelFamily::Qwen4Exp;
    int64_t n_mtp_layers = 0;       ///< MTP blocks inside the model file, after the trunk (qwen35moe: blk.40)

    // PLE n-gram prelude (qwen4exp); appended, so Flash-Next's earlier fields keep their places
    int64_t ple_layer = 1;          ///< 0-based layer whose input gets the PLE block (blk.N.ple_*; HF ple_layer_ids [2] = "before layer 2")
    int64_t ple_head_dim = 160;     ///< embedding_length_per_layer_input: one table row
    int64_t ple_ngram = 3;          ///< ple.ngram_size
    int64_t ple_heads_per_ngram = 8;///< ple.heads_per_ngram
    int64_t ple_conv = 4;           ///< ple.conv_kernel
    /// True when the file ships the shared expert fused into the routed tensors as expert index n_expert
    /// (expert_count = n_expert + 1, expert_used_count = top-k + 1); the loader splits it out.
    bool shexp_fused = false;

    constexpr bool has_indexer() const { return idx_q_heads > 0; }              ///< false: dense attention only
    constexpr bool has_hyper_connections() const { return hc > 0; }             ///< false: plain pre-norm residual
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
    constexpr int64_t ple_n_heads() const { return (ple_ngram - 1) * ple_heads_per_ngram; }
    constexpr int64_t ple_embed_dim() const { return ple_n_heads() * ple_head_dim; }   ///< = n_embd
};

/// Qwen3.8-Flash-Next (the defaults above).
inline constexpr ModelGeometry kFlashNextGeometry{};

/// Qwen4-35B-A3B, from pre-release information, unconfirmed.  hidden 2048, 40 layers (3 GDN + 1 QSA), QSA 16 q / 2 kv
/// heads of 256 (GQA 8), indexer 4 x 128 / block 4 / top-2048, HC 4 x low-rank 256, 256 experts top-8, expert and
/// shared FFN 512, PLE 16 heads x 128.  The GDN head counts were not in the pre-release information: 16 k / 32 v heads (Qwen3.5-35B's)
/// is a guess, the first thing to check against the real config.
inline constexpr ModelGeometry make_qwen4_35b_geometry() {
    ModelGeometry g{};
    g.n_embd = 2048;
    g.n_layers = 40;
    g.ssm_v_heads = 32;
    g.ssm_value_dim = 128 * 32;
    g.ssm_conv_channels = 2 * 128 * 16 + 128 * 32;
    g.n_head = 16;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.ple_head_dim = 128;
    g.n_mtp_layers = 1;   // the MTP draft layer, if the converter keeps it in the file (nextn_predict_layers)
    return g;
}
inline constexpr ModelGeometry kQwen4_35BGeometry = make_qwen4_35b_geometry();

/// Every shape one of this engine's builds can be compiled for; `kCompiledGeometry` is the one THIS build is.
/// A build is one shape (no run-time dispatch): the default build is Flash-Next, byte for byte what it was before
/// the shape set existed; `-DSTRATA_SHAPE=qwen4_35b` (STRATA_SHAPE_QWEN4_35B) builds the Qwen4-35B edition.
inline constexpr ModelGeometry kCompiledShapes[] = {kFlashNextGeometry, kQwen4_35BGeometry};
inline constexpr const char* kCompiledShapeNames[] = {"Qwen3.8-Flash-Next", "Qwen4-35B-A3B"};

/// The shape the kernels are compiled for.  A kernel that fixes a dimension at compile time asserts it here.
#if defined(STRATA_SHAPE_QWEN4_35B)
inline constexpr ModelGeometry kCompiledGeometry = kQwen4_35BGeometry;
inline constexpr int kCompiledShapeIndex = 1;
#else
inline constexpr ModelGeometry kCompiledGeometry{};
inline constexpr int kCompiledShapeIndex = 0;
#endif

/// " (it is the <name> shape: run the build compiled for it)" when `g` matches another shape of the set on the
/// fields that tell the shapes apart, else "".  For messages only.
inline const char* other_shape_hint(const ModelGeometry& g) {
    for (int i = 0; i < (int) (sizeof kCompiledShapes / sizeof kCompiledShapes[0]); ++i) {
        const ModelGeometry& c = kCompiledShapes[i];
        if (i != kCompiledShapeIndex && g.n_embd == c.n_embd && g.n_layers == c.n_layers && g.n_head == c.n_head && g.hc_lr == c.hc_lr &&
            g.n_ff == c.n_ff)
            return i == 0 ? " (it is the Qwen3.8-Flash-Next shape: run the default build)"
                          : " (it is the Qwen4-35B-A3B shape: run the -DSTRATA_SHAPE=qwen4_35b build)";
    }
    return "";
}

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and `read_geometry` checks that the two agree.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

/// Whether a GGUF tensor name belongs to the trunk this build runs: a `blk.<l>.` tensor with l past the compiled shape's
/// layers is an in-file MTP block (Qwen4-35B-A3B's blk.40), which the drafter loads from its own runtime instead.
/// Names without the `blk.` prefix (token_embd, output, per_layer_token_embd) are always the trunk's.
inline bool is_trunk_tensor(std::string_view name, int64_t n_trunk = kCompiledGeometry.n_layers) {
    if (name.substr(0, 4) != "blk.") return true;
    int64_t l = 0;
    size_t i = 4;
    if (i >= name.size() || name[i] < '0' || name[i] > '9') return true;
    for (; i < name.size() && name[i] >= '0' && name[i] <= '9'; ++i) l = l * 10 + (name[i] - '0');
    return l < n_trunk;
}

/// The verify window's shape check beyond the fused HC read (verify.cpp): top-k is the compiled shape's (Flash-Next 10,
/// Qwen4-35B 8 - a literal 10 here refused every 35B layer-split start), and the GDN state/conv the kernels are written for.
inline bool verify_shape_ok(const ModelGeometry& g, int64_t top_k) {
    return top_k == kCompiledGeometry.n_expert_used && g.ssm_state_size == 128 && g.ssm_d_conv == 4;
}

}  // namespace strata::core
