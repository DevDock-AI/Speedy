// include/strata/core/lora.hpp - load-time GGUF LoRA adapter loader and FP32 weight merger.
//
// Reads standard llama.cpp-format GGUF LoRA adapters (`general.type = "adapter"`, `adapter.type = "lora"`,
// `*.lora_a` / `*.lora_b` pairs with optional `adapter.lora.alpha`) and merges them into model weights once at
// load time so steady-state decode and prefill run with zero runtime LoRA overhead.
//
// Handles:
//   * 2D dense / attention / shared-expert / head / embedding projections
//   * Fused Qwen4 LoRA tensors split to match Strata's unpacked names (`attn_qkv_gate.weight`,
//     `ssm_beta_alpha.weight`, `hc_{attn,ffn}_down_inject.weight`) while keeping the original fused rank for
//     `alpha / rank` scaling (matching llama.cpp's convert_lora_to_gguf.py)
//   * 3D MoE routed expert LoRAs (`blk.L.ffn_{gate,up,down}_exps.weight`)
//   * Additive stacking of multiple `--lora` / `--lora-scaled` adapters
//
// CPU-only and platform-portable (no CUDA/HIP or POSIX-only dependencies), so unit tests run everywhere.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

struct LoraStats {
    size_t adapters = 0;
    size_t raw_pairs = 0;
    size_t dense_targets = 0;
    size_t expert_targets = 0;
    double load_ms = 0.0;
};

class LoraSet {
public:
    LoraSet() = default;
    ~LoraSet() = default;
    LoraSet(const LoraSet&) = delete;
    LoraSet& operator=(const LoraSet&) = delete;

    /// Load and validate one or more GGUF LoRA adapters for the given model geometry.
    /// `splits` may be passed from the base GGUF (`GgufFile::merged_splits()`); when empty, Qwen4Exp
    /// split rules are derived from `g`.
    bool load(const std::vector<LoraSpec>& specs, const ModelGeometry& g, std::string& err,
              const std::vector<strata::GgufFile::MergedSplit>& splits = {});

    bool empty() const { return specs_.empty(); }
    const std::vector<LoraSpec>& specs() const { return specs_; }
    const LoraStats& stats() const { return stats_; }

    /// 2D dense / native / head / embedding queries.
    bool has(const std::string& name) const;
    bool has_nonzero(const std::string& name) const;
    void mark_applied(const std::string& name);

    /// Apply all stacked 2D LoRA deltas for `name` onto row-major FP32 matrix `w` of shape [ne0, ne1]
    /// (ne1 rows of ne0 contiguous elements). Marks `name` as applied.
    bool apply_2d_f32(const std::string& name, float* w, int64_t ne0, int64_t ne1, std::string& err);

    /// Apply stacked 2D LoRA deltas for vocabulary/output row slice [row0, row1) onto `w` of shape
    /// [ne0, row1 - row0]. Used by NativeHead::load_rows. Marks `name` as applied.
    bool apply_2d_rows_f32(const std::string& name, float* w, int64_t ne0, int64_t row0, int64_t row1,
                           std::string& err);

    /// 3D MoE routed expert queries (role: 0 = gate, 1 = up, 2 = down).
    bool has_any_experts() const { return !experts_.empty(); }
    bool has_nonzero_experts() const;
    bool has_expert(int64_t layer, int role) const;
    bool has_nonzero_expert(int64_t layer, int role) const;
    void mark_expert_applied(int64_t layer, int role);

    /// Apply all stacked 3D expert LoRA deltas for (layer, role, expert) onto row-major FP32 matrix `w`
    /// of shape [ne0, ne1]. Safe to call concurrently from multiple worker threads for distinct experts.
    bool apply_expert_f32(int64_t layer, int role, int64_t expert, float* w, int64_t ne0, int64_t ne1,
                          std::string& err);

    /// Verify every loaded LoRA target was consumed by at least one weight loader.
    /// Returns false with a list of unapplied targets when any adapter tensor was never applied.
    bool verify_all_applied(std::string& err) const;

    /// Free decoded FP32 adapter buffers after startup loading finishes (preserving specs and stats).
    /// Set `keep_output_head = true` when --prefill-head-alias may reload NativeHead mid-serve.
    void release_weights(bool keep_output_head = false);

    /// Human-readable one-line startup summary.
    std::string summary() const;

    /// Derive Qwen4Exp merged-tensor split rules from ModelGeometry (matches GgufFile::merged_splits).
    static std::vector<strata::GgufFile::MergedSplit> splits_for_geometry(const ModelGeometry& g);

private:
    struct Term2D {
        std::shared_ptr<std::vector<float>> a;
        std::shared_ptr<std::vector<float>> b;
        int64_t in_dim = 0;         ///< ne0 of W (or n_embd for token_embd)
        int64_t out_dim = 0;        ///< ne1 of W (or n_vocab for token_embd)
        int64_t rank = 0;
        int64_t b_row_offset = 0;   ///< starting row in B for split fused tensors
        float scale = 0.0f;         ///< adapter_scale * (alpha ? alpha / rank : 1)
        bool is_token_embd = false; ///< token_embd.weight uses llama.cpp's [rank, vocab] x [rank, embd] layout
    };

    struct Target2D {
        std::vector<Term2D> terms;
        std::unique_ptr<std::atomic<bool>> applied = std::make_unique<std::atomic<bool>>(false);
    };

    struct Term3D {
        std::shared_ptr<std::vector<float>> a;   ///< [in, rank, n_exp]
        std::shared_ptr<std::vector<float>> b;   ///< [rank, out, n_exp]
        int64_t in_dim = 0;
        int64_t out_dim = 0;
        int64_t rank = 0;
        int64_t n_expert = 0;
        float scale = 0.0f;
    };

    struct Target3D {
        std::string name;
        std::vector<Term3D> terms;
        std::unique_ptr<std::atomic<bool>> applied = std::make_unique<std::atomic<bool>>(false);
    };

    static uint64_t expert_key(int64_t layer, int role) {
        return (static_cast<uint64_t>(layer) << 4) | static_cast<uint64_t>(role & 0xF);
    }

    std::vector<LoraSpec> specs_;
    LoraStats stats_;
    std::unordered_map<std::string, Target2D> dense_;
    std::unordered_map<uint64_t, Target3D> experts_;
};

}  // namespace strata::core
