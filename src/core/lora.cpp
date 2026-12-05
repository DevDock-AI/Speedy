// src/core/lora.cpp - load-time GGUF LoRA adapter loader and FP32 weight merger.
#include "strata/core/lora.hpp"

#include "strata/artifact/model_family.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <thread>
#include <utility>

namespace strata::core {
namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool decode_lora_tensor_f32(const strata::GgufFile& gguf, const strata::TensorInfo& t,
                            std::vector<float>& out, std::string& err) {
    if (t.shape.empty()) {
        err = "LoRA tensor '" + t.name + "' has empty shape";
        return false;
    }
    uint64_t elems = 1;
    for (uint64_t d : t.shape) {
        if (d == 0 || elems > (std::numeric_limits<uint64_t>::max)() / d) {
            err = "LoRA tensor '" + t.name + "' has invalid shape";
            return false;
        }
        elems *= d;
    }
    const uint64_t payload = gguf.file_size() - gguf.data_start();
    const uint64_t nbytes = strata::tensor_payload_bytes(t);
    if (nbytes == 0 || t.offset > payload || nbytes > payload - t.offset) {
        err = "LoRA tensor '" + t.name + "' payload is out of bounds or truncated";
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(gguf.tensor_data(t));
    out.resize((size_t) elems);
    if (t.type == 0) {   // F32
        if (nbytes != elems * 4) {
            err = "LoRA tensor '" + t.name + "' F32 byte size mismatch";
            return false;
        }
        std::memcpy(out.data(), src, (size_t) nbytes);
        return true;
    }
    if (t.type == 1) {   // F16
        if (nbytes != elems * 2) {
            err = "LoRA tensor '" + t.name + "' F16 byte size mismatch";
            return false;
        }
        for (uint64_t i = 0; i < elems; ++i) {
            uint16_t h;
            std::memcpy(&h, src + i * 2, 2);
            out[(size_t) i] = strata::kernels::f32_from_f16(h);
        }
        return true;
    }
    if (t.type == 30) {  // BF16
        if (nbytes != elems * 2) {
            err = "LoRA tensor '" + t.name + "' BF16 byte size mismatch";
            return false;
        }
        for (uint64_t i = 0; i < elems; ++i) {
            uint16_t h;
            std::memcpy(&h, src + i * 2, 2);
            out[(size_t) i] = strata::kernels::f32_from_bf16(h);
        }
        return true;
    }
    err = "LoRA tensor '" + t.name + "' uses unsupported type " +
          std::string(strata::ggml_type_name(t.type)) + " (expected F32, F16, or BF16)";
    return false;
}

bool parse_expert_tensor_name(const std::string& name, int64_t& layer, int& role) {
    if (name.rfind("blk.", 0) != 0) return false;
    char* end = nullptr;
    const long long l = std::strtoll(name.c_str() + 4, &end, 10);
    if (end == name.c_str() + 4 || *end != '.' || l < 0) return false;
    const char* rest = end + 1;
    if (std::strcmp(rest, "ffn_gate_exps.weight") == 0) {
        layer = (int64_t) l;
        role = 0;
        return true;
    }
    if (std::strcmp(rest, "ffn_up_exps.weight") == 0) {
        layer = (int64_t) l;
        role = 1;
        return true;
    }
    if (std::strcmp(rest, "ffn_down_exps.weight") == 0) {
        layer = (int64_t) l;
        role = 2;
        return true;
    }
    return false;
}

const char* role_shexp_name(int role) {
    switch (role) {
    case 0: return "ffn_gate_shexp.weight";
    case 1: return "ffn_up_shexp.weight";
    case 2: return "ffn_down_shexp.weight";
    default: return "";
    }
}

void add_low_rank_rows(float* w, int64_t in_dim, int64_t row_count,
                       const float* a, const float* b_base, int64_t rank, float scale) {
    if (scale == 0.0f || row_count <= 0 || in_dim <= 0 || rank <= 0) return;

    auto worker = [&](int64_t r0, int64_t r1) {
        for (int64_t o = r0; o < r1; ++o) {
            float* w_row = w + o * in_dim;
            const float* b_row = b_base + o * rank;
            for (int64_t r = 0; r < rank; ++r) {
                const float sb = scale * b_row[r];
                if (sb == 0.0f) continue;
                const float* a_row = a + r * in_dim;
                for (int64_t k = 0; k < in_dim; ++k) {
                    w_row[k] += sb * a_row[k];
                }
            }
        }
    };

    const uint64_t work = (uint64_t) row_count * (uint64_t) in_dim * (uint64_t) rank;
    const unsigned hw = (std::max)(1u, std::thread::hardware_concurrency());
    const unsigned nt = (work >= (1ull << 21) && row_count >= 64) ? (std::min)(hw, 16u) : 1u;
    if (nt <= 1u) {
        worker(0, row_count);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        const int64_t r0 = row_count * (int64_t) t / (int64_t) nt;
        const int64_t r1 = row_count * (int64_t) (t + 1) / (int64_t) nt;
        if (r0 < r1) threads.emplace_back(worker, r0, r1);
    }
    for (auto& th : threads) th.join();
}

void add_token_embd_rows(float* w, int64_t n_embd, int64_t row0, int64_t row_count,
                         const float* a, const float* b, int64_t rank, float scale) {
    if (scale == 0.0f || row_count <= 0 || n_embd <= 0 || rank <= 0) return;

    // llama.cpp token_embd LoRA layout:
    //   A has shape [rank, n_vocab] -> row v is A[v * rank .. v * rank + rank)
    //   B has shape [rank, n_embd]  -> col k is B[k * rank .. k * rank + rank)
    //   delta[v, k] = scale * dot(A[v, :], B[k, :])
    auto worker = [&](int64_t r0, int64_t r1) {
        for (int64_t i = r0; i < r1; ++i) {
            const int64_t v = row0 + i;
            float* w_row = w + i * n_embd;
            const float* a_row = a + v * rank;
            for (int64_t k = 0; k < n_embd; ++k) {
                const float* b_col = b + k * rank;
                float acc = 0.0f;
                for (int64_t r = 0; r < rank; ++r) acc += a_row[r] * b_col[r];
                w_row[k] += scale * acc;
            }
        }
    };

    const uint64_t work = (uint64_t) row_count * (uint64_t) n_embd * (uint64_t) rank;
    const unsigned hw = (std::max)(1u, std::thread::hardware_concurrency());
    const unsigned nt = (work >= (1ull << 21) && row_count >= 64) ? (std::min)(hw, 16u) : 1u;
    if (nt <= 1u) {
        worker(0, row_count);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        const int64_t r0 = row_count * (int64_t) t / (int64_t) nt;
        const int64_t r1 = row_count * (int64_t) (t + 1) / (int64_t) nt;
        if (r0 < r1) threads.emplace_back(worker, r0, r1);
    }
    for (auto& th : threads) th.join();
}

}  // namespace

std::vector<strata::GgufFile::MergedSplit> LoraSet::splits_for_geometry(const ModelGeometry& g) {
    if (g.family != strata::ModelFamily::Qwen4Exp) return {};
    std::vector<strata::GgufFile::MergedSplit> out;
    if (g.ssm_state_size > 0 && g.ssm_k_heads > 0 && g.ssm_value_dim > 0 &&
        g.ssm_value_dim % g.ssm_state_size == 0) {
        const uint64_t qkv = (uint64_t) (2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim);
        const uint64_t inner = (uint64_t) g.ssm_value_dim;
        const uint64_t beta = (uint64_t) (g.ssm_value_dim / g.ssm_state_size);
        out.push_back({"attn_qkv_gate.weight", {{"attn_qkv.weight", qkv}, {"attn_gate.weight", inner}}});
        out.push_back({"ssm_beta_alpha.weight", {{"ssm_beta.weight", beta}, {"ssm_alpha.weight", beta}}});
    }
    if (g.hc > 0 && g.hc_lr > 0) {
        const uint64_t lr = (uint64_t) g.hc_lr;
        const uint64_t hc = (uint64_t) g.hc;
        out.push_back({"hc_attn_down_inject.weight", {{"hc_attn_down.weight", lr}, {"hc_attn_inject.weight", hc}}});
        out.push_back({"hc_ffn_down_inject.weight", {{"hc_ffn_down.weight", lr}, {"hc_ffn_inject.weight", hc}}});
    }
    return out;
}

bool LoraSet::load(const std::vector<LoraSpec>& specs, const ModelGeometry& g, std::string& err,
                   const std::vector<strata::GgufFile::MergedSplit>& splits_in) {
    specs_.clear();
    dense_.clear();
    experts_.clear();
    stats_ = LoraStats{};
    if (specs.empty()) return true;

    const double t0 = now_ms();
    const std::vector<strata::GgufFile::MergedSplit> splits =
        splits_in.empty() ? splits_for_geometry(g) : splits_in;

    for (const auto& spec : specs) {
        if (spec.path.empty()) {
            err = "LoRA adapter path is empty";
            return false;
        }
        if (!std::isfinite(spec.scale)) {
            err = "LoRA adapter '" + spec.path + "' has non-finite scale";
            return false;
        }
        try {
            strata::GgufFile gguf(spec.path);

            const auto* gtype = gguf.get("general.type");
            if (!gtype || gtype->type != strata::MetaType::STRING || gtype->s != "adapter") {
                err = "LoRA '" + spec.path + "': expected general.type = \"adapter\"";
                return false;
            }
            const auto* atype = gguf.get("adapter.type");
            if (!atype || atype->type != strata::MetaType::STRING || atype->s != "lora") {
                err = "LoRA '" + spec.path + "': expected adapter.type = \"lora\"";
                return false;
            }
            if (const auto* arch = gguf.get("general.architecture");
                arch && arch->type == strata::MetaType::STRING && !arch->s.empty()) {
                const strata::ModelFamily af = strata::model_family_from_arch(arch->s);
                if (af != g.family) {
                    err = "LoRA '" + spec.path + "': architecture '" + arch->s +
                          "' does not match base model architecture '" +
                          strata::model_family_arch(g.family) + "'";
                    return false;
                }
            }
            float alpha = 0.0f;
            if (const auto* av = gguf.get("adapter.lora.alpha")) {
                if (!av->is_num()) {
                    err = "LoRA '" + spec.path + "': adapter.lora.alpha is not numeric";
                    return false;
                }
                alpha = (float) av->num();
                if (!std::isfinite(alpha)) {
                    err = "LoRA '" + spec.path + "': adapter.lora.alpha is not finite";
                    return false;
                }
            }

            struct Pair {
                const strata::TensorInfo* a = nullptr;
                const strata::TensorInfo* b = nullptr;
            };
            std::unordered_map<std::string, Pair> pairs;
            std::vector<std::string> order;

            for (const auto& t : gguf.tensors()) {
                if (ends_with(t.name, ".lora_a")) {
                    const std::string base = t.name.substr(0, t.name.size() - 7);
                    auto& p = pairs[base];
                    if (p.a != nullptr) {
                        err = "LoRA '" + spec.path + "': duplicate tensor '" + t.name + "'";
                        return false;
                    }
                    if (p.b == nullptr) order.push_back(base);
                    p.a = &t;
                } else if (ends_with(t.name, ".lora_b")) {
                    const std::string base = t.name.substr(0, t.name.size() - 7);
                    auto& p = pairs[base];
                    if (p.b != nullptr) {
                        err = "LoRA '" + spec.path + "': duplicate tensor '" + t.name + "'";
                        return false;
                    }
                    if (p.a == nullptr) order.push_back(base);
                    p.b = &t;
                } else {
                    err = "LoRA '" + spec.path + "': unexpected tensor '" + t.name +
                          "' (expected *.lora_a / *.lora_b pairs)";
                    return false;
                }
            }
            if (order.empty()) {
                err = "LoRA '" + spec.path + "': file contains no LoRA tensor pairs";
                return false;
            }

            for (const std::string& base : order) {
                const Pair& p = pairs.at(base);
                if (!p.a || !p.b) {
                    err = "LoRA '" + spec.path + "': incomplete pair for '" + base +
                          "' (missing " + (!p.a ? "lora_a" : "lora_b") + ")";
                    return false;
                }
                if (p.a->shape.size() != p.b->shape.size() ||
                    (p.a->shape.size() != 2 && p.a->shape.size() != 3)) {
                    err = "LoRA '" + spec.path + "': tensor '" + base +
                          "' has unsupported rank/ndims (" + std::to_string(p.a->shape.size()) +
                          " vs " + std::to_string(p.b->shape.size()) + "; expected 2D or 3D)";
                    return false;
                }

                auto a_buf = std::make_shared<std::vector<float>>();
                auto b_buf = std::make_shared<std::vector<float>>();
                if (!decode_lora_tensor_f32(gguf, *p.a, *a_buf, err) ||
                    !decode_lora_tensor_f32(gguf, *p.b, *b_buf, err)) {
                    return false;
                }

                const bool is_token_embd = (base == "token_embd.weight");
                if (p.a->shape.size() == 2) {
                    int64_t in_dim = 0, out_dim = 0, rank = 0;
                    if (is_token_embd) {
                        // llama.cpp token_embd LoRA: A=[rank, n_vocab], B=[rank, n_embd]
                        if (p.a->shape[0] != p.b->shape[0]) {
                            err = "LoRA '" + spec.path + "': token_embd rank mismatch (" +
                                  std::to_string(p.a->shape[0]) + " vs " + std::to_string(p.b->shape[0]) + ")";
                            return false;
                        }
                        rank = (int64_t) p.b->shape[0];
                        in_dim = (int64_t) p.b->shape[1];
                        out_dim = (int64_t) p.a->shape[1];
                    } else {
                        if (p.a->shape[1] != p.b->shape[0]) {
                            err = "LoRA '" + spec.path + "': '" + base + "' rank mismatch (lora_a ne1=" +
                                  std::to_string(p.a->shape[1]) + " vs lora_b ne0=" +
                                  std::to_string(p.b->shape[0]) + ")";
                            return false;
                        }
                        in_dim = (int64_t) p.a->shape[0];
                        rank = (int64_t) p.b->shape[0];
                        out_dim = (int64_t) p.b->shape[1];
                    }
                    if (rank <= 0 || in_dim <= 0 || out_dim <= 0) {
                        err = "LoRA '" + spec.path + "': '" + base + "' has non-positive dimensions";
                        return false;
                    }
                    const float eff_scale = (alpha != 0.0f) ? (spec.scale * alpha / (float) rank) : spec.scale;

                    // Check if this 2D tensor is a fused Qwen4 tensor that Strata splits into two targets.
                    bool did_split = false;
                    if (!is_token_embd && base.rfind("blk.", 0) == 0) {
                        for (const auto& sp : splits) {
                            if (base.size() <= sp.suffix.size() ||
                                base.compare(base.size() - sp.suffix.size(), sp.suffix.size(), sp.suffix) != 0) {
                                continue;
                            }
                            uint64_t total_rows = 0;
                            for (const auto& pr : sp.parts) total_rows += pr.second;
                            if ((uint64_t) out_dim != total_rows) {
                                err = "LoRA '" + spec.path + "': fused tensor '" + base + "' has " +
                                      std::to_string(out_dim) + " output rows, expected " +
                                      std::to_string(total_rows);
                                return false;
                            }
                            const std::string prefix = base.substr(0, base.size() - sp.suffix.size());
                            int64_t row_off = 0;
                            for (const auto& pr : sp.parts) {
                                Term2D term;
                                term.a = a_buf;
                                term.b = b_buf;
                                term.in_dim = in_dim;
                                term.out_dim = (int64_t) pr.second;
                                term.rank = rank;
                                term.b_row_offset = row_off;
                                term.scale = eff_scale;
                                term.is_token_embd = false;
                                dense_[prefix + pr.first].terms.push_back(std::move(term));
                                row_off += (int64_t) pr.second;
                            }
                            did_split = true;
                            break;
                        }
                    }
                    if (!did_split) {
                        Term2D term;
                        term.a = a_buf;
                        term.b = b_buf;
                        term.in_dim = in_dim;
                        term.out_dim = out_dim;
                        term.rank = rank;
                        term.b_row_offset = 0;
                        term.scale = eff_scale;
                        term.is_token_embd = is_token_embd;
                        dense_[base].terms.push_back(std::move(term));
                    }
                } else {
                    // 3D MoE expert tensor: A=[in, rank, n_exp], B=[rank, out, n_exp]
                    int64_t layer = -1;
                    int role = -1;
                    if (!parse_expert_tensor_name(base, layer, role)) {
                        err = "LoRA '" + spec.path + "': unsupported 3D tensor '" + base +
                              "' (expected blk.<L>.ffn_{gate,up,down}_exps.weight)";
                        return false;
                    }
                    if (layer < 0 || layer >= g.n_layers) {
                        err = "LoRA '" + spec.path + "': 3D expert tensor '" + base +
                              "' layer " + std::to_string(layer) + " is outside model block_count " +
                              std::to_string(g.n_layers);
                        return false;
                    }
                    if (p.a->shape[1] != p.b->shape[0] || p.a->shape[2] != p.b->shape[2]) {
                        err = "LoRA '" + spec.path + "': 3D tensor '" + base + "' shape mismatch";
                        return false;
                    }
                    const int64_t in_dim = (int64_t) p.a->shape[0];
                    const int64_t rank = (int64_t) p.b->shape[0];
                    const int64_t out_dim = (int64_t) p.b->shape[1];
                    const int64_t n_exp = (int64_t) p.a->shape[2];
                    const bool fused_shexp = g.shexp_fused && (n_exp == g.n_expert + 1);
                    if (n_exp != g.n_expert && !fused_shexp) {
                        err = "LoRA '" + spec.path + "': '" + base + "' has " + std::to_string(n_exp) +
                              " experts, base model has " + std::to_string(g.n_expert);
                        return false;
                    }
                    const int64_t exp_in = (role == 2) ? g.n_ff : g.n_embd;
                    const int64_t exp_out = (role == 2) ? g.n_embd : g.n_ff;
                    if (in_dim != exp_in || out_dim != exp_out) {
                        err = "LoRA '" + spec.path + "': '" + base + "' has shape [" +
                              std::to_string(in_dim) + ", " + std::to_string(out_dim) +
                              "], expected [" + std::to_string(exp_in) + ", " + std::to_string(exp_out) + "]";
                        return false;
                    }
                    const float eff_scale = (alpha != 0.0f) ? (spec.scale * alpha / (float) rank) : spec.scale;

                    // If the model fuses the shared expert as slice g.n_expert, also route that slice to the
                    // unpacked shared-expert 2D target (`blk.<L>.ffn_<role>_shexp.weight`).
                    if (fused_shexp) {
                        const size_t a_stride = (size_t) in_dim * (size_t) rank;
                        const size_t b_stride = (size_t) rank * (size_t) out_dim;
                        auto sa = std::make_shared<std::vector<float>>(
                            a_buf->begin() + (ptrdiff_t) ((size_t) g.n_expert * a_stride),
                            a_buf->begin() + (ptrdiff_t) ((size_t) (g.n_expert + 1) * a_stride));
                        auto sb = std::make_shared<std::vector<float>>(
                            b_buf->begin() + (ptrdiff_t) ((size_t) g.n_expert * b_stride),
                            b_buf->begin() + (ptrdiff_t) ((size_t) (g.n_expert + 1) * b_stride));
                        Term2D sterm;
                        sterm.a = std::move(sa);
                        sterm.b = std::move(sb);
                        sterm.in_dim = in_dim;
                        sterm.out_dim = out_dim;
                        sterm.rank = rank;
                        sterm.b_row_offset = 0;
                        sterm.scale = eff_scale;
                        sterm.is_token_embd = false;
                        dense_["blk." + std::to_string(layer) + "." + role_shexp_name(role)]
                            .terms.push_back(std::move(sterm));
                    }

                    Term3D term;
                    term.a = std::move(a_buf);
                    term.b = std::move(b_buf);
                    term.in_dim = in_dim;
                    term.out_dim = out_dim;
                    term.rank = rank;
                    term.n_expert = g.n_expert;
                    term.scale = eff_scale;
                    auto& entry = experts_[expert_key(layer, role)];
                    if (entry.name.empty()) entry.name = base;
                    entry.terms.push_back(std::move(term));
                }
                ++stats_.raw_pairs;
            }
            specs_.push_back(spec);
            ++stats_.adapters;
        } catch (const std::exception& e) {
            err = "LoRA '" + spec.path + "': " + e.what();
            return false;
        }
    }

    stats_.dense_targets = dense_.size();
    stats_.expert_targets = experts_.size();
    stats_.load_ms = now_ms() - t0;
    return true;
}

bool LoraSet::has(const std::string& name) const {
    return dense_.find(name) != dense_.end();
}

bool LoraSet::has_nonzero(const std::string& name) const {
    const auto it = dense_.find(name);
    if (it == dense_.end()) return false;
    for (const auto& t : it->second.terms) {
        if (t.scale != 0.0f) return true;
    }
    return false;
}

void LoraSet::mark_applied(const std::string& name) {
    const auto it = dense_.find(name);
    if (it != dense_.end()) it->second.applied->store(true, std::memory_order_relaxed);
}

bool LoraSet::apply_2d_f32(const std::string& name, float* w, int64_t ne0, int64_t ne1, std::string& err) {
    return apply_2d_rows_f32(name, w, ne0, 0, ne1, err);
}

bool LoraSet::apply_2d_rows_f32(const std::string& name, float* w, int64_t ne0, int64_t row0, int64_t row1,
                                std::string& err) {
    const auto it = dense_.find(name);
    if (it == dense_.end()) return true;
    if (row0 < 0 || row1 < row0) {
        err = "LoRA '" + name + "': invalid row slice [" + std::to_string(row0) + ", " +
              std::to_string(row1) + ")";
        return false;
    }
    const int64_t nrows = row1 - row0;
    for (const auto& t : it->second.terms) {
        if (t.in_dim != ne0 || row1 > t.out_dim) {
            err = "LoRA '" + name + "': shape mismatch (adapter [" + std::to_string(t.in_dim) + ", " +
                  std::to_string(t.out_dim) + "] vs weight ne0=" + std::to_string(ne0) +
                  ", row1=" + std::to_string(row1) + ")";
            return false;
        }
        if (t.scale == 0.0f) continue;
        if (!t.a || !t.b) {
            err = "LoRA '" + name + "': adapter weights were already released";
            return false;
        }
        if (t.is_token_embd) {
            add_token_embd_rows(w, ne0, row0, nrows, t.a->data(), t.b->data(), t.rank, t.scale);
        } else {
            const float* b_ptr = t.b->data() + (t.b_row_offset + row0) * t.rank;
            add_low_rank_rows(w, ne0, nrows, t.a->data(), b_ptr, t.rank, t.scale);
        }
    }
    it->second.applied->store(true, std::memory_order_relaxed);
    return true;
}

bool LoraSet::has_nonzero_experts() const {
    for (const auto& kv : experts_) {
        for (const auto& t : kv.second.terms) {
            if (t.scale != 0.0f) return true;
        }
    }
    return false;
}

bool LoraSet::has_expert(int64_t layer, int role) const {
    return experts_.find(expert_key(layer, role)) != experts_.end();
}

bool LoraSet::has_nonzero_expert(int64_t layer, int role) const {
    const auto it = experts_.find(expert_key(layer, role));
    if (it == experts_.end()) return false;
    for (const auto& t : it->second.terms) {
        if (t.scale != 0.0f) return true;
    }
    return false;
}

void LoraSet::mark_expert_applied(int64_t layer, int role) {
    const auto it = experts_.find(expert_key(layer, role));
    if (it != experts_.end()) it->second.applied->store(true, std::memory_order_relaxed);
}

bool LoraSet::apply_expert_f32(int64_t layer, int role, int64_t expert, float* w, int64_t ne0, int64_t ne1,
                               std::string& err) {
    const auto it = experts_.find(expert_key(layer, role));
    if (it == experts_.end()) return true;
    for (const auto& t : it->second.terms) {
        if (t.in_dim != ne0 || t.out_dim != ne1 || expert < 0 || expert >= t.n_expert) {
            err = "LoRA '" + it->second.name + "': expert shape/index mismatch (adapter [" +
                  std::to_string(t.in_dim) + ", " + std::to_string(t.out_dim) + ", " +
                  std::to_string(t.n_expert) + "] vs [" + std::to_string(ne0) + ", " +
                  std::to_string(ne1) + "] expert " + std::to_string(expert) + ")";
            return false;
        }
        if (t.scale == 0.0f) continue;
        if (!t.a || !t.b) {
            err = "LoRA '" + it->second.name + "': adapter weights were already released";
            return false;
        }
        const float* a_e = t.a->data() + expert * t.in_dim * t.rank;
        const float* b_e = t.b->data() + expert * t.out_dim * t.rank;
        // Single-threaded per expert: caller parallelizes across experts/layers.
        for (int64_t o = 0; o < ne1; ++o) {
            float* w_row = w + o * ne0;
            const float* b_row = b_e + o * t.rank;
            for (int64_t r = 0; r < t.rank; ++r) {
                const float sb = t.scale * b_row[r];
                if (sb == 0.0f) continue;
                const float* a_row = a_e + r * ne0;
                for (int64_t k = 0; k < ne0; ++k) {
                    w_row[k] += sb * a_row[k];
                }
            }
        }
    }
    it->second.applied->store(true, std::memory_order_relaxed);
    return true;
}

bool LoraSet::verify_all_applied(std::string& err) const {
    std::vector<std::string> missed;
    for (const auto& kv : dense_) {
        if (!kv.second.applied->load(std::memory_order_relaxed)) missed.push_back(kv.first);
    }
    for (const auto& kv : experts_) {
        if (!kv.second.applied->load(std::memory_order_relaxed)) missed.push_back(kv.second.name);
    }
    if (missed.empty()) return true;
    std::sort(missed.begin(), missed.end());
    err = "LoRA: " + std::to_string(missed.size()) + " adapter target(s) did not match any loaded model weight";
    const size_t show = (std::min<size_t>)(missed.size(), 8);
    err += ": ";
    for (size_t i = 0; i < show; ++i) {
        if (i) err += ", ";
        err += missed[i];
    }
    if (missed.size() > show) err += " (+" + std::to_string(missed.size() - show) + " more)";
    return false;
}

void LoraSet::release_weights(bool keep_output_head) {
    for (auto& kv : dense_) {
        if (keep_output_head && kv.first == "output.weight") continue;
        for (auto& t : kv.second.terms) {
            t.a.reset();
            t.b.reset();
        }
    }
    for (auto& kv : experts_) {
        for (auto& t : kv.second.terms) {
            t.a.reset();
            t.b.reset();
        }
    }
}

std::string LoraSet::summary() const {
    if (specs_.empty()) return "none";
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "%zu adapter(s), %zu pair(s) -> %zu dense + %zu expert targets (loaded in %.0f ms)",
                  stats_.adapters, stats_.raw_pairs, stats_.dense_targets, stats_.expert_targets, stats_.load_ms);
    return std::string(buf);
}

}  // namespace strata::core
