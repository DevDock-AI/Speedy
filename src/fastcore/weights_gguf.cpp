// src/fastcore/weights_gguf.cpp - a GGUF file under the names and shapes the loader reads (weights_gguf.h)
#include "speedy/fastcore/weights_gguf.h"
#include "speedy/fastcore/os.hpp"
#include "speedy/fastcore/shape.hpp"


#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>

#include "speedy/artifact/gguf_reader.hpp"
#include "speedy/kernels/fastcore_kf4.hpp"

namespace {
namespace kf = speedy::kernels::fc::kf4;
namespace shape = speedy::fastcore::shape;
using speedy::GgufModel;

uint16_t to_bf16(float f) {  // nearest, ties to even
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
constexpr int kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// n values of a row that starts at b (n: whole blocks)
void decode(uint32_t type, const uint8_t* b, size_t n, float* x) {
    switch (type) {
    case 0: memcpy(x, b, n * 4); return;
    case 1:
        for (size_t i = 0; i < n; i++) x[i] = kf::from_half(b[2 * i] | (uint32_t)b[2 * i + 1] << 8);
        return;
    case 30:
        for (size_t i = 0; i < n; i++) x[i] = from_bf16((uint16_t)(b[2 * i] | b[2 * i + 1] << 8));
        return;
    case 8:
        for (size_t i = 0; i < n; i += 32, b += 34) {
            const float s = kf::from_half(b[0] | (uint32_t)b[1] << 8);
            for (int j = 0; j < 32; j++) x[i + j] = (float)(int8_t)b[2 + j] * s;
        }
        return;
    case 20:
        for (size_t i = 0; i < n; i += 32, b += 18) {
            const float s = kf::from_half(b[0] | (uint32_t)b[1] << 8);
            for (int j = 0; j < 32; j++) x[i + j] = (float)kIq4nl[(b[2 + (j & 15)] >> (j >> 4 << 2)) & 15] * s;
        }
        return;
    case 14:
        for (size_t i = 0; i < n; i += 256, b += 210) {
            const float d = kf::from_half(b[208] | (uint32_t)b[209] << 8);
            for (int j = 0; j < 256; j++) {
                const int h = j >> 7, p = (j >> 5) & 3, k = j & 31;
                const int q = ((b[64 * h + 32 * (p & 1) + k] >> (p & 2 ? 4 : 0)) & 15) | ((b[128 + 32 * h + k] >> (2 * p)) & 3) << 4;
                x[i + j] = (float)((q - 32) * (int)(int8_t)b[192 + (j >> 4)]) * d;
            }
        }
        return;
    case 7:
        for (size_t i = 0; i < n; i += 32, b += 24) {
            const float d = kf::from_half(b[0] | (uint32_t)b[1] << 8), m = kf::from_half(b[2] | (uint32_t)b[3] << 8);
            for (int j = 0; j < 32; j++) x[i + j] = (float)(((b[8 + (j & 15)] >> (j >> 4 << 2)) & 15) | ((b[4 + (j >> 3)] >> (j & 7)) & 1) << 4) * d + m;
        }
        return;
    case 12:
    case 13:
    case 23:
        for (size_t i = 0; i < n; i += 256, b += kf::gguf_block_bytes((int)type)) {
            kf::gguf128((int)type, b, 0, x + i);
            kf::gguf128((int)type, b, 1, x + i + 128);
        }
        return;
    }
    throw std::runtime_error("no reader for this type");  // (checked before any tensor is listed)
}
bool readable(uint32_t t) { return t == 0 || t == 1 || t == 7 || t == 8 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23 || t == 30; }

struct Src {  // one GGUF tensor: rows x cols
    uint32_t type = 0;
    const uint8_t* data = nullptr;
    size_t rows = 1, cols = 1, stride = 0;
};
using Map = std::function<long long(size_t)>;  // output row -> source row

class Opener {
public:
    Opener(SafeTensors& st, const std::string& path) : st_(st), g_(std::make_shared<GgufModel>(GgufModel::open(path))) {
        for (size_t s = 0; s < g_->size(); s++) base_.push_back(st.map_file(g_->shard(s).path()));
        path_ = g_->meta().path();
        const int mtp = number("nextn_predict_layers");  // (counted as a layer)
        const shape::FileSizes have{number("embedding_length") * number("hyper_connection.count"), number("embedding_length"),
                                    number("block_count") - mtp, number("expert_count")};
        const shape::ModelShape* m = shape::find_model(have);
        if (!m) throw std::runtime_error(path + ": hidden size " + std::to_string(have.hidden) + ", " + std::to_string(have.layers) + " layers, " +
                                         std::to_string(have.experts) + " experts: not a model the fast core runs");
        m_ = *m;
        tile_.copies = m_.value_heads / shape::Family::kKeyHeads;
    }
    int number(const std::string& key) const {  // 0: not in the file
        const speedy::MetaValue* v = g_->meta().get("qwen4exp." + key);
        return v && v->is_num() ? (int)v->num() : 0;
    }
    bool has(const std::string& n) const { return g_->find(n) != nullptr; }
    Src src(const std::string& n) const {
        size_t s = 0;
        const speedy::TensorInfo* t = g_->find(n, &s);
        if (!t) throw std::runtime_error("the GGUF has no tensor " + n);
        if (!g_->in_bounds(*t, s)) throw std::runtime_error("tensor " + n + " lies outside its file");
        int be = 0, bb = 0;
        if (!readable(t->type) || !speedy::block_geometry(t->type, be, bb))
            throw std::runtime_error("tensor " + n + ": the fast core has no reader for type " + t->type_name());
        Src r;
        r.type = t->type;
        r.data = (const uint8_t*)base_[s] + g_->shard(s).data_start() + t->offset;
        r.cols = t->shape[0];
        for (size_t i = 1; i < t->shape.size(); i++) r.rows *= t->shape[i];
        r.stride = r.cols / be * bb;
        return r;
    }
    // BF16 tensor `to` of `shape`; its rows are src rows from[..]; col_heads > 0: the columns are the tiled value heads of
    // that many values, wanted grouped by key head; add: to every value;
    // neg_exp: the file has -exp(value)
    void dense(const std::string& to, const std::string& from, std::vector<long long> shape, float add = 0.f, Map row = {}, int col_heads = 0, bool neg_exp = false) {
        const Src s = src(from);
        size_t n = 1;
        for (long long d : shape) n *= (size_t)d;
        if (n % s.cols || (!row && n != s.rows * s.cols) || n / s.cols > s.rows)
            throw std::runtime_error("tensor " + from + ": not the size " + to + " needs");
        TensorInfo t;
        t.dtype = "BF16";
        t.shape = std::move(shape);
        t.nbytes = n * 2;
        const size_t rows = n / s.cols;
        st_.put_made(to, t, path_, [s, rows, add, row, col_heads, neg_exp, tile = tile_](char* out) {
            const int nt = rows * s.cols < (1u << 20) ? 1 : (int)std::clamp(std::thread::hardware_concurrency() / 2, 1u, 12u);
            std::atomic<size_t> next{0};
            const size_t step = std::max<size_t>(1, rows / (nt * 8));
            auto work = [&] {
                std::vector<float> x(s.cols);
                for (size_t a; (a = next.fetch_add(step)) < rows;)
                    for (size_t r = a; r < std::min(rows, a + step); r++) {
                        decode(s.type, s.data + (size_t)(row ? row(r) : (long long)r) * s.stride, s.cols, x.data());
                        if (neg_exp) for (float& v : x) v = std::log(-v);
                        uint16_t* o = (uint16_t*)out + r * s.cols;
                        if (col_heads)
                            for (size_t c = 0; c < s.cols; c++) o[c] = to_bf16(x[(size_t)tile(c / col_heads) * col_heads + c % col_heads] + add);
                        else
                            for (size_t c = 0; c < s.cols; c++) o[c] = to_bf16(x[c] + add);
                    }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < nt; i++) th.emplace_back(work);
            work();
            for (auto& q : th) q.join();
        });
    }
    // the GGUF tiles the value heads over the key heads (head = copy x key heads + key); here they lie key by key
    struct Tile {
        int copies = 1;
        size_t operator()(size_t head) const { return head % copies * shape::Family::kKeyHeads + head / copies; }
    };
    Map heads(size_t rows_per_head) const {
        return [tile = tile_, n = rows_per_head](size_t r) { return (long long)(tile(r / n) * n + r % n); };
    }
    void bytes(const std::string& to, const char* dtype, std::vector<long long> shape, const void* p, size_t n) {
        TensorInfo t;
        t.dtype = dtype;
        t.shape = std::move(shape);
        t.nbytes = n;
        std::vector<char> v((const char*)p, (const char*)p + n);
        st_.put_made(to, t, path_, [v](char* out) { memcpy(out, v.data(), v.size()); });
    }
    void raw(const std::string& to, const std::string& dtype, std::vector<long long> shape, const uint8_t* p, size_t n) {
        TensorInfo t;
        t.dtype = dtype;
        t.shape = std::move(shape);
        t.data = (const char*)p;
        t.nbytes = n;
        st_.put(to, t);
    }
    void ints(const std::string& to, const std::string& key, size_t n) {
        const speedy::MetaValue* v = g_->meta().get(key);
        if (!v || v->items.size() != n) throw std::runtime_error("the GGUF has no " + key + " with " + std::to_string(n) + " values");
        std::vector<int64_t> x;
        for (auto& e : v->items) x.push_back((int64_t)e.u);
        bytes(to, "I64", {(long long)n}, x.data(), n * 8);
    }
    void hc(const std::string& to, const std::string& from, bool inject) {  // one hyper-connection read
        const int row = m_.residual_row(), rank = m_.mixer_rank;
        dense(to + "input_mix_weight_down.weight", from + "down.weight", {rank, row});
        if (inject) dense(to + "block_inject_weight.weight", from + "inject.weight", {m_.streams, row});
        dense(to + "input_mix_weight_up.weight", from + "up.weight", {row, rank});
        dense(to + "hc_norm.weight", from + "norm.weight", {row}, -1.f);
    }
    void layer(const std::string& to, int i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        using F = shape::Family;
        const int h = m_.hidden, vh = m_.value_heads;
        hc(to + "attn_hyper_connection.", b + "hc_attn_", true);
        hc(to + "mlp_hyper_connection.", b + "hc_ffn_", true);
        if (has(b + "attn_qkv.weight")) {
            const std::string d = to + "linear_attn.";
            const int qk = 2 * F::kKeyHeads * F::kKeyDim, v = vh * F::kValueDim;  // rows: queries and keys, then values
            const Map qkv = [qk, value = heads(F::kValueDim)](size_t r) { return r < (size_t)qk ? (long long)r : qk + value(r - qk); };
            dense(d + "in_proj_qkv.weight", b + "attn_qkv.weight", {qk + v, h}, 0.f, qkv);
            dense(d + "in_proj_z.weight", b + "attn_gate.weight", {v, h}, 0.f, heads(F::kValueDim));
            dense(d + "conv1d.weight", b + "ssm_conv1d.weight", {qk + v, 1, 4}, 0.f, qkv);
            dense(d + "in_proj_b.weight", b + "ssm_beta.weight", {vh, h}, 0.f, heads(1));
            dense(d + "in_proj_a.weight", b + "ssm_alpha.weight", {vh, h}, 0.f, heads(1));
            dense(d + "out_proj.weight", b + "ssm_out.weight", {h, v}, 0.f, {}, F::kValueDim);
            dense(d + "A_log", b + "ssm_a", {vh}, 0.f, {}, 1, true);
            dense(d + "dt_bias", b + "ssm_dt.bias", {vh}, 0.f, {}, 1);
            dense(d + "norm.weight", b + "ssm_norm.weight", {F::kValueDim});
        } else {
            const std::string a = to + "self_attn.";
            const int q = m_.query_heads * F::kHeadDim, kv = F::kKvHeads * F::kHeadDim;
            dense(a + "q_proj.weight", b + "attn_q.weight", {2 * q, h});  // queries, then their gates
            dense(a + "k_proj.weight", b + "attn_k.weight", {kv, h});
            dense(a + "v_proj.weight", b + "attn_v.weight", {kv, h});
            dense(a + "o_proj.weight", b + "attn_output.weight", {h, q});
            dense(a + "q_norm.weight", b + "attn_q_norm.weight", {F::kHeadDim}, -1.f);
            dense(a + "k_norm.weight", b + "attn_k_norm.weight", {F::kHeadDim}, -1.f);
            dense(a + "indexer.q_layernorm.weight", b + "indexer.q_norm.weight", {128}, -1.f);
            dense(a + "indexer.k_layernorm.weight", b + "indexer.k_norm.weight", {128}, -1.f);
            join(a + "indexer.index_qk_proj.weight", b + "indexer.q_proj.weight", b + "indexer.k_proj.weight", {640, h});
        }
        dense(to + "mlp.gate.weight", b + "ffn_gate_inp.weight", {m_.experts, h});
        dense(to + "mlp.shared_expert_gate.weight", b + "ffn_gate_inp_shexp.weight", {1, h});
        dense(to + "mlp.shared_expert.gate_proj.weight", b + "ffn_gate_shexp.weight", {m_.expert_width, h});
        dense(to + "mlp.shared_expert.up_proj.weight", b + "ffn_up_shexp.weight", {m_.expert_width, h});
        dense(to + "mlp.shared_expert.down_proj.weight", b + "ffn_down_shexp.weight", {h, m_.expert_width});
        const std::string e = to + "mlp.experts.";
        // SPEEDY_FC_EXPERTS_FROM=DIR: the trunk's experts from a ready folder of the same model (experts-NN.safetensors)
        const char* ready = getenv("SPEEDY_FC_EXPERTS_FROM");
        if (ready && *ready && i < m_.layers) {
            const std::string n = std::to_string(i);
            st_.open(std::string(ready) + "/experts-" + (i < 10 ? "0" : "") + n + ".safetensors");
            if (!st_.has(e + "kf_levels") || !st_.has(e + "gate_up_proj.weight_packed")) throw std::runtime_error(std::string(ready) + ": no 4-bit experts of layer " + n);
            return;
        }
        for (const char* n : {"gate", "up", "down"}) {
            const Src s = src(b + "ffn_" + n + "_exps.weight");
            const size_t cols = n[0] == 'd' ? m_.expert_width : h, rows = (size_t)m_.experts * (m_.expert_width + h - cols);
            const int ty = kf::gguf_type(speedy::ggml_type_name(s.type));
            if (!ty || cols / 128 % kf::gguf_block_runs(ty) || s.cols != cols || s.rows != rows)
                throw std::runtime_error("layer " + std::to_string(i) + ": the fast core needs Q4_K, Q5_K, Q6_K, Q5_1, Q8_0, IQ4_NL or IQ4_XS experts of " + std::to_string(h) + " x " + std::to_string(m_.expert_width) + " (ffn_" + n + "_exps is " +
                                         speedy::ggml_type_name(s.type) + ")");
            raw(e + "gguf_" + n, speedy::ggml_type_name(s.type), {m_.experts, (long long)(rows / m_.experts), (long long)cols}, s.data, s.rows * s.stride);
        }
        uint16_t lv[16];
        for (int c = 0; c < 16; c++) lv[c] = (uint16_t)(c < 8 ? kf::level_half(7 - c) | 0x8000u : kf::level_half(c - 8));
        bytes(e + "kf_levels", "F16", {16}, lv, 32);
    }
    void join(const std::string& to, const std::string& a, const std::string& b, std::vector<long long> shape) {  // rows of a, then of b
        const Src x = src(a), y = src(b);
        if (x.cols != y.cols || (long long)(x.rows + y.rows) != shape[0] || (long long)x.cols != shape[1]) throw std::runtime_error(to + ": wrong sizes in the GGUF");
        TensorInfo t;
        t.dtype = "BF16";
        t.shape = std::move(shape);
        t.nbytes = (x.rows + y.rows) * x.cols * 2;
        st_.put_made(to, t, path_, [x, y](char* out) {
            uint16_t* o = (uint16_t*)out;
            std::vector<float> v(x.cols);
            for (const Src* s : {&x, &y})
                for (size_t r = 0; r < s->rows; r++) {
                    decode(s->type, s->data + r * s->stride, s->cols, v.data());
                    for (float f : v) *o++ = to_bf16(f);
                }
        });
    }
    void half(const std::string& to, const std::string& from, int part) {  // half of every row (the MTP input projections)
        const Src s = src(from);
        const int h = m_.hidden;
        TensorInfo t;
        t.dtype = "BF16";
        t.shape = {h, h};
        t.nbytes = (size_t)h * h * 2;
        if (s.rows != (size_t)h || s.cols != (size_t)2 * h) throw std::runtime_error(from + ": not two halves of the hidden size");
        st_.put_made(to, t, path_, [s, part, h](char* out) {
            uint16_t* o = (uint16_t*)out;
            std::vector<float> v(s.cols);
            for (size_t r = 0; r < s.rows; r++) {
                decode(s.type, s.data + r * s.stride, s.cols, v.data());
                for (int c = 0; c < h; c++) *o++ = to_bf16(v[(size_t)part * h + c]);
            }
        });
    }
    void trunk() {
        const std::string m = "model.language_model.";
        const int h = m_.hidden, row = m_.residual_row();
        dense("lm_head.weight", "output.weight", {shape::Family::kVocab, h});
        dense(m + "embed_tokens.weight", "token_embd.weight", {shape::Family::kVocab, h});
        hc(m + "hyper_connection_mixer.", "output_hc_", false);
        for (int i = 0; i < m_.layers; i++) layer(m + "layers." + std::to_string(i) + ".", i);
        const std::string p = m + "layers.1.ple.", b = "blk.1.ple_", e = p + "ple_embedding.", k = "qwen4exp.ple.";
        dense(p + "conv1d.weight", b + "conv1d.weight", {row, 1, 4});
        dense(p + "key_proj.weight", b + "key.weight", {row, h});
        dense(p + "value_proj.weight", b + "value.weight", {h, h});
        for (const char* n : {"norm_conv", "norm_key", "norm_query"}) dense(p + n + ".weight", b + n + ".weight", {row}, -1.f);
        ints(e + "layer_multipliers", k + "layer_multipliers", 3);
        ints(e + "ngram_heads_offsets", k + "head_offsets", 16);
        ints(e + "ngram_heads_vocab_sizes", k + "head_vocab_sizes", 16);
        const Src s = src("per_layer_token_embd.weight");
        const int values = m_.ngram_values, shards = 128;
        if (s.type != 20 || s.cols != (size_t)values || s.rows % shards)
            throw std::runtime_error("per_layer_token_embd: IQ4_NL rows of " + std::to_string(values) + " expected");
        const size_t rows = s.rows / shards;
        for (int i = 0; i < shards; i++)
            raw(e + "ngram_iq4nl.shard_" + std::to_string(i), "U8", {(long long)rows, (long long)s.stride}, s.data + (size_t)i * rows * s.stride, rows * s.stride);
    }
    void mtp() {
        const std::string n = "blk." + std::to_string(m_.layers) + ".nextn.";  // behind the last layer
        if (!has(n + "eh_proj.weight")) throw std::runtime_error("the GGUF has no MTP block");
        layer("mtp.layers.0.", m_.layers);
        half("mtp.fc_embedding.weight", n + "eh_proj.weight", 0);
        half("mtp.fc_hidden.weight", n + "eh_proj.weight", 1);
        dense("mtp.pre_fc_norm_embedding.weight", n + "enorm.weight", {m_.hidden}, -1.f);
        dense("mtp.pre_fc_norm_hidden.weight", n + "hnorm.weight", {m_.residual_row()}, -1.f);
        hc("mtp.hyper_connection_mixer.", n + "hc_head_", false);
    }

private:
    SafeTensors& st_;
    std::shared_ptr<GgufModel> g_;
    shape::ModelShape m_;
    Tile tile_;
    std::vector<const void*> base_;
    std::string path_;
};
}  // namespace

bool is_gguf(const std::string& m) { return m.size() > 5 && m.compare(m.size() - 5, 5, ".gguf") == 0; }
void open_gguf(SafeTensors& st, const std::string& path) { Opener(st, path).trunk(); }
void open_gguf_mtp(SafeTensors& mst, const std::string& path) { Opener(mst, path).mtp(); }

bool open_model(SafeTensors& st, const std::string& model, const char* tag) {
    if (is_gguf(model)) {
        open_gguf(st, model);
        if (const char* f = getenv("SPEEDY_FC_NGRAM_FILE"); f && *f) st.open(f);  // another n-gram table beside the GGUF's own
        return true;
    }
    std::vector<std::string> names;
    if (!fc_os::dir_list(model, names)) return false;
    for (const std::string& n : names) {
        if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors" && n.rfind("mtp", 0) != 0) st.open_scanned(model + "/" + n, tag);
    }
    return true;
}
// A draft block kept beside the model: the folder Speedy's own engine reads (tools/mtp_rt.py). dense.txt names the tensors of
// dense.bin (norms stored as 1 + w); experts.bin: per expert the 2-bit codes of gate and up rows in turn, the down rows' codes,
// then the half-float scales of both in the same order.
void open_mtp_pack(SafeTensors& mst, const std::string& dir) {
    const std::string ef = dir + "/experts.bin", df = dir + "/dense.bin", layer = "mtp.layers.0.";
    size_t en = 0, dn = 0;
    const uint8_t *ex = (const uint8_t*)mst.map_file(ef, &en), *d = (const uint8_t*)mst.map_file(df, &dn);
    std::ifstream in(dir + "/dense.txt");
    if (!in) throw std::runtime_error("cannot open " + dir + "/dense.txt");
    long long h = 0, experts = 0, width = 0;
    std::string n, kind;
    for (long long rows, cols, off, size; in >> n >> kind >> rows >> cols >> off >> size;) {
        const uint32_t type = kind == "q8_0" ? 8 : kind == "bf16" ? 30 : kind == "f32" ? 0 : 99;
        if (type == 99 || off < 0 || size < 0 || (size_t)(off + size) > dn || size != rows * cols * (type == 8 ? 34 : type == 30 ? 2 : 4) / (type == 8 ? 32 : 1))
            throw std::runtime_error(dir + "/dense.txt: bad entry " + n);
        if (n == "mlp.gate.weight") { experts = rows; h = cols; }
        if (n == "mlp.shared_expert.gate_proj.weight") width = rows;
        TensorInfo t;
        t.dtype = "BF16";
        t.shape = rows == 1 && type == 0 ? std::vector<long long>{cols} : std::vector<long long>{rows, cols};
        t.nbytes = (size_t)(rows * cols) * 2;
        const bool top = n.rfind("fc_", 0) == 0 || n.rfind("pre_fc_", 0) == 0 || n.rfind("hyper_connection_mixer.", 0) == 0;
        mst.put_made((top ? "mtp." : layer) + n, t, df, [type, rows, cols, src = d + off, stride = size / rows](char* out) {
            std::vector<float> x(cols);
            for (long long r = 0; r < rows; r++) {
                decode(type, src + r * stride, cols, x.data());
                for (long long c = 0; c < cols; c++) ((uint16_t*)out)[r * cols + c] = to_bf16(x[c] - (type == 0 ? 1.f : 0.f));
            }
        });
    }
    const size_t codes = (size_t)(h * width) / 4, scales = (size_t)(h * width) / 32, one = 3 * (codes + scales);  // a matrix; an expert
    if (!h || !width || !experts || en != one * experts) throw std::runtime_error(ef + ": not the size " + dir + "/dense.txt needs");
    for (int part = 0; part < 3; part++) {
        const long long rows = part < 2 ? width : h, cols = part < 2 ? h : width, blocks = cols / 64;
        TensorInfo t;
        t.dtype = "Q2_0";
        t.shape = {experts, rows, cols};
        t.nbytes = (size_t)(experts * rows * blocks) * 18;
        mst.put_made(layer + "mlp.experts." + (part == 0 ? "gguf_gate" : part == 1 ? "gguf_up" : "gguf_down"), t, ef, [=](char* out) {
            for (long long e = 0; e < experts; e++) {
                const uint8_t *q = ex + e * one + (part < 2 ? 0 : 2 * codes), *s = ex + e * one + 3 * codes + (part < 2 ? 0 : 2 * scales);
                for (long long r = 0; r < rows; r++)
                    for (long long b = 0; b < blocks; b++, out += 18) {
                        const size_t at = (size_t)((part < 2 ? 2 * r + part : r) * blocks + b);
                        memcpy(out, s + at * 2, 2);
                        memcpy(out + 2, q + at * 16, 16);
                    }
            }
        });
    }
    uint16_t lv[16];
    for (int c = 0; c < 16; c++) lv[c] = (uint16_t)(c < 8 ? kf::level_half(7 - c) | 0x8000u : kf::level_half(c - 8));
    TensorInfo t;
    t.dtype = "F16";
    t.shape = {16};
    t.nbytes = 32;
    mst.put_made(layer + "mlp.experts.kf_levels", t, ef, [v = std::vector<uint16_t>(lv, lv + 16)](char* out) { memcpy(out, v.data(), 32); });
}
void open_model_mtp(SafeTensors& mst, const std::string& model) {
    if (const char* f = getenv("SPEEDY_FC_MTP"); f && *f) {
        if (const char* t = getenv("SPEEDY_FC_MTP_FT"); t && *t && strcmp(t, "0") != 0)
            throw std::runtime_error("SPEEDY_FC_MTP (a whole draft block) and SPEEDY_FC_MTP_FT (tuned weights for the model's own) exclude each other: set one");
        open_mtp_pack(mst, f);
        return;
    }
    if (is_gguf(model)) { open_gguf_mtp(mst, model); return; }
    mst.open(model + "/mtp.safetensors");
    mst.open(model + "/mtp-int4.safetensors");
}
std::string model_aux(const std::string& model, const std::string& name) {
    if (!is_gguf(model)) return model + "/" + name;
    if (const char* d = getenv("SPEEDY_FC_AUX")) return std::string(d) + "/" + name;
    const size_t s = model.rfind('/');
    return (s == std::string::npos ? std::string(".") : model.substr(0, s)) + "/" + name;
}
