#include "load_gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "speedy/fastcore/gguf_reader.hpp"

namespace m5 {
namespace {
constexpr int H = 3072, VOCAB = 262144, NEXP = 512, LAT = 768, EXPN = 4096, DFF = 12288;
constexpr const char* PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";   // state.cuh

float half(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) { v = std::ldexp((float)m, -24); return s ? -v : v; }
    const uint32_t u = s | (e == 31 ? 255u << 23 : (e + 112) << 23) | m << 13;
    memcpy(&v, &u, 4);
    return v;
}
void threads(int n, size_t bytes, const std::function<void(int, int)>& f) {   // f(from, to) over 0..n-1
    const int k = (int)std::min<size_t>(8, bytes / (4 << 20) + 1);
    std::vector<std::thread> t;
    for (int i = 1; i < k; i++) t.emplace_back([&, i] { f((int)((long long)n * i / k), (int)((long long)n * (i + 1) / k)); });
    f(0, n / k);
    for (auto& x : t) x.join();
}

struct Files {
    std::vector<std::unique_ptr<speedy::GgufModel>> g;
    std::vector<std::vector<const void*>> base;
};
struct Src { const uint8_t* p = nullptr; uint32_t type = 0; size_t rows = 0, cols = 0; };

struct Lister {
    SafeTensors& st;
    Files& fs;
    size_t file = 0;                                      // of fs
    std::string path;
    GgufCkpt& out;

    Src src(const std::string& name) const {
        const speedy::GgufModel& g = *fs.g[file];
        size_t s = 0;
        const speedy::TensorInfo* t = g.find(name, &s);
        if (!t) throw std::runtime_error("mistral5: " + path + " has no tensor " + name);
        if (!g.in_bounds(*t, s)) throw std::runtime_error("mistral5: tensor " + name + " lies outside its file");
        Src r;
        r.p = (const uint8_t*)fs.base[file][s] + g.shard(s).data_start() + t->offset, r.type = t->type, r.cols = t->shape[0], r.rows = t->elements() / t->shape[0];
        return r;
    }
    Src dense(const std::string& name, size_t rows, size_t cols) const {
        const Src s = src(name);
        if (s.rows * s.cols != rows * cols || (s.rows != rows && rows != 1)) throw std::runtime_error("mistral5: tensor " + name + " has another shape than this model's");
        if (s.type != 0 && s.type != 1 && s.type != 8 && s.type != 30) throw std::runtime_error("mistral5: tensor " + name + " is stored as " + speedy::ggml_type_name(s.type) + "; this engine reads Q8_0, F32, F16 and BF16 there");
        return s;
    }
    static size_t row_bytes(const Src& s) { return s.type == 8 ? s.cols / 32 * 34 : s.cols * (s.type == 0 ? 4 : 2); }
    static void row(const Src& s, size_t r, float* x) {
        const uint8_t* p = s.p + r * row_bytes(s);
        const int n = (int)s.cols;
        if (s.type == 8) { q8_row(p, n, x); return; }
        if (s.type == 0) { memcpy(x, p, (size_t)n * 4); return; }
        for (int i = 0; i < n; i++) {
            uint16_t u; memcpy(&u, p + 2 * i, 2);
            if (s.type == 1) x[i] = half(u);
            else { const uint32_t w = (uint32_t)u << 16; memcpy(&x[i], &w, 4); }
        }
    }
    // The three Householder writes of a token: the file has them outside, [write][head][unit rows], this engine inside, [head][write][unit rows]. unit 0: rows as they are
    static size_t from_row(size_t r, size_t unit) { return unit ? ((r / unit % 3) * 24 + r / unit / 3) * unit + r % unit : r; }
    static void rows_bf16(const Src& s, size_t from, size_t n, size_t unit, uint16_t* d) {
        threads((int)n, n * s.cols * 2, [&](int a, int b) {
            std::vector<float> x(s.cols);
            for (int r = a; r < b; r++) {
                row(s, from + from_row((size_t)r, unit), x.data());
                for (size_t i = 0; i < s.cols; i++) d[(size_t)r * s.cols + i] = to_bf16(x[i]);
            }
        });
    }
    // a bf16 tensor of `shape` from rows `from`.. of a tensor of `all` rows in the file
    void bf16(const std::string& to, const std::string& name, std::vector<long long> shape, size_t from = 0, size_t all = 0, size_t unit = 0) {
        const size_t cols = (size_t)shape.back(), rows = shape.size() > 1 ? (size_t)shape[0] : 1;
        const Src s = dense(name, all ? all : rows, cols);
        TensorInfo t;
        t.dtype = "BF16", t.shape = std::move(shape), t.nbytes = rows * cols * 2;
        st.put_made(to, t, path, [=](char* d) { rows_bf16(s, from, rows, unit, (uint16_t*)d); });
        out.dense[to] = [=](size_t r, float* x) { row(s, from + from_row(r, unit), x); };
    }
    // the weight and the power-of-two scales, one per 32 columns, that the loader rounds it to E4M3 with
    void fp8(const std::string& to, const std::string& name, long long R, long long C) {
        bf16(to + ".weight", name, {R, C});
        const SafeTensors* p = &st;
        TensorInfo t;
        t.dtype = "F32", t.shape = {R, C / 32}, t.nbytes = (size_t)(R * (C / 32) * 4);
        st.put_made(to + ".qscale_weight", t, path, [=](char* d) {
            const uint16_t* w = (const uint16_t*)p->get(to + ".weight").data;
            threads((int)R, (size_t)(R * C * 2), [&](int a, int b) { for (int r = a; r < b; r++) for (int k = 0; k < C / 32; k++) ((float*)d)[(size_t)r * (C / 32) + k] = fp8_scale_of(w + (size_t)r * C + 32 * k, 32); });
        });
    }
    void f32(const std::string& to, const std::string& name, long long n) {   // fp32 as it lies in the file
        const Src s = dense(name, 1, (size_t)n);
        if (s.type != 0) throw std::runtime_error("mistral5: tensor " + name + " is not F32");
        TensorInfo t;
        t.dtype = "F32", t.shape = {n}, t.nbytes = (size_t)n * 4, t.data = (const char*)s.p;
        st.put(to, t);
    }
    void made(const std::string& to, std::vector<float> v) {
        TensorInfo t;
        t.dtype = "F32", t.shape = {(long long)v.size()}, t.nbytes = v.size() * 4;
        st.put_made(to, t, path, [v](char* d) { memcpy(d, v.data(), v.size() * 4); });
    }
    void conn(const std::string& to, const std::string& b, const std::string& kind) {
        f32(to + ".reader.read_logit", b + "hc_" + kind + "_read.weight", 3);
        f32(to + ".writer.write_logit", b + "hc_" + kind + "_write.weight", 3);
        const Src m = dense(b + "hc_" + kind + "_mix.weight", 3, 3);   // a diagonal: what each stream keeps
        std::vector<float> v(9);
        for (int r = 0; r < 3; r++) row(m, r, &v[3 * r]);
        for (int i = 0; i < 9; i++) if (i % 4 && v[i] != 0.f) throw std::runtime_error("mistral5: " + b + "hc_" + kind + "_mix is not diagonal");
        made(to + ".writer.discount.retention_logit", {v[0], v[4], v[8]});
    }
    void sparse(const std::string& a, const std::string& b) {
        fp8(a + "wq", b + "attn_q.weight", 4096, H), fp8(a + "wk", b + "attn_k.weight", 256, H), fp8(a + "wv", b + "attn_v.weight", 256, H), fp8(a + "wo", b + "attn_output.weight", H, 4096);
        fp8(a + "indexer.wq_b", b + "indexer.attn_q_b.weight", 512, H);
        bf16(a + "indexer.wk.weight", b + "indexer.attn_k.weight", {128, H}), bf16(a + "indexer.weights_proj.weight", b + "indexer.proj.weight", {4, H});
        bf16(a + "indexer.q_input_norm.weight", b + "indexer.q_norm.weight", {H}), bf16(a + "indexer.q_input_norm.bias", b + "indexer.q_norm.bias", {H});
        bf16(a + "indexer.k_norm.weight", b + "indexer.k_norm.weight", {128}), bf16(a + "indexer.k_norm.bias", b + "indexer.k_norm.bias", {128});
    }
    ExpertBlocks moe(const std::string& f, const std::string& b) {
        bf16(f + "gate.weight", b + "ffn_gate_inp.weight", {NEXP, H}), bf16(f + "routed_expert_down_proj.weight", b + "ffn_latent_down.weight", {LAT, H});
        bf16(f + "routed_expert_up_proj.weight", b + "ffn_latent_up.weight", {H, LAT}), bf16(f + "routed_expert_norm.weight", b + "ffn_routed_norm.weight", {LAT});
        bf16(f + "shortcut_moe_pre_norm.weight", b + "ffn_pre_exp_norm.weight", {H});
        fp8(f + "shared_experts.w1", b + "ffn_up_shexp.weight", EXPN, H), fp8(f + "shared_experts.w2", b + "ffn_down_shexp.weight", H, EXPN);
        f32(f + "router_biases", b + "exp_probs_b.bias", NEXP);
        ExpertBlocks x;
        const struct { const char* name; size_t rows, cols; const uint8_t** to; } two[2] = {{"ffn_up_exps.weight", EXPN, LAT, &x.w1}, {"ffn_down_exps.weight", LAT, EXPN, &x.w2}};
        for (const auto& t : two) {
            const Src s = src(b + t.name);
            if (s.type != 39 || s.cols != t.cols || s.rows != t.rows * NEXP) throw std::runtime_error("mistral5: " + b + t.name + " is " + speedy::ggml_type_name(s.type) + "; this engine runs the maker's MXFP4 experts (512 of 4096 x 768) only");
            *t.to = s.p;
        }
        return x;
    }
};

std::string first_file(const std::string& path) {
    if (!std::filesystem::is_directory(path)) return path;
    std::vector<std::string> v;
    for (const auto& e : std::filesystem::directory_iterator(path)) if (e.path().extension() == ".gguf") v.push_back(e.path().string());
    std::sort(v.begin(), v.end());
    if (v.empty()) throw std::runtime_error("mistral5: no .gguf file in " + path);
    return v[0];
}
}  // namespace

bool is_gguf(const std::string& path) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(path)) return fs::path(path).extension() == ".gguf";
    for (const auto& e : fs::directory_iterator(path)) if (e.path().extension() == ".gguf") return true;
    return false;
}

void unblock4(const uint8_t* src, int n, uint8_t* codes, uint8_t* scales) {
    for (int b = 0; b < n; b++, src += GB4, codes += 16) {
        scales[b] = src[0];
        uint64_t q[2], lo[2], hi[2];
        memcpy(q, src + 1, 16);
        constexpr uint64_t M = 0x0f0f0f0f0f0f0f0full;
        // values 0..15 are the low halves of the 16 bytes, 16..31 the high ones; two neighbours make a byte of `codes`
        for (int i = 0; i < 2; i++) {
            auto pack = [](uint64_t v) {                  // bytes with a value each -> four bytes with two each
                v = (v | v >> 4) & 0x00ff00ff00ff00ffull;
                v = (v | v >> 8) & 0x0000ffff0000ffffull;
                return (v | v >> 16) & 0xffffffffull;
            };
            lo[i] = pack(q[i] & M), hi[i] = pack(q[i] >> 4 & M);
        }
        const uint64_t a = lo[0] | lo[1] << 32, c = hi[0] | hi[1] << 32;
        memcpy(codes, &a, 8), memcpy(codes + 8, &c, 8);
    }
}
void q8_row(const uint8_t* src, int n, float* out) {
    for (int b = 0; b < n / 32; b++, src += 34, out += 32) {
        uint16_t h; memcpy(&h, src, 2);
        const float d = half(h);
        for (int i = 0; i < 32; i++) out[i] = d * (float)(int8_t)src[2 + i];
    }
}
uint16_t to_bf16(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    return (uint16_t)((u + 0x7fffu + (u >> 16 & 1u)) >> 16);
}
float fp8_scale_of(const uint16_t* w, int n) {
    unsigned m = 0;
    for (int i = 0; i < n; i++) m = std::max(m, (unsigned)(w[i] & 0x7fff));
    if (m < 1u << 7) return 1.f;                          // zeros (or below any normal number)
    // 448 = 1.75 * 2^8: up to a mantissa of 1.75 the exponent stays, above it goes up by one
    const int e = (int)(m >> 7) + ((m & 127) > 96) - 8;
    const uint32_t u = (uint32_t)std::max(e, 1) << 23;
    float s; memcpy(&s, &u, 4);
    return s;
}

GgufCkpt open_gguf(SafeTensors& st, const std::string& path, const std::string& mtp) {
    auto fs = std::make_shared<Files>();
    GgufCkpt c;
    auto open = [&](const std::string& p) {
        fs->g.push_back(std::make_unique<speedy::GgufModel>(speedy::GgufModel::open(first_file(p))));
        const speedy::GgufModel& g = *fs->g.back();
        const speedy::MetaValue* a = g.meta().get("general.architecture");
        if (!a || a->s != "nemochonk") throw std::runtime_error("mistral5: " + p + " is not a Mistral 5 GGUF (general.architecture nemochonk)");
        fs->base.emplace_back();
        for (size_t s = 0; s < g.size(); s++) fs->base.back().push_back(st.map_file(g.shard(s).path()));
        return Lister{st, *fs, fs->g.size() - 1, g.meta().path(), c};
    };
    c.files = fs;
    Lister l = open(path);
    l.bf16("tok_embeddings.weight", "token_embd.weight", {VOCAB, H}), l.bf16("output.weight", "output.weight", {VOCAB, H});
    l.bf16("norm.weight", "output_norm.weight", {H}), l.f32("wide_residual_readout.read_logit", "hc_head_read.weight", 3);
    int b = -1;
    for (int i = 0, mixer = 0; PATTERN[i]; i++) {
        const char k = PATTERN[i];
        const std::string g = "blk." + std::to_string(b + (k == 'M' || k == '*')) + ".", p = "layers." + std::to_string(i) + ".", a = p + "attention.";
        if (k == 'M' || k == '*') {
            b++, mixer = i;
            l.conn(p + "attention_connection", g, "attn"), l.bf16(p + "attention_norm.weight", g + "attn_norm.weight", {H});
            if (k == '*') { l.sparse(a, g); continue; }
            const struct { const char *to, *from; long long R, C; size_t unit = 0; } m[7] = {{"wq", "attn_q", H, H}, {"wk", "attn_k", 3 * H, H, 128}, {"wv", "attn_v", 4608, H, 64}, {"wo_gate", "attn_gate", 1536, H}, {"wo", "attn_output", H, 1536}, {"w_decay", "ssm_alpha", 24, H}, {"w_beta", "ssm_beta", 72, H, 1}};
            for (const auto& x : m) l.bf16(a + x.to + ".weight", g + x.from + ".weight", {x.R, x.C}, 0, 0, x.unit);
            const struct { const char* to; long long R; size_t at, unit; } v[3] = {{"q_conv1d.weight", 3072, 0, 0}, {"k_conv1d.weight", 9216, 3072, 128}, {"v_conv1d.weight", 4608, 12288, 64}};
            for (const auto& x : v) l.bf16(a + x.to, g + "ssm_conv1d.weight", {x.R, 4}, x.at, 16896, x.unit);
            l.f32(a + "decay.A_log", g + "ssm_a.weight", 24), l.bf16(a + "decay.dt_bias", g + "ssm_dt.bias", {24}), l.bf16(a + "o_norm.weight", g + "ssm_norm.weight", {1536});
            continue;
        }
        const std::string f = "layers." + std::to_string(k == '-' ? i : mixer) + ".";   // MoE tensors carry the number of their mixer
        l.conn(f + "ffn_connection", g, "ffn"), l.bf16(f + "ffn_norm.weight", g + "ffn_norm.weight", {H});
        if (k == '-') { l.fp8(f + "ffn.ffn.w1", g + "ffn_up.weight", DFF, H), l.fp8(f + "ffn.ffn.w2", g + "ffn_down.weight", H, DFF); continue; }
        l.f32(f + "shortcut_moe_reader.read_logit", g + "hc_moe_read.weight", 3);
        c.experts[f] = l.moe(f, g);
    }
    if (mtp.empty()) return c;
    Lister m = open(mtp);
    const std::string g = "blk.40.", p = "mtp_layers.0.";
    m.sparse(p + "attention.", g), m.bf16(p + "attention_norm.weight", g + "attn_norm.weight", {H}), m.bf16(p + "ffn_norm.weight", g + "ffn_norm.weight", {H});
    c.experts[p] = m.moe(p, g);
    m.fp8("mtp_linear", g + "nextn.eh_proj.weight", H, 2 * H), m.bf16("mtp_norm_e.weight", g + "nextn.enorm.weight", {H});
    m.bf16("mtp_norm_h.weight", g + "nextn.hnorm.weight", {H}), m.bf16("mtp_norm.weight", g + "nextn.shared_head_norm.weight", {H});
    return c;
}

std::string check_gguf(const std::string& path, const std::string& mtp, bool& ok) {
    SafeTensors st;
    const GgufCkpt c = open_gguf(st, path, mtp);
    std::atomic<long long> bad{0}, blocks{0};
    auto rows = [&](const uint8_t* p, int n, int per) {    // n rows of `per` blocks
        std::vector<std::thread> t;
        for (int w = 0; w < 8; w++) t.emplace_back([&, w] {
            std::vector<uint8_t> q(per * 16), s(per);
            long long b = 0;
            for (int r = (int)((long long)n * w / 8); r < (int)((long long)n * (w + 1) / 8); r++) {
                const uint8_t* x = p + (size_t)r * per * GB4;
                unblock4(x, per, q.data(), s.data());
                for (int k = 0; k < per; k++) {
                    uint8_t y[GB4] = {s[k]};
                    for (int j = 0; j < 32; j++) y[1 + (j & 15)] |= (q[k * 16 + j / 2] >> (j & 1 ? 4 : 0) & 15) << (j < 16 ? 0 : 4);   // column j as the packing kernels read it
                    b += memcmp(y, x + k * GB4, GB4) != 0;
                }
            }
            bad += b, blocks += (long long)(n * (long long)(w + 1) / 8 - (long long)n * w / 8) * per;
        });
        for (auto& x : t) x.join();
    };
    for (const auto& e : c.experts) rows(e.second.w1, NEXP * EXPN, LAT / 32), rows(e.second.w2, NEXP * LAT, EXPN / 32);
    struct Err { double d = 0, n = 0, worst = 0; int tensors = 0; void add(double a, double b) { d += a, n += b, tensors++; if (b > 0) worst = std::max(worst, std::sqrt(a / b)); } } bf, f8, i8;
    for (const auto& e : c.dense) {
        const TensorInfo& t = st.get(e.first);
        const size_t C = (size_t)t.shape.back(), R = t.nbytes / 2 / C;
        const std::string stem = e.first.size() > 7 ? e.first.substr(0, e.first.size() - 7) : "";
        const float* sc = st.has(stem + ".qscale_weight") ? (const float*)st.get(stem + ".qscale_weight").data : nullptr;
        const bool gdp = !sc && C % 128 == 0 && R > 256 && e.first.find("attention.w") != std::string::npos;   // the GDP projections: INT8, a bf16 step per 128 columns, rounded up
        std::mutex mu;
        double a[3] = {}, n = 0;
        threads((int)R, t.nbytes, [&](int from, int to) {
            std::vector<float> x(C);
            double q[3] = {}, m = 0;
            for (int r = from; r < to; r++) {
                e.second(r, x.data());
                const uint16_t* w = (const uint16_t*)t.data + (size_t)r * C;
                for (size_t k = 0; k < C; k += 128) {
                    float v[128], top = 0;
                    const size_t N = std::min<size_t>(128, C - k);
                    for (size_t i = 0; i < N; i++) { const uint32_t u = (uint32_t)w[k + i] << 16; memcpy(&v[i], &u, 4); top = std::max(top, std::fabs(v[i])); }
                    float step = top / 127.f;
                    uint32_t u; memcpy(&u, &step, 4); u = (u + 0xffff) & 0xffff0000u; memcpy(&step, &u, 4);
                    for (size_t i = 0; i < N; i++) {
                        const double y = x[k + i];
                        m += y * y, q[0] += (v[i] - y) * (v[i] - y);
                        if (sc) {
                            const float s = sc[(size_t)r * (C / 32) + (k + i) / 32], z = v[i] / s;
                            const float g = z == 0.f ? 1.f : std::ldexp(1.f, std::max(std::ilogb(z), -6) - 3);
                            const double f = std::min(448.f, std::max(-448.f, std::nearbyint(z / g) * g)) * s;
                            q[1] += (f - y) * (f - y);
                        }
                        if (gdp && step > 0) { const double f = std::nearbyint(v[i] / step) * step; q[2] += (f - y) * (f - y); }
                    }
                }
            }
            std::lock_guard<std::mutex> l(mu);
            n += m; for (int i = 0; i < 3; i++) a[i] += q[i];
        });
        bf.add(a[0], n);
        if (sc) f8.add(a[1], n);
        if (gdp) i8.add(a[2], n);
        st.drop_prefix(stem.empty() ? e.first : stem + ".");
    }
    ok = bad == 0 && blocks > 0;
    char b[600];
    auto rel = [](const Err& e) { return e.n > 0 ? std::sqrt(e.d / e.n) : 0.; };
    snprintf(b, sizeof b, "experts: %lld blocks of 32 values in %zu layers, %lld differ from the file\ndense tensors, relative rounding error (RMS, worst tensor): bf16 %.2e %.2e (%d), FP8 %.4f %.4f (%d), INT8 %.4f %.4f (%d)\n",
             (long long)blocks, c.experts.size(), (long long)bad, rel(bf), bf.worst, bf.tensors, rel(f8), f8.worst, f8.tensors, rel(i8), i8.worst, i8.tensors);
    return b;
}
}  // namespace m5
