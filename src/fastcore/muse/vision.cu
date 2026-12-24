// The picture encoder of Muse (vision.h, kernels/vision.cuh). Written from the model's config files and from what the published model code (Hugging Face transformers, models/muse_glimmer, Apache-2.0)
// computes; checked against its numbers (bench: pics/ref_vision.py)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "device.h"
#include "load.h"
#include "vision.h"

namespace muse {
namespace {
#include "kernels/vision.cuh"

constexpr int LAYERS = 50, VFF = 8960, CHUNK = 2048, MID = 4096, WINDOW = 32;
struct St { cudaStream_t s = nullptr; void before(const char*) {} void after(); };
void ok(cudaError_t e, const char* what) { if (e != cudaSuccess) throw std::runtime_error(std::string("the picture encoder: ") + what + ": " + cudaGetErrorString(e)); }
void St::after() { ok(cudaGetLastError(), "a launch"); }
int upto(int n, int per) { return (n + per - 1) / per; }
struct Mod { size_t w, s, lo, b; int N, K; bool four; };      // places in a layer's bytes

struct Encoder final : Vision {
    int dev;
    St s, up;
    char* host = nullptr;                      // the layers one after the other, then the rest
    size_t layer = 0, rest = 0, total = 0, pe = 0, table = 0, pre[2] = {}, post[2] = {}, ad[3] = {};
    Mod mod[6];                                // q, k, v, out, fc1, fc2
    size_t norm[4] = {};
    std::vector<void*> mine;
    cudaEvent_t there[2] = {}, used[2] = {};

    Encoder(const std::string& model, int d) : dev(d) {
        const Files f(model, "");
        auto place = [](size_t& at, size_t n) { const size_t p = at; at += (n + 255) / 256 * 256; return p; };
        const struct { int N, K; bool four; } m[6] = {{VD, VD, true}, {VD, VD, true}, {VD, VD, false}, {VD, VD, true}, {VFF, VD, true}, {VD, VFF, false}};
        for (int i = 0; i < 6; i++) {
            const size_t N = (size_t) m[i].N, K = (size_t) m[i].K;
            mod[i] = Mod{place(layer, m[i].four ? N * K / 2 : N * K), place(layer, N * K / 16), m[i].four ? place(layer, N * K / 16) : 0, place(layer, N * 4), m[i].N, m[i].K, m[i].four};
        }
        for (size_t& n : norm) n = place(layer, VD * 4);
        rest = layer * LAYERS, total = rest;
        pe = place(total, (size_t) VD * VPIX * 2), table = place(total, (size_t) VSIDE * VSIDE * VD * 4);
        for (size_t* p : {pre, post}) for (int i = 0; i < 2; i++) p[i] = place(total, VD * 4);
        ad[0] = place(total, (size_t) MID * VD * 8), ad[1] = place(total, (size_t) MID * MID * 2), ad[2] = place(total, (size_t) H * MID * 2);
        cudaSetDevice(dev);
        ok(cudaHostAlloc((void**) &host, total, cudaHostAllocPortable), "no pinned host memory for its weights");
        auto raw = [&](size_t to, const std::string& n, size_t bytes) {
            const Tensor t = f.find(n, false);
            size_t have = t.dtype == "BF16" || t.dtype == "F16" ? 2 : 1;
            for (auto d : t.shape) have *= (size_t) d;
            if (have != bytes) throw std::runtime_error(n + " has another size than the picture encoder needs");
            std::memcpy(host + to, f.data(n, false), bytes);
        };
        auto wide = [&](size_t to, const std::string& n, size_t count) { std::vector<uint16_t> v(count); const uint16_t* p = (const uint16_t*) f.data(n, false); for (size_t i = 0; i < count; i++) ((float*) (host + to))[i] = from_bf16(p[i]); };
        auto half = [&](size_t to, const std::string& n, int N, int K, int KP) {
            const uint16_t* p = (const uint16_t*) f.data(n, false);
            uint16_t* q = (uint16_t*) (host + to);
            for (int r = 0; r < N; r++) for (int k = 0; k < KP; k++) *q++ = k < K ? to_half(from_bf16(p[(size_t) r * (size_t) K + (size_t) k])) : (uint16_t) 0;
        };
        std::vector<std::thread> t;
        for (int part = 0; part < 8; part++) t.emplace_back([&, part] {
            static const char* names[6] = {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2"};
            static const char* norms[4] = {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"};
            for (int l = part; l < LAYERS; l += 8) {
                const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
                const size_t at = layer * (size_t) l;
                for (int i = 0; i < 6; i++) {
                    const Mod& x = mod[i];
                    const size_t n = (size_t) x.N * (size_t) x.K;
                    raw(at + x.w, p + names[i] + (x.four ? ".weight_packed" : ".weight"), x.four ? n / 2 : n), raw(at + x.s, p + names[i] + ".weight_scale", n / 16), wide(at + x.b, p + names[i] + ".bias", (size_t) x.N);
                    if (x.four) raw(at + x.lo, p + names[i] + ".weight_min", n / 16);
                }
                for (int i = 0; i < 4; i++) wide(at + norm[i], p + norms[i], VD);
            }
        });
        for (auto& x : t) x.join();
        const std::string v = "model.vision_tower.";
        half(pe, v + "patch_embedder.patch_embedding.weight", VD, 1176, VPIX), wide(table, v + "patch_embedder.position_embedding_table.weight", (size_t) VSIDE * VSIDE * VD);
        wide(pre[0], v + "ln_pre.weight", VD), wide(pre[1], v + "ln_pre.bias", VD), wide(post[0], v + "ln_post.weight", VD), wide(post[1], v + "ln_post.bias", VD);
        half(ad[0], "model.vision_adapter.fc1.weight", MID, VD * 4, VD * 4), half(ad[1], "model.vision_adapter.fc2.weight", MID, MID, MID), half(ad[2], "model.vision_projection.weight", H, MID, MID);
        for (St* x : {&s, &up}) ok(cudaStreamCreate(&x->s), "a stream");
        for (int i = 0; i < 2; i++) ok(cudaEventCreate(&there[i]), "an event"), ok(cudaEventCreate(&used[i]), "an event");
    }
    ~Encoder() override {
        cudaSetDevice(dev), leave();
        for (St* x : {&s, &up}) if (x->s) cudaStreamDestroy(x->s);
        for (int i = 0; i < 2; i++) for (cudaEvent_t e : {there[i], used[i]}) if (e) cudaEventDestroy(e);
        if (host) cudaFreeHost(host);
    }
    void leave() { for (St* x : {&s, &up}) if (x->s) cudaStreamSynchronize(x->s); for (void* p : mine) cudaFree(p); mine.clear(); }
    template <class T> T* take(size_t n) {
        void* p = nullptr;
        ok(cudaMalloc(&p, n * sizeof(T)), "no memory left on the card for this picture");
        mine.push_back(p), most_bytes += n * sizeof(T);
        return (T*) p;
    }
    template <class T> T* give(const std::vector<T>& v) { T* p = take<T>(v.size()); ok(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "a copy"); return p; }
    void send(void* to, size_t from, size_t n, St& x) { ok(cudaMemcpyAsync(to, host + from, n, cudaMemcpyHostToDevice, x.s), "a copy"); }
    void show(const char* name, const float* y, int n, int width, const std::vector<int>* place) {      // tests
        std::vector<float> v((size_t) n * (size_t) width), o;
        ok(cudaStreamSynchronize(s.s), "a layer"), ok(cudaMemcpy(v.data(), y, v.size() * 4, cudaMemcpyDeviceToHost), "a copy");
        if (place) { o.resize(v.size()); for (int i = 0; i < n; i++) std::copy_n(v.data() + (size_t) (*place)[(size_t) i] * (size_t) width, width, o.data() + (size_t) i * (size_t) width); v.swap(o); }
        look(name, v.data(), n, width);
    }
    template <int OUT> void gemm(const u16* x, const u16* w, const float* bias, int n, int K, int N, void* y) { RUN(s, upto(n, 128) * upto(N, 128), 256, v_gemm<OUT>, x, w, bias, n, K, N, y); }

    void encode(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& rows) override {
        if (w < 28 || h < 28 || w % 28 || h % 28 || (long long) w * h > 4096ll * 28 * 28) throw std::runtime_error("a picture of a size that the encoder does not take");
        cudaSetDevice(dev);
        struct Leave { Encoder& e; ~Leave() { e.leave(); } } leave_{*this};
        const auto t0 = std::chrono::steady_clock::now();
        most_bytes = 0;
        const int gw = w / 14, gh = h / 14, n = gw * gh, cells = n / 4;
        std::vector<int> slot, place((size_t) n), at[2];      // slot: place in the order of the windows -> patch; place: the other way; at: a row's key among the parts, [0] in its window, [1] in the whole
        std::vector<int2> pos;
        std::vector<Tap> tap;
        std::vector<Job> job[2];
        int parts[2] = {0, upto(n, VKEYS)};
        for (int wy = 0; wy < gh; wy += WINDOW) for (int wx = 0; wx < gw; wx += WINDOW) {
            const int first = (int) slot.size();
            for (int y = wy; y < std::min(gh, wy + WINDOW); y++) for (int x = wx; x < std::min(gw, wx + WINDOW); x++) {
                place[(size_t) (y * gw + x)] = (int) slot.size(), at[0].push_back(parts[0] * VKEYS + (int) slot.size() - first), at[1].push_back((int) slot.size());
                slot.push_back(y * gw + x), pos.push_back(make_int2(x + 1, y + 1));
                // (patch number i reads the table where number i of a picture with height and width exchanged would)
                const int i = y * gw + x;
                Tap t;
                const float a = ((float) (i / gh) + .5f) * VSIDE / (float) gw - .5f, b = ((float) (i % gh) + .5f) * VSIDE / (float) gh - .5f;
                const int a0 = (int) std::floor(a), b0 = (int) std::floor(b);
                for (int k = 0; k < 4; k++) {
                    const int r = a0 + k / 2, c = b0 + k % 2;
                    const bool in = r >= 0 && r < VSIDE && c >= 0 && c < VSIDE;
                    t.at[k] = in ? r * VSIDE + c : 0, t.w[k] = in ? (1.f - std::fabs(a - (float) r)) * (1.f - std::fabs(b - (float) c)) : 0.f;
                }
                tap.push_back(t);
            }
            const int m = (int) slot.size() - first;
            for (int r = 0; r < m; r += 64) job[0].push_back({first + r, std::min(64, m - r), parts[0], m});
            parts[0] += upto(m, VKEYS);
        }
        for (int r = 0; r < n; r += 64) job[1].push_back({r, std::min(64, n - r), 0, n});
        const int most = std::max(parts[0], parts[1]);
        const size_t N = (size_t) n;
        char* bytes[2] = {take<char>(layer), take<char>(layer)};
        u16 *wt = take<u16>((size_t) H * MID), *hv = take<u16>(std::max(N * VD, (size_t) cells * H)), *qs = take<u16>(N * VD), *ks = take<u16>((size_t) most * VKEYS * VD), *vs = take<u16>((size_t) most * VKEYS * VD), *mid = take<u16>(std::max((size_t) std::min(n, CHUNK) * VFF, (size_t) cells * MID * 2));
        float *x = take<float>(N * VD), *y = take<float>(std::max(N * VD, (size_t) cells * H)), *tb = take<float>((size_t) VSIDE * VSIDE * VD), *nm = take<float>(VD * 4);
        const unsigned char* px = give(std::vector<unsigned char>(rgb, rgb + (size_t) w * (size_t) h * 3));
        const int *slots = give(slot), *places = give(place), *ats[2] = {give(at[0]), give(at[1])};
        const int2* ps = give(pos);
        const Tap* tp = give(tap);
        const Job* jobs[2] = {give(job[0]), give(job[1])};
        size_t all = 0;
        ok(cudaMemGetInfo(&least_free, &all), "the card's memory");
        auto load = [&](int l) {               // into buffer l & 1, once the layer before the last has used it
            if (l >= LAYERS) return;
            if (l > 1) ok(cudaStreamWaitEvent(up.s, used[l & 1], 0), "a wait");
            send(bytes[l & 1], layer * (size_t) l, layer, up), ok(cudaEventRecord(there[l & 1], up.s), "an event");
        };
        load(0), load(1);
        for (u16* p : {ks, vs}) ok(cudaMemsetAsync(p, 0, (size_t) most * VKEYS * VD * 2, s.s), "a clear");      // the places behind a window's last key count 0 times what is there: it must be a number
        send(wt, pe, (size_t) VD * VPIX * 2, s), send(tb, table, (size_t) VSIDE * VSIDE * VD * 4, s);
        for (int i = 0; i < 2; i++) send(nm + i * VD, pre[i], VD * 4, s), send(nm + (2 + i) * VD, post[i], VD * 4, s);
        RUN(s, n, 256, v_patches, px, slots, gw, n, hv);
        gemm<0>(hv, wt, nullptr, n, VPIX, VD, y);
        RUN(s, n, 256, v_positions, tp, tb, y);
        if (look) show("embedded", y, n, VD, &place);
        RUN(s, n, 256, v_norm, y, nm, nm + VD, x, (u16*) nullptr);
        for (int l = 0; l < LAYERS; l++) {
            const int whole = l % 4 == 3 || l == LAYERS - 1;
            const char* b = bytes[l & 1];
            ok(cudaStreamWaitEvent(s.s, there[l & 1], 0), "a wait");
            auto weight = [&](int i) {
                const Mod& m = mod[i];
                if (m.four) RUN(s, m.N, 256, v_unpack4, (const unsigned char*) (b + m.w), (const u16*) (b + m.s), (const u16*) (b + m.lo), m.N, m.K, wt); else RUN(s, m.N, 256, v_unpack8, (const signed char*) (b + m.w), (const u16*) (b + m.s), m.N, m.K, wt);
                return (const float*) (b + m.b);
            };
            RUN(s, n, 256, v_norm, x, (const float*) (b + norm[0]), (const float*) (b + norm[1]), (float*) nullptr, hv);
            gemm<0>(hv, wt, weight(0), n, VD, VD, y);
            RUN(s, n, 256, v_place<0>, y, ps, ats[whole], n, parts[whole], qs);
            gemm<0>(hv, wt, weight(1), n, VD, VD, y);
            RUN(s, n, 256, v_place<1>, y, ps, ats[whole], n, parts[whole], ks);
            gemm<0>(hv, wt, weight(2), n, VD, VD, y);
            RUN(s, n, 256, v_place<2>, y, ps, ats[whole], n, parts[whole], vs);
            RUN(s, VHEADS * (int) job[whole].size(), 128, v_attn, qs, ks, vs, jobs[whole], (int) job[whole].size(), n, parts[whole], hv);
            gemm<2>(hv, wt, weight(3), n, VD, VD, x);
            RUN(s, n, 256, v_norm, x, (const float*) (b + norm[2]), (const float*) (b + norm[3]), (float*) nullptr, hv);
            for (int r = 0; r < n; r += CHUNK) {
                const int k = std::min(CHUNK, n - r);
                gemm<1>(hv + (size_t) r * VD, wt, weight(4), k, VD, VFF, mid);
                gemm<2>(mid, wt, weight(5), k, VFF, VD, x + (size_t) r * VD);
            }
            ok(cudaEventRecord(used[l & 1], s.s), "an event"), load(l + 2);
            if (look) { const std::string name = "layer" + std::to_string(l); show(name.c_str(), x, n, VD, nullptr); }
        }
        RUN(s, n, 256, v_norm, x, nm + 2 * VD, nm + 3 * VD, y, (u16*) nullptr);
        RUN(s, cells, 256, v_merge, y, places, gw, hv);
        const size_t half = (size_t) cells * MID;
        send(wt, ad[0], (size_t) MID * VD * 8, s), gemm<1>(hv, wt, nullptr, cells, VD * 4, MID, mid);
        send(wt, ad[1], (size_t) MID * MID * 2, s), gemm<1>(mid, wt, nullptr, cells, MID, MID, mid + half);
        send(wt, ad[2], (size_t) H * MID * 2, s), gemm<0>(mid + half, wt, nullptr, cells, MID, H, y);
        RUN(s, cells, 256, v_rows, y, hv);
        rows.resize((size_t) cells * H);
        ok(cudaMemcpyAsync(rows.data(), hv, rows.size() * 2, cudaMemcpyDeviceToHost, s.s), "a copy"), ok(cudaStreamSynchronize(s.s), "a picture");
        for (uint16_t v : rows) if ((v & 0x7c00) == 0x7c00) throw std::runtime_error("a number overflowed in the picture");
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};
}  // namespace
std::unique_ptr<Vision> open_vision(const std::string& model, int device) { return std::make_unique<Encoder>(model, device); }
}  // namespace muse
