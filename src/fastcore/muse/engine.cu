// The engine of Muse Glimmer 1.5 on two cards. Card A (the larger one) has the running sum, attention, all K/V and the drafter; the MLPs and the output head lie on both (plan.h).
// Steps (up to 32 rows of any seats) and prompt pieces (up to 2,048 rows of a seat) run the same kernels but for the products (k_gemv, k_gemm) and the way between the cards (words that a kernel
// stores into the other card and one there waits for; copies and events). Both give the same bits for a row.
// Launches are plain ones, card after card in the order of what needs what: whatever is launched can end, so a kernel that waits for the other card never waits for the host.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "device.h"
#include "engine.h"
#include "lean_head.h"
#include "load.h"
#include "pick.h"
#include "tree.h"
#include "speedy/fastcore/env.h"

namespace muse {
namespace {
#include "kernels/linear.cuh"
#include "kernels/rows.cuh"
#include "kernels/attention.cuh"
#include "kernels/drafter.cuh"
#include "link.cuh"

constexpr int RD = PIECE, A = 0, B = 1, MASK_TOKEN = 201818;
void cu(cudaError_t e, const char* what) { if (e != cudaSuccess) throw Stopped(std::string("a card stopped at ") + what + ": " + cudaGetErrorString(e)); }
#define CU(x) cu((x), #x)

struct Prof {
    struct Item { const char *part, *name; int card; cudaEvent_t a, b; };
    bool on = false;
    const char* part = "";                     // of the step: the text model's launches, the drafter's
    std::vector<Item> v;
    std::vector<cudaEvent_t> spare[2];         // made once: making them takes longer than some kernels
    void more(int card, int n) { for (int i = 0; i < n; i++) { cudaEvent_t e = nullptr; cu(cudaEventCreate(&e), "an event"); spare[card].push_back(e); } }
    cudaEvent_t event(int card) {
        if (spare[card].empty()) more(card, 4096);
        const cudaEvent_t e = spare[card].back();
        spare[card].pop_back();
        return e;
    }
};
struct St {                                    // a stream of a card
    int card = 0, dev = 0;
    cudaStream_t s = nullptr;
    Prof* prof = nullptr;
    bool* busy = nullptr;
    const char* what = nullptr;                // a better name than the kernel's for what is launched now
    void use() const { cudaSetDevice(dev); }
    void before(const char* name) {
        use();
        if (busy) *busy = true;
        if (!prof || !prof->on) return;
        const Prof::Item i{prof->part, what ? what : name, card, prof->event(card), prof->event(card)};
        CU(cudaEventRecord(i.a, s)), prof->v.push_back(i);
    }
    void after() { CU(cudaGetLastError()); if (prof && prof->on) CU(cudaEventRecord(prof->v.back().b, s)); }
};
struct Layer { Mat qkvg[2], o[2], gu[2], d[2]; float* norm[4] = {}; };
struct DLayer { Mat qkv, o, gu, d; float* norm[2] = {}; u16 *qn = nullptr, *kn = nullptr, *base[2] = {}, *dyn[2] = {}; };
int blocks(long long n, int per) { return (int) ((n + per - 1) / per); }

struct Cards final : Probe {
    Config cfg;
    Split sp;
    int dev[2] = {0, 1}, nh[2], ff[2], hn[2], seats, chat, tcap, npages = 0;
    bool p2p = false, drafts = false, trees = false;
    Fault fault;
    bool &dead = fault.dead;
    St s[2], cs[2];
    cudaEvent_t ready[2] = {}, sent[2] = {};   // of card c: what it wants to send is there; its last copy to the other card is there
    Prof prof;
    unsigned tag = 0, *late = nullptr;
    GiveOrder order;
    std::vector<int> run;                      // layers that are loaded, in order
    // ---- weights
    std::vector<Layer> L;
    Mat headm[2];
    unsigned char* ew = nullptr;
    u16 *es = nullptr, *eo = nullptr;
    float *fnorm = nullptr, *freq = nullptr;
    std::vector<DLayer> D;
    Mat dfc;
    float *dhn = nullptr, *dnorm = nullptr;
    u16* dsel = nullptr;
    std::vector<uint16_t> pre, suc;
    // ---- buffers
    long long used[2] = {};
    bool counting = false;
    float *x = nullptr, *y1[2] = {}, *at[2] = {}, *z1[2] = {}, *yo[2] = {}, *rz = nullptr, *gu[2] = {}, *zt[2] = {}, *zd[2] = {}, *mx[2] = {}, *least[2] = {};
    u16 *qf[2] = {}, *lin[2] = {}, *tap = nullptr, *rings[2] = {}, *dring = nullptr, *dkvo = nullptr, *dside = nullptr;
    char *side[2] = {}, *q[2] = {}, *q1[2] = {}, *q2[2] = {}, *qt = nullptr, *qff = nullptr, *rx[2] = {}, *pool[2] = {};
    int *table_[2] = {}, *ids = nullptr, *bad = nullptr, *count[2] = {};
    uint2* list[2] = {};
    float *dx = nullptr, *dh = nullptr, *ddyn = nullptr, *dqo = nullptr, *dg = nullptr;
    size_t RXMAX = 0, RXROWS = 0;              // parts of rx: the largest values, then on B the codes of a step's rows, on A twice B's sums
    // ---- on the host
    struct Seat { int pos = 0, dfrom = 0, row0 = 0, rows = 0, drow0 = 0; std::vector<int> way; Sampling smp; };      // way: the rows of the last step that gave its tokens, in a tree
    std::vector<Seat> seat;
    int *hids = nullptr, *hbad = nullptr, *hcount[2] = {}, *htable[2] = {};
    uint2* hlist[2] = {};
    float *hz = nullptr, *hg = nullptr;
    std::vector<std::pair<int, void*>> mem;    // device memory by card; -1: host

    // ================================================================ memory
    template <class T> void take(T*& p, int c, long long n) {
        const long long b = (n * (long long) sizeof(T) + 255) / 256 * 256;
        used[c] += b;
        if (counting || !b) return;
        cudaSetDevice(dev[c]);
        void* v = nullptr;
        if (const cudaError_t e = cudaMalloc(&v, (size_t) b); e != cudaSuccess) throw std::runtime_error("card " + std::to_string(c + 1) + " has no " + std::to_string(b / 1000000) + " MB left: " + cudaGetErrorString(e));
        mem.push_back({c, v}), p = (T*) v;
    }
    template <class T> void pin(T*& p, long long n) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, (size_t) n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) throw std::runtime_error("no pinned host memory left");
        std::memset(v, 0, (size_t) n * sizeof(T)), mem.push_back({-1, v}), p = (T*) v;
    }
    // one chat behind more than 262,144 tokens: a row's sums have up to 480 parts, and such an engine takes 16 rows a step (its token and 15 drafts), so that the second card keeps 130 MB more free
    int step_rows() const { return seats == 1 && chat > 262144 ? DBLOCK : MAX_ROWS; }
    int parts() const { return part_of(pages_of(chat) - 1, false) + 1; }
    int ldy1(int c) const { return nh[c] * 34 * HD; }      // 16 queries, a key, a value, 16 gates per K/V head
    void buffers() {
        take(x, A, (long long) RD * H), take(rz, A, (long long) RD * H), take(ids, A, RD), take(bad, A, RD), take(freq, A, HD / 2);
        if (nh[B]) take(freqb, B, HD / 2);
        for (int c = 0; c < 2; c++) {
            take(q[c], c, (long long) Q::slice_bytes(H) * (RD / SL)), take(yo[c], c, (long long) RD * H), take(gu[c], c, (long long) SL * 2 * ff[c]);
            take(q2[c], c, (long long) Q::slice_bytes(ff[c])), take(zt[c], c, (long long) MAX_ROWS * hn[c]), take(mx[c], c, MAX_ROWS * TSEGS), take(least[c], c, MAX_ROWS), take(count[c], c, MAX_ROWS);
            take(list[c], c, MAX_ROWS * TCAP);
            RXMAX = (size_t) RD * 16, RXROWS = 2 * (size_t) MAX_ROWS * H * 4;
            if (p2p) take(rx[c], c, (long long) (RXMAX + rxrows(c)));
            if (!nh[c]) continue;
            const long long slots = std::max((long long) RD * nh[c], (long long) step_rows() * nh[c] * std::max(parts(), 12));
            take(y1[c], c, (long long) RD * ldy1(c)), take(qf[c], c, (long long) RD * nh[c] * QN), take(at[c], c, slots * SLOT), take(z1[c], c, (long long) RD * nh[c] * QN);
            take(q1[c], c, (long long) Q::slice_bytes(nh[c] * QN) * (RD / SL)), take(lin[c], c, (long long) LIN_BYTES(nh[c]) / 2), take(table_[c], c, (long long) seats * tcap);
            if (trees) take(side[c], c, (long long) SIDE_BYTES(nh[c]));
            if (side[c]) CU(cudaSetDevice(dev[c])), CU(cudaMemset(side[c], 0, (size_t) SIDE_BYTES(nh[c])));      // (masked places are read too)
        }
        if (!drafts) return;
        take(tap, A, (long long) DL * RD * H), take(qt, A, (long long) Q::slice_bytes(DL * H)), take(qff, A, (long long) Q::slice_bytes(FF)), take(dx, A, MAX_ROWS * H), take(dh, A, MAX_ROWS * H);
        take(ddyn, A, MAX_ROWS * (H / 4)), take(dqo, A, MAX_ROWS * QW), take(dkvo, A, MAX_ROWS * DKH * 2 * 16 * HD), take(dg, A, MAX_ROWS * DRANK);
        if (trees) take(dside, A, (long long) DL * 32 * DKH * 2 * HD);
        if (dside) CU(cudaSetDevice(dev[A])), CU(cudaMemset(dside, 0, (size_t) DL * 32 * DKH * 2 * HD * sizeof *dside));
        for (int c = 0; c < 2; c++) take(zd[c], c, (long long) MAX_ROWS * hn[c]), take(lt[c], c, (long long) hn[c] * 8), take(lcol[c], c, (long long) std::size(lean_columns)), take(laim[c], c, MAX_ROWS * 8);
    }
    float *freqb = nullptr, *lcol[2] = {}, *laim[2] = {};
    u16* lt[2] = {};
    const bool whole_head = std::getenv("MUSE_WHOLE_HEAD") != nullptr;      // the drafter reads all parts of the head (to compare)
    void lean_table() {
        constexpr int C = LEAN_REST * WGRP, D = LEAN_DIRS + 1;
        std::vector<float> v((size_t) C * D);
        for (int d = 0; d < D; d++) {
            double l = 0;
            for (int i = 0; i < C; i++) l += (double) lean_columns[i * D + d] * lean_columns[i * D + d];
            for (int i = 0; i < C; i++) v[(size_t) d * C + i] = (float) (lean_columns[i * D + d] / (d ? std::sqrt(l) : 1e4));
        }
        for (int c = 0; c < 2; c++) { up(lcol[c], v.data(), v.size() * 4, c); RUN(s[c], blocks(hn[c], 8), 256, k_lean_table, headm[c], lcol[c], lt[c]); }
        wait({&s[A], &s[B]});
    }
    void up(void* to, const void* from, size_t n, int c) { cudaSetDevice(dev[c]), CU(cudaMemcpy(to, from, n, cudaMemcpyHostToDevice)); }

    // ================================================================ weights
    // part: rows from n0 of the matrix are those of tensor `name` that place() gives to card c
    void pack(const Files& f, bool dr, const Mat& m, int c, const std::vector<std::pair<std::string, int>>& part) {
        std::vector<uint8_t> w(w_bytes(m.N, m.K));
        std::vector<uint16_t> so(s_bytes(m.N, m.K) / 2);
        std::vector<std::thread> t;
        int n = 0;
        for (auto& [name, n0] : part) {
            const Tensor tw = f.find(name + ".weight_packed", dr), ts = f.find(name + ".weight_scale", dr);
            Slice a, b;
            for (const Slice& i : place(tw, sp, dr)) if (i.at == c) a = i;
            for (const Slice& i : place(ts, sp, dr)) if (i.at == c) b = i;
            const int rows = (int) (a.r1 - a.r0);
            if ((a.c1 - a.c0) * 2 != m.K || n0 % 8 || n0 + rows > m.N || (b.c1 - b.c0) * WGRP != m.K) throw std::runtime_error(name + ": the plan and the engine do not agree");
            n += rows;
            const size_t wrow = (size_t) tw.shape[1], srow = (size_t) ts.shape[1];
            const uint8_t* wp = (const uint8_t*) f.data(name + ".weight_packed", dr) + a.c0;
            const uint16_t *sc = (const uint16_t*) f.data(name + ".weight_scale", dr) + b.c0, *of = (const uint16_t*) f.data(name + ".weight_offset", dr) + b.c0;
            const int step = std::max(8, (rows / 8 + 7) / 8 * 8);
            for (int r = 0; r < rows; r += step) t.emplace_back([=, &w, &so] { pack_rows(w.data(), so.data(), n0 + r, m.K, wp, wrow, sc, of, srow, (int) a.r0 + r, (int) a.r0 + std::min(rows, r + step)); });
        }
        for (auto& i : t) i.join();
        if (n != m.N) throw std::runtime_error(part[0].first + ": rows are missing in the engine's matrix");
        up((void*) m.w, w.data(), w.size(), c), up((void*) m.s, so.data(), so.size() * 2, c);
    }
    Mat mat(int c, int N, int K) { if (N % 16 || K % WGRP) throw std::runtime_error("a matrix must have a multiple of 16 rows and of 256 columns"); Mat m; char* w = nullptr; unsigned* t = nullptr; take(w, c, (long long) w_bytes(N, K)), take(t, c, (long long) s_bytes(N, K) / 4), m.w = w, m.s = t, m.N = N, m.K = K; return m; }
    float* norm(const Files& f, bool dr, const std::string& n, float add) {
        const uint16_t* p = (const uint16_t*) f.data(n, dr);
        std::vector<float> v((size_t) H);
        for (int i = 0; i < H; i++) v[(size_t) i] = add + from_bf16(p[i]);
        float* to = nullptr;
        take(to, A, H), up(to, v.data(), H * 4, A);
        return to;
    }
    u16* plain(const Files& f, bool dr, const std::string& n) { const Tensor t = f.find(n, dr); u16* p = nullptr; take(p, A, t.bytes / 2), up(p, f.data(n, dr), (size_t) t.bytes, A); return p; }
    void load(const Files& f) {
        const std::string lm = "model.language_model.";
        const auto t0 = std::chrono::steady_clock::now();
        L.resize(NL);
        for (int l : run) {
            const std::string p = lm + "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
            Layer& y = L[(size_t) l];
            for (int c = 0; c < 2; c++) {
                y.gu[c] = mat(c, 2 * ff[c], H), y.d[c] = mat(c, H, ff[c]);
                pack(f, false, y.gu[c], c, {{m + "gate_proj", 0}, {m + "up_proj", ff[c]}}), pack(f, false, y.d[c], c, {{m + "down_proj", 0}});
                if (!nh[c]) continue;
                y.qkvg[c] = mat(c, ldy1(c), H), y.o[c] = mat(c, H, nh[c] * QN);
                pack(f, false, y.qkvg[c], c, {{a + "q_proj", 0}, {a + "k_proj", nh[c] * QN}, {a + "v_proj", nh[c] * (QN + HD)}, {a + "gate_proj", nh[c] * (QN + 2 * HD)}}), pack(f, false, y.o[c], c, {{a + "o_proj", 0}});
            }
            int i = 0;
            for (const char* n : {"input", "post_attention", "pre_feedforward", "post_feedforward"}) y.norm[i++] = norm(f, false, p + n + "_layernorm.weight", 1.f);
        }
        for (int c = 0; c < 2; c++) headm[c] = mat(c, hn[c], H), pack(f, false, headm[c], c, {{"lm_head", 0}});
        fnorm = norm(f, false, lm + "norm.weight", 0.f);
        const Tensor e = f.find(lm + "embed_tokens.weight_packed", false), g = f.find(lm + "embed_tokens.weight_scale", false);
        take(ew, A, e.bytes), take(es, A, g.bytes / 2), take(eo, A, g.bytes / 2);
        up(ew, f.data(e.name, false), (size_t) e.bytes, A), up(es, f.data(g.name, false), (size_t) g.bytes, A), up(eo, f.data(lm + "embed_tokens.weight_offset", false), (size_t) g.bytes, A);
        if (drafts) {
            dfc = mat(A, H, DL * H), pack(f, true, dfc, A, {{"fc", 0}});
            dhn = norm(f, true, "hidden_norm.weight", 0.f), dnorm = norm(f, true, "norm.weight", 0.f), dsel = plain(f, true, "candidate_selector.hidden_projection.weight");
            for (auto [v, n] : {std::pair{&pre, "predecessor"}, std::pair{&suc, "successor"}}) { const uint16_t* p = (const uint16_t*) f.data(std::string("candidate_selector.") + n + "_codebook", true); v->assign(p, p + (size_t) VOCAB * DRANK); }
            for (int l = 0; l < DL; l++) {
                const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
                DLayer y;
                y.qkv = mat(A, QW + 2 * DKH * HD, H), y.o = mat(A, H, QW), y.gu = mat(A, 2 * FF, H), y.d = mat(A, H, FF);
                pack(f, true, y.qkv, A, {{a + "q_proj", 0}, {a + "k_proj", QW}, {a + "v_proj", QW + DKH * HD}}), pack(f, true, y.o, A, {{a + "o_proj", 0}});
                pack(f, true, y.gu, A, {{m + "gate_proj", 0}, {m + "up_proj", FF}}), pack(f, true, y.d, A, {{m + "down_proj", 0}});
                y.norm[0] = norm(f, true, p + "input_layernorm.weight", 0.f), y.norm[1] = norm(f, true, p + "post_attention_layernorm.weight", 0.f);
                y.qn = plain(f, true, a + "q_norm.weight"), y.kn = plain(f, true, a + "k_norm.weight");
                int i = 0;
                for (const char* n : {"attention", "mlp"}) y.base[i] = plain(f, true, p + n + "_conv.base_kernel"), y.dyn[i++] = plain(f, true, p + n + "_conv.kernel_projection.weight");
                D.push_back(y);
            }
        }
        std::fprintf(stderr, "[fastcore] Muse: weights on the cards after %.0f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    // ================================================================ start and end
    explicit Cards(const Config& g) : cfg(g), sp(g.set.split), seats(g.set.seats), chat(g.set.chat), tcap(pages_of(g.set.chat) + 1), drafts(g.set.drafts && !g.drafter.empty()), trees(drafts && g.trees) {
        if (const std::string e = sp.error(); !e.empty()) throw std::runtime_error(e);
        const std::vector<Card> all = muse::cards(g.devices);
        if (all.size() < 2) throw std::runtime_error("Muse needs two cards");
        for (int c = 0; c < 2; c++) {
            dev[c] = all[(size_t) c].id, nh[c] = sp.kv_heads(c), ff[c] = c == A ? sp.ff_a : FF - sp.ff_a, hn[c] = c == A ? sp.head_a : VOCAB - sp.head_a;
            for (St* t : {&s[c], &cs[c]}) { t->card = c, t->dev = dev[c], t->prof = t == &s[c] ? &prof : nullptr, t->busy = &fault.busy; cudaSetDevice(dev[c]); CU(cudaStreamCreate(&t->s)); }
            CU(cudaEventCreate(&ready[c])), CU(cudaEventCreate(&sent[c]));
        }
        run = g.only;
        if (run.empty()) for (int l = 0; l < NL; l++) run.push_back(l);
        try { start(); } catch (...) { end(); throw; }
    }
    void start() {
        p2p = link_ok(dev);
        std::fprintf(stderr, "[fastcore] Muse: the cards exchange through %s\n", p2p ? "peer access" : "host memory");
        for (int c = 0; c < 2; c++) {          // what is free now, less what launches and the driver take later
            size_t fr = 0, tot = 0;
            cudaSetDevice(dev[c]), CU(cudaMemGetInfo(&fr, &tot));
            cfg.set.usable[c] = (long long) fr - 150000000ll;
        }
        counting = true, buffers(), counting = false;
        for (int c = 0; c < 2; c++) cfg.set.work[c] = used[c], used[c] = 0;
        cfg.set.draft_work = 0;                // (in work already)
        cfg.set.drafts = drafts;
        Room r[2];
        if (const std::string e = fit_error(cfg.set, r, &npages); !e.empty()) throw std::runtime_error(e);
        std::fprintf(stderr, "%s", room_table(r).c_str());
        {
            Files f(cfg.model, drafts ? cfg.drafter : "");
            load(f);
        }
        buffers();
        float fq[HD / 2];
        for (int i = 0; i < HD / 2; i++) fq[i] = 1.f / powf(500000.f, (float) (2 * i) / 128.f);
        up(freq, fq, sizeof fq, A);
        if (nh[B]) up(freqb, fq, sizeof fq, B);
        for (int c = 0; c < 2; c++) {
            if (!p2p) pin(rx[c], (long long) (RXMAX + rxrows(c)));
            else CU(cudaSetDevice(dev[c])), CU(cudaMemset(rx[c], 0, RXMAX + rxrows(c)));
            if (c == A) { if (p2p) CU(cudaMemset(rx[c] + RXMAX, 0xff, RXROWS)); else std::memset(rx[c] + RXMAX, 0xff, RXROWS); }      // NOT_YET
            pin(hcount[c], MAX_ROWS), pin(hlist[c], MAX_ROWS * TCAP), pin(htable[c], (long long) seats * tcap);
            if (!nh[c]) continue;
            take(rings[c], c, seats * ring_bytes(sp, c) / 2), take(pool[c], c, npages * page_bytes(sp, c));
            cudaSetDevice(dev[c]);
            CU(cudaMemset(rings[c], 0, (size_t) (seats * ring_bytes(sp, c)))), CU(cudaMemset(pool[c], 0, (size_t) (npages * page_bytes(sp, c)))), CU(cudaMemset(lin[c], 0, LIN_BYTES(nh[c])));     // (masked places are read too: nothing there may be infinite)
        }
        if (drafts) take(dring, A, seats * DRING_BYTES / 2), cudaSetDevice(dev[A]), CU(cudaMemset(dring, 0, (size_t) (seats * DRING_BYTES))), CU(cudaMemset(dkvo, 0, (size_t) MAX_ROWS * DKH * 2 * 16 * HD * 2));      // k_dattn weighs places nobody wrote with 0: they must hold numbers
        if (drafts) lean_table();
        pin(late, 1), pin(hids, RD), pin(hbad, RD), pin(hz, VOCAB), pin(hg, MAX_ROWS * DRANK);
        seat.resize((size_t) seats);
        for (int c = 0; c < 2; c++) std::fprintf(stderr, "[fastcore] Muse: card %d keeps %.2f GB free\n", c + 1, (double) free_bytes(c) / 1e9);
    }
    void end() {
        if (!dead) for (int c = 0; c < 2; c++) for (St* t : {&s[c], &cs[c]}) if (t->s) t->use(), cudaStreamSynchronize(t->s);
#ifdef MUSE_COUNT_LATE
        if (late) std::fprintf(stderr, "sums written before the last ones were taken: %u, in %u exchanges\n", *late, order.given);
#endif
        if (dead) return;                      // (after a stopped card nothing can be waited for; the process ends)
        for (auto it = mem.rbegin(); it != mem.rend(); ++it) { if (it->first < 0) cudaFreeHost(it->second); else cudaSetDevice(dev[it->first]), cudaFree(it->second); }
        mem.clear();
        for (auto& b : slabs) cudaFreeHost(b.p);
        slabs.clear();
        for (int c = 0; c < 2; c++) for (St* t : {&s[c], &cs[c]}) if (t->s) t->use(), cudaStreamDestroy(t->s), t->s = nullptr;
    }
    ~Cards() override { end(); }
#ifdef MUSE_CPU
    static constexpr int PATIENCE = 3600;
#else
    static constexpr int PATIENCE = 60;        // seconds for one step or prompt piece
#endif
    void wait(std::initializer_list<St*> v) {
        const auto t0 = std::chrono::steady_clock::now();
        for (St* t : v) {
            t->use();
            cudaError_t e;
            while ((e = cudaStreamQuery(t->s)) == cudaErrorNotReady) if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(PATIENCE)) { dead = true; throw Stopped("a card does not answer"); }
            if (e != cudaSuccess) dead = true;
            cu(e, "a step");
        }
        if (!fault.busy) return;
        fault.busy = false;
        for (int c = 0; c < 2; c++) for (const St* t : {&s[c], &cs[c]}) if (t->s && cudaStreamQuery(t->s) != cudaSuccess) fault.busy = true;
    }
    template <class F> auto guard(const F& f) { return fault.guard(f); }

    // ================================================================ between the cards
    char *maxs(int c, int row0) const { return rx[c] + (size_t) row0 * 16; }
    char *words() const { return rx[B] + RXMAX; }
    // The places for B's sums of number k, two sets in turn, without tags: a place holds NOT_YET until its number is there, and again once k_add took it. This is safe only while B cannot start number k before
    // k_add of number k - 2 has ended: A runs its kernels one after the other, and before every k_give B has a k_take for codes that A sent later than that. `order` checks it for every step: who drops a
    // k_take or gives a step more than one slice of rows gets an error there, not a wrong text
    float *sums(unsigned k) const { return (float*) (rx[A] + RXMAX) + (k & 1) * (size_t) MAX_ROWS * H; }
    size_t rxrows(int c) const { return c == A ? RXROWS : (size_t) MAX_ROWS * CODE_WORDS * 16; }
    Wire wire(int c, bool both, unsigned t, int row0) const { return both ? Wire{maxs(1 - c, row0), maxs(c, row0), t} : Wire{}; }
    void send(int from, void* to, const void* p, size_t n) {   // a copy beside the computing, after what is launched on `from` now
        const int o = 1 - from;
        s[from].use();
        CU(cudaEventRecord(ready[from], s[from].s)), CU(cudaStreamWaitEvent(cs[from].s, ready[from], 0));
        CU(cudaMemcpyPeerAsync(to, dev[o], p, dev[from], n, cs[from].s)), CU(cudaEventRecord(sent[from], cs[from].s));
    }
    void arrived(int from) { s[1 - from].use(), CU(cudaStreamWaitEvent(s[1 - from].s, sent[from], 0)); }

    // ================================================================ products
    void mul(St& t, const Mat& m, Q in, int n, float* y, int ldy, bool piece, const char* what) {
        t.what = what;
        if (!piece) {                          // (long rows of weights: 8 warps a block, else 4 and more blocks; measured)
            if (m.K > H) { if (n <= 16) RUN(t, blocks(m.N, 128), 256, (k_gemv<1, 8>), m, in, n, y, ldy, Guess{}); else RUN(t, blocks(m.N, 128), 256, (k_gemv<2, 8>), m, in, n, y, ldy, Guess{}); }
            else if (n <= 16) RUN(t, blocks(m.N, 64), 128, (k_gemv<1, 4>), m, in, n, y, ldy, Guess{}); else RUN(t, blocks(m.N, 64), 128, (k_gemv<2, 4>), m, in, n, y, ldy, Guess{});
            t.what = nullptr;
            return;
        }
        for (int i = 0; i * SL < n; i++) { const int k = std::min(SL, n - i * SL); RUN(t, blocks(k, 128) * (m.N / 128), 256, k_gemm, m, in.slice(i), k, y + (size_t) i * SL * ldy, ldy); }
        t.what = nullptr;
    }

    void act(St& t, const float* y, int K, const Q& to, const Wire& w, int n) {
        if (K <= 20 * RT) RUN(t, n, RT, k_act<20>, y, 2 * K, K, to, w, n); else RUN(t, n, RT, k_act<39>, y, 2 * K, K, to, w, n);
    }

    // ================================================================ the text model
    struct Work { Rows g, w; Groups gg[2], gw[2]; Ways yg, yw; int n = 0; bool piece = false; };      // rows for global and window layers (their parts differ); groups of up to FEW rows, larger ones; what trees need besides
    static constexpr int FEW = 4;
    void parts_of(Rows& r, Groups (&gs)[2], Ways& ways, bool window, int heads) const {
        if (r.tree) { tree_groups(r, gs, ways, window, heads, FEW); return; }
        for (Groups& g : gs) g.n = 0, g.blocks = 0, g.most = 0;
        int slot = 0;
        for (int i = 0; i < r.n;) {
            int k = 1;
            while (i + k < r.n && k < (window ? 8 : 16) && r.s[i + k] == r.s[i] && r.p[i + k] == r.p[i] + k) k++;
            const int c0 = part_of(window ? std::max(0, r.p[i] - (WIN - 1)) / PAGE : 0, window), ns = part_of(r.p[i + k - 1] / PAGE, window) - c0 + 1;
            Groups& g = gs[k > FEW];
            g.most = std::max(g.most, k), g.g[g.n++] = {i, k, r.s[i], c0, ns, g.blocks};
            g.blocks += ns * heads;
            for (int j = 0; j < k; j++) r.base[i + j] = slot, r.ns[i + j] = ns, slot += ns * heads;
            i += k;
        }
    }
    void prepare(Work& w) const { if (w.piece) return; const int h = nh[A]; parts_of(w.g, w.gg, w.yg, false, h), parts_of(w.w, w.gw, w.yw, true, h); }      // (with a K/V head on each card both have one)
    char* side_glob(int c) const { return side[c] ? side[c] + (size_t) 32 * nh[c] * 2 * NLOC * SIDE_W : nullptr; }
    KvView view(int c, int l, const Rows& r, bool piece) const {
        const bool glob = is_global(l);
        KvView v{pool[c], table_[c], tcap, rings[c], nullptr, 0, glob ? l / 4 : loc_of(l), nh[c], glob ? side_glob(c) : side[c]};
        if (piece && !glob) v.lin = lin[c], v.lin0 = std::max(0, r.p0 - (WIN - 1)) / PAGE * PAGE;
        return v;
    }
    template <int W> void sums(int c, const Work& w, const Rows& r, const Groups (&gs)[2], const KvView& v) {
        const Groups &few = gs[0], &g = gs[1];
        if (w.piece) { if (W) RUN(s[c], blocks(w.n, 8) * nh[c], 256, (k_attn<W, 8>), qf[c], v, r, g, at[c]); else RUN(s[c], blocks(w.n, 16) * nh[c], 512, (k_attn<W, 16>), qf[c], v, r, g, at[c]); return; }
        if (few.most == 1) RUN(s[c], few.blocks, 256, (k_attn_few<W, 1>), qf[c], v, r, few, at[c]);
        else if (few.most == 2) RUN(s[c], few.blocks, 256, (k_attn_few<W, 2>), qf[c], v, r, few, at[c]);
        else if (few.most) RUN(s[c], few.blocks, 256, (k_attn_few<W, 4>), qf[c], v, r, few, at[c]);
        if (g.most > 8) RUN(s[c], g.blocks, 512, (k_attn<W, 16>), qf[c], v, r, g, at[c]); else if (g.n) RUN(s[c], g.blocks, 256, (k_attn<W, 8>), qf[c], v, r, g, at[c]);
        if (r.tree) { const Ways& y = W ? w.yw : w.yg; RUN(s[c], y.blocks, 256, (k_attn_way<W>), qf[c], v, r, y, at[c]); }
    }
    void attention(int c, int l, const Work& w, const Wire& wi) {
        const Layer& y = L[(size_t) l];
        const bool glob = is_global(l);
        const Rows& r = glob ? w.g : w.w;
        const Groups (&gs)[2] = glob ? w.gg : w.gw;
        const KvView v = view(c, l, r, w.piece);
        const float* f = c == A ? freq : freqb;
        mul(s[c], y.qkvg[c], Q{q[c], H}, w.n, y1[c], ldy1(c), w.piece, "qkvg");
        if (v.lin && r.p0) { KvView o = v; o.lin = nullptr; const int from = std::max(0, r.p0 - (WIN - 1)) / 16 * 16; RUN(s[c], blocks(r.p0 - from, 16) * 2 * nh[c], 128, k_ring_copy, o, v, r.s0, from, r.p0, 0); }
        const int vec = blocks((long long) w.n * nh[c] * 18, 8);
        if (glob) RUN(s[c], vec, 256, k_kv<0>, y1[c], ldy1(c), v, r, f, qf[c]); else RUN(s[c], vec, 256, k_kv<1>, y1[c], ldy1(c), v, r, f, qf[c]);
        if (glob) sums<0>(c, w, r, gs, v); else sums<1>(c, w, r, gs, v);
        if (v.lin) { KvView o = v; o.lin = nullptr; const int to = r.p0 + r.n, from = std::max(0, to - (WIN - 1)) / 16 * 16; RUN(s[c], blocks(to - from, 16) * 2 * nh[c], 128, k_ring_copy, o, v, r.s0, from, to, 1); }
        RUN(s[c], w.n, RT, k_gate, y1[c] + nh[c] * (QN + 2 * HD), ldy1(c), at[c], r, nh[c], z1[c], Q{q1[c], nh[c] * QN}, wi);
    }
    // the running sum plus `y` (and B's part), normed for the next product, as codes; to_b: B needs them
    void add(int n, bool piece, const float* y, bool with_b, unsigned zt_, const float* post, const float* pre_, bool to_b, u16* tp = nullptr, float* h = nullptr) {
        AddP a{};
        a.x = x, a.y = y, a.post = post, a.pre = pre_, a.q = Q{q[A], H}, a.tap = tp, a.h = h, a.bad = bad;
        if (y && with_b) { if (piece) arrived(B), a.z = rz; else a.zw = sums(zt_); }
        if (!piece) order.add(zt_, y && with_b, to_b);
        if (to_b && !piece) a.to = words(), a.tag = ++tag;
        RUN(s[A], n, RT, k_add, a, n);
        if (to_b && !piece) RUN(s[B], n, RT, k_take, (const char*) words(), a.tag, Q{q[B], H}, n);
    }
    void codes_to_b(int slice) { const size_t b = Q::slice_bytes(H); send(A, q[B] + (size_t) slice * b, q[A] + (size_t) slice * b, b), arrived(A); }
    // x and the codes for the attention of layer l are there; pre_: norm of what comes after the layer, nullptr: nothing
    void layer_run(int l, const Work& w, const float* next, bool next_to_b, u16* tp) {
        const Layer& y = L[(size_t) l];
        const int n = w.n;
        const bool pc = w.piece, two = nh[B] > 0;
        unsigned t = 0;
        if (two && pc) for (int i = 0; i * SL < n; i++) codes_to_b(i);
        const unsigned tm = ++tag;
        for (int c = 0; c < (two ? 2 : 1); c++) attention(c, l, w, wire(c, two, tm, 0));
        for (int c = 0; c < (two ? 2 : 1); c++) mul(s[c], y.o[c], Q{q1[c], nh[c] * QN}, n, yo[c], H, pc, "o");
        if (two) { if (pc) send(B, rz, yo[B], (size_t) n * H * 4); else { t = order.give(); RUN(s[B], n, RT, k_give, yo[B], sums(t), late, n); } }
        add(n, pc, yo[A], two, t, y.norm[1], y.norm[2], true);
        for (int i = 0; i * SL < n; i++) {     // the MLP: a slice after the other on both cards, B's parts travel while the next slice is computed
            const int k = std::min(SL, n - i * SL);
            if (pc) codes_to_b(i);
            const unsigned ta = ++tag;
            for (int c = B; c >= A; c--) mul(s[c], y.gu[c], Q{q[c], H}.slice(i), k, gu[c], 2 * ff[c], pc, "gate up");
            for (int c = B; c >= A; c--) act(s[c], gu[c], ff[c], Q{q2[c], ff[c]}, wire(c, true, ta, i * SL), k);
            for (int c = B; c >= A; c--) mul(s[c], y.d[c], Q{q2[c], ff[c]}, k, yo[c] + (size_t) i * SL * H, H, pc, "down");
            if (pc) send(B, rz + (size_t) i * SL * H, yo[B] + (size_t) i * SL * H, (size_t) k * H * 4);
            else { t = order.give(); RUN(s[B], k, RT, k_give, yo[B], sums(t), late, k); }
        }
        add(n, pc, yo[A], true, t, y.norm[3], next ? next : fnorm, next_to_b && next, tp);
    }
    struct Run { int at, n; const uint16_t* rows; };          // rows of a prompt piece that belong to a picture
    int tap_of(int l) const { for (int i = 0; i < DL; i++) if (DTAPS[i] == l) return i; return -1; }
    void trunk(Work& w, bool with_head, const std::vector<Run>* pics = nullptr) {
        const int n = w.n;
        const bool two = nh[B] > 0;
        s[A].use();
        CU(cudaMemcpyAsync(ids, hids, (size_t) n * 4, cudaMemcpyHostToDevice, s[A].s)), CU(cudaMemsetAsync(bad, 0, RD * 4, s[A].s));
        RUN(s[A], n, RT, k_embed, ids, ew, es, eo, n, x, true);
        if (pics) for (const Run& p : *pics) { // (rz: nothing else has it before the first layer)
            CU(cudaMemcpyAsync(rz, p.rows, (size_t) p.n * H * 2, cudaMemcpyHostToDevice, s[A].s));
            RUN(s[A], p.n, RT, k_picture, (const u16*) rz, x + (size_t) p.at * H);
        }
        prepare(w);
        add(n, w.piece, nullptr, false, 0, nullptr, L[(size_t) run[0]].norm[0], two);
        for (size_t i = 0; i < run.size(); i++) {
            const bool last = i + 1 == run.size();
            const int k = drafts ? tap_of(run[i]) : -1;
            layer_run(run[i], w, last ? (with_head ? fnorm : nullptr) : L[(size_t) run[i + 1]].norm[0], last ? with_head : two, k < 0 ? nullptr : tap + (size_t) k * RD * H);
        }
    }
    // the head of n rows whose codes are on both cards, the best k of each -> host
    // lean: a guess of 14 of the 26 parts chooses LEAN_TOP and the marks, these get their whole values
    void heads(int n, int k, float* const (&z)[2], bool lean = false) {
        for (int c = 0; c < 2; c++) {
            const int N = hn[c], S = blocks(N, TSEG);
            if (lean) {
                const Q x{q[c], H};
                const Guess e{lt[c], laim[c], c == B || sp.head_a == VOCAB ? VOCAB - 2048 - (c ? sp.head_a : 0) : -1};
                RUN(s[c], n, 256, k_lean_aim, x, lcol[c], laim[c]);
                s[c].what = "lean head";
                if (n <= 16) RUN(s[c], blocks(N, 64), 128, (k_gemv<1, 4, true>), headm[c], x, n, z[c], N, e); else RUN(s[c], blocks(N, 64), 128, (k_gemv<2, 4, true>), headm[c], x, n, z[c], N, e);
                s[c].what = nullptr;
            } else mul(s[c], headm[c], Q{q[c], H}, n, z[c], N, false, "head");
            RUN(s[c], blocks((long long) n * S, 8), 256, k_top_max, z[c], N, n, mx[c]);
            RUN(s[c], n, 256, k_top_least, mx[c], N, n, k, least[c], count[c]);
            RUN(s[c], blocks((long long) n * S, 8), 256, k_top_list, z[c], N, n, least[c], count[c], list[c]);
            if (lean) RUN(s[c], n * 16, 256, k_lean_exact, headm[c], Q{q[c], H}, count[c], list[c], TCAP);
            CU(cudaMemcpyAsync(hcount[c], count[c], (size_t) n * 4, cudaMemcpyDeviceToHost, s[c].s)), CU(cudaMemcpyAsync(hlist[c], list[c], (size_t) n * TCAP * 8, cudaMemcpyDeviceToHost, s[c].s));
        }
    }
    bool cands(int row, std::vector<Cand>& v) const {          // false: too many are as good as the last one
        v.clear();
        for (int c = 0; c < 2; c++) {
            if (hcount[c][row] > TCAP) return false;
            for (int i = 0; i < hcount[c][row]; i++) { const uint2 e = hlist[c][(size_t) row * TCAP + (size_t) i]; v.push_back({(int) e.x + (c ? sp.head_a : 0), of_bits(e.y)}); }
        }
        return !v.empty();
    }
    static bool numbers(const float* v) { for (int i = 0; i < DRANK; i++) if (!std::isfinite(v[i])) return false; return true; }      // (cands() has no NaN: a kernel takes only values >= a bound; this row is copied as it is)
    void all_logits(float* const (&z)[2], int row) {
        for (int c = 0; c < 2; c++) s[c].use(), CU(cudaMemcpyAsync(hz + (c ? sp.head_a : 0), z[c] + (size_t) row * hn[c], (size_t) hn[c] * 4, cudaMemcpyDeviceToHost, s[c].s));
        wait({&s[A], &s[B]});
    }

    // ================================================================ the drafter
    // the text model's sums of these rows -> keys and values of the drafter's context
    void context(const Rows& r, bool piece) {
        prof.part = "context ";
        for (int i = 0; i * SL < r.n; i++) {
            const int k = std::min(SL, r.n - i * SL);
            RUN(s[A], k, RT, k_taps, tap + (size_t) i * SL * H, RD, Q{qt, DL * H}, k);
            mul(s[A], dfc, Q{qt, DL * H}, k, yo[A] + (size_t) i * SL * H, H, piece, "fc");
        }
        AddP a{};
        a.x = yo[A], a.pre = dhn, a.q = Q{q[A], H};
        RUN(s[A], r.n, RT, k_add, a, r.n);
        for (int l = 0; l < DL; l++) {
            const DLayer& y = D[(size_t) l];
            mul(s[A], y.qkv.rows(QW, 2 * DKH * HD), Q{q[A], H}, r.n, y1[A], 2 * DKH * HD, piece, "kv");
            RUN(s[A], blocks((long long) r.n * 2 * DKH, 8), 256, k_dkv, y1[A], 2 * DKH * HD, DView{dring, l, dside}, r, y.qn, y.kn, freq, nullptr, nullptr, DRows{});
        }
        prof.part = "";
    }
    void mul_bf(const u16* w, int N, int n, float* y) {        // dh through a bf16 matrix
        if (n <= 8) RUN(s[A], blocks(N, 64), 256, k_gemv_bf<1>, w, N, H, dh, H, n, y, N);
        else if (n <= 16) RUN(s[A], blocks(N, 64), 256, k_gemv_bf<2>, w, N, H, dh, H, n, y, N);
        else RUN(s[A], blocks(N, 64), 256, k_gemv_bf<4>, w, N, H, dh, H, n, y, N);
    }
    void half_layer(const DLayer& y, int i, const DRows& d, const Rows& r) {
        AddP a{};
        a.x = dx, a.pre = y.norm[i], a.h = dh;
        RUN(s[A], d.n, RT, k_add, a, d.n);
        mul_bf(y.dyn[i], H / 4, d.n, ddyn);
        RUN(s[A], d.n, RT, k_conv, dh, ddyn, y.base[i], 0, d, Q{q[A], H}, nullptr);
        if (i == 0) {
            const int ld = QW + 2 * DKH * HD, l = (int) (&y - D.data());
            mul(s[A], y.qkv, Q{q[A], H}, d.n, y1[A], ld, false, "qkv");
            RUN(s[A], blocks((long long) d.n * (QH + 2 * DKH), 8), 256, k_dkv, y1[A], ld, DView{dring, l, dside}, r, y.qn, y.kn, freq, dqo, dkvo, d);
            DGroups gr;
            for (int i = 0; i < d.n; i++) if ((i - d.first[i]) % 8 == 0) gr.row[gr.n++] = i;
            RUN(s[A], gr.n * DKH, 256, k_dattn, dqo, dkvo, DView{dring, l, dside}, d, gr, z1[A]);
            RUN(s[A], d.n, RT, k_round, z1[A], QW, Q{q1[A], QW}, d.n);
            mul(s[A], y.o, Q{q1[A], QW}, d.n, yo[A], H, false, "o");
        } else {
            mul(s[A], y.gu, Q{q[A], H}, d.n, gu[A], 2 * FF, false, "gate up");
            act(s[A], gu[A], FF, Q{qff, FF}, Wire{}, d.n);
            mul(s[A], y.d, Q{qff, FF}, d.n, yo[A], H, false, "down");
        }
        RUN(s[A], d.n, RT, k_conv, yo[A], ddyn, y.base[i], 1, d, Q{}, dx);
    }
    void draft_pass(const DRows& d) {          // hids: the last token and the places to fill of every block
        Rows r;
        prof.part = "draft ";
        r.n = d.n;
        for (int i = 0; i < d.n; i++) r.p[i] = d.pos[i], r.s[i] = d.seat[i];
        s[A].use();
        CU(cudaMemcpyAsync(ids, hids, (size_t) d.n * 4, cudaMemcpyHostToDevice, s[A].s));
        RUN(s[A], d.n, RT, k_embed, ids, ew, es, eo, d.n, dx, false);       // (the drafter takes the rows as they are, the text model normed ones)
        for (const DLayer& y : D) half_layer(y, 0, d, r), half_layer(y, 1, d, r);
        AddP a{};
        a.x = dx, a.pre = dnorm, a.h = dh, a.q = Q{q[A], H}, a.to = words(), a.tag = ++tag;
        RUN(s[A], d.n, RT, k_add, a, d.n);
        RUN(s[B], d.n, RT, k_take, (const char*) words(), a.tag, Q{q[B], H}, d.n);
        mul_bf(dsel, DRANK, d.n, dg);
        CU(cudaMemcpyAsync(hg, dg, (size_t) d.n * DRANK * 4, cudaMemcpyDeviceToHost, s[A].s));
        heads(d.n, whole_head ? DTOP : LEAN_TOP + 1, zd, !whole_head);
        prof.part = "";
    }

    // ================================================================ Engine
    int pool_pages() const override { return npages; }
    void sampling(int k, const Sampling& v) override { seat[(size_t) k].smp = v; }
    void read(int k, const int* t, int n, const uint16_t* pictures) override { guard([&] {
        if (n < 1 || n > PIECE) throw std::runtime_error("a piece of a prompt has 1 to 2,048 tokens");
        Seat& e = seat[(size_t) k];
        // a short part goes in as steps, the same bits: the products of a piece look through the whole chat for however few rows (64 tokens behind 100,000: 218 ms, as steps 54)
        for (const int most = step_rows(); n > most && n <= std::min(512, 96 + e.pos / 500);) {
            read(k, t, most, pictures);
            if (pictures) pictures += (size_t) std::count_if(t, t + most, [](int i) { return i >= PICTURE; }) * H;
            t += most, n -= most;
            if (n <= most) return read(k, t, n, pictures);
        }
        if (e.pos + n > chat) throw std::runtime_error("the chat is longer than its limit");
        if (e.dfrom < 0) e.dfrom = e.pos;
        std::vector<Run> pics;
        for (int i = 0; i < n; i++) {
            if (t[i] < 0 || (t[i] >= VOCAB && (t[i] < PICTURE || !pictures))) throw std::runtime_error("a prompt with something that is no token");
            hids[i] = t[i] < PICTURE ? t[i] : 0;
            if (t[i] < PICTURE) continue;
            if (i && t[i - 1] >= PICTURE) pics.back().n++; else pics.push_back({i, 1, pictures});
            pictures += H;
        }
        Work w;
        rows_of(w, k, e.pos, n, n > step_rows());
        trunk(w, false, pics.empty() ? nullptr : &pics);
        if (drafts) context(w.w, w.piece);
        CU(cudaMemcpyAsync(hbad, bad, (size_t) n * 4, cudaMemcpyDeviceToHost, s[A].s));
        wait({&s[A], &s[B], &cs[A], &cs[B]});
        for (int i = 0; i < n; i++) if (hbad[i]) throw std::runtime_error("a number overflowed in the prompt");
        e.pos += n, e.rows = 0;
    }); }
    void rows_of(Work& w, int k, int p0, int n, bool piece) const {
        w.n = n, w.piece = piece;
        Rows r;
        r.n = n, r.piece = piece, r.p0 = p0, r.s0 = k;
        if (!piece) for (int i = 0; i < n; i++) r.p[i] = p0 + i, r.s[i] = k;
        w.g = w.w = r;
    }
    void step(const std::vector<Job>& in, std::vector<Out>& out) override { guard([&] {
        const auto t0 = std::chrono::steady_clock::now();
        const auto since = [](auto t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
        Work w;
        Rows r;
        for (const Job& j : in) if (!j.parent.empty()) r.tree = 1;
        if (r.tree && !trees) throw std::runtime_error("trees of drafts are off");
        for (const Job& j : in) {
            Seat& e = seat[(size_t) j.seat];
            if (!j.parent.empty() && j.parent.size() != j.drafts.size()) throw std::runtime_error("a tree needs the row before each draft");
            if (!j.parent.empty() && j.masks) throw std::runtime_error("masks go along a line of drafts, not a tree");
            if (r.n + 1 + (int) j.drafts.size() > step_rows()) throw std::runtime_error("a step has at most " + std::to_string(step_rows()) + " rows");
            if (e.dfrom < 0) e.dfrom = e.pos;
            e.row0 = r.n, e.rows = 1 + (int) j.drafts.size();
            for (int i = 0; i < e.rows; i++, r.n++) {
                const int before = !i ? -1 : j.parent.empty() ? i - 1 : j.parent[(size_t) i - 1];
                if (before >= i || (i && before < 0)) throw std::runtime_error("a draft comes before the row that it follows");
                hids[r.n] = i ? j.drafts[(size_t) i - 1] : j.tok, r.p[r.n] = i ? r.p[e.row0 + before] + 1 : e.pos, r.s[r.n] = j.seat;
                r.par[r.n] = (signed char) (i ? e.row0 + before : -1), r.top[r.n] = (signed char) e.row0;
                if (r.p[r.n] >= chat) throw std::runtime_error("the chat is longer than its limit");
            }
        }
        w.n = r.n, w.g = w.w = r;
        trunk(w, true);
        heads(r.n, TOPK, zt);
        CU(cudaSetDevice(dev[A])), CU(cudaMemcpyAsync(hbad, bad, (size_t) r.n * 4, cudaMemcpyDeviceToHost, s[A].s)), CU(cudaEventRecord(ready[A], s[A].s));
        if (drafts) context(w.w, false);       // of all rows: what a wrong draft leaves is written again before it is read (a tree's: lies beside)
        queue_ms[0] = since(t0), queue_ms[1] = 0;
        wait({&s[B]});
        for (cudaError_t q_; (q_ = cudaEventQuery(ready[A])) != cudaSuccess;) if (q_ != cudaErrorNotReady) cu(q_, "a step"); else if (cudaStreamQuery(s[A].s) != cudaErrorNotReady) wait({&s[A]});
        out.assign(in.size(), Out{});
        std::vector<Cand> c;
        DRows d;
        Keep kp;
        for (size_t i = 0; i < in.size(); i++) {
            const Job& j = in[i];
            Seat& e = seat[(size_t) j.seat];
            e.way.clear();
            for (int k = 0, at_ = 0; k < e.rows; k++) {
                const int row = e.row0 + at_;
                if (hbad[row]) { out[i].bad = true; if (k == 0) out[i].toks.push_back(EOT); break; }
                const unsigned* m = j.masks ? j.masks + (size_t) k * ((VOCAB + 31) / 32) : nullptr;
                int t;
                if (needs_all(e.smp, m != nullptr) || !cands(row, c)) all_logits(zt, row), t = pick_all(e.smp, e.pos + k + 1, hz, m); else t = pick(e.smp, e.pos + k + 1, c);
                out[i].toks.push_back(t);
                if (e.smp.presence != 0 || e.smp.frequency != 0) e.smp.seen[t]++;
                if (r.tree) e.way.push_back(at_);
                int to = at_ + 1;              // the row of this token behind this one
                while (to < e.rows && (j.drafts[(size_t) to - 1] != t || r.par[e.row0 + to] != row)) to++;
                if (to >= e.rows) break;
                at_ = to;
            }
            if (r.tree) for (int k = 0; k < (int) out[i].toks.size(); k++) kp.row[kp.n] = (unsigned char) (e.row0 + (k < (int) e.way.size() ? e.way[(size_t) k] : 0)), kp.pos[kp.n] = e.pos + k, kp.seat[kp.n] = j.seat, kp.n++;
            e.pos += (int) out[i].toks.size();
            if (j.tree > 0 && !trees) throw std::runtime_error("trees of drafts are off");
            const int most = std::min({j.next, MAX_DRAFTS, chat - e.pos - 1, step_rows() - d.n - 1});
            if (j.rep) for (int t : out[i].toks) j.rep->saw(t);
            if (!drafts || out[i].bad || most < 1) continue;
            e.drow0 = d.n;
            for (int k = 0; k <= most; k++) hids[d.n] = k ? MASK_TOKEN : out[i].toks.back(), d.pos[d.n] = e.pos + k, d.seat[d.n] = j.seat, d.first[d.n] = e.drow0, d.count[d.n] = most + 1, d.from[d.n] = e.dfrom, d.n++;
        }
        if (kp.n) keep(kp);
        std::vector<TreeSeat> ts;
        std::vector<size_t> to;
        int rows = (int) in.size();
        auto give = [&] { for (size_t i = 0; i < ts.size(); i++) for (const TreeNode& n : ts[i].nodes) { Out& o = out[to[i]]; o.drafts.push_back(n.id), o.parent.push_back(n.parent), o.hope += n.p; if (n.line) o.plain.push_back(n.id); } };
        auto tree_of = [&](size_t i) { const Seat& e = seat[(size_t) in[i].seat]; TreeSeat t; t.pos = e.pos, t.tok = out[i].toks.back(), t.s = &e.smp, t.trust = in[i].tree, t.rep = in[i].rep, t.deep = std::min(MAX_ROWS - 1, chat - e.pos - 1); return t; };
        if (int t = 0; again.last >= 0) { for (const Out& o : out) t += (int) o.toks.size(); again.saw(t, r.n, pace_); }
        grow_ms = 0;
        bool said = d.n > 0;                   // every chat repeats itself: is that enough without the drafter?
        for (size_t i = 0; i < in.size() && said; i++) said = in[i].tree > 0 && !out[i].bad && in[i].rep && in[i].next > 0 && in[i].rep->ask(nullptr, 0).len >= RepeatRule::SURE;
        if (said) {
            for (size_t i = 0; i < in.size(); i++) ts.push_back(tree_of(i)), to.push_back(i);
            const auto t2 = std::chrono::steady_clock::now();
            const float got = grow_trees(Selector{pre.data(), suc.data()}, ts, step_rows(), pace_.without);
            for (const TreeSeat& t : ts) rows += (int) t.nodes.size();
            if (again.without(got, rows, pace_)) { give(), grow_ms = since(t2), wait({&s[A], &s[B]}); return; }
            ts.clear(), to.clear(), rows = (int) in.size();
        }
        if (d.n) { const auto t1 = std::chrono::steady_clock::now(); draft_pass(d), queue_ms[1] = since(t1); }
        wait({&s[A], &s[B]});
        for (Out& o : out) o.pass = d.n > 0;
        for (size_t i = 0; i < in.size(); i++) {
            const Seat& e = seat[(size_t) in[i].seat];
            if (in[i].tree > 0) {
                if (out[i].bad || in[i].next < 1) continue;
                TreeSeat t = tree_of(i);
                for (int f = 0; f < d.n; f += d.count[f]) if (d.seat[f] == in[i].seat) for (int k = 1; k < d.count[f] && cands(f + k, c) && numbers(hg + (size_t) (f + k) * DRANK); k++) t.place(c, hg + (size_t) (f + k) * DRANK);
                if (!t.at.empty() || t.rep) ts.push_back(std::move(t)), to.push_back(i);
                continue;
            }
            for (int f = 0; f < d.n; f += d.count[f]) if (d.seat[f] == in[i].seat) for (int k = 1, prev = out[i].toks.back(); k < d.count[f] && cands(f + k, c) && numbers(hg + (size_t) (f + k) * DRANK); k++)
                out[i].drafts.push_back(prev = draft(Selector{pre.data(), suc.data()}, e.smp, e.pos + k, prev, c, hg + (size_t) (f + k) * DRANK));
            rows += (int) out[i].drafts.size();
        }
        if (ts.empty()) return;
        const auto t3 = std::chrono::steady_clock::now();
        grow_trees(Selector{pre.data(), suc.data()}, ts, step_rows() - rows + (int) ts.size(), pace_.with);
        give(), grow_ms = since(t3);
    }); }
    // the rows of a tree that became text go to their places
    void keep(const Keep& k) {
        for (int c = 0; c < 2; c++) if (nh[c]) {
            KvView v{pool[c], table_[c], tcap, rings[c], nullptr, 0, 0, nh[c], side[c]};
            RUN(s[c], blocks((long long) k.n * NLOC * nh[c] * 2, 8), 256, k_keep<1>, v, k);
            v.side = side_glob(c);
            RUN(s[c], blocks((long long) k.n * NGLOB * nh[c] * 2, 8), 256, k_keep<0>, v, k);
        }
        RUN(s[A], blocks((long long) k.n * DL * DKH * 2, 8), 256, k_dkeep, DView{dring, 0, dside}, k);
    }
    static constexpr int EOT = 200008;
    bool logits(int k, int row, float* to) override { return guard([&] {
        const Seat& e = seat[(size_t) k];
        if (row < 0 || row >= e.rows) return false;
        if (!e.way.empty() && row >= (int) e.way.size()) return false;
        all_logits(zt, e.row0 + (e.way.empty() ? row : e.way[(size_t) row]));
        for (int i = 0; i < VOCAB; i++) to[i] = soft_cap(hz[i]);
        return true;
    }); }
    Pace pace_;
    RepeatRule again;
    void pace(const Pace& p) override { pace_ = p; }
    bool broken() const override { return dead; }
    long long free_bytes(int c) const override { size_t f = 0, t = 0; cudaSetDevice(dev[c]); return cudaMemGetInfo(&f, &t) == cudaSuccess ? (long long) f : 0; }

    // ================================================================ Machine: pages and rings
    size_t page_size() const override { return (size_t) (page_bytes(sp, A) + page_bytes(sp, B)); }
    size_t ring_size(bool d) const override { return (size_t) (ring_bytes(sp, A) + ring_bytes(sp, B)) + 64 + (d ? (size_t) DRING_BYTES : 0); }
    // host memory for copies: slabs of about 64 MB per size. Pinning one takes 30-60 ms, and every chat waits for it: up to SPARE bytes of slabs
    // with nothing in use are kept for the next copy
    static constexpr size_t SPARE = (size_t) 1 << 30;
    struct Slab { char* p; size_t piece; int n, used; std::vector<int> free; };
    std::vector<Slab> slabs;
    void* host(size_t b) override {
        const size_t piece = (b + 4095) / 4096 * 4096;
        for (Slab& l : slabs) if (l.piece == piece && !l.free.empty()) { const int i = l.free.back(); l.free.pop_back(), l.used++; return l.p + (size_t) i * piece; }
        Slab l{nullptr, piece, (int) std::max<size_t>(1, (64u << 20) / piece), 1, {}};
        void* p = nullptr;
        if (cudaHostAlloc(&p, piece * (size_t) l.n, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError(), spare(0);
            if (cudaHostAlloc(&p, piece * (size_t) l.n, cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        }
        l.p = (char*) p;
        for (int i = l.n - 1; i > 0; i--) l.free.push_back(i);
        slabs.push_back(std::move(l));
        return p;
    }
    void host_free(void* p, size_t) override {
        for (size_t i = 0; i < slabs.size(); i++) {
            Slab& l = slabs[i];
            if ((char*) p < l.p || (char*) p >= l.p + l.piece * (size_t) l.n) continue;
            l.free.push_back((int) (((char*) p - l.p) / (std::ptrdiff_t) l.piece));
            if (!--l.used) spare(SPARE);
            return;
        }
    }
    void spare(size_t most) {                  // gives slabs without use back, the oldest first, until `most` bytes of them are left
        size_t sum = 0;
        for (const Slab& l : slabs) if (!l.used) sum += l.piece * (size_t) l.n;
        for (size_t i = 0; i < slabs.size() && sum > most;) {
            if (slabs[i].used) { i++; continue; }
            sum -= slabs[i].piece * (size_t) slabs[i].n;
            if (!dead) cudaFreeHost(slabs[i].p);
            slabs.erase(slabs.begin() + (std::ptrdiff_t) i);
        }
    }
    void table(int k, const std::vector<int>& v) override { guard([&] {
        if ((int) v.size() > tcap) throw std::runtime_error("a chat has more pages than its limit allows");
        for (int c = 0; c < 2; c++) if (nh[c] && !v.empty()) {
            int* h = htable[c] + (size_t) k * tcap;
            std::copy(v.begin(), v.end(), h);
            s[c].use(), CU(cudaMemcpyAsync(table_[c] + (size_t) k * tcap, h, v.size() * 4, cudaMemcpyHostToDevice, s[c].s));
        }
        wait({&s[A], &s[B]});
    }); }
    void begin(int k, int pos) override { guard([&] {
        Seat& e = seat[(size_t) k];
        e.pos = pos, e.rows = 0;
        if (!pos) e.dfrom = 0;
        if (!pos && drafts) s[A].use(), CU(cudaMemsetAsync((char*) dring + (size_t) k * DRING_BYTES, 0, (size_t) DRING_BYTES, s[A].s));      // (a reply that overflowed may have left what is no number)
    }); }
    void page_copy(int from, int to) override { guard([&] {
        for (int c = 0; c < 2; c++) if (const size_t b = (size_t) page_bytes(sp, c)) s[c].use(), CU(cudaMemcpyAsync(pool[c] + (size_t) to * b, pool[c] + (size_t) from * b, b, cudaMemcpyDeviceToDevice, s[c].s));
        wait({&s[A], &s[B]});
    }); }
    void pages(const std::vector<Move>& v, bool out) override { guard([&] {
        for (int c = 0; c < 2; c++) if (const size_t b = (size_t) page_bytes(sp, c)) {
            s[c].use();
            const size_t o = c ? (size_t) page_bytes(sp, A) : 0;
            for (const Move& m : v) { char *g = pool[c] + (size_t) m.page * b, *h = (char*) m.host + o; CU(out ? cudaMemcpyAsync(h, g, b, cudaMemcpyDeviceToHost, s[c].s) : cudaMemcpyAsync(g, h, b, cudaMemcpyHostToDevice, s[c].s)); }
        }
        wait({&s[A], &s[B]});
    }); }
    void ring_move(int c, void* g, char* h, size_t b, bool out) { if (b) s[c].use(), CU(out ? cudaMemcpyAsync(h, g, b, cudaMemcpyDeviceToHost, s[c].s) : cudaMemcpyAsync(g, h, b, cudaMemcpyHostToDevice, s[c].s)); }
    void ring(int k, void* host, bool d, bool out) override { guard([&] {
        char* h = (char*) host;
        Seat& e = seat[(size_t) k];
        for (int c = 0; c < 2; c++) { const size_t b = (size_t) ring_bytes(sp, c); ring_move(c, (char*) rings[c] + (size_t) k * b, h, b, out), h += b; }
        int* from = (int*) h;
        h += 64;
        if (d && drafts) ring_move(A, (char*) dring + (size_t) k * DRING_BYTES, h, (size_t) DRING_BYTES, out);
        if (out) *from = d ? std::max(e.dfrom, 0) : 0; else e.dfrom = d ? *from : -1;      // -1: the drafter's context begins with the next row
        wait({&s[A], &s[B]});
    }); }

    // ================================================================ Probe
    bool peer() const override { return p2p; }
    void put_x(const float* v, int n) override { up(x, v, (size_t) n * H * 4, A); }
    void get_x(float* v, int n) override { s[A].use(), CU(cudaMemcpy(v, x, (size_t) n * H * 4, cudaMemcpyDeviceToHost)); }
    void layer(int l, int k, int p0, int n, bool piece) override { guard([&] {
        Work w;
        rows_of(w, k, p0, n, piece), prepare(w);
        CU(cudaSetDevice(dev[A])), CU(cudaMemsetAsync(bad, 0, RD * 4, s[A].s));
        add(n, piece, nullptr, false, 0, nullptr, L[(size_t) l].norm[0], nh[B] > 0);
        layer_run(l, w, nullptr, false, nullptr);
        wait({&s[A], &s[B], &cs[A], &cs[B]});
    }); }
    void put_kv(int l, int k, int p0, int n, const float* kk, const float* vv) override {
        for (int c = 0; c < 2; c++) for (int h = 0; h < nh[c]; h++) for (int v = 0; v < 2; v++) {
            const float* from = (v ? vv : kk) + (size_t) ((c ? KH - nh[B] : 0) + h) * (size_t) n * HD;
            const KvView e = view(c, l, Rows{}, false);
            cudaSetDevice(dev[c]);
            if (is_global(l)) for (int p = p0; p < p0 + n;) {
                char b[KV_PART];
                const int pg = p / PAGE;
                char* at_ = pool[c] + (size_t) htable[c][(size_t) k * tcap + (size_t) pg] * (size_t) page_bytes(sp, c) + (size_t) ((e.layer * nh[c] + h) * 2 + v) * KV_PART;
                CU(cudaMemcpy(b, at_, KV_PART, cudaMemcpyDeviceToHost));
                for (; p < p0 + n && p / PAGE == pg; p++) for (int g = 0; g < 4; g++) {
                    const Kv4 y = kv4_pack(from + (size_t) (p - p0) * HD + g * 32);
                    const int t = p % PAGE;
                    std::memcpy(b + t * (HD / 2) + g * 16, y.code, 16), std::memcpy(b + PAGE * HD / 2 + (t * 4 + g) * 4, &y.scale, 4);
                }
                CU(cudaMemcpy(at_, b, KV_PART, cudaMemcpyHostToDevice));
            } else for (int p = std::max(p0, p0 + n - RING); p < p0 + n;) {
                uint16_t b[2048];
                u16* at_ = e.piece(k, p & ~15, h, v);
                CU(cudaMemcpy(b, at_, sizeof b, cudaMemcpyDeviceToHost));
                const int pc = p / 16;
                for (; p < p0 + n && p / 16 == pc; p++) for (int d = 0; d < HD; d++) b[v ? v_at(p % 16, d) : k_at(p % 16, d)] = to_bf16(from[(size_t) (p - p0) * HD + (size_t) d]);
                CU(cudaMemcpy(at_, b, sizeof b, cudaMemcpyHostToDevice));
            }
        }
    }
    void head(const float* h, int n, float* z) override { guard([&] {   // (the rows are normed: with weights of 1 and a mean square of 1 k_add would change them, so the codes are made on the host)
        std::vector<char> b(Q::slice_bytes(H));
        Q t{b.data(), H};
        for (int r = 0; r < n; r++) {
            const float* v = h + (size_t) r * H;
            float m = 0;
            for (int i = 0; i < H; i++) m = std::max(m, std::fabs(v[i]));
            const float sc = act_scale(m);
            *t.sx(r) = sc;
            for (int i = 0; i < H; i++) { const int cd = act_code(v[i], sc); t.codes(r)[code_at(r, i, H)] = (signed char) cd; if (i % WGRP == 0) t.gs(r)[i / WGRP] = 0; t.gs(r)[i / WGRP] += (float) cd; }
        }
        for (int c = 0; c < 2; c++) up(q[c], b.data(), b.size(), c);
        heads(n, TOPK, zt);
        wait({&s[A], &s[B]});
        for (int r = 0; r < n; r++) { all_logits(zt, r); for (int i = 0; i < VOCAB; i++) z[(size_t) r * VOCAB + (size_t) i] = soft_cap(hz[i]); }
    }); }
    void draft_logits(int k, int row, float* z) override { all_logits(zd, seat[(size_t) k].drow0 + row), std::copy(hz, hz + VOCAB, z); }
    void context(int k, const float* v, int p0, int n) override { guard([&] {
        std::vector<u16> b((size_t) n * H);
        for (int i = 0; i < DL; i++) { for (size_t j = 0; j < b.size(); j++) b[j] = to_bf16(v[(size_t) i * n * H + j]); up(tap + (size_t) i * RD * H, b.data(), b.size() * 2, A); }
        Work w;
        rows_of(w, k, p0, n, n > step_rows()), s[A].use(), context(w.w, w.piece), wait({&s[A]});
    }); }
    void draft_block(int k, int start, int tok, int rows, float* z, float* g) override { guard([&] {
        DRows d;
        for (; d.n < rows; d.n++) hids[d.n] = d.n ? MASK_TOKEN : tok, d.pos[d.n] = start + d.n, d.seat[d.n] = k, d.first[d.n] = 0, d.count[d.n] = rows, d.from[d.n] = 0;
        draft_pass(d), wait({&s[A], &s[B]}), std::copy(hg, hg + (size_t) rows * DRANK, g);
        for (int r = 0; r < rows; r++) all_logits(zd, r), std::copy(hz, hz + VOCAB, z + (size_t) r * VOCAB);
    }); }
    void profile(bool on) override {
        if (on) { for (int c = 0; c < 2; c++) cudaSetDevice(dev[c]), prof.more(c, std::max(0, 60000 - (int) prof.spare[c].size())); prof.v.clear(), prof.on = true; return; }
        prof.on = false;
        wait({&s[A], &s[B]});
        std::map<std::pair<int, std::string>, std::pair<double, int>> m;
        for (auto& i : prof.v) { float ms = 0; cudaSetDevice(dev[i.card]); CU(cudaEventElapsedTime(&ms, i.a, i.b)); auto& e = m[{i.card, std::string(i.part) + i.name}]; e.first += ms, e.second++; prof.spare[i.card].push_back(i.a), prof.spare[i.card].push_back(i.b); }
        prof.v.clear();
        for (auto& [n, e] : m) std::printf("card %d %-20s %6d launches %9.3f ms\n", n.first + 1, n.second.c_str(), e.second, e.first);
    }
};
}  // namespace

std::vector<Card> cards(const std::string& list) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
    std::vector<int> ids;
    for (size_t i = 0; i < list.size();) { size_t e = list.find(',', i); if (e == std::string::npos) e = list.size(); ids.push_back(std::atoi(list.substr(i, e - i).c_str())), i = e + 1; }
    if (ids.empty()) for (int i = 0; i < n; i++) ids.push_back(i);
    std::vector<Card> v;
    for (int i : ids) if (i >= 0 && i < n) { cudaDeviceProp p; if (cudaGetDeviceProperties(&p, i) == cudaSuccess) v.push_back({i, p.name, (double) p.totalGlobalMem / (1ull << 30)}); }
    std::stable_sort(v.begin(), v.end(), [](const Card& a, const Card& b) { return a.gb > b.gb; });
    return v;
}
std::unique_ptr<Engine> open(const Config& c) { return std::make_unique<Cards>(c); }
std::unique_ptr<Probe> open_probe(const Config& c) { return std::make_unique<Cards>(c); }
}  // namespace muse
