// The kernels of Muse run on the processor (muse_cpu/cuda_runtime.h) with made-up numbers: products against the formula, attention against fp64, every way to split the rows gives the same bits,
// the lists of best tokens against a sort, rows as words to the other card, the drafter's matrices and attention against fp64. No model, no card.
#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "device.h"
#include "engine.h"
#include "lean_head.h"
namespace muse {
namespace {
#include "kernels/linear.cuh"
#include "kernels/rows.cuh"
#include "kernels/attention.cuh"
#include "kernels/drafter.cuh"
int bad = 0, seen = 0;
void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) std::printf("FAILED %s\n", what); }
struct St { cudaStream_t s; void before(const char*) {} void after() {} } st;
void done() { cudaStreamSynchronize(st.s); }
template <class T> struct Buf {               // ends at a page that may not be touched
    T* p = nullptr; size_t n;
    explicit Buf(size_t k) : n(k) { if (cudaMalloc((void**) &p, k * sizeof(T)) != cudaSuccess) std::abort(); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
};
std::mt19937 rnd(7);
float gauss(float s = 1) { return std::normal_distribution<float>(0, s)(rnd); }

void places() {
    for (int K : {256, 4096, 6656, 9984}) { std::set<size_t> v; for (int r = 0; r < 16; r++) for (int k = 0; k < K; k++) v.insert(code_at(r, k, K)); chk((int) v.size() == 16 * K && *v.rbegin() == (size_t) 16 * K - 1, "places of codes"); }
    std::set<int> k, v, q;
    for (int t = 0; t < 64; t++) for (int d = 0; d < HD; d++) k.insert(k_at(t, d)), v.insert(v_at(t, d)), chk(k_at(t, d) / 2048 == t / 16 && v_at(t, d) / 2048 == t / 16, "16 positions in one piece");
    for (int h = 0; h < 16; h++) for (int d = 0; d < HD; d++) q.insert(q_at(h, d));
    chk((int) k.size() == PAGE * HD && *k.rbegin() == PAGE * HD - 1 && (int) v.size() == PAGE * HD && *v.rbegin() == PAGE * HD - 1 && (int) q.size() == QN && *q.rbegin() == QN - 1, "places of K/V and queries");
    for (bool w : {false, true}) for (int p = 0; p < 20000; p++) { const int c = part_of(p, w); chk(part_page(c, w) <= p && p < part_page(c + 1, w), "parts"); }
    for (int l = 0, n = 0; l < NL; l++) if (!is_global(l)) chk(loc_of(l) == n++, "window layers");
}
void products() {
    for (auto [N, K] : {std::pair{128, 256}, std::pair{256, 9984}, std::pair{384, 6656}}) {
        const int n = 200, G = K / WGRP;
        std::vector<uint8_t> w((size_t) N * K / 2);
        std::vector<uint16_t> s((size_t) N * G), o(s.size());
        for (auto& x : w) x = (uint8_t) rnd();
        for (auto& x : s) x = to_half(std::fabs(gauss(.01f)) + 1e-4f);
        for (auto& x : o) x = to_half(-7.5f + gauss(2));
        Buf<char> W(w_bytes(N, K)), X(Q::slice_bytes(K));
        Buf<unsigned> S(s_bytes(N, K) / 4);
        pack_rows((uint8_t*) W.p, (uint16_t*) S.p, 0, K, w.data(), (size_t) K / 2, s.data(), o.data(), (size_t) G, 0, N / 2), pack_rows((uint8_t*) W.p, (uint16_t*) S.p, N / 2, K, w.data(), (size_t) K / 2, s.data(), o.data(), (size_t) G, N / 2, N);
        Buf<float> z((size_t) n * K);
        for (size_t i = 0; i < z.n; i++) z.p[i] = gauss();
        const Q q{X.p, K};
        RUN(st, n, RT, k_round, z.p, K, q, n); done();
        const Mat m{W.p, S.p, N, K};
        std::vector<float> want((size_t) n * N);
        for (int r = 0; r < n; r++) {
            const float* x = z.p + (size_t) r * K;
            float a = 0;
            for (int k = 0; k < K; k++) a = std::max(a, std::fabs(x[k]));
            const float sc = act_scale(a);
            chk(*q.sx(r) == sc, "scale of a row");
            for (int i = 0; i < N; i++) {
                float acc = 0;
                for (int g = 0; g < G; g++) {
                    int cx = 0, sx = 0;
                    for (int k = g * WGRP; k < (g + 1) * WGRP; k++) { const int c = act_code(x[k], sc); cx += c * (w[((size_t) i * K + k) / 2] >> (k & 1) * 4 & 15), sx += c; }
                    acc = group_add(acc, (float) cx, (float) sx, from_half(s[(size_t) i * G + g]), from_half(o[(size_t) i * G + g]));
                }
                want[(size_t) r * N + i] = acc * sc;
            }
        }
        Buf<float> y((size_t) n * N);
        auto same = [&](int rows, const char* what) { done(); chk(!std::memcmp(y.p, want.data(), (size_t) rows * N * 4), what); std::memset(y.p, 0, y.n * 4); };
        RUN(st, 2 * (N / 128), 256, k_gemm, m, q, n, y.p, N); same(n, "k_gemm, 200 rows");
        RUN(st, 1 * (N / 128), 256, k_gemm, m, q, 3, y.p, N); same(3, "k_gemm, 3 rows");
        RUN(st, (N + 127) / 128, 256, (k_gemv<1, 8>), m, q, 11, y.p, N, Guess{}); same(11, "k_gemv, 11 rows");
        RUN(st, (N + 127) / 128, 256, (k_gemv<2, 8>), m, q, 29, y.p, N, Guess{}); same(29, "k_gemv, 29 rows");
        RUN(st, (N + 63) / 64, 128, (k_gemv<1, 4>), m, q, 1, y.p, N, Guess{}); same(1, "k_gemv, 1 row");
        RUN(st, (N + 63) / 64, 128, (k_gemv<2, 4>), m, q, 32, y.p, N, Guess{}); same(32, "k_gemv, 32 rows");
        if (K == H) {                          // the head with parts left out: the values of the guess, and the whole ones for a list
            const int C = LEAN_REST * WGRP, D = LEAN_DIRS + 1;
            Buf<float> col((size_t) C * D), aim(17 * 8);
            Buf<u16> t((size_t) N * 8);
            for (size_t i = 0; i < col.n; i++) col.p[i] = gauss(i < (size_t) C ? .3f : .0167f);
            RUN(st, (N + 7) / 8, 256, k_lean_table, m, col.p, t.p);
            RUN(st, 17, 256, k_lean_aim, q, col.p, aim.p);
            RUN(st, (N + 63) / 64, 128, (k_gemv<2, 4, true>), m, q, 17, y.p, N, Guess{t.p, aim.p, 100}); done();
            double off = 0, all = 0;
            for (int r = 0; r < 17; r++) {
                const double sc = *q.sx(r);
                std::vector<double> x((size_t) K), g((size_t) K);
                for (int k = 0; k < K; k++) x[(size_t) k] = act_code(z.p[(size_t) r * K + k], (float) sc) * sc;
                g = x;
                for (int i = 0; i < C; i++) g[(size_t) lean_part(LEAN_READ + i / WGRP) * WGRP + i % WGRP] = col.p[i];
                for (int d = 1; d < D; d++) {
                    double v = 0;
                    for (int i = 0; i < C; i++) v += (x[(size_t) lean_part(LEAN_READ + i / WGRP) * WGRP + i % WGRP] - col.p[i]) * col.p[d * C + i];
                    for (int i = 0; i < C; i++) g[(size_t) lean_part(LEAN_READ + i / WGRP) * WGRP + i % WGRP] += v * col.p[d * C + i];
                }
                for (int i = 0; i < N; i++) {
                    double v = i >= 100 && i < 100 + LEAN_MARKS ? 1e6 : 0;
                    for (int k = 0; k < K; k++) v += ((w[((size_t) i * K + k) / 2] >> (k & 1) * 4 & 15) + from_half(o[(size_t) i * G + k / WGRP])) * from_half(s[(size_t) i * G + k / WGRP]) * g[(size_t) k];
                    const double e = v - y.p[(size_t) r * N + i];
                    if (v < 1e5) off += e * e, all += v * v; else chk(std::fabs(e) < .2, "a mark");
                }
            }
            chk(off < 1e-6 * all, "the guess of the lean head");
            std::printf("lean head: relative difference of the guess to fp64 %.1e\n", std::sqrt(off / all));
            Buf<int> count(3);
            Buf<uint2> list(3 * 200);
            for (int r = 0; r < 3; r++) { count.p[r] = r == 1 ? 900 : 150; for (int i = 0; i < 200; i++) list.p[r * 200 + i] = make_uint2((unsigned) rnd() % N, 0u); }
            RUN(st, 48, 256, k_lean_exact, m, q, count.p, list.p, 200); done();
            for (int r = 0; r < 3; r++) for (int i = 0; i < (r == 1 ? 200 : 150); i++) { const uint2 e = list.p[r * 200 + i]; chk(of_bits(e.y) == want[(size_t) r * N + e.x], "the whole value of a listed token"); }
        }
    }
}
// where the parts of the sums get wider (32,768 and 262,144 tokens), and between: rows just below and above it as a prompt piece, as steps of 1 to 32 rows, with both kernels
static void border(int at_) {
    const int nh = 1, T = 96, start = at_ - 50, ld = nh * 34 * HD, tcap = start / PAGE + 8, layer = 5;
    chk(part_of(4095, false) == 287 && part_of(4096, false) == 288 && part_page(288, false) == 4096 && part_of(16383, false) == 479, "parts up to 1,048,576");
    std::vector<float> y((size_t) T * ld);
    for (float& v : y) v = gauss();
    float freq[64] = {};
    Buf<char> pool((size_t) 24 * KV_PART * 2 * NGLOB * nh);
    Buf<int> table(tcap);
    for (int i = 0; i < tcap; i++) table.p[i] = i < start / PAGE ? i * 7 % 16 : 16 + i - start / PAGE;
    for (size_t i = 0; i < pool.n; i++) pool.p[i] = (char) rnd();
    for (int g = 0; g < 24 * 2 * NGLOB * nh; g++) { u16* s = (u16*) (pool.p + (size_t) g * KV_PART + PAGE * HD / 2); for (int i = 0; i < PAGE * 4; i++) s[2 * i] = to_half(.05f + .01f * (float) (rnd() % 16)), s[2 * i + 1] = to_half(-7.5f); }
    const std::vector<char> before(pool.p, pool.p + pool.n);
    Buf<u16> qf((size_t) T * QN);
    KvView v{pool.p, table.p, tcap, nullptr, nullptr, 0, layer, nh, nullptr};
    Buf<float> out((size_t) 32 * 480 * SLOT), z((size_t) T * QN), z2((size_t) T * QN), yb((size_t) T * ld);
    Buf<char> q(Q::slice_bytes(QN));
    std::copy(y.begin(), y.end(), yb.p);
    Groups none;
    Rows r; r.n = T, r.piece = 1, r.p0 = start, r.s0 = 0;
    RUN(st, (T * 18 + 7) / 8, 256, k_kv<0>, yb.p, ld, v, r, freq, qf.p);
    RUN(st, (T + 15) / 16, 512, (k_attn<0, 16>), qf.p, v, r, none, out.p);
    RUN(st, T, RT, k_gate, yb.p + 18 * HD, ld, out.p, r, nh, z.p, Q{q.p, QN}, Wire{}); done();
    std::copy(before.begin(), before.end(), pool.p);
    for (int at = 0, k = 0; at < T; k++) {
        const int sizes[] = {1, 9, 2, 32, 4, 16}, n = std::min(T - at, sizes[k % 6]), wide = n > 9 ? 16 : 8;
        Rows w; w.n = n;
        Groups g;
        int slot = 0;
        for (int i = 0; i < n; i++) w.p[i] = start + at + i, w.s[i] = 0;
        for (int i = 0; i < n; i += wide) {
            const int m = std::min(wide, n - i), ns = part_of(w.p[i + m - 1] / PAGE, false) + 1;
            g.g[g.n++] = {i, m, 0, 0, ns, g.blocks}, g.blocks += ns;
            for (int j = 0; j < m; j++) w.base[i + j] = slot, w.ns[i + j] = ns, slot += ns;
        }
        RUN(st, (n * 18 + 7) / 8, 256, k_kv<0>, yb.p + (size_t) at * ld, ld, v, w, freq, qf.p);
        if (n == 1) RUN(st, g.blocks, 256, (k_attn_few<0, 1>), qf.p, v, w, g, out.p); else if (n == 2) RUN(st, g.blocks, 256, (k_attn_few<0, 2>), qf.p, v, w, g, out.p); else if (n <= 4) RUN(st, g.blocks, 256, (k_attn_few<0, 4>), qf.p, v, w, g, out.p);
        else if (wide == 16) RUN(st, g.blocks, 512, (k_attn<0, 16>), qf.p, v, w, g, out.p); else RUN(st, g.blocks, 256, (k_attn<0, 8>), qf.p, v, w, g, out.p);
        RUN(st, n, RT, k_gate, yb.p + (size_t) at * ld + 18 * HD, ld, out.p, w, nh, z2.p + (size_t) at * QN, Q{q.p, QN}, Wire{}); done();
        at += n;
    }
    double size = 0; for (size_t i = 0; i < z.n; i++) size += (double) z.p[i] * z.p[i];
    chk(std::isfinite(size) && size > 0 && !std::memcmp(z.p, z2.p, z.n * 4), ("at " + std::to_string(at_) + " tokens: steps = pieces").c_str());
}
template <int WINDOW> void attention() {
    const int nh = 1, T = WINDOW ? 2700 : 1500, last = 70, layer = 2, ld = nh * 34 * HD, tcap = 60;
    std::vector<float> y((size_t) T * ld);
    for (float& v : y) v = gauss();
    float freq[64];
    for (int i = 0; i < 64; i++) freq[i] = 1.f / powf(500000.f, (float) (2 * i) / 128.f);
    Buf<char> pool((size_t) 40 * KV_PART * 2 * NGLOB * nh);
    Buf<int> table(2 * tcap);
    Buf<u16> ring((size_t) 2 * NLOC * nh * 2 * PIECES * 2048), lin(LIN_BYTES(nh) / 2), qf((size_t) T * nh * QN);
    std::memset(pool.p, 0, pool.n), std::memset(ring.p, 0, ring.n * 2);          // (lin as it comes: NaN)
    for (int i = 0; i < 2 * tcap; i++) table.p[i] = i * 11 % 40;
    const int seat = WINDOW ? 1 : 0;
    Buf<char> side(SIDE_BYTES(nh));
    KvView v{pool.p, table.p, tcap, ring.p, nullptr, 0, layer, nh, WINDOW ? side.p : side.p + (size_t) 32 * nh * 2 * NLOC * SIDE_W};
    Buf<float> out((size_t) T * SLOT), z((size_t) T * QN), z2((size_t) last * QN), yb((size_t) T * ld);
    Buf<char> q(Q::slice_bytes(QN) * (size_t) (T / SL + 1));
    std::copy(y.begin(), y.end(), yb.p);
    Groups none;
    auto piece = [&](int p0, int n) {
        Rows r; r.n = n, r.piece = 1, r.p0 = p0, r.s0 = seat;
        KvView u = v;
        if (WINDOW) u.lin = lin.p, u.lin0 = std::max(0, p0 - (WIN - 1)) / PAGE * PAGE;
        if (WINDOW && p0) { const int f = std::max(0, p0 - (WIN - 1)) / 16 * 16; RUN(st, (p0 - f + 15) / 16 * 2 * nh, 128, k_ring_copy, v, u, seat, f, p0, 0); }
        RUN(st, (n * nh * 18 + 7) / 8, 256, k_kv<WINDOW>, yb.p + (size_t) p0 * ld, ld, u, r, freq, qf.p);
        if (p0) RUN(st, (n + 7) / 8 * nh, 256, (k_attn<WINDOW, 8>), qf.p, u, r, none, out.p); else RUN(st, (n + 15) / 16 * nh, 512, (k_attn<WINDOW, 16>), qf.p, u, r, none, out.p);
        if (WINDOW) { const int t = p0 + n, f = std::max(0, t - (WIN - 1)) / 16 * 16; RUN(st, (t - f + 15) / 16 * 2 * nh, 128, k_ring_copy, v, u, seat, f, t, 1); }
        RUN(st, n, RT, k_gate, yb.p + (size_t) p0 * ld + nh * 18 * HD, ld, out.p, r, nh, z.p + (size_t) p0 * QN, Q{q.p, QN}, Wire{}); done();
    };
    const int cut = T - last;
    if (cut > 2048) piece(0, 1111), piece(1111, cut - 1111); else piece(0, cut);
    std::vector<u16> saved(ring.p, ring.p + ring.n);
    piece(cut, last);
    std::copy(saved.begin(), saved.end(), ring.p);
    for (int at = cut, k = 0; at < T; k++) {      // the last rows again, as steps of 1, 9, 2, 4, 3, 19 and 32 rows
        const int sizes[] = {1, 9, 2, 4, 3, 19, 32}, n = std::min(T - at, sizes[k % 7]);
        Rows r; r.n = n;
        Groups g;
        int slot = 0;
        for (int i = 0; i < n; i++) r.p[i] = at + i, r.s[i] = seat;
        const int wide = n == 19 || n == 32 ? 16 : 8;
        for (int i = 0; i < n; i += wide) {
            const int m = std::min(wide, n - i), c0 = part_of(WINDOW ? std::max(0, r.p[i] - (WIN - 1)) / PAGE : 0, WINDOW), ns = part_of(r.p[i + m - 1] / PAGE, WINDOW) - c0 + 1;
            g.g[g.n++] = {i, m, seat, c0, ns, g.blocks}, g.blocks += ns * nh;
            for (int j = 0; j < m; j++) r.base[i + j] = slot, r.ns[i + j] = ns, slot += ns * nh;
        }
        RUN(st, (n * nh * 18 + 7) / 8, 256, k_kv<WINDOW>, yb.p + (size_t) at * ld, ld, v, r, freq, qf.p);
        if (wide == 16) RUN(st, g.blocks, 512, (k_attn<WINDOW, 16>), qf.p, v, r, g, out.p); else RUN(st, g.blocks, 256, (k_attn<WINDOW, 8>), qf.p, v, r, g, out.p); done();
        if (n <= 4) {                             // the other kernel for few rows
            std::vector<float> a(out.p, out.p + (size_t) slot * SLOT);
            std::memset(out.p, 0, a.size() * 4);
            if (n == 1) RUN(st, g.blocks, 256, (k_attn_few<WINDOW, 1>), qf.p, v, r, g, out.p);
            if (n <= 2) RUN(st, g.blocks, 256, (k_attn_few<WINDOW, 2>), qf.p, v, r, g, out.p); else RUN(st, g.blocks, 256, (k_attn_few<WINDOW, 4>), qf.p, v, r, g, out.p);
            done();
            size_t bits = 0;                      // (the place behind the 128 sums and their weight is not used)
            for (size_t i = 0; i < a.size(); i++) if (i % (HD + 4) <= HD) bits += std::memcmp(&a[i], out.p + i, 4) != 0;
            chk(!bits, "few rows: the same bits as many");
        }
        RUN(st, n, RT, k_gate, yb.p + (size_t) at * ld + nh * 18 * HD, ld, out.p, r, nh, z2.p + (size_t) (at - cut) * QN, Q{q.p, QN}, Wire{}); done();
        at += n;
    }
    chk(!std::memcmp(z2.p, z.p + (size_t) cut * QN, z2.n * 4), WINDOW ? "window attention: steps = pieces" : "global attention: steps = pieces");
    // the same rows as trees: every row on the way of the text has the bits of a plain step whatever hangs beside it, a wrong branch has those of a plain step with its text; what stays is found by later steps
    const size_t behind = (size_t) (T - 14);   // the last rows are left for a plain step after the trees
    std::vector<float> wrong((size_t) 32 * ld);
    for (float& x : wrong) x = gauss();
    Buf<float> ys((size_t) 32 * ld), zs((size_t) 32 * QN);
    auto rows_run = [&](Rows& r, const Groups (&gs)[2], const Ways& w) {
        RUN(st, (r.n * nh * 18 + 7) / 8, 256, k_kv<WINDOW>, ys.p, ld, v, r, freq, qf.p);
        if (gs[0].most > 2) RUN(st, gs[0].blocks, 256, (k_attn_few<WINDOW, 4>), qf.p, v, r, gs[0], out.p); else if (gs[0].most) RUN(st, gs[0].blocks, 256, (k_attn_few<WINDOW, 2>), qf.p, v, r, gs[0], out.p);
        if (gs[1].most > 8) RUN(st, gs[1].blocks, 512, (k_attn<WINDOW, 16>), qf.p, v, r, gs[1], out.p); else if (gs[1].n) RUN(st, gs[1].blocks, 256, (k_attn<WINDOW, 8>), qf.p, v, r, gs[1], out.p);
        if (r.tree) RUN(st, w.blocks, 256, k_attn_way<WINDOW>, qf.p, v, r, w, out.p);
        RUN(st, r.n, RT, k_gate, ys.p + nh * 18 * HD, ld, out.p, r, nh, zs.p, Q{q.p, QN}, Wire{}); done();
    };
    auto one_by_one = [&](int pos, const float* from, float* to) {
        Rows r; r.n = 1, r.p[0] = pos, r.s[0] = seat;
        const int c0 = part_of(WINDOW ? std::max(0, pos - (WIN - 1)) / PAGE : 0, WINDOW);
        Groups g[2]; g[0].n = g[0].most = 1, g[0].g[0] = Group{0, 1, seat, c0, part_of(pos / PAGE, WINDOW) - c0 + 1, 0}, g[0].blocks = g[0].g[0].ns * nh, r.base[0] = 0, r.ns[0] = g[0].g[0].ns;
        std::copy(from, from + ld, ys.p), rows_run(r, g, Ways{}), std::copy(zs.p, zs.p + QN, to);
    };
    std::memset(out.p, 0xff, out.n * 4);
    int trees = 0, rows_right = 0, rows_wrong = 0, most_groups = 0;
    std::copy(saved.begin(), saved.end(), ring.p);
    for (size_t at = (size_t) cut; at < behind; trees++) {
        const int n = trees == 0 ? 32 : 2 + (int) (rnd() % 31), stay = 1 + (int) (rnd() % 15);
        Rows r; r.n = n, r.tree = 1;
        std::vector<int> truth(1, 0), bad_rows;                 // the text's rows; the others
        for (int i = 0; i < n; i++) {
            const int depth = (int) truth.size();
            const bool good = i == 0 || (depth <= stay && at + (size_t) depth < behind && rnd() % 3 == 0);
            int b = i == 0 ? -1 : good ? truth.back() : (int) (rnd() % (unsigned) i);
            while (b >= 0 && r.p[b] - (int) at >= 15) b = r.par[b];
            r.par[i] = (signed char) b, r.top[i] = 0, r.s[i] = seat, r.p[i] = i ? r.p[b] + 1 : (int) at;
            if (i && good) truth.push_back(i); else if (i) bad_rows.push_back(i);
            std::copy(i == 0 || good ? &y[(size_t) r.p[i] * ld] : &wrong[(size_t) i * ld], (i == 0 || good ? &y[(size_t) r.p[i] * ld] : &wrong[(size_t) i * ld]) + ld, ys.p + (size_t) i * ld);
        }
        Groups g[2];
        Ways w;
        tree_groups(r, g, w, WINDOW, nh, 4);
        most_groups = std::max(most_groups, w.n);
        rows_run(r, g, w);
        std::vector<float> got(zs.p, zs.p + (size_t) n * QN);
        for (int i : truth) chk(!std::memcmp(&got[(size_t) i * QN], z.p + (size_t) r.p[i] * QN, QN * 4), WINDOW ? "window: a tree's right rows" : "global: a tree's right rows"), rows_right++;
        if (trees < 2) {                       // each wrong row against its text token by token, written over the places; then the places are put back
            std::vector<u16> ring0(ring.p, ring.p + ring.n);
            std::vector<char> pool0(pool.p, pool.p + pool.n);
            std::vector<float> alone((size_t) QN);
            for (int i : bad_rows) {
                std::vector<int> way;
                for (int k = i; k >= 0; k = r.par[k]) way.insert(way.begin(), k);
                for (int k : way) one_by_one(r.p[k], std::find(truth.begin(), truth.end(), k) != truth.end() ? &y[(size_t) r.p[k] * ld] : &wrong[(size_t) k * ld], alone.data());
                chk(!std::memcmp(alone.data(), &got[(size_t) i * QN], QN * 4), WINDOW ? "window: a tree's wrong rows" : "global: a tree's wrong rows"), rows_wrong++;
                std::copy(ring0.begin(), ring0.end(), ring.p), std::copy(pool0.begin(), pool0.end(), pool.p);
            }
        }
        Keep kp;
        for (int i : truth) kp.row[kp.n] = (unsigned char) i, kp.pos[kp.n] = r.p[i], kp.seat[kp.n++] = seat;
        KvView u = v;
        u.layer = 0;
        RUN(st, (kp.n * (WINDOW ? NLOC : NGLOB) * nh * 2 + 7) / 8, 256, k_keep<WINDOW>, u, kp); done();
        at += truth.size();
        if (at >= behind) for (; at < (size_t) T; at++) { std::vector<float> a((size_t) QN); one_by_one((int) at, &y[at * ld], a.data()); chk(!std::memcmp(a.data(), z.p + at * QN, QN * 4), "a plain step after trees"); }
    }
    std::printf("%s attention: %d trees, %d rows of the text and %d beside it, at most %d groups of ways\n", WINDOW ? "window" : "global", trees, rows_right, rows_wrong, most_groups);
    // the last row against fp64 with the same stored K/V
    auto vec = [&](int p, int i, bool norm) {
        std::vector<double> x((size_t) HD), u((size_t) HD);
        double s = 0;
        for (int d = 0; d < HD; d++) x[(size_t) d] = y[(size_t) p * ld + i * HD + d], s += x[(size_t) d] * x[(size_t) d];
        if (!norm) return x;
        for (double& e : x) e /= std::sqrt(s / HD + 1e-5);
        if (!WINDOW) return x;
        for (int d = 0; d < 64; d++) { const double a = (double) ((float) p * freq[d]); u[(size_t) d] = x[(size_t) d] * std::cos(a) - x[(size_t) d + 64] * std::sin(a), u[(size_t) d + 64] = x[(size_t) d + 64] * std::cos(a) + x[(size_t) d] * std::sin(a); }
        return u;
    };
    auto stored = [&](std::vector<double> x) {
        for (int g = 0; g < HD; g += 32) { float f[32]; for (int i = 0; i < 32; i++) f[i] = (float) x[(size_t) (g + i)]; const Kv4 k = kv4_pack(f); for (int i = 0; i < 32; i++) x[(size_t) (g + i)] = WINDOW ? from_bf16(to_bf16(f[i])) : kv4_get(k, i); }
        return x;
    };
    const int p = T - 1, from = WINDOW ? p - WIN + 1 : 0;
    std::vector<std::vector<double>> ks, vs;
    for (int t = from; t <= p; t++) ks.push_back(stored(vec(t, 16, true))), vs.push_back(stored(vec(t, 17, false)));
    double worst = 0;
    for (int h = 0; h < 16; h++) {
        const auto x = vec(p, h, true);
        std::vector<double> sum((size_t) HD);
        double w = 0, top = 0, diff = 0;
        for (size_t t = 0; t < ks.size(); t++) { double s = 0; for (int d = 0; d < HD; d++) s += x[(size_t) d] * ks[t][(size_t) d]; s = std::exp(s * 3.87 / std::sqrt(128.)), w += s; for (int d = 0; d < HD; d++) sum[(size_t) d] += s * vs[t][(size_t) d]; }
        for (int d = 0; d < HD; d++) { const double e = sum[(size_t) d] / w / (1 + std::exp(-(double) y[(size_t) p * ld + 18 * HD + h * HD + d])), a = z2.p[(size_t) (last - 1) * QN + h * HD + d]; diff += (a - e) * (a - e), top += e * e; }
        worst = std::max(worst, std::sqrt(diff / top));
    }
    std::printf("%s attention over %zu positions: relative difference to fp64 %.1e\n", WINDOW ? "window" : "global", ks.size(), worst);
    chk(worst < 3e-3, "attention against fp64");
}
void best() {
    const int N = 100928, n = 3, k = 64;
    Buf<float> z((size_t) n * N), mx((size_t) n * TSEGS), least((size_t) n);
    Buf<int> count((size_t) n);
    Buf<uint2> list((size_t) n * TCAP);
    for (size_t i = 0; i < z.n; i++) z.p[i] = gauss(3);
    for (int i = 0; i < 40; i++) z.p[N + i * 7] = 20;             // equal values at the top
    const int S = (N + 255) / 256;
    RUN(st, (n * S + 7) / 8, 256, k_top_max, z.p, N, n, mx.p);
    RUN(st, n, 256, k_top_least, mx.p, N, n, k, least.p, count.p);
    RUN(st, (n * S + 7) / 8, 256, k_top_list, z.p, N, n, least.p, count.p, list.p); done();
    for (int r = 0; r < n; r++) {
        std::vector<float> v(z.p + (size_t) r * N, z.p + (size_t) (r + 1) * N), g;
        std::sort(v.begin(), v.end(), std::greater<float>());
        chk(count.p[r] >= k && count.p[r] <= TCAP, "length of a list");
        for (int i = 0; i < std::min(TCAP, count.p[r]); i++) { const uint2 e = list.p[(size_t) r * TCAP + i]; g.push_back(of_bits(e.y)); chk(z.p[(size_t) r * N + e.x] == g.back(), "a token and its value"); }
        std::sort(g.begin(), g.end(), std::greater<float>());
        chk((int) g.size() >= k && std::equal(g.begin(), g.begin() + k, v.begin()), "the best tokens");
    }
}
void words() {                                 // a row to the other card and back
    const int n = 32;
    Buf<float> x((size_t) n * H), one((size_t) H), y((size_t) n * H), x2((size_t) n * H);
    Buf<char> a(Q::slice_bytes(H)), b(Q::slice_bytes(H)), w((size_t) n * CODE_WORDS * 16);
    Buf<float> z((size_t) n * H);
    std::memset(z.p, 0xff, z.n * 4);
    Buf<int> f((size_t) n);
    std::memset(w.p, 0, w.n), std::memset(f.p, 0, (size_t) n * 4);
    for (size_t i = 0; i < x.n; i++) x.p[i] = gauss(), y.p[i] = gauss(), x2.p[i] = x.p[i];
    for (int i = 0; i < H; i++) one.p[i] = 1 + gauss(.1f);
    AddP p{};
    p.x = x.p, p.pre = one.p, p.q = Q{a.p, H}, p.to = w.p, p.tag = 5, p.bad = f.p;
    RUN(st, n, RT, k_add, p, n);
    RUN(st, n, RT, k_take, w.p, 5u, Q{b.p, H}, n); done();
    const size_t codes = (size_t) n * H;
    chk(!std::memcmp(a.p, b.p, codes) && !std::memcmp(Q{a.p, H}.sx(0), Q{b.p, H}.sx(0), n * 4) && !std::memcmp(Q{a.p, H}.gs(0), Q{b.p, H}.gs(0), (size_t) n * 26 * 4), "codes on the other card");
    std::memset(y.p, 0, 0);
    RUN(st, n, RT, k_give, y.p, z.p, nullptr, n);
    AddP u{}, t{};
    u.x = x.p, u.y = y.p, u.zw = z.p, u.post = u.pre = one.p, u.q = Q{a.p, H}, u.bad = f.p;
    t = u, t.x = x2.p, t.zw = nullptr, t.z = y.p, t.q = Q{b.p, H};
    RUN(st, n, RT, k_add, u, n);
    RUN(st, n, RT, k_add, t, n); done();
    chk(!std::memcmp(x.p, x2.p, codes * 4) && !std::memcmp(a.p, b.p, codes), "sums by words and by copies");
    for (size_t i = 0; i < z.n; i++) chk(bits_of(z.p[i]) == NOT_YET, "a place is empty again");
    for (int i = 0; i < n; i++) chk(f.p[i] == 0, "a row is not marked");
    RUN(st, n, RT, k_give, y.p, z.p, nullptr, n);
    x.p[7 * H + 99] = INFINITY;
    RUN(st, n, RT, k_add, u, n); done();
    for (int i = 0; i < n; i++) chk(f.p[i] == (i == 7), "a row that overflowed is marked");
}
u16 some(float s = 1) { return to_bf16(gauss(s)); }
template <int NT> void product_bf(int n) {      // a bf16 matrix of the drafter
    const int N = 208, K = 768;
    Buf<u16> w((size_t) N * K);
    Buf<float> x((size_t) n * K), y((size_t) n * N);
    for (size_t i = 0; i < w.n; i++) w.p[i] = some();
    for (size_t i = 0; i < x.n; i++) x.p[i] = gauss();
    RUN(st, (N + 63) / 64, 256, k_gemv_bf<NT>, w.p, N, K, x.p, K, n, y.p, N); done();
    for (int r = 0; r < n; r++) for (int i = 0; i < N; i++) {
        double v = 0;
        for (int k = 0; k < K; k++) v += (double) from_bf16(w.p[(size_t) i * K + k]) * from_bf16(to_bf16(x.p[(size_t) r * K + k]));
        chk(std::fabs(v - y.p[(size_t) r * N + i]) < 2e-4, "k_gemv_bf");
    }
}
void drafter() {
    product_bf<1>(1), product_bf<1>(7), product_bf<2>(13), product_bf<4>(27);
    // k_dkv puts context and block where k_dattn looks for them: three chats' blocks, one at the ring's border behind a full window, one with a short context, one with none
    const int seats = 3, layer = 2, ld = QW + 2 * DKH * HD, ctx[3] = {4150, 37, 0}, from[3] = {0, 20, 0}, cnt[3] = {11, 3, 16}, seat[3] = {1, 0, 2};
    Buf<u16> ring((size_t) seats * DL * DKH * 2 * DRING * HD), kvo((size_t) MAX_ROWS * DKH * 2 * 16 * HD), qn(HD), kn(HD);
    Buf<float> freq(HD / 2), qo((size_t) MAX_ROWS * QW), z((size_t) MAX_ROWS * QW), yb((size_t) MAX_ROWS * ld);
    for (int i = 0; i < HD; i++) qn.p[i] = to_bf16(1.5f), kn.p[i] = to_bf16(1.f + .01f * (float) i);
    for (int i = 0; i < HD / 2; i++) freq.p[i] = std::pow(10000.f, -(float) i / (HD / 2));
    const DView v{ring.p, layer};
    std::vector<std::vector<float>> all(3);    // [position][row of y]
    for (int c = 0; c < 3; c++) {
        all[(size_t) c].resize((size_t) (ctx[c] + cnt[c]) * ld);
        for (auto& f : all[(size_t) c]) f = gauss();
        for (int p = std::max(0, ctx[c] - WIN - 20); p < ctx[c]; p += 32) {
            Rows r;
            r.n = std::min(32, ctx[c] - p);
            for (int i = 0; i < r.n; i++) r.p[i] = p + i, r.s[i] = seat[c], std::memcpy(yb.p + (size_t) i * ld, &all[(size_t) c][(size_t) (p + i) * ld], (size_t) ld * 4);
            RUN(st, (r.n * 2 * DKH + 7) / 8, 256, k_dkv, yb.p + QW, ld, v, r, qn.p, kn.p, freq.p, nullptr, nullptr, DRows{}); done();
        }
    }
    DRows d;
    DGroups gr;
    Rows r;
    for (int c = 0; c < 3; c++) for (int i = 0, f = d.n; i < cnt[c]; i++) {
        if (i % 8 == 0) gr.row[gr.n++] = d.n;
        std::memcpy(yb.p + (size_t) d.n * ld, &all[(size_t) c][(size_t) (ctx[c] + i) * ld], (size_t) ld * 4);
        r.p[d.n] = d.pos[d.n] = ctx[c] + i, r.s[d.n] = d.seat[d.n] = seat[c], d.first[d.n] = f, d.count[d.n] = cnt[c], d.from[d.n] = from[c], r.n = ++d.n;
    }
    RUN(st, (d.n * (QH + 2 * DKH) + 7) / 8, 256, k_dkv, yb.p, ld, v, r, qn.p, kn.p, freq.p, qo.p, kvo.p, d);
    RUN(st, gr.n * DKH, 256, k_dattn, qo.p, kvo.p, v, d, gr, z.p); done();
    auto vec = [&](int c, int pos, int w, const u16* n) {      // query or key number w of a position, normed and turned
        std::vector<double> o(HD), t(HD);
        const float* s = &all[(size_t) c][(size_t) pos * ld + (size_t) w * HD];
        double q = 0;
        for (int i = 0; i < HD; i++) q += (double) s[i] * s[i];
        for (int i = 0; i < HD; i++) t[(size_t) i] = s[i] / std::sqrt(q / HD + 1e-5) * from_bf16(n[i]);
        for (int i = 0; i < HD / 2; i++) { const double a = (double) ((float) pos * freq.p[i]), C = std::cos(a), S = std::sin(a); o[(size_t) i] = t[(size_t) i] * C - t[(size_t) i + 64] * S, o[(size_t) i + 64] = t[(size_t) i + 64] * C + t[(size_t) i] * S; }
        return o;
    };
    double worst = 0;
    for (int row = 0; row < d.n; row++) {
        const int c = row < cnt[0] ? 0 : row < cnt[0] + cnt[1] ? 1 : 2;
        for (int h : {0, 13, 31}) {
            const auto q = vec(c, d.pos[row], h, qn.p);
            std::vector<double> s, sum(HD);
            std::vector<int> at;
            double top = -1e300, e = 0, err = 0, len = 0;
            for (int p = std::max({0, from[c], d.pos[row] - WIN + 1}); p < ctx[c] + cnt[c]; p++) {
                const auto k = vec(c, p, QH + h / 4, kn.p);
                double x = 0;
                for (int i = 0; i < HD; i++) x += q[(size_t) i] * k[(size_t) i];
                s.push_back(x / std::sqrt((double) HD)), at.push_back(p), top = std::max(top, s.back());
            }
            for (size_t i = 0; i < s.size(); i++) { const double w = std::exp(s[i] - top); e += w; for (int j = 0; j < HD; j++) sum[(size_t) j] += w * all[(size_t) c][(size_t) at[i] * ld + (size_t) ((QH + DKH + h / 4) * HD + j)]; }
            for (int j = 0; j < HD; j++) { const double a = sum[(size_t) j] / e, b = z.p[((size_t) row * QH + (size_t) h) * HD + (size_t) j]; err += (a - b) * (a - b), len += a * a; }
            worst = std::max(worst, std::sqrt(err / len));
        }
    }
    std::printf("k_dattn: worst relative error %.1e\n", worst);
    chk(worst < 3e-2, "k_dattn");
}
}  // namespace
}  // namespace muse
// the order of the exchanges as the engine launches them, and three programs that would break it
void give_order() {
    using namespace muse;
    auto broken = [](auto f) { try { f(); } catch (const std::logic_error&) { return true; } return false; };
    auto layer = [](GiveOrder& o, bool heads_b, bool codes) { unsigned t = 0; if (heads_b) t = o.give(); o.add(t, heads_b, true); t = o.give(); o.add(t, true, codes); };
    chk(!broken([&] { GiveOrder o; for (int step = 0; step < 3; step++) { o.add(0, false, true); for (int l = 0; l < 52; l++) layer(o, l % 4 != 3, l + 1 < 52 && l % 4 != 2); } }), "the engine's order is allowed");
    chk(broken([&] { GiveOrder o; o.add(0, false, true); o.give(), o.give(); }), "two slices are refused");
    chk(broken([&] { GiveOrder o; o.add(0, false, true); for (int i = 0; i < 4; i++) { const unsigned t = o.give(); o.add(t, true, i != 1); } }), "a dropped k_take is refused");
    chk(broken([&] { GiveOrder o; const unsigned t = o.give(); o.add(t + 1, true, true); }), "other sums than sent are refused");
}
// an error behind the first launch leaves places between the cards filled: the engine must be dead. One before a launch, or after the cards were seen idle, must not kill it
void faults() {
    using namespace muse;
    auto run = [](bool launch, bool waited, auto error) { Fault f; bool out = false; try { f.guard([&] { if (launch) f.busy = true; if (waited) f.busy = false; throw error; }); } catch (const std::exception&) { out = true; } return out ? (int) f.dead : -1; };
    chk(run(false, false, std::runtime_error("too long")) == 0, "an error before a launch");
    chk(run(true, true, std::runtime_error("a number overflowed")) == 0, "an error after the wait");
    chk(run(true, false, std::logic_error("order")) == 1, "an error between launch and wait");
    chk(run(true, false, std::bad_alloc()) == 1, "no memory between launch and wait");
    chk(run(false, false, Stopped("a card")) == 1, "a stopped card");
}
int main() {
    using namespace muse;
    cudaStreamCreate(&st.s);
    places(), products(), border(32768), border(98504), border(262144), attention<0>(), attention<1>(), best(), words(), give_order(), faults(), drafter();
    cudaStreamDestroy(st.s);
    std::printf("muse_kernels_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
