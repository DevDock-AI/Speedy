// Attention of the text model: keys, values and queries of new rows, the sums over the positions, the gate. Piece of engine.cu.
// A row's result is the same whatever else is in the step: a warp has one row and one K/V head (16 queries), the positions are summed in parts with fixed borders (layout.h part_of), the parts in order.
// Queries and keys have norms of at most 3.87 sqrt(128) and sqrt(128): a score is at most 43.8 and exp() of it, over a million positions, stays inside fp32. So no pass for the largest score is needed;
// within a page the weights are divided by the page's largest one, for the products in fp16.
struct KvView {                                // K/V of a layer on this card
    char* pool; const int* table; int tcap;    // global: pages of the pool, page numbers [seat][tcap]
    u16* ring; u16* lin; int lin0;             // window: rings; for a prompt piece a straight buffer that begins at position lin0
    int layer, heads;                          // number among the global or the window layers; K/V heads of this card
    char* side;                                // K/V of the rows of a tree: [layer][row][head][K, V] {128 bf16} or {codes [64], {scale, offset} [4]}
    DI char* beside(int row, int head, int v, int bytes) const { return side + (((size_t) (layer * 32 + row) * heads + head) * 2 + v) * (size_t) bytes; }
    DI char* page(int seat, int pg, int head, int v) const { return pool + (size_t) table[(size_t) seat * tcap + pg] * (size_t) (KV_PART * 2 * NGLOB * heads) + (size_t) ((layer * heads + head) * 2 + v) * KV_PART; }
    // 16 positions from pos on (a multiple of 16)
    MUSE_HD u16* piece(int seat, int pos, int head, int v) const {
        if (lin) return lin + ((size_t) (head * 2 + v) * LINP + (pos - lin0) / 16) * 2048;
        return ring + (((size_t) (seat * NLOC + layer) * heads + head) * 2 + v) * (size_t) PIECES * 2048 + (size_t) (pos / 16 % PIECES) * 2048;
    }
};
// y: the row's queries [16 heads][128], keys [heads][128], values [heads][128], gates, one after the other. A warp per vector of 128
template <int WINDOW> __global__ void __launch_bounds__(256) k_kv(const float* y, int ldy, const KvView kv, const Rows rw, const float* freq, u16* qf) {
    const int nh = kv.heads, per = nh * 18, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row = i / per, v = i % per, lane = threadIdx.x & 31;
    if (row >= rw.n) return;
    const float* s = y + (size_t) row * ldy + v * HD + lane;
    float x[4] = {s[0], s[32], s[64], s[96]};
    const bool isq = v < 16 * nh, isv = v >= 17 * nh;
    const int pos = rw.pos(row), seat = rw.seat(row);
    if (!isv) {
        const float f = 1.f / sqrtf(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.f / HD) + 1e-5f);
        MUSE_UNROLL for (int j = 0; j < 4; j++) { x[j] *= f; if (isq) x[j] *= 3.87f; }
        if (WINDOW) MUSE_UNROLL for (int j = 0; j < 2; j++) {
            const float a = (float) pos * freq[lane + 32 * j], c = cosf(a), n = sinf(a), p = x[j], q = x[j + 2];
            x[j] = p * c - q * n, x[j + 2] = q * c + p * n;
        }
    }
    if (isq) {
        u16* to = qf + (size_t) (row * nh + v / 16) * QN;
        MUSE_UNROLL for (int j = 0; j < 4; j++) to[q_at(v % 16, lane + 32 * j)] = f2h(x[j]);
        return;
    }
    const int head = isv ? v - 17 * nh : v - 16 * nh;
    if (WINDOW) {
        if (rw.tree) { u16* to = (u16*) kv.beside(row, head, isv, SIDE_W); MUSE_UNROLL for (int j = 0; j < 4; j++) to[lane + 32 * j] = to_bf16(x[j]); return; }
        u16* to = kv.piece(seat, pos & ~15, head, isv);
        MUSE_UNROLL for (int j = 0; j < 4; j++) to[isv ? v_at(pos & 15, lane + 32 * j) : k_at(pos & 15, lane + 32 * j)] = to_bf16(x[j]);
        return;
    }
    char *to = rw.tree ? kv.beside(row, head, isv, SIDE_G) : kv.page(seat, pos / PAGE, head, isv), *so = rw.tree ? to + HD / 2 : to + PAGE * HD / 2;
    const int t = rw.tree ? 0 : pos % PAGE;
    MUSE_UNROLL for (int j = 0; j < 4; j++) {
        const float lo = wmin(x[j]), hi = wmax(x[j]);
        unsigned sc = kv4_scale(lo, hi), of = to_half(lo / from_half((u16) sc));
        const bool ok = sc < 0x7c00u && (of & 0x7fffu) < 0x7c00u;       // else a number overflowed: the row is marked elsewhere, and here is nothing that spoils later rows
        if (!ok) sc = 0, of = 0;
        int c = ok ? kv4_code(x[j], from_half((u16) sc), from_half((u16) of)) : 0;
        c |= __shfl_xor_sync(~0u, c, 1) << 4;
        if (!(lane & 1)) ((unsigned char*) to)[t * (HD / 2) + j * 16 + lane / 2] = (unsigned char) c;
        if (!lane) ((unsigned*) so)[t * 4 + j] = sc | of << 16;
    }
}
struct Group { int row, n, seat, c0, ns, item; };       // up to 16 rows of a seat; parts c0 .. c0 + ns - 1; the first of its blocks
struct Groups { int n = 0, blocks = 0, most = 0; Group g[32]; };      // most: rows of its largest
// Keys and values of a page as a lane of a product takes them (layout.h k_at, v_at): the lane reads the bytes of its positions and makes its numbers, so nothing has to go through other lanes.
// two codes, turned to bit 19 by sl and sh -> (code + offset) scale in fp16. of_bits(..): 16 + code, exact; the offsets are less 16
DI unsigned nib2(unsigned lo, unsigned hi, int sl, int sh, float ol, float cl, float oh, float ch) {
    return pack2((of_bits(0x41800000u | (rotl(lo, sl) & 0x780000u)) + ol) * cl, (of_bits(0x41800000u | (rotl(hi, sh) & 0x780000u)) + oh) * ch);
}
DI unsigned bf2h2(unsigned b) {                // two bf16 -> fp16 (never infinite and no NaN: a weight of 0 must take a value away)
    const float x = from_bf16(b & 0xffffu), y = of_bits(b & 0xffff0000u);
    return pack2(x > 65504.f ? 65504.f : x >= -65504.f ? x : -65504.f, y > 65504.f ? 65504.f : y >= -65504.f ? y : -65504.f);
}
// N of them (8 or 4), from the k0-th on: indices the compiler knows, else the numbers would lie in memory
template <int WINDOW, int N> struct Keys {     // of 8 positions: get(k) for the values 16 (k0 + k) .. 16 (k0 + k) + 15
    unsigned c[2 * N]; float sc[N / 2], of[N / 2]; const uint2* p; int q;
    DI void load(const KvView& kv, int seat, int pg, int head, int t, int k0, int lane) {
        if (WINDOW) { p = (const uint2*) (kv.piece(seat, pg * PAGE + t / 2 * 16, head, 0) + t % 2 * 1024) + k0 * 32 + lane; return; }
        const char* g = kv.page(seat, pg, head, 0);
        const int at = t * 8 + (lane >> 2);
        MUSE_UNROLL for (int i = 0; i < N / 2; i++) { const uint4 v = ((const uint4*) g)[at * 4 + k0 / 2 + i]; c[4 * i] = v.x, c[4 * i + 1] = v.y, c[4 * i + 2] = v.z, c[4 * i + 3] = v.w; }
        MUSE_UNROLL for (int i = 0; i < N / 2; i++) { const unsigned so = ((const unsigned*) (g + PAGE * HD / 2))[at * 4 + k0 / 2 + i]; sc[i] = h2f(so & 0xffffu), of[i] = h2f(so >> 16) - 16.f; }
        q = 19 - (lane & 3) * 8;
    }
    DI uint2 get(int k) const {
        if (WINDOW) { const uint2 v = p[k * 32]; return make_uint2(bf2h2(v.x), bf2h2(v.y)); }
        const int g = k / 2;
        return make_uint2(nib2(c[2 * k], c[2 * k], q, q - 4, of[g], sc[g], of[g], sc[g]), nib2(c[2 * k + 1], c[2 * k + 1], q, q - 4, of[g], sc[g], of[g], sc[g]));
    }
};
template <int WINDOW, int N> struct Vals {     // of 16 positions, the values 64 half + 8 t0 .. : get(t) for 8 of them
    unsigned c[4][N]; float sc[4][N / 4], of[4][N / 4]; const uint2* p; int r;
    DI void load(const KvView& kv, int seat, int pg, int head, int k, int half, int t0, int lane) {
        if (WINDOW) { p = (const uint2*) (kv.piece(seat, pg * PAGE + k * 16, head, 1) + half * 1024) + t0 * 32 + lane; return; }
        const char* g = kv.page(seat, pg, head, 1);
        r = 19 - (lane >> 2) * 4;
        MUSE_UNROLL for (int j = 0; j < 4; j++) {
            const int at = k * 16 + (lane & 3) * 2 + j / 2 * 8 + j % 2;
            MUSE_UNROLL for (int i = 0; i < N / 4; i++) {
                const uint4 v = ((const uint4*) g)[at * 4 + half * 2 + t0 / 4 + i];
                const unsigned so = ((const unsigned*) (g + PAGE * HD / 2))[at * 4 + half * 2 + t0 / 4 + i];
                c[j][4 * i] = v.x, c[j][4 * i + 1] = v.y, c[j][4 * i + 2] = v.z, c[j][4 * i + 3] = v.w, sc[j][i] = h2f(so & 0xffffu), of[j][i] = h2f(so >> 16) - 16.f;
            }
        }
    }
    DI uint2 get(int t) const {
        if (WINDOW) { const uint2 v = p[t * 32]; return make_uint2(bf2h2(v.x), bf2h2(v.y)); }
        const int g = t / 4;
        return make_uint2(nib2(c[0][t], c[1][t], r, r, of[0][g], sc[0][g], of[1][g], sc[1][g]), nib2(c[2][t], c[3][t], r, r, of[2][g], sc[2][g], of[3][g], sc[3][g]));
    }
};
// the scores of 16 queries over a page -> weights in fp16 for the product with the values, times e; d: their sum
template <bool ALL> DI void weigh_(float (&s)[8][4], int pg, int from, int pos, int q, unsigned (&a)[8][2], float (&e)[2], float (&d)[2]) {
    float m[2] = {-INFINITY, -INFINITY};
    MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 2; j++) {
        const int p = pg * PAGE + t * 8 + q * 2 + j;
        const bool see = ALL || (p >= from && p <= pos);
        MUSE_UNROLL for (int h = 0; h < 2; h++) { s[t][h * 2 + j] = see ? s[t][h * 2 + j] * 0.08838834764831845f : -INFINITY; m[h] = fmaxf(m[h], s[t][h * 2 + j]); }
    }
    d[0] = d[1] = 0.f;
    MUSE_UNROLL for (int h = 0; h < 2; h++) {
        m[h] = fmaxf(m[h], __shfl_xor_sync(~0u, m[h], 1)), m[h] = fmaxf(m[h], __shfl_xor_sync(~0u, m[h], 2));
        e[h] = ALL || m[h] > -1e30f ? expf(m[h]) : 0.f;
    }
    MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int h = 0; h < 2; h++) {
        a[t][h] = pack2(ALL || s[t][h * 2] > -1e30f ? expf(s[t][h * 2] - m[h]) : 0.f, ALL || s[t][h * 2 + 1] > -1e30f ? expf(s[t][h * 2 + 1] - m[h]) : 0.f);
        d[h] += h2f(a[t][h] & 0xffffu) + h2f(a[t][h] >> 16);
    }
    MUSE_UNROLL for (int h = 0; h < 2; h++) d[h] += __shfl_xor_sync(~0u, d[h], 1), d[h] += __shfl_xor_sync(~0u, d[h], 2);
}
DI void weigh(float (&s)[8][4], int pg, int from, int pos, int q, unsigned (&a)[8][2], float (&e)[2], float (&d)[2]) {
    if (from <= pg * PAGE && pos >= pg * PAGE + PAGE - 1) weigh_<true>(s, pg, from, pos, q, a, e, d); else weigh_<false>(s, pg, from, pos, q, a, e, d);      // (the row sees the whole page: the same for the warp)
}
// ---- trees of drafts: a seat's rows are its last token (row top) and drafts, each behind another row (par); positions count along the way. What lies before a seat's first row is the same for all its
// rows, so any of them go together there, through the kernels of plain steps. From the part with that row on they see different texts: a group is up to 8 rows on the way to one of them (deep), whose
// own places show the rows on that way, so every row gets the bits that it has in a plain step. A row's slots count from its seat's first part: cs
struct Way { unsigned char row[8]; int n, seat, c0, ns, item, cs, deep; };
struct Ways { int n = 0, blocks = 0; Way g[32]; };
inline void tree_groups(Rows& r, Groups (&gs)[2], Ways& w, bool window, int heads, int few) {      // on the host
    int slot = 0;
    for (Groups& g : gs) g.n = 0, g.blocks = 0, g.most = 0;
    w.n = 0, w.blocks = 0;
    for (int a = 0, z; a < r.n; a = z) {
        for (z = a + 1; z < r.n && r.top[z] == a; z++) {}
        const int c0 = part_of(window ? std::max(0, r.p[a] - (WIN - 1)) / PAGE : 0, window), ct = part_of(r.p[a] / PAGE, window), wide = window ? 8 : 16;
        if (ct > c0) for (int i = a; i < z; i += wide) {
            const int k = std::min(z - i, wide);
            Groups& g = gs[k > few];
            g.most = std::max(g.most, k), g.g[g.n++] = {i, k, r.s[a], c0, ct - c0, g.blocks}, g.blocks += (ct - c0) * heads;
        }
        bool done[32] = {};
        for (;;) {
            int deep = -1;
            for (int i = a; i < z; i++) if (!done[i] && (deep < 0 || r.p[i] > r.p[deep])) deep = i;
            if (deep < 0) break;
            Way& e = w.g[w.n++];
            e = Way{{}, 0, r.s[a], ct, part_of(r.p[deep] / PAGE, window) - ct + 1, w.blocks, c0, deep}, w.blocks += e.ns * heads;
            for (int i = deep; i >= 0 && e.n < 8; i = r.par[i]) if (!done[i]) e.row[e.n++] = (unsigned char) i, done[i] = true, r.base[i] = slot, r.ns[i] = ct - c0 + e.ns, slot += r.ns[i] * heads;
        }
    }
}
DI int lowest(const Rows& rw, int r0) { return rw.tree ? rw.p[rw.top[r0]] : rw.pos(r0); }       // first position of a group (its rows are in the order of their positions, or those of a tree)
struct AttnJob { int r0, nr, head, ca, cb, slot; };
DI AttnJob attn_job(const Rows& rw, const Groups& gr, int nh, int block, int W) {
    if (rw.piece) { const int r0 = block / nh * W; return {r0, min(W, rw.n - r0), block % nh, 0, 0, 0}; }
    int g = 0;                                 // (the last parts are the longest: they start first)
    while (g + 1 < gr.n && block >= gr.g[g + 1].item) g++;
    const int k = block - gr.g[g].item, slot = gr.g[g].ns - 1 - k / nh, ca = gr.g[g].c0 + slot;
    return {gr.g[g].row, gr.g[g].n, k % nh, ca, ca + 1, slot};
}
// Groups of 5 and more rows, and prompt pieces. The page goes once through shared memory for all rows, a warp each: W = 8 or 16.
// Piece: a block has W rows and all their positions (slot row * heads + head); else one part of them, k_gate adds the parts
template <int WINDOW, int W> __global__ void __launch_bounds__(W * 32, 16 / W) k_attn(const u16* qf, const KvView kv, const Rows rw, const Groups gr, float* out) {
    __shared__ __align__(16) u16 sk[PAGE * HD];
    __shared__ __align__(16) u16 sv[PAGE * HD];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = lane >> 2, q = lane & 3, nh = kv.heads;
    AttnJob b = attn_job(rw, gr, nh, blockIdx.x, W);
    const int seat = rw.seat(b.r0), last = rw.pos(b.r0 + b.nr - 1) / PAGE, first = WINDOW ? max(0, lowest(rw, b.r0) - (WIN - 1)) / PAGE : 0;
    if (rw.piece) b.ca = part_of(first, WINDOW), b.cb = part_of(last, WINDOW) + 1;
    const bool on = warp < b.nr;
    const int row = b.r0 + (on ? warp : 0), pos = rw.pos(row), from = WINDOW ? max(0, pos - (WIN - 1)) : 0;
    const uint4* qa = (const uint4*) (qf + (size_t) (row * nh + b.head) * QN) + lane;
    float* o = out + (size_t) (rw.piece ? row * nh + b.head : rw.base[row] + b.head * rw.ns[row] + b.slot) * SLOT;
    for (int c = b.ca; c < b.cb; c++) {
        float part[16][4], pd[2] = {0.f, 0.f};
        MUSE_UNROLL for (int i = 0; i < 16; i++) MUSE_UNROLL for (int j = 0; j < 4; j++) part[i][j] = 0.f;
        const int pb = min(part_page(c + 1, WINDOW), last + 1);
        for (int pg = max(part_page(c, WINDOW), first); pg < pb; pg++) {      // (a page that no row sees adds nothing, also not to the bits)
            __syncthreads();
            {
                Keys<WINDOW, 64 / W> k;
                const int t = warp & 7, k0 = W == 16 ? warp >> 3 << 2 : 0;
                k.load(kv, seat, pg, b.head, t, k0, lane);
                MUSE_UNROLL for (int i = 0; i < 64 / W; i++) ((uint2*) sk)[(t * 8 + k0 + i) * 32 + lane] = k.get(i);
            }
            {
                Vals<WINDOW, 64 / W> v;
                const int k = warp & 3, half = warp >> 2 & 1, t0 = W == 16 ? warp >> 3 << 2 : 0;
                v.load(kv, seat, pg, b.head, k, half, t0, lane);
                MUSE_UNROLL for (int i = 0; i < 64 / W; i++) ((uint2*) sv)[(k * 16 + half * 8 + t0 + i) * 32 + lane] = v.get(i);
            }
            __syncthreads();
            if (!on) continue;
            float s[8][4], e[2], d[2];
            unsigned a[8][2];
            MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) s[t][j] = 0.f;
            MUSE_UNROLL for (int k = 0; k < 8; k++) {
                const uint4 v = qa[k * 32];
                const unsigned w[4] = {v.x, v.y, v.z, v.w};
                MUSE_UNROLL for (int t = 0; t < 8; t++) { const uint2 u = ((const uint2*) sk)[(t * 8 + k) * 32 + lane]; mma_h(s[t], w, u.x, u.y); }
            }
            weigh(s, pg, from, pos, q, a, e, d);
            pd[0] = fmaf(e[0], d[0], pd[0]), pd[1] = fmaf(e[1], d[1], pd[1]);
            MUSE_UNROLL for (int half = 0; half < 2; half++) {
                MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) s[t][j] = 0.f;
                MUSE_UNROLL for (int k = 0; k < 4; k++) {
                    const unsigned w[4] = {a[2 * k][0], a[2 * k][1], a[2 * k + 1][0], a[2 * k + 1][1]};
                    MUSE_UNROLL for (int t = 0; t < 8; t++) { const uint2 u = ((const uint2*) sv)[(k * 16 + half * 8 + t) * 32 + lane]; mma_h(s[t], w, u.x, u.y); }
                }
                MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) part[half * 8 + t][j] = fmaf(e[j >> 1], s[t][j], part[half * 8 + t][j]);
            }
        }
        if (!on) continue;
        const bool add = c > b.ca;             // (the sum of a piece's parts is kept in memory: as registers it would leave room for one block only)
        MUSE_UNROLL for (int h = 0; h < 2; h++) {
            float* w = o + (r + 8 * h) * (HD + 4);
            MUSE_UNROLL for (int i = 0; i < 16; i++) { float2* z = (float2*) (w + i * 8 + q * 2); float2 v = add ? *z : make_float2(0.f, 0.f); v.x += part[i][h * 2], v.y += part[i][h * 2 + 1]; *z = v; }
            if (!q) w[HD] = (add ? w[HD] : 0.f) + pd[h];
        }
    }
}
// the rows of a tree on the way to row `deep` over their places in a page that is in shared memory (the same numbers that the page would have)
template <int WINDOW> DI void page_way(const KvView& kv, const Rows& rw, int deep, int pg, int head, u16* sk, u16* sv) {
    signed char way[32];
    const int base = rw.p[rw.top[deep]], n = rw.p[deep] - base + 1;
    for (int r = deep, k = n - 1; k >= 0; k--) way[k] = (signed char) r, r = rw.par[r];
    for (int i = threadIdx.x; i < n * 2 * HD; i += blockDim.x) {
        const int k = i / (2 * HD), v = i / HD % 2, d = i % HD, p = base + k, t = p % PAGE;
        if (p / PAGE != pg) continue;
        u16 x;
        if (WINDOW) x = (u16) bf2h2(((const u16*) kv.beside(way[k], head, v, SIDE_W))[d]);
        else {
            const unsigned char* c = (const unsigned char*) kv.beside(way[k], head, v, SIDE_G);
            const unsigned so = ((const unsigned*) (c + HD / 2))[d / 32];
            const float sc = h2f(so & 0xffffu), of = h2f(so >> 16) - 16.f;
            x = f2h((of_bits(0x41800000u | ((unsigned) c[d / 2] >> (d & 1) * 4 & 15u) << 19) + of) * sc);
        }
        if (v) sv[v_at(t, d)] = x; else sk[k_at(t, d)] = x;
    }
}
template <int WINDOW> __global__ void __launch_bounds__(256, 2) k_attn_way(const u16* qf, const KvView kv, const Rows rw, const Ways gr, float* out) {
    __shared__ __align__(16) u16 sk[PAGE * HD];
    __shared__ __align__(16) u16 sv[PAGE * HD];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = lane >> 2, q = lane & 3, nh = kv.heads;
    int g = 0;
    while (g + 1 < gr.n && (int) blockIdx.x >= gr.g[g + 1].item) g++;
    const Way& b = gr.g[g];
    const int at = blockIdx.x - b.item, head = at % nh, c = b.c0 + at / nh, seat = b.seat, low = rw.p[rw.top[b.deep]], last = rw.p[b.deep] / PAGE, first = WINDOW ? max(0, low - (WIN - 1)) / PAGE : 0;
    const bool on = warp < b.n;
    const int row = b.row[on ? warp : 0], pos = rw.pos(row), from = WINDOW ? max(0, pos - (WIN - 1)) : 0;
    const uint4* qa = (const uint4*) (qf + (size_t) (row * nh + head) * QN) + lane;
    float* o = out + (size_t) (rw.base[row] + head * rw.ns[row] + c - b.cs) * SLOT;
    {
        float part[16][4], pd[2] = {0.f, 0.f};
        MUSE_UNROLL for (int i = 0; i < 16; i++) MUSE_UNROLL for (int j = 0; j < 4; j++) part[i][j] = 0.f;
        const int pb = min(part_page(c + 1, WINDOW), last + 1);
        for (int pg = max(part_page(c, WINDOW), first); pg < pb; pg++) {      // (a page that no row sees adds nothing, also not to the bits)
            __syncthreads();
            {
                Keys<WINDOW, 8> k;
                const int t = warp, k0 = 0;
                k.load(kv, seat, pg, head, t, k0, lane);
                MUSE_UNROLL for (int i = 0; i < 8; i++) ((uint2*) sk)[(t * 8 + k0 + i) * 32 + lane] = k.get(i);
            }
            {
                Vals<WINDOW, 8> v;
                const int k = warp & 3, half = warp >> 2 & 1, t0 = 0;
                v.load(kv, seat, pg, head, k, half, t0, lane);
                MUSE_UNROLL for (int i = 0; i < 8; i++) ((uint2*) sv)[(k * 16 + half * 8 + t0 + i) * 32 + lane] = v.get(i);
            }
            __syncthreads();
            if ((pg + 1) * PAGE > low) { page_way<WINDOW>(kv, rw, b.deep, pg, head, sk, sv); __syncthreads(); }
            if (!on) continue;
            float s[8][4], e[2], d[2];
            unsigned a[8][2];
            MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) s[t][j] = 0.f;
            MUSE_UNROLL for (int k = 0; k < 8; k++) {
                const uint4 v = qa[k * 32];
                const unsigned w[4] = {v.x, v.y, v.z, v.w};
                MUSE_UNROLL for (int t = 0; t < 8; t++) { const uint2 u = ((const uint2*) sk)[(t * 8 + k) * 32 + lane]; mma_h(s[t], w, u.x, u.y); }
            }
            weigh(s, pg, from, pos, q, a, e, d);
            pd[0] = fmaf(e[0], d[0], pd[0]), pd[1] = fmaf(e[1], d[1], pd[1]);
            MUSE_UNROLL for (int half = 0; half < 2; half++) {
                MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) s[t][j] = 0.f;
                MUSE_UNROLL for (int k = 0; k < 4; k++) {
                    const unsigned w[4] = {a[2 * k][0], a[2 * k][1], a[2 * k + 1][0], a[2 * k + 1][1]};
                    MUSE_UNROLL for (int t = 0; t < 8; t++) { const uint2 u = ((const uint2*) sv)[(k * 16 + half * 8 + t) * 32 + lane]; mma_h(s[t], w, u.x, u.y); }
                }
                MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) part[half * 8 + t][j] = fmaf(e[j >> 1], s[t][j], part[half * 8 + t][j]);
            }
        }
        if (!on) return;
        MUSE_UNROLL for (int h = 0; h < 2; h++) {
            float* w = o + (r + 8 * h) * (HD + 4);
            MUSE_UNROLL for (int i = 0; i < 16; i++) { float2* z = (float2*) (w + i * 8 + q * 2); *z = make_float2(0.f + part[i][h * 2], 0.f + part[i][h * 2 + 1]); }
            if (!q) w[HD] = 0.f + pd[h];
        }
    }
}
// Groups of up to R rows (1, 2 or 4): every warp has a page of its own and takes its keys and values straight from memory; 8 / R pages of a part at once. Then the warps add what they have in the
// order of the pages. The same bits as k_attn
template <int WINDOW, int R> __global__ void __launch_bounds__(256, 2) k_attn_few(const u16* qf, const KvView kv, const Rows rw, const Groups gr, float* out) {
    constexpr int P = 8 / R;
    __shared__ __align__(16) float4 acc[R][17][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r = lane >> 2, q = lane & 3, nh = kv.heads, at = warp % R, me = warp / R;
    const AttnJob b = attn_job(rw, gr, nh, blockIdx.x, 8);
    const int seat = rw.seat(b.r0), last = rw.pos(b.r0 + b.nr - 1) / PAGE, first = WINDOW ? max(0, lowest(rw, b.r0) - (WIN - 1)) / PAGE : 0;
    const bool on = at < b.nr;
    const int row = b.r0 + (on ? at : 0), pos = rw.pos(row), from = WINDOW ? max(0, pos - (WIN - 1)) : 0;
    const uint4* qa = (const uint4*) (qf + (size_t) (row * nh + b.head) * QN) + lane;
    if (!me) MUSE_UNROLL for (int i = 0; i < 17; i++) { float4& v = acc[at][i][lane]; v.x = v.y = v.z = v.w = 0.f; }
    __syncthreads();
    const int pb = min(part_page(b.ca + 1, WINDOW), last + 1);
    for (int p0 = max(part_page(b.ca, WINDOW), first); p0 < pb; p0 += P) {
        const int pg = p0 + me;
        const bool work = on && pg < pb;
        float s[8][4], e[2] = {0.f, 0.f}, d[2] = {0.f, 0.f};
        unsigned a[8][2];
        if (work) {
            MUSE_UNROLL for (int t = 0; t < 8; t++) {
                MUSE_UNROLL for (int j = 0; j < 4; j++) s[t][j] = 0.f;
                Keys<WINDOW, 8> k;
                k.load(kv, seat, pg, b.head, t, 0, lane);
                MUSE_UNROLL for (int i = 0; i < 8; i++) {
                    const uint4 v = qa[i * 32];
                    const unsigned w[4] = {v.x, v.y, v.z, v.w};
                    const uint2 u = k.get(i);
                    mma_h(s[t], w, u.x, u.y);
                }
            }
            weigh(s, pg, from, pos, q, a, e, d);
        }
        MUSE_UNROLL for (int half = 0; half < 2; half++) {
            if (work) {
                MUSE_UNROLL for (int t = 0; t < 8; t++) MUSE_UNROLL for (int j = 0; j < 4; j++) s[t][j] = 0.f;
                MUSE_UNROLL for (int k = 0; k < 4; k++) {
                    const unsigned w[4] = {a[2 * k][0], a[2 * k][1], a[2 * k + 1][0], a[2 * k + 1][1]};
                    Vals<WINDOW, 8> v;
                    v.load(kv, seat, pg, b.head, k, half, 0, lane);
                    MUSE_UNROLL for (int t = 0; t < 8; t++) { const uint2 u = v.get(t); mma_h(s[t], w, u.x, u.y); }
                }
            }
            __syncthreads();
            for (int i = 0; i < P; i++) {
                if (i == me && work) {
                    MUSE_UNROLL for (int t = 0; t < 8; t++) {
                        float4 v = acc[at][half * 8 + t][lane];
                        v.x = fmaf(e[0], s[t][0], v.x), v.y = fmaf(e[0], s[t][1], v.y), v.z = fmaf(e[1], s[t][2], v.z), v.w = fmaf(e[1], s[t][3], v.w);
                        acc[at][half * 8 + t][lane] = v;
                    }
                    if (half) { float4 v = acc[at][16][lane]; v.x = fmaf(e[0], d[0], v.x), v.y = fmaf(e[1], d[1], v.y); acc[at][16][lane] = v; }
                }
                __syncthreads();
            }
        }
    }
    if (me || !on) return;
    float* o = out + (size_t) (rw.base[row] + b.head * rw.ns[row] + b.slot) * SLOT;
    MUSE_UNROLL for (int h = 0; h < 2; h++) {
        float* w = o + (r + 8 * h) * (HD + 4);
        MUSE_UNROLL for (int i = 0; i < 16; i++) { const float4 v = acc[at][i][lane]; *(float2*) (w + i * 8 + q * 2) = h ? make_float2(v.z, v.w) : make_float2(v.x, v.y); }
        if (!q) { const float4 v = acc[at][16][lane]; w[HD] = h ? v.y : v.x; }
    }
}
// the parts of a row's sums, divided by their weights and gated, rounded for the output matrix. g: the gates (after queries, keys and values in the row of k_kv)
__global__ void __launch_bounds__(RT) k_gate(const float* g, int ldy, const float* at, const Rows rw, int nh, float* z, const Q q, const Wire w) {
    __shared__ float wv[RT / 32];
    __shared__ int gs[QW / WGRP];
    const int row = blockIdx.x, K = nh * QN, ns = rw.piece ? 1 : rw.ns[row], base = rw.piece ? row * nh : rw.base[row];
    float* o = z + (size_t) row * K;
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += RT) {
        const float* p = at + (size_t) (base + k / QN * ns) * SLOT + k % QN / HD * (HD + 4);
        float a = 0.f, b = 0.f;
        for (int i = 0; i < ns; i += 8) {      // eight are on their way at once, added in order
            float u[8], v[8];
            MUSE_UNROLL for (int j = 0; j < 8; j++) u[j] = i + j < ns ? p[(size_t) (i + j) * SLOT + k % HD] : 0.f, v[j] = i + j < ns ? p[(size_t) (i + j) * SLOT + HD] : 0.f;
            MUSE_UNROLL for (int j = 0; j < 8; j++) a += u[j], b += v[j];
        }
        const float v = a / b * (1.f / (1.f + expf(-g[(size_t) row * ldy + k])));
        o[k] = v, m = fmaxf(m, fabsf(v));
    }
    const float s = act_scale(with_other(all_max(m, wv), w, row));
    round_row(q, row, K, s, gs, [&](int k, float sc) { return act_code(o[k], sc); }, [](int, int) {});
}
// pieces of 16 positions between a seat's ring and the straight buffer; positions from, from + 16, ... below to
__global__ void k_ring_copy(const KvView ring, const KvView lin, int seat, int from, int to, int save) {
    const int per = (to - from + 15) / 16, i = blockIdx.x, v = i % 2, head = i / 2 % ring.heads, p = from + i / 2 / ring.heads * 16;
    if (i >= per * 2 * ring.heads) return;
    u16 *a = ring.piece(seat, p, head, v), *b = lin.piece(seat, p, head, v);
    for (int k = threadIdx.x; k < 256; k += blockDim.x) ((uint4*) (save ? a : b))[k] = ((const uint4*) (save ? b : a))[k];
}
// the rows of a tree that stay in the chat: from beside to their places. A warp per row, layer, head and K or V
struct Keep { int n = 0; unsigned char row[32]; int pos[32], seat[32]; };
template <int WINDOW> __global__ void k_keep(KvView kv, const Keep kp) {
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, v = i % 2, head = i / 2 % kv.heads, w = i / 2 / kv.heads, k = w % kp.n;
    kv.layer = w / kp.n;
    if (kv.layer >= (WINDOW ? NLOC : NGLOB)) return;
    const int pos = kp.pos[k];
    if (WINDOW) {
        const u16* from = (const u16*) kv.beside(kp.row[k], head, v, SIDE_W);
        u16* to = kv.piece(kp.seat[k], pos & ~15, head, v);
        MUSE_UNROLL for (int d = lane; d < HD; d += 32) to[v ? v_at(pos & 15, d) : k_at(pos & 15, d)] = from[d];
        return;
    }
    const unsigned* from = (const unsigned*) kv.beside(kp.row[k], head, v, SIDE_G);
    char* to = kv.page(kp.seat[k], pos / PAGE, head, v);
    const int t = pos % PAGE;
    if (lane < HD / 8) ((unsigned*) (to + t * (HD / 2)))[lane] = from[lane];
    else if (lane < HD / 8 + 4) ((unsigned*) (to + PAGE * HD / 2))[t * 4 + lane - HD / 8] = from[lane];
}
