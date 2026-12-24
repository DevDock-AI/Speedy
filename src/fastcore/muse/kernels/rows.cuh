// What happens to a row between the products: embedding, norms, the running sum, activations, rounding to INT8, words to and from the other card. One block per row. Piece of engine.cu.
constexpr int RT = 512;                        // threads of a row: thread t has the columns t, t + 512, ...
struct Rows {                                  // rows of a step (n <= 32, any seats and positions) or of a prompt piece (one seat, one position after the other)
    int n = 0, piece = 0, p0 = 0, s0 = 0;
    int p[32], s[32], base[32], ns[32];        // position, seat; attention: first slot of the row's results, slots per head
    int tree = 0;                              // rows of a tree of drafts: several may have the same position. Their K/V lie beside the chats' until the host knows which stay (k_keep)
    signed char par[32], top[32];              // the row before it in the text, -1: the seat's first one; that first one
    DI int pos(int r) const { return piece ? p0 + r : p[r]; }
    DI int seat(int r) const { return piece ? s0 : s[r]; }
};
struct Wire { char* to = nullptr; const char* from = nullptr; unsigned tag = 0; };    // where words go on the other card, where its words come in
DI float all_sum(float v, float* wv) {         // over the block: warps first, then those in order. The same bits on every thread
    const int warp = threadIdx.x >> 5, W = blockDim.x >> 5;
    v = wsum(v);
    if (!(threadIdx.x & 31)) wv[warp] = v;
    __syncthreads();
    v = wv[0];
    for (int i = 1; i < W; i++) v += wv[i];
    __syncthreads();
    return v;
}
DI float all_max(float v, float* wv) {
    const int warp = threadIdx.x >> 5, W = blockDim.x >> 5;
    v = wmax(v);
    if (!(threadIdx.x & 31)) wv[warp] = v;
    __syncthreads();
    v = wv[0];
    for (int i = 1; i < W; i++) v = fmaxf(v, wv[i]);
    __syncthreads();
    return v;
}
// codes of a row (val(k): column k; code(k, c) sees each of them), its scale and the sums per group. gs: shared, K / 256
template <class V, class C> DI void round_row(const Q& q, int row, int K, float scale, int* gs, const V& val, const C& code) {
    const int G = K / WGRP, t = threadIdx.x;
    for (int g = t; g < G; g += RT) gs[g] = 0;
    __syncthreads();
    signed char* to = q.codes(row);
    for (int j = 0; j < (K + RT - 1) / RT; j++) {
        const int k = t + j * RT;
        int c = 0;
        if (k < K) c = val(k, scale), to[code_at(row % SL, k, K)] = (signed char) c, code(k, c);
        c = wsum(c);
        if (!(t & 31) && k < K) atomicAdd(&gs[k / WGRP], c);         // (a warp's 32 columns lie in one group)
    }
    __syncthreads();
    float* s = q.gs(row);
    for (int g = t; g < G; g += RT) s[g] = (float) gs[g];
    if (!t) *q.sx(row) = scale;
}
// the same for columns that lie in registers (val(j): column t + j RT), a thread's J at once
template <int J, class V> DI void round_columns(const Q& q, int row, int K, float scale, int* gs, const V& val) {
    const int G = K / WGRP, t = threadIdx.x;
    for (int g = t; g < G; g += RT) gs[g] = 0;
    __syncthreads();
    signed char* to = q.codes(row);
    MUSE_UNROLL for (int j = 0; j < J; j++) {
        const int k = t + j * RT;
        int c = 0;
        if (k < K) c = val(j, scale), to[code_at(row % SL, k, K)] = (signed char) c;
        c = wsum(c);
        if (!(t & 31) && k < K) atomicAdd(&gs[k / WGRP], c);
    }
    __syncthreads();
    float* s = q.gs(row);
    for (int g = t; g < G; g += RT) s[g] = (float) gs[g];
    if (!t) *q.sx(row) = scale;
}
DI float with_other(float m, const Wire& w, int row) {               // the largest value over both cards' halves of the row
    if (!w.to) return m;
    if (!threadIdx.x) word_put(w.to + (size_t) row * 16, bits_of(m), 0u, 0u, w.tag);
    return fmaxf(m, of_bits(word_wait(w.from + (size_t) row * 16, w.tag).x));
}
constexpr int CODE_WORDS = (H + 11) / 12 + 1;  // a row's INT8 codes and its scale

__global__ void __launch_bounds__(RT) k_embed(const int* ids, const unsigned char* w, const u16* sc, const u16* of, int n, float* x, bool norm) {
    __shared__ float wv[RT / 32];
    const int row = blockIdx.x, id = ids[row];
    float v[H / RT], ss = 0.f;
    MUSE_UNROLL for (int j = 0; j < H / RT; j++) {
        const int k = threadIdx.x + j * RT;
        const size_t g = (size_t) id * (H / WGRP) + k / WGRP;
        v[j] = ((float) (w[(size_t) id * (H / 2) + k / 2] >> (k & 1) * 4 & 15) + h2f(of[g])) * h2f(sc[g]);
        ss = fmaf(v[j], v[j], ss);
    }
    const float f = norm ? 1.f / sqrtf(all_sum(ss, wv) * (1.f / H) + 1e-5f) : 1.f;
    MUSE_UNROLL for (int j = 0; j < H / RT; j++) x[(size_t) row * H + threadIdx.x + j * RT] = v[j] * f;
}
__global__ void __launch_bounds__(RT) k_picture(const u16* rows, float* x) {
    MUSE_UNROLL for (int j = 0; j < H / RT; j++) { const size_t k = (size_t) blockIdx.x * H + threadIdx.x + j * RT; x[k] = h2f(rows[k]); }
}
struct AddP {                                  // of k_add
    float* x;                                  // the running sum
    const float *y, *z;                        // what is added: a part, and the other card's (z in memory, or zw: as they come in); y null: nothing
    float* zw;
    const float *post, *pre;                   // norm of what is added (1 + w); norm of the sum for the next product
    Q q; char* to; unsigned tag;               // its codes, and where they go on the other card
    u16* tap; float* h;                        // copies: the sum in bf16 for the drafter, the normed row
    int* bad;                                  // [row]: a number is not finite
};
__global__ void __launch_bounds__(RT) k_add(const AddP a, int n) {
    __shared__ float wv[RT / 32];
    __shared__ int gs[H / WGRP];
    __shared__ __align__(16) unsigned char cs[(H + 11) / 12 * 12 + 4];
    constexpr int J = H / RT;
    const int row = blockIdx.x, t = threadIdx.x;
    float v[J], ss = 0.f;
    float* x = a.x + (size_t) row * H;
    if (a.y) {
        MUSE_UNROLL for (int j = 0; j < J; j++) v[j] = a.y[(size_t) row * H + t + j * RT];
        if (a.z) MUSE_UNROLL for (int j = 0; j < J; j++) v[j] += a.z[(size_t) row * H + t + j * RT];
        if (a.zw) MUSE_UNROLL for (int j = 0; j < J; j++) v[j] += of_bits(number_take(a.zw + (size_t) row * H + t + j * RT));
        MUSE_UNROLL for (int j = 0; j < J; j++) ss = fmaf(v[j], v[j], ss);
        const float f = 1.f / sqrtf(all_sum(ss, wv) * (1.f / H) + 1e-8f);
        MUSE_UNROLL for (int j = 0; j < J; j++) v[j] = x[t + j * RT] + v[j] * f * a.post[t + j * RT];
        MUSE_UNROLL for (int j = 0; j < J; j++) x[t + j * RT] = v[j];
        ss = 0.f;
    } else MUSE_UNROLL for (int j = 0; j < J; j++) v[j] = x[t + j * RT];
    if (a.tap) MUSE_UNROLL for (int j = 0; j < J; j++) a.tap[(size_t) row * H + t + j * RT] = to_bf16(v[j]);
    MUSE_UNROLL for (int j = 0; j < J; j++) ss = fmaf(v[j], v[j], ss);
    ss = all_sum(ss, wv);
    if (a.bad && !t && !(ss < 3e38f)) a.bad[row] = 1;
    const float f = 1.f / sqrtf(ss * (1.f / H) + 1e-5f);
    float m = 0.f;
    MUSE_UNROLL for (int j = 0; j < J; j++) v[j] = v[j] * f * a.pre[t + j * RT], m = fmaxf(m, fabsf(v[j]));
    if (a.h) MUSE_UNROLL for (int j = 0; j < J; j++) a.h[(size_t) row * H + t + j * RT] = v[j];
    if (!a.q.p) return;
    const float s = act_scale(all_max(m, wv));
    round_row(a.q, row, H, s, gs, [&](int k, float sc) { return act_code(v[k / RT], sc); }, [&](int k, int c) { cs[k] = (unsigned char) (signed char) c; });
    if (!a.to) return;
    __syncthreads();
    for (int w = t; w < CODE_WORDS; w += RT) {
        const unsigned* p = (const unsigned*) (cs + w * 12);
        char* to = a.to + ((size_t) row * CODE_WORDS + w) * 16;
        if (w == CODE_WORDS - 1) word_put(to, bits_of(s), 0u, 0u, a.tag); else word_put(to, p[0], p[1], p[2], a.tag);
    }
}
// the codes of k_add on the other card
__global__ void __launch_bounds__(RT) k_take(const char* from, unsigned tag, const Q q, int n) {
    __shared__ int gs[H / WGRP];
    __shared__ __align__(16) unsigned char cs[(H + 11) / 12 * 12 + 4];
    __shared__ float sc;
    const int row = blockIdx.x;
    for (int w = threadIdx.x; w < CODE_WORDS; w += RT) {
        const uint4 u = word_wait(from + ((size_t) row * CODE_WORDS + w) * 16, tag);
        if (w == CODE_WORDS - 1) sc = of_bits(u.x);
        else { unsigned* p = (unsigned*) (cs + w * 12); p[0] = u.x, p[1] = u.y, p[2] = u.z; }
    }
    __syncthreads();
    round_row(q, row, H, sc, gs, [&](int k, float) { return (int) (signed char) cs[k]; }, [](int, int) {});
}
// the MLP's middle: silu(gate) * up of this card's columns, rounded with the scale of the whole row
template <int J> __global__ void __launch_bounds__(RT) k_act(const float* y, int ldy, int K, const Q q, const Wire w, int n) {      // J: columns of a thread, at least K / RT
    __shared__ float wv[RT / 32];
    __shared__ int gs[FF / WGRP];
    const int row = blockIdx.x;
    const float *g = y + (size_t) row * ldy, *u = g + K;
    float a[J], v[J], m = 0.f;
    MUSE_UNROLL for (int j = 0; j < J; j++) { const int k = threadIdx.x + j * RT; const bool in = k < K; a[j] = in ? g[k] : 0.f, v[j] = in ? u[k] : 0.f; }
    MUSE_UNROLL for (int j = 0; j < J; j++) v[j] = a[j] / (1.f + expf(-a[j])) * v[j], m = fmaxf(m, fabsf(v[j]));
    const float s = act_scale(with_other(all_max(m, wv), w, row));
    round_columns<J>(q, row, K, s, gs, [&](int j, float sc) { return act_code(v[j], sc); });
}
// a card's partial sums to the other one: 4 bytes a number, the bus is what costs here
// late (only with -DMUSE_COUNT_LATE): places whose last number was not taken yet, must stay 0
DI unsigned a_number(unsigned v) { return v == NOT_YET ? 0x7fc00000u : v; }
__global__ void __launch_bounds__(RT) k_give(const float* y, float* to, unsigned* late, int n) {
    const int row = blockIdx.x;
    for (int k = threadIdx.x * 4; k < H; k += RT * 4) {
        const uint4 v = *(const uint4*) (y + (size_t) row * H + k);
#ifdef MUSE_COUNT_LATE
        for (int j = 0; j < 4; j++) if (*(volatile unsigned*) (to + (size_t) row * H + k + j) != NOT_YET) atomicAdd(late, 1u);
#endif
        word_put(to + (size_t) row * H + k, a_number(v.x), a_number(v.y), a_number(v.z), a_number(v.w));
    }
}
// The best tokens of a row, for the host: every value that is at least the k-th largest of the maxima of 256 neighbours, which is at most the k-th largest value. The list has the best k, and few more
constexpr int TSEG = 256, TSEGS = 400, TCAP = 1024;
__global__ void __launch_bounds__(256) k_top_max(const float* z, int N, int n, float* mx) {
    const int S = (N + TSEG - 1) / TSEG, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row = i / S, seg = i % S;
    if (row >= n) return;
    float m = -INFINITY;
    for (int k = seg * TSEG + (threadIdx.x & 31); k < min(N, (seg + 1) * TSEG); k += 32) m = fmaxf(m, z[(size_t) row * N + k]);
    m = wmax(m);
    if (!(threadIdx.x & 31)) mx[(size_t) row * TSEGS + seg] = m;
}
__global__ void __launch_bounds__(256) k_top_least(const float* mx, int N, int n, int k, float* least, int* count) {
    __shared__ float m[TSEGS];
    const int S = (N + TSEG - 1) / TSEG, row = blockIdx.x;
    for (int i = threadIdx.x; i < S; i += blockDim.x) m[i] = mx[(size_t) row * TSEGS + i];
    if (!threadIdx.x) count[row] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        int before = 0;
        for (int j = 0; j < S; j++) before += m[j] > m[i] || (m[j] == m[i] && j < i);
        if (before == k - 1) least[row] = m[i];
    }
}
__global__ void __launch_bounds__(256) k_top_list(const float* z, int N, int n, const float* least, int* count, uint2* list) {
    const int S = (N + TSEG - 1) / TSEG, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row = i / S, seg = i % S;
    if (row >= n) return;
    const float l = least[row];
    for (int k = seg * TSEG + (threadIdx.x & 31); k < min(N, (seg + 1) * TSEG); k += 32) {
        const float v = z[(size_t) row * N + k];
        if (v >= l) { const int at = atomicAdd(&count[row], 1); if (at < TCAP) list[(size_t) row * TCAP + at] = make_uint2((unsigned) k, bits_of(v)); }
    }
}
