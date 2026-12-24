// The block drafter (5 layers, 8 K/V heads, window 2,048): what differs from the text model. It never decides about the text, so nothing here has to give the same bits for another number of rows.
// Its context is made of the text model's sums after 5 of its layers; a block is the last token and up to 15 places to fill, which all see each other. Piece of engine.cu.
struct DRows { int n = 0; int pos[32], seat[32], first[32], count[32], from[32]; };     // first row and rows of the row's block; first position of its context
// the ring: [seat][layer][head][K, V][DRING][HD]; values in tiles of 16 positions, inside as v_at has them
static_assert(DRING % 16 == 0, "tiles of the drafter's ring");
struct DView { u16* ring; int layer; u16* side; DI u16* at(int seat, int head, int v, int pos) const { return ring + (((size_t) (seat * DL + layer) * DKH + head) * 2 + v) * (size_t) DRING * HD + (size_t) (pos % DRING) * HD; } };
// the five sums of a row side by side -> codes
__global__ void __launch_bounds__(RT) k_taps(const u16* tap, int rows, const Q q, int n) {      // tap: [5][rows][H]
    constexpr int K = DL * H;
    __shared__ float wv[RT / 32];
    __shared__ int gs[K / WGRP];
    const int row = blockIdx.x;
    auto v = [&](int k) { return from_bf16(tap[((size_t) (k / H) * rows + row) * H + k % H]); };
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += RT) m = fmaxf(m, fabsf(v(k)));
    round_row(q, row, K, act_scale(all_max(m, wv)), gs, [&](int k, float sc) { return act_code(v(k), sc); }, [](int, int) {});
}
DI void turn(float (&x)[4], int lane, int pos, const float* freq) {
    MUSE_UNROLL for (int j = 0; j < 2; j++) {
        const float a = (float) pos * freq[lane + 32 * j], c = cosf(a), n = sinf(a), p = x[j], q = x[j + 2];
        x[j] = p * c - q * n, x[j + 2] = q * c + p * n;
    }
}
// a warp per vector of 128. Context rows: y = keys, values -> the seat's ring. Block rows: y = queries, keys, values -> qo [row][32][128], kvo [first row of the block][8][2][16][128], laid out as in the ring
__global__ void __launch_bounds__(256) k_dkv(const float* y, int ldy, const DView v, const Rows rw, const u16* qn, const u16* kn, const float* freq, float* qo, u16* kvo, const DRows d) {
    const int nq = qo ? QH : 0, per = nq + 2 * DKH, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row = i / per, w = i % per, lane = threadIdx.x & 31;
    if (row >= rw.n) return;
    const float* s = y + (size_t) row * ldy + w * HD + lane;
    float x[4] = {s[0], s[32], s[64], s[96]};
    const bool isq = w < nq, isv = w >= nq + DKH;
    if (!isv) {
        const float f = 1.f / sqrtf(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.f / HD) + 1e-5f);
        MUSE_UNROLL for (int j = 0; j < 4; j++) x[j] *= f * from_bf16((isq ? qn : kn)[lane + 32 * j]);
        turn(x, lane, rw.pos(row), freq);
    }
    if (isq) { MUSE_UNROLL for (int j = 0; j < 4; j++) qo[((size_t) row * QH + w) * HD + lane + 32 * j] = x[j]; return; }
    const int head = (w - nq) % DKH;
    if (!kvo && rw.tree) { u16* to = v.side + ((size_t) ((v.layer * 32 + row) * DKH + head) * 2 + isv) * HD; MUSE_UNROLL for (int j = 0; j < 4; j++) to[lane + 32 * j] = to_bf16(x[j]); return; }
    const int f = kvo ? d.first[row] : 0, at = kvo ? row - f : rw.pos(row) % 16;
    u16* to = kvo ? kvo + ((size_t) (f * DKH + head) * 2 + isv) * 16 * HD : v.at(rw.seat(row), head, isv, rw.pos(row) - at);
    MUSE_UNROLL for (int j = 0; j < 4; j++) to[isv ? v_at(at, lane + 32 * j) : at * HD + lane + 32 * j] = to_bf16(x[j]);
}
// a block per 8 rows of a chat's block and K/V head: their 4 queries each over the context and the rows of the chat's block, bf16. Two groups of 16 queries by four warps, which take every fourth tile of 16 positions
// and scale their sums down whenever a larger score comes (softmax without keeping the scores)
struct DGroups { int n = 0; int row[MAX_ROWS]; };       // the first row of each 8
__global__ void __launch_bounds__(256) k_dattn(const float* qo, const u16* kvo, const DView v, const DRows r, const DGroups gr, float* z) {
    constexpr int DT = HD / 8;
    __shared__ float top[2][4][16];
    __shared__ float sum[2][HD + 1][16];
    const int row0 = gr.row[blockIdx.x / DKH], head = blockIdx.x % DKH, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3, part = warp & 3, side = warp >> 2;
    const int f0 = r.first[row0], cnt = r.count[row0], seat = r.seat[row0], start = r.pos[f0], from = max(r.from[row0], start - (WIN - 1)), row = row0 + side * 4 + g / 4, end = f0 + cnt;
    const int t0 = from / 16, ctx = from < start ? (start + 15) / 16 - t0 : 0;
    const int rw[2] = {row, row + 2};          // this lane's queries: number g of the 16 and g + 8, a row's 4 side by side
    uint4 qa[4][2];
    MUSE_UNROLL for (int d = 0; d < 4; d++) MUSE_UNROLL for (int h = 0; h < 2; h++) {
        qa[d][h] = uint4{0u, 0u, 0u, 0u};
        if (rw[h] < end) qa[d][h] = bf16_of((const float4*) (qo + ((size_t) rw[h] * QH + head * 4 + (g & 3)) * HD + d * 32 + q * 8));
    }
    float m[2] = {-1e30f, -1e30f}, e[2] = {0.f, 0.f}, acc[DT][4];
    MUSE_UNROLL for (int u = 0; u < DT; u++) MUSE_UNROLL for (int j = 0; j < 4; j++) acc[u][j] = 0.f;
    for (int t = part; row0 + side * 4 < end && t <= ctx; t += 4) {        // tile ctx: the block's own rows
        const bool own = t == ctx;
        const int p0 = own ? start : (t0 + t) * 16;
        const u16 *kp = own ? kvo + (size_t) (f0 * DKH + head) * 2 * 16 * HD : v.at(seat, head, 0, p0), *vp = own ? kvo + ((size_t) (f0 * DKH + head) * 2 + 1) * 16 * HD : v.at(seat, head, 1, p0);
        uint4 kt[2][4];
        uint2 vt[DT];
        MUSE_UNROLL for (int h = 0; h < 2; h++) MUSE_UNROLL for (int d = 0; d < 4; d++) kt[h][d] = *(const uint4*) (kp + (h * 8 + g) * HD + d * 32 + q * 8);
        MUSE_UNROLL for (int u = 0; u < DT; u++) vt[u] = *(const uint2*) (vp + u * 128 + lane * 4);
        float s[2][4];
        MUSE_UNROLL for (int h = 0; h < 2; h++) {
            s[h][0] = s[h][1] = s[h][2] = s[h][3] = 0.f;
            MUSE_UNROLL for (int d = 0; d < 4; d++) {
                const unsigned a0[4] = {qa[d][0].x, qa[d][1].x, qa[d][0].y, qa[d][1].y}, a1[4] = {qa[d][0].z, qa[d][1].z, qa[d][0].w, qa[d][1].w};
                mma_b(s[h], a0, kt[h][d].x, kt[h][d].y), mma_b(s[h], a1, kt[h][d].z, kt[h][d].w);
            }
        }
        float w[2] = {-1e30f, -1e30f}, f[2];
        MUSE_UNROLL for (int h = 0; h < 2; h++) MUSE_UNROLL for (int j = 0; j < 4; j++) {
            const int i = h * 8 + 2 * q + (j & 1), at = p0 + i, k = j >> 1;
            const bool in = rw[k] < end && (own ? i < cnt : at >= from && at < start && start + (rw[k] - f0) - at < WIN);
            s[h][j] = in ? s[h][j] * 0.08838834764831845f : -INFINITY, w[k] = fmaxf(w[k], s[h][j]);
        }
        MUSE_UNROLL for (int k = 0; k < 2; k++) {
            w[k] = fmaxf(w[k], __shfl_xor_sync(~0u, w[k], 1)), w[k] = fmaxf(w[k], __shfl_xor_sync(~0u, w[k], 2)), w[k] = fmaxf(w[k], m[k]);
            f[k] = expf(m[k] - w[k]), m[k] = w[k], e[k] *= f[k];
        }
        MUSE_UNROLL for (int u = 0; u < DT; u++) MUSE_UNROLL for (int j = 0; j < 4; j++) acc[u][j] *= f[j >> 1];
        unsigned pa[4];
        MUSE_UNROLL for (int h = 0; h < 2; h++) MUSE_UNROLL for (int k = 0; k < 2; k++) {
            const float a = expf(s[h][k * 2] - m[k]), b = expf(s[h][k * 2 + 1] - m[k]);
            e[k] += a + b, pa[h * 2 + k] = to_bf16(a) | (unsigned) to_bf16(b) << 16;
        }
        MUSE_UNROLL for (int u = 0; u < DT; u++) mma_b(acc[u], pa, vt[u].x, vt[u].y);
    }
    MUSE_UNROLL for (int k = 0; k < 2; k++) {
        e[k] += __shfl_xor_sync(~0u, e[k], 1), e[k] += __shfl_xor_sync(~0u, e[k], 2);
        if (!q) top[side][part][g + k * 8] = m[k];
    }
    __syncthreads();
    MUSE_UNROLL for (int k = 0; k < 2; k++) {
        const int i = g + k * 8;
        const float a = fmaxf(fmaxf(top[side][0][i], top[side][1][i]), fmaxf(top[side][2][i], top[side][3][i])), f = expf(m[k] - a);
        e[k] *= f;
        MUSE_UNROLL for (int u = 0; u < DT; u++) acc[u][k * 2] *= f, acc[u][k * 2 + 1] *= f;
    }
    for (int p = 0; p < 4; p++) {
        if (p == part) MUSE_UNROLL for (int k = 0; k < 2; k++) {
            const int i = g + k * 8;
            MUSE_UNROLL for (int u = 0; u < DT; u++) MUSE_UNROLL for (int j = 0; j < 2; j++) { float& o = sum[side][u * 8 + 2 * q + j][i]; o = p ? o + acc[u][k * 2 + j] : acc[u][k * 2 + j]; }
            if (!q) { float& o = sum[side][HD][i]; o = p ? o + e[k] : e[k]; }
        }
        __syncthreads();
    }
    if (part) return;                          // a group's first warp writes: 4 rows, 4 queries, 128 numbers
    MUSE_UNROLL for (int i = 0; i < 16; i++) {
        const int to = row0 + side * 4 + i / 4;
        if (to < end) MUSE_UNROLL for (int d = lane; d < HD; d += 32) z[((size_t) to * QH + head * 4 + i % 4) * HD + d] = sum[side][d][i] / sum[side][HD][i];
    }
}
// numbers of a buffer -> codes (the output matrix' input)
__global__ void __launch_bounds__(RT) k_round(const float* z, int K, const Q q, int n) {
    __shared__ float wv[RT / 32];
    __shared__ int gs[FF / WGRP];
    const float* o = z + (size_t) blockIdx.x * K;
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += RT) m = fmaxf(m, fabsf(o[k]));
    round_row(q, blockIdx.x, K, act_scale(all_max(m, wv)), gs, [&](int k, float sc) { return act_code(o[k], sc); }, [](int, int) {});
}
// convolution over the row and the one before it in its block: base kernel plus what the normed row asks for (dyn [row][2][2][H / 16]; at: 0 before, 1 after the layer).
// q: the result as codes; else it is added to x
__global__ void __launch_bounds__(RT) k_conv(const float* y, const float* dyn, const u16* base, int at, const DRows r, const Q q, float* x) {
    __shared__ float wv[RT / 32];
    __shared__ int gs[H / WGRP];
    constexpr int J = H / RT;
    const int row = blockIdx.x, t = threadIdx.x;
    const bool prev = row > r.first[row];
    float v[J], m = 0.f;
    MUSE_UNROLL for (int j = 0; j < J; j++) {
        const int k = t + j * RT;
        const float* f = dyn + (size_t) row * (H / 4) + at * (H / 8) + k / 16;
        v[j] = (from_bf16(base[at * 2 * H + k]) + f[0]) * y[(size_t) row * H + k];
        if (prev) v[j] += (from_bf16(base[(at * 2 + 1) * H + k]) + f[H / 16]) * y[(size_t) (row - 1) * H + k];
        m = fmaxf(m, fabsf(v[j]));
    }
    if (!q.p) { MUSE_UNROLL for (int j = 0; j < J; j++) x[(size_t) row * H + t + j * RT] += v[j]; return; }
    round_row(q, row, H, act_scale(all_max(m, wv)), gs, [&](int k, float sc) { return act_code(v[k / RT], sc); }, [](int, int) {});
}
// the drafter's context of the rows of a tree that stay
__global__ void k_dkeep(DView v, const Keep kp) {
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, w = i % 2, head = i / 2 % DKH, j = i / 2 / DKH, k = j % kp.n;
    v.layer = j / kp.n;
    if (v.layer >= DL) return;
    const u16* from = v.side + ((size_t) ((v.layer * 32 + kp.row[k]) * DKH + head) * 2 + w) * HD;
    const int t = kp.pos[k] % 16;
    u16* to = v.at(kp.seat[k], head, w, kp.pos[k] - t);
    MUSE_UNROLL for (int d = lane; d < HD; d += 32) to[w ? v_at(t, d) : t * HD + d] = from[d];
}
