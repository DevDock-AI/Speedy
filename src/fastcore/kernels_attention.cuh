// src/fastcore/kernels_attention.cuh - part of core_kernels.cuh (included there, inside namespace speedy::fastcore)
template <bool K4 = false>
// proj rows [q nqp heads (global qh0..)][gate local][k 2][v 2]; grid (nqp + 4, m)
__global__ void k_qsa_prep(const float* __restrict__ proj, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                           const int* __restrict__ pos0, float* __restrict__ qb, uint8_t* __restrict__ kc,
                           uint8_t* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, Plan p, int nqp, int qh0,
                           const int* __restrict__ rpos = nullptr, const int* __restrict__ rbase = nullptr,
                           const int* __restrict__ rsl = nullptr, KvMap km = KvMap(), QllSend qsend = QllSend()) {
    __shared__ float red[32];
    __shared__ float xs[HD];
    const int hb = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int h = hb < nqp ? qh0 + hb : NQ + hb - nqp;  // q head (global) or NQ + {k0, k1, v0, v1}
    // batched rows (rpos / rbase, batch.cuh): the row's own position and KV region (first row of its slot)
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);
    const int kvo = (nqp + (p.q1 - p.q0)) * HD;
    const float* src;
    const bf16* w = nullptr;
    if (h < NQ) { src = proj + (size_t)t * ld + hb * HD; w = qn; }
    else if (h < NQ + 2) { src = proj + (size_t)t * ld + kvo + (h - NQ) * HD; w = kn; }
    else src = proj + (size_t)t * ld + kvo + 2 * HD + (h - NQ - 2) * HD;
    float x = src[d];
    if (w) {
        const float ss = block_sum<256>(x * x, red);
        x = x * rsqrtf(ss / HD + EPS) * (1.f + __bfloat162float(w[d]));
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(pos, i, rsl ? rsl[t] : -1);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
    }
    if constexpr (K4) x = kv4_fwht(x * kv4_sign(d), d, xs);  // (block-uniform: every block of the launch)
    qb[((size_t)t * (NQ + 4) + h) * HD + d] = x;
    if (qsend.xseq && h < NQ) {  // this head's tagged q words to every peer (block-uniform branch)
        __shared__ float qx[HD];
        qx[d] = x;
        __syncthreads();
        if (d < kQllHW) {
            const unsigned s = *qsend.xseq + 1;
            constexpr float k = 1.f / 16.f;
            unsigned u[3];
#pragma unroll
            for (int j = 0; j < 3; j++) {
                const int c = 6 * d + 2 * j;
                u[j] = c < HD ? f2h2(qx[c] * k, qx[c + 1] * k) : 0u;
            }
            // (slot_floats = ngpu x XROWS x qper, rank_off = rank x XROWS x qper: this sender's slot)
#pragma unroll
            for (int g = 0; g < 4; g++) {
                if (!qsend.xd[g]) continue;
                uint4* dst = reinterpret_cast<uint4*>(qsend.xd[g] + (size_t)(s & qsend.slot_mask) * qsend.slot_floats + qsend.rank_off) +
                             (size_t)t * qsend.rw + hb * kQllHW + d;
                asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(xll_tag(s)) : "memory");
            }
        }
    }
    if (h >= NQ) {  // k / v -> cache if owned (fp8 e4m3, scale per (row, head))
        const int row = own_row(p, pos);
        if (row < 0) return;
        if constexpr (K4) {  // 4-bit: nibble byte d / 2 from the even threads, the group's fp16 scale from lane 0 of each warp
            int n;
            unsigned short sb;
            kv4_code(x, n, sb);
            const int n1 = __shfl_down_sync(0xffffffffu, n, 1);
            const uint8_t byte = (uint8_t)(n | (n1 << 4));
            const int kvh = (h - NQ) & 1;
            const bool isk = h < NQ + 2;
            const bool wb = !(d & 1), ws = (d & 31) == 0;
            if (km.pt) {  // streaming: the host row always (write-through), the cached block's row when it is resident
                const size_t g = rb0 + (size_t)row;
                if (wb) __stwt((isk ? km.hk : km.hv) + (g * NKV + kvh) * (HD / 2) + (d >> 1), byte);
                if (ws) __stwt(reinterpret_cast<unsigned short*>(isk ? km.hks : km.hvs) + (g * NKV + kvh) * 8 + (d >> 5), sb);
                const int b = km.pt[g >> 2];
                if (b < 0) return;
                const size_t pr = (size_t)b * 4 + (g & 3);
                if (wb) (isk ? kc : vc)[(pr * NKV + kvh) * (HD / 2) + (d >> 1)] = byte;
                if (ws) reinterpret_cast<unsigned short*>(isk ? ks : vs)[(pr * NKV + kvh) * 8 + (d >> 5)] = sb;
                return;
            }
            if (wb) (isk ? kc : vc)[((size_t)row * NKV + kvh) * (HD / 2) + (d >> 1)] = byte;
            if (ws) reinterpret_cast<unsigned short*>(isk ? ks : vs)[((size_t)row * NKV + kvh) * 8 + (d >> 5)] = sb;
            return;
        }
#if FC_KV4_EMU
        if (const int em = g_kv4emu; em & (h < NQ + 2 ? 1 : 2)) x = kv4_emu_row(x, d, !(em & 4) && !((em & 16) && h >= NQ + 2), xs, em & 8);
#endif
        const float mx = block_max<256>(fabsf(x), red);
        const float sc = mx > 0.f ? mx / 448.f : 1.f;
        const int kvh = (h - NQ) & 1;
        const bool isk = h < NQ + 2;
        __nv_fp8_e4m3 q8(x / sc);
        const uint8_t q8b = *reinterpret_cast<uint8_t*>(&q8);
        if (km.pt) {  // streaming: the host row always (write-through), the cached block's row when it is resident
            const size_t g = rb0 + (size_t)row;
            __stwt((isk ? km.hk : km.hv) + (g * NKV + kvh) * HD + d, q8b);
            if (d == 0) __stwt((isk ? km.hks : km.hvs) + g * NKV + kvh, sc);
            const int b = km.pt[g >> 2];
            if (b < 0) return;
            const size_t pr = (size_t)b * 4 + (g & 3);
            (isk ? kc : vc)[(pr * NKV + kvh) * HD + d] = q8b;
            if (d == 0) (isk ? ks : vs)[pr * NKV + kvh] = sc;
            return;
        }
        (isk ? kc : vc)[((size_t)row * NKV + kvh) * HD + d] = q8b;
        if (d == 0) (isk ? ks : vs)[row * NKV + kvh] = sc;
    }
}
// indexer: q heads (layernorm 1 + w, RoPE at pos), raw key into the tail ring; a completed block of 4 is pooled
// (mean, layernorm, RoPE at the block start) and stored by its owner. Rows in order: one block, 128 threads.
__global__ void k_idx_prep(const float* __restrict__ ip, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                           const int* __restrict__ pos0, float* __restrict__ iq, float* __restrict__ tail,
                           bf16* __restrict__ ikb, Plan p, int m, const int* __restrict__ kvb0 = nullptr) {
    __shared__ float red[32];
    __shared__ float xs[IDX_HD];
    const int d = threadIdx.x;
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;  // slot region (rows)
    auto norm_rope = [&](float x, const bf16* w, int pos) {
        const float ss = block_sum<128>(x * x, red);
        x = x * rsqrtf(ss / IDX_HD + EPS) * (1.f + __bfloat162float(w[d]));
        __syncthreads();
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(pos, i);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
        return x;
    };
    for (int t = 0; t < m; t++) {
        const int pos = *pos0 + t;
        for (int h = 0; h < IDX_NH; h++) iq[((size_t)t * IDX_NH + h) * IDX_HD + d] = norm_rope(ip[(size_t)t * ld + h * IDX_HD + d], qn, pos);
        const float rk = __bfloat162float(__float2bfloat16(ip[(size_t)t * ld + IDX_NH * IDX_HD + d]));
        tail[(pos & (IDX_TAIL - 1)) * IDX_HD + d] = rk;
        __syncthreads();
        if ((pos & 3) == 3) {
            float s = 0.f;
            for (int i = 0; i < 4; i++) s += tail[((pos - i) & (IDX_TAIL - 1)) * IDX_HD + d];
            const float pooled = __bfloat162float(__float2bfloat16(s * 0.25f));
            const float kr = norm_rope(pooled, kn, pos - 3);
            const int row = own_row(p, pos - 3);
            if (row >= 0) ikb[(size_t)(row >> 2) * IDX_HD + d] = __float2bfloat16(kr);
        }
        __syncthreads();
    }
}
// Row-parallel k_idx_prep for prefill chunks: grid m, block t does the q heads of row t and, when pos_t closes a
// block of 4, its pooled key (raw keys of earlier rows from ip or, before the chunk, from tail). The tail update
// (last raw keys of the chunk) is k_idx_tail, launched after.
__global__ void k_idx_prep_rows(const float* __restrict__ ip, int ld, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
                                const int* __restrict__ pos0, float* __restrict__ iq, const float* __restrict__ tail,
                                bf16* __restrict__ ikb, Plan p, const int* __restrict__ kvb0 = nullptr) {
    __shared__ float red[32];
    __shared__ float xs[IDX_HD];
    const int d = threadIdx.x, t = blockIdx.x;
    const int pos = *pos0 + t;
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;  // slot region (rows)
    auto norm_rope = [&](float x, const bf16* w, int ps) {
        const float ss = block_sum<128>(x * x, red);
        x = x * rsqrtf(ss / IDX_HD + EPS) * (1.f + __bfloat162float(w[d]));
        __syncthreads();
        xs[d] = x;
        __syncthreads();
        if (d < ROT) {
            const int i = d & 31;
            const float f = rope_freq(ps, i);
            float sn, cs;
            rope_sc(f, &sn, &cs);
            x = d < 32 ? xs[d] * cs - xs[d + 32] * sn : xs[d] * cs + xs[d - 32] * sn;
        }
        return x;
    };
    for (int h = 0; h < IDX_NH; h++) iq[((size_t)t * IDX_NH + h) * IDX_HD + d] = norm_rope(ip[(size_t)t * ld + h * IDX_HD + d], qn, pos);
    if ((pos & 3) == 3) {
        float s = 0.f;
        for (int i = 0; i < 4; i++) {
            const int tt = t - i;
            s += tt >= 0 ? __bfloat162float(__float2bfloat16(ip[(size_t)tt * ld + IDX_NH * IDX_HD + d])) : tail[((pos - i) & (IDX_TAIL - 1)) * IDX_HD + d];
        }
        const float pooled = __bfloat162float(__float2bfloat16(s * 0.25f));
        const float kr = norm_rope(pooled, kn, pos - 3);
        const int row = own_row(p, pos - 3);
        if (row >= 0) ikb[(size_t)(row >> 2) * IDX_HD + d] = __float2bfloat16(kr);
    }
}
__global__ void k_idx_tail(const float* __restrict__ ip, int ld, const int* __restrict__ pos0, float* __restrict__ tail, int m) {
    const int d = threadIdx.x;
    // every row (a verify step's accepted rows can be any prefix of them), the last IDX_TAIL of a prefill chunk
    for (int t = max(0, m - IDX_TAIL); t < m; t++)
        tail[((*pos0 + t) & (IDX_TAIL - 1)) * IDX_HD + d] = __bfloat162float(__float2bfloat16(ip[(size_t)t * ld + IDX_NH * IDX_HD + d]));
}
// P2P exchange of the partial attention: every card sends each peer the rows of that peer's 8 q heads
// ([MAXM][8][HD + 2]) into the peer's receive buffer [2 slots][ngpu senders][MAXM][8][HD + 2], then raises
// the peer's flag[sender] = s (release, system scope). One block per peer.
struct Xchg {
    float* recv[4];       // receive buffer of every rank (device pointers, peer access)
    unsigned* flags[4];   // [ngpu senders] flag words of every rank
    unsigned* seq;        // local exchange counter
    unsigned* done;       // local arrival counter of k_qsa_comb2 blocks
    unsigned* scnt;       // local per-peer arrival counters of the sending blocks
};
constexpr int XROWS = PFM;  // rows of the exchange buffers (a whole prefill chunk)
// slots of the QSA exchange receive ring (q / partials / indexer); the slot index is s & (XSLOT - 1). 2 slots are
// enough: the consumer accepts flag >= s, and the per-layer all-reduce keeps the cards within one exchange of each
// other. (prefill-r4 tried 4 slots and a consumer -> sender credit handshake while hunting the 2-GPU garbage: no
// effect, the cause was a load-time copy race; bench/patches/qfn_r4_garbage_hunt_full.patch)
constexpr int XSLOT = 2;
// per-row floats of a receive slot: the QSA q heads of one card (3 cards: 8, 2 cards: 12) x (HD + 2) partial records;
// the q exchange uses qper (x HD). Allocations: the plan's value (3 cards: the former constant 8 x (HD + 2))
// uneven q-head split (16 heads on 3 cards: 5 / 5 / 6, the extra heads on the last ranks so that a slot read of
// QPC heads from any rank's first head stays inside the NQ heads). QPC = the exchange slot's capacity (heads per rank,
// rounded up); qbeg / qown = the rank's first head / a head's owner. Even splits: the same values as below.
__host__ __device__ __forceinline__ int QPC(const Plan& p) { return (NQ + p.ngpu - 1) / p.ngpu; }
__host__ __device__ __forceinline__ int qbeg(const Plan& p, int r) {
    const int b = NQ / p.ngpu, x = NQ % p.ngpu;
    return r * b + (r > p.ngpu - x ? r - (p.ngpu - x) : 0);
}
__host__ __device__ __forceinline__ int qown(const Plan& p, int h) {
    int r = 0;
    while (r + 1 < p.ngpu && qbeg(p, r + 1) <= h) r++;
    return r;
}
__host__ __device__ __forceinline__ int xper(const Plan& p) { return QPC(p) * (HD + 2); }
__host__ __device__ __forceinline__ int qper(const Plan& p) { return QPC(p) * HD; }
// grid (peers, blocks per peer): the last block of a peer raises its flag
__device__ __forceinline__ void xsend_done(const Xchg& xc, int peer, unsigned s, const Plan& p) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(xc.scnt + peer, 1u) == gridDim.y - 1) {
            xc.scnt[peer] = 0u;
            __threadfence_system();
            fc_st_release_sys(xc.flags[peer] + p.rank, s);
        }
    }
}
// Row all-gather of the sequence-parallel HC prefill: every card copies its own rows [r0, r1) of up to 3 arrays
// (x bf16, xh fp16, or the residual R) into the same rows of every peer's array (P2P stores), then raises the peer's
// flag[sender] = s; k_row_ag_wait waits for the flags of all peers and advances the local counter.
struct RowAg {
    char* dst[3][4];      // [array][rank] base pointers (device, peer access)
    int rowb[3];          // bytes per row (multiple of 16; 0: array unused)
    unsigned* flags[4];   // [rank] flag words [ngpu senders]
    unsigned* seq;        // local counter
    unsigned* scnt;       // local per-peer block counters
    unsigned* acks[4];    // pull mode: [rank] ack words [ngpu readers] (a reader is done with the owner's rows)
    int rr[8];            // pull mode: rows [rr[2g], rr[2g + 1]) of rank g
    unsigned pm;          // Comm::pullm (bit 4 i + j: rank i reads rank j's rows)
};
// Pull variant of k_row_ag (prefill-r4): SM stores into the peers' memory stall this card's memory system for the
// kernels next to them (tools/mb/mb_gdn.cu), loads of the same bytes from the peer barely. Per directed pair (a.pm bit
// 4 i + j: rank i reads rank j's rows, Comm::pullm): k_row_ag_mix stores this card's rows into the pushed peers' arrays
// (+ their flag after the rows) and raises the "rows ready" flag of the pulling peers; k_row_ag_pull (block x = peer
// slot) waits for a pulled peer's flag, copies its rows into the local arrays (P2P loads) and acks in the peer's
// memory; k_row_ag_fin waits for the pushed peers' rows and for the acks of the peers that read this card's rows (the
// MoE quantizes them in place next), then advances the sequence.
__device__ __forceinline__ bool ag_pull(unsigned pm, int reader, int owner) { return (pm >> (4 * reader + owner)) & 1u; }
__global__ void k_row_ag_mix(RowAg a, int r0, int r1, int rank, int ngpu, unsigned amask) {
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *a.seq + 1;
    if (ag_pull(a.pm, peer, rank)) {
        if (blockIdx.y == 0 && threadIdx.x == 0) { __threadfence_system(); fc_st_release_sys(a.flags[peer] + rank, s); }
        return;
    }
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        for (size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.y * blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(a.scnt + peer, 1u) == gridDim.y - 1) {
            a.scnt[peer] = 0u;
            __threadfence_system();
            fc_st_release_sys(a.flags[peer] + rank, s);
        }
    }
}
__global__ void k_row_ag_pull(RowAg a, int rank, int ngpu, unsigned amask) {
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    if (!ag_pull(a.pm, rank, peer)) return;
    const unsigned s = *a.seq + 1;
    if (threadIdx.x == 0)
        for (unsigned long long it = 0, ws_ = 0; (int)(fc_ld_acquire_sys(a.flags[rank] + peer) - s) < 0; it++) {
            fc_wsleep(20);
            FC_WD_POLL(ws_, kWdRowAg, peer, s, fc_ld_acquire_sys(a.flags[rank] + peer));
            if (it == (1ull << 27)) printf("[fastcore] stall: rank %d row-AG pull wait for %d: seq %u\n", rank, peer, s);
        }
    __syncthreads();
    const int r0 = a.rr[2 * peer], r1 = a.rr[2 * peer + 1];
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x;
        const size_t st = (size_t)gridDim.y * blockDim.x;
        for (; i + st < n16; i += 2 * st) {  // two loads in flight per thread
            const uint4 v0 = __ldcv(src + i), v1 = __ldcv(src + i + st);
            dst[i] = v0;
            dst[i + st] = v1;
        }
        if (i < n16) dst[i] = __ldcv(src + i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(a.scnt + 4 + peer, 1u) == gridDim.y - 1) {
            a.scnt[4 + peer] = 0u;
            fc_st_release_sys(a.acks[peer] + rank, s);
        }
    }
}
__global__ void k_row_ag_fin(RowAg a, int rank, int ngpu) {
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    for (int g = 0; g < ngpu; g++) {
        if (g == rank) continue;
        if (!ag_pull(a.pm, rank, g))  // g pushed its rows: its flag lands after them
            for (unsigned long long it = 0, ws_ = 0; (int)(fc_ld_acquire_sys(a.flags[rank] + g) - s) < 0; it++) {
                fc_wsleep(20);
                FC_WD_POLL(ws_, kWdRowAg, g, s, fc_ld_acquire_sys(a.flags[rank] + g));
                if (it == (1ull << 27)) printf("[fastcore] stall: rank %d row-AG wait for %d: seq %u\n", rank, g, s);
            }
        if (ag_pull(a.pm, g, rank))  // g reads this card's rows: wait until it is done
            for (unsigned long long it = 0, ws_ = 0; (int)(fc_ld_acquire_sys(a.acks[rank] + g) - s) < 0; it++) {
                fc_wsleep(20);
                FC_WD_POLL(ws_, kWdRowAg, g, s, fc_ld_acquire_sys(a.acks[rank] + g));
                if (it == (1ull << 27)) printf("[fastcore] stall: rank %d row-AG ack wait for %d: seq %u\n", rank, g, s);
            }
    }
    __threadfence_system();
    *a.seq = s;
}
__global__ void k_row_ag(RowAg a, int r0, int r1, int rank, int ngpu, unsigned amask) {
    const int peer = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *a.seq + 1;
    for (int k = 0; k < 3; k++) {
        if (!((amask >> k) & 1) || r1 <= r0) continue;
        const size_t n16 = (size_t)(r1 - r0) * a.rowb[k] / 16;
        const uint4* src = reinterpret_cast<const uint4*>(a.dst[k][rank] + (size_t)r0 * a.rowb[k]);
        uint4* dst = reinterpret_cast<uint4*>(a.dst[k][peer] + (size_t)r0 * a.rowb[k]);
        for (size_t i = (size_t)blockIdx.y * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.y * blockDim.x) dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(a.scnt + peer, 1u) == gridDim.y - 1) {
            a.scnt[peer] = 0u;
            __threadfence_system();
            fc_st_release_sys(a.flags[peer] + rank, s);
        }
    }
}
// x (bf16) of gathered rows from their fp16 copy: only xh crosses the links (5 KB per row, as the all-reduce's sums);
// every card converts all rows of the chunk, own ones included, so all cards hold the same x
__global__ void k_xh_to_x(const __half* __restrict__ xh, bf16* __restrict__ x, size_t n2) {
    // n2 = rows * H / 2; xh rows are in the XH column order (xh_pos) and scaled by 1 / kXhScale (clamped at kXhClamp)
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += (size_t)gridDim.x * blockDim.x) {
        const size_t e = 2 * i, r = e / H;
        const int k = (int)(e % H);
        const __half* row = xh + r * H;
        const float a = __half2float(row[xh_pos(k)]) * kXhScale, b = __half2float(row[xh_pos(k + 1)]) * kXhScale;
        reinterpret_cast<bf162*>(x)[i] = __floats2bfloat162_rn(a, b);
    }
}
// copy-engine variant: the rows went by cudaMemcpyAsync (peer copies on the same stream, complete before this
// kernel starts); raise every peer's flag[rank] = s
__global__ void k_row_ag_flag(RowAg a, int rank, int ngpu) {
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) fc_st_release_sys(a.flags[g] + rank, s);
}
__global__ void k_row_ag_wait(RowAg a, int rank, int ngpu) {
    if (threadIdx.x != 0) return;
    const unsigned s = *a.seq + 1;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(fc_ld_acquire_sys(a.flags[rank] + g) - s) < 0; it++) {
                fc_wsleep(20);
                FC_WD_POLL(ws_, kWdRowAg, g, s, fc_ld_acquire_sys(a.flags[rank] + g));
                if (it == (1ull << 27)) printf("[fastcore] stall: rank %d row-AG wait for %d: seq %u, seen %u\n", rank, g, s, fc_ld_acquire_sys(a.flags[rank] + g));
            }
    __threadfence_system();
    *a.seq = s;
}
// ---- staged prefill transfers (comm_select_path: SPEEDY_FC_COMM=ce / host, or auto on slow SM stores)
// host-staged row all-gather: the sender waits until every peer has copied its previous rows out of its pinned staging
// rows (ack words, raised after the peer's H2D), so the staging rows can be reused
struct AckP {
    unsigned* w[4];  // [rank] the ack words [4 senders] of every card for this channel
};
__global__ void k_rag_ackwait(const unsigned* __restrict__ mine, const unsigned* seq, int rank, int ngpu) {
    if (threadIdx.x != 0) return;
    const unsigned s = *seq;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(fc_ld_acquire_sys(mine + g) - s) < 0; it++) {
                fc_wsleep(64);
                FC_WD_POLL(ws_, kWdRowAg, g, s, fc_ld_acquire_sys(mine + g));
                if (it == (1ull << 26)) printf("[fastcore] stall: rank %d row-AG ack wait for %d: seq %u, seen %u\n", rank, g, s, fc_ld_acquire_sys(mine + g));
            }
}
__global__ void k_rag_ack(AckP a, const unsigned* seq, int rank, int ngpu) {
    if (threadIdx.x != 0) return;
    const unsigned s = *seq;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) fc_st_release_sys(a.w[g] + rank, s);
}
// staged QSA exchange: the send kernel wrote into the local outbox, the copies follow; raise the receivers' flags with
// the exchange's sequence number (flags: [rank] the flag words [4 senders] of every card)
struct FlagP {
    unsigned* f[4];
};
// (add: 1 = the exchange counter's next value; 0 = seq points at a precomputed flag value, the pipelined partials)
__global__ void k_xs_flag(FlagP p, const unsigned* seq, int rank, int ngpu, int add = 1) {
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    __threadfence_system();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) fc_st_release_sys(p.f[g] + rank, s);
}
// host-staged exchange: the peers' rows are in the receive slot (H2D before this kernel): raise this card's own flag
// words of every sender, which the consumer kernel waits for
// copy-engine staged transfers: the transfer's flag value (*seq + 1) into a local word, which the stream's copies then
// write into the peers' flag words after the rows
__global__ void k_seq_word(unsigned* w, const unsigned* seq, int ahead = 0) { *w = *seq + 1 + ahead; }
__global__ void k_xs_local(unsigned* mine, const unsigned* seq, int rank, int ngpu, int add = 1) {
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    __threadfence();
    for (int g = 0; g < ngpu; g++)
        if (g != rank) fc_st_release_sys(mine + g, s);
}
// wait for the peers' flags of the exchange (host words), without advancing the counter (the consumer kernel does)
__global__ void k_xs_wait(const unsigned* __restrict__ mine, const unsigned* seq, int rank, int ngpu, int add = 1) {
    if (threadIdx.x != 0) return;
    const unsigned s = *seq + add;
    for (int g = 0; g < ngpu; g++)
        if (g != rank)
            for (unsigned long long it = 0, ws_ = 0; (int)(fc_ld_acquire_sys(mine + g) - s) < 0; it++) {
                fc_wsleep(64);
                FC_WD_POLL(ws_, kWdRowAg, g, s, fc_ld_acquire_sys(mine + g));
                if (it == (1ull << 26)) printf("[fastcore] stall: rank %d staged exchange wait for %d: seq %u, seen %u\n", rank, g, s, fc_ld_acquire_sys(mine + g));
            }
    __threadfence_system();
}
// no peer access, direct (unstaged) exchanges (decode / verify rows): the peers' rows landed in this card's host-mapped
// receive slot (their SM stores + flags). One pass copies them into the device slot of the same layout and raises the
// device flag words, so the consumer kernels (k_qsa_dec in every split block, k_qsa_comb2 / comb16) poll and read device
// memory instead of issuing small PCIe reads per block (decode k_qsa_dec 27.9 -> 211.5 us per call without P2P).
// grid (ngpu - 1 owners, blocks per owner); bytes: the exchange's rows of one owner (multiple of 8)
__global__ void k_xpull(const float* __restrict__ hrecv, float* __restrict__ drecv, const unsigned* __restrict__ hflags,
                        unsigned* dflags, const unsigned* seq, unsigned* cnt, int rank, int ngpu, size_t per_owner, int bytes) {
    __shared__ unsigned s_s;
    const int owner = blockIdx.x >= (unsigned)rank ? blockIdx.x + 1 : blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *seq + 1;
        for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(hflags + owner) - s) < 0;) { fc_wsleep(20); FC_WD_POLL(ws_, kWdQsaX, owner, s, fc_ld_acquire_sys(hflags + owner)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const size_t off = ((size_t)(s & (XSLOT - 1)) * ngpu + owner) * per_owner;
    const uint2* src = reinterpret_cast<const uint2*>(hrecv + off);
    uint2* dst = reinterpret_cast<uint2*>(drecv + off);
    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < bytes / 8; i += gridDim.y * blockDim.x) dst[i] = __ldcv(src + i);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(cnt + owner, 1u) == gridDim.y - 1) {
            cnt[owner] = 0u;
            __threadfence();
            fc_st_release_sys(dflags + owner, s);
        }
    }
}
// receive slots of the QSA exchanges by an even counter at the start of a prefill batch: the host then knows the slot
// parity of every staged exchange of the batch (its copies are addressed on the host, also in a replayed graph)
// staged batches: align the exchange counters to a multiple of XSLOT, so exchange k of the batch (host counter k = 1,
// 2, ...) uses slot k & (XSLOT - 1), the slot the consumers read (s & (XSLOT - 1), s = seq + 1); was parity (2 slots)
__global__ void k_xpar_align(unsigned* a, unsigned* b) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *a += (XSLOT - *a % XSLOT) % XSLOT;
        *b += (XSLOT - *b % XSLOT) % XSLOT;
    }
}
__global__ void k_xsend(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p);
    const int h0 = qbeg(p, peer);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * xper(p) / 2; idx += gridDim.y * blockDim.x) {
        const int t = idx / (xper(p) / 2), r = idx % (xper(p) / 2);
        reinterpret_cast<float2*>(dst)[idx] = reinterpret_cast<const float2*>(part + ((size_t)t * NQ + h0) * (HD + 2))[r];
    }
    xsend_done(xc, peer, s, p);
}
// decode partial exchange with the flag inside the data: k_xsend_ll stores each 3 floats of the row's partial
// records with the exchange number s as the 4th word (16-byte P2P stores are single transactions, as LL16), into the
// row's word area of the slot; no fence, no flag (st.release.sys / ld.acquire.sys flag: 2.08 us one way vs 0.90 us for a
// tagged word). k_qsa_comb2_ll polls only its record's words (s never repeats: slots alternate, stale words hold s - 2).
// Same values as k_xsend / k_qsa_comb2 (bit-identical).
// partial word format, head-aligned: per (row, peer head) 86 words of 3 floats (the HD + 2 record) + s
constexpr int kPllHW = (HD + 2 + 2) / 3;  // 86
__global__ void k_xsend_ll(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    uint4* dst = reinterpret_cast<uint4*>(xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p));
    const int h0 = qbeg(p, peer), qpc = QPC(p), nw = qpc * kPllHW;
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * nw; idx += gridDim.y * blockDim.x) {
        const int t = idx / nw, w = idx % nw, hl = w / kPllHW, wj = w % kPllHW;
        const float* src = part + ((size_t)t * NQ + h0 + hl) * (HD + 2);
        float f[3];
#pragma unroll
        for (int k = 0; k < 3; k++) f[k] = 3 * wj + k < HD + 2 ? src[3 * wj + k] : 0.f;
        const uint4 v = make_uint4(__float_as_uint(f[0]), __float_as_uint(f[1]), __float_as_uint(f[2]), xll_tag(s));
        asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst + idx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
}
__global__ void k_qsa_comb2_ll(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                               bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) {
    __shared__ float xs[HD];
    __shared__ float pr[4][HD + 2 + 6];  // the peers' records of this (head, row)
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const unsigned s = *xc.seq + 1;
    {  // the other slot's tag words (rows 0..7, every peer), spread over the launch's blocks
        const int nb = gridDim.x * gridDim.y, bi = blockIdx.y * gridDim.x + blockIdx.x, per = kXllRows * QPC(p) * kPllHW;
        for (int i = bi * blockDim.x + threadIdx.x; i < p.ngpu * per; i += nb * blockDim.x) {
            const int g = i / per;
            if (g == p.rank) continue;
            uint4* o = reinterpret_cast<uint4*>(xc.recv[p.rank] + ((size_t)((s + 1) & (XSLOT - 1)) * p.ngpu + g) * XROWS * xper(p));
            reinterpret_cast<unsigned*>(o + (i - g * per))[3] = 0u;
        }
    }
    for (int g = 0; g < p.ngpu; g++) {
        if (g == p.rank) continue;
        const uint4* src = reinterpret_cast<const uint4*>(xc.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + g) * XROWS * xper(p)) +
                           ((size_t)t * QPC(p) + hl) * kPllHW;
        for (int w = d; w < kPllHW; w += blockDim.x) {
            uint4 v;
            unsigned ws_ = 0;
            do {
                asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + w) : "memory");
                FC_WD_POLL(ws_, kWdQsaX, g, s, v.w);
            } while (v.w != xll_tag(s));
            const float fv[3] = {__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z)};
#pragma unroll
            for (int k = 0; k < 3; k++) {
                const int fi = 3 * w + k;
                if (fi < HD + 2) pr[g][fi] = fv[k];
            }
        }
    }
    __syncthreads();
    float M = -INFINITY;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : pr[g];
        M = fmaxf(M, g == p.rank ? __ldcg(o + HD) : o[HD]);
    }
    float a = 0.f, L = 0.f;
    for (int g = 0; g < p.ngpu; g++) {
        const bool own = g == p.rank;
        const float* o = own ? part + ((size_t)t * NQ + h) * (HD + 2) : pr[g];
        const float mg = own ? __ldcg(o + HD) : o[HD];
        if (mg == -INFINITY) continue;
        const float c = __expf(mg - M);
        a += c * (own ? __ldcg(o + d) : o[d]);
        L += c * (own ? __ldcg(o + HD + 1) : o[HD + 1]);
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// wait for the peers' partials, combine with the own one, * sigmoid(gate) -> bf16 input of o_proj
// rot (4-bit cache): the merged output is in the rotated space of V (kv4_fwht at the write); rotated back before the
// element-wise sigmoid gate (which does not commute with the rotation). Block-uniform (HD threads, no early exit)
__global__ void k_qsa_comb2(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                            bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) {
    __shared__ unsigned s_s;
    __shared__ float xs[HD];
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { fc_wsleep(20); FC_WD_POLL(ws_, kWdQsaX, g, s, fc_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const float* rb = xc.recv[p.rank] + (size_t)(s & (XSLOT - 1)) * p.ngpu * XROWS * xper(p);
    float M = -INFINITY;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : rb + ((size_t)g * XROWS + t) * xper(p) + hl * (HD + 2);
        M = fmaxf(M, __ldcg(o + HD));
    }
    float a = 0.f, L = 0.f;
    for (int g = 0; g < p.ngpu; g++) {
        const float* o = g == p.rank ? part + ((size_t)t * NQ + h) * (HD + 2) : rb + ((size_t)g * XROWS + t) * xper(p) + hl * (HD + 2);
        const float mg = __ldcg(o + HD);
        if (mg == -INFINITY) continue;
        const float c = __expf(mg - M);
        a += c * __ldcg(o + d);
        L += c * __ldcg(o + HD + 1);
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    // last block: the exchange is complete on this card
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
// ------------------------------------------------------------------ QSA block selection (indexer)
// owned positions <= pos (rows of this card's cache)
__device__ __forceinline__ int owned_upto(const Plan& p, int pos) {
    if (pos < 0) return 0;
    const int nper = pos / p.period, rem = pos % p.period - p.own0;
    return nper * p.own + (rem < 0 ? 0 : min(rem + 1, p.own));
}
// ---- KV streaming: block residency. One call per (layer, kind) launch: every block a coming reader / writer of the
// call's rows needs is made resident in the layer's block cache, synchronously (copied from the host rows by the
// warp that claims it). Physical block state st[i] = (use id << 32) | logical block (0xffffffff: none); a block used
// by the current call (use id == call id) is never evicted, so the call's whole set stays until its kernels ran.
// Victims: a clock over the physical blocks (hand), first block whose use id is older. No victim (the call needs
// more than P blocks): the block stays uncached (pt -1) and its readers read the host rows.
// entries e = warp0, warp0 + nw, ... of a row: its selected blocks sel[0..ns) then its blocks [tb0, tb1) (tail, or
// every visible block without selection); rb = the row's region start row
// pout (optional): per entry the resolved block for the reader (physical block, or -(logical block + 1): host rows)
__device__ __forceinline__ void kv_need_ents(const KvPool& kp, unsigned id, size_t rb, const int* sel, int ns, int tb0,
                                             int tb1, int warp0, int nw, int* pout = nullptr) {
    const int lane = threadIdx.x & 31;
    const int ne = ns + (tb1 - tb0);
    for (int e = warp0; e < ne; e += nw) {
        const int b = (int)(rb / IDX_R) + (e < ns ? sel[e] : tb0 + (e - ns));  // logical block
        int phys = -1, res = -(b + 1);
        bool load = false;
        if (lane == 0) {
            for (int tries = 0; tries < 1 << 20; tries++) {
                const int c = __ldcg(kp.pt + b);
                if (c >= 0) {
                    const unsigned long long w = __ldcg(kp.st + c);
                    if ((unsigned)w != (unsigned)b) continue;  // being evicted: its pt changes next
                    if ((unsigned)(w >> 32) == id) { res = c; break; }  // hit, already marked by this call
                    if (atomicCAS(kp.st + c, w, ((unsigned long long)id << 32) | (unsigned)b) == w) { res = c; break; }  // hit
                    continue;
                }
                if (c == -2) {  // another warp loads it in this call: without a result list nothing to wait for
                    if (!pout) break;
                    __nanosleep(32);
                    continue;
                }
                if (atomicCAS(kp.pt + b, -1, -2) != -1) continue;
                // claimed: a victim among the blocks the cache may use now (ctl[6])
                const int Pe = (int)__ldcg(kp.ctl + 6);
                for (int k = 0; k < 2 * Pe && phys < 0; k++) {
                    const int i = (int)(atomicAdd(kp.ctl + 1, 1u) % (unsigned)Pe);
                    const unsigned long long w = __ldcg(kp.st + i);
                    if ((unsigned)(w >> 32) >= id) continue;
                    if (atomicCAS(kp.st + i, w, ((unsigned long long)id << 32) | (unsigned)b) != w) continue;
                    const unsigned o = (unsigned)w;
                    if (o != 0xffffffffu) atomicCAS(kp.pt + o, i, -1);
                    phys = i;
                }
                if (phys < 0) { atomicExch(kp.pt + b, -1); atomicAdd(kp.ctl + 4, 1u); }
                else { load = true; atomicAdd(kp.ctl + 3, 1u); res = phys; }
                break;
            }
            if (pout) pout[e] = res;
        }
        load = __shfl_sync(0xffffffffu, load, 0);
        phys = __shfl_sync(0xffffffffu, phys, 0);
        if (!load) continue;
        const size_t g0 = (size_t)b * IDX_R, d0 = (size_t)phys * IDX_R;
        if (kp.k4) {  // 4-bit: 4 rows = K 1024 B, V 1024 B (64 uint4 each), scales 32 + 32 floats
            const uint4* sk = reinterpret_cast<const uint4*>(kp.m.hk + g0 * NKV * (HD / 2));
            const uint4* sv = reinterpret_cast<const uint4*>(kp.m.hv + g0 * NKV * (HD / 2));
            uint4* dk = reinterpret_cast<uint4*>(kp.kc + d0 * NKV * (HD / 2));
            uint4* dv = reinterpret_cast<uint4*>(kp.vc + d0 * NKV * (HD / 2));
            uint4 x[4];
#pragma unroll
            for (int j = 0; j < 2; j++) { x[j] = __ldcv(sk + lane + 32 * j); x[2 + j] = __ldcv(sv + lane + 32 * j); }
            const float a = __ldcv(kp.m.hks + g0 * NKV * 4 + lane), c = __ldcv(kp.m.hvs + g0 * NKV * 4 + lane);
#pragma unroll
            for (int j = 0; j < 2; j++) { dk[lane + 32 * j] = x[j]; dv[lane + 32 * j] = x[2 + j]; }
            kp.ks[d0 * NKV * 4 + lane] = a;
            kp.vs[d0 * NKV * 4 + lane] = c;
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicExch(kp.pt + b, phys);
            continue;
        }
        // 4 rows: K 2048 B, V 2048 B (128 uint4 each), scales 8 + 8 floats
        const uint4* sk = reinterpret_cast<const uint4*>(kp.m.hk + g0 * NKV * HD);
        const uint4* sv = reinterpret_cast<const uint4*>(kp.m.hv + g0 * NKV * HD);
        uint4* dk = reinterpret_cast<uint4*>(kp.kc + d0 * NKV * HD);
        uint4* dv = reinterpret_cast<uint4*>(kp.vc + d0 * NKV * HD);
        uint4 x[8];
#pragma unroll
        for (int j = 0; j < 4; j++) { x[j] = __ldcv(sk + lane + 32 * j); x[4 + j] = __ldcv(sv + lane + 32 * j); }
        float sc = 0.f;
        if (lane < 8) sc = __ldcv(kp.m.hks + g0 * NKV + lane);
        else if (lane < 16) sc = __ldcv(kp.m.hvs + g0 * NKV + lane - 8);
#pragma unroll
        for (int j = 0; j < 4; j++) { dk[lane + 32 * j] = x[j]; dv[lane + 32 * j] = x[4 + j]; }
        if (lane < 8) kp.ks[d0 * NKV + lane] = sc;
        else if (lane < 16) kp.vs[d0 * NKV + lane - 8] = sc;
        __threadfence();
        __syncwarp();
        if (lane == 0) atomicExch(kp.pt + b, phys);
    }
}
// the row's block range besides its selection: the tail (rows of its incomplete block) or, without selection (ns < 0),
// every visible block
__device__ __forceinline__ void kv_need_range(const Plan& p, int pos, int ns, int& tb0, int& tb1) {
    const int nra = owned_upto(p, pos);
    tb1 = (nra + IDX_R - 1) / IDX_R;
    tb0 = ns < 0 ? 0 : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1) / IDX_R;
}
// the last block of a call advances the call id (thread 0, after the block's entries)
__device__ __forceinline__ void kv_need_done(const KvPool& kp, unsigned id, unsigned nblocks) {
    __threadfence();
    if (atomicAdd(kp.ctl + 2, 1u) == nblocks - 1) {
        kp.ctl[2] = 0;
        atomicExch(kp.ctl, id);
        __threadfence();
    }
}
// readers' keys of each row resident (no selection, or a selection not fused into k_idx_select).
// grid (ceil(KN_ENT / 8), rows), 256 threads (a warp per entry)
constexpr int KN_ENT = IDX_TOPB + 2;
__global__ void __launch_bounds__(256) k_kv_need(KvPool kp, const int* __restrict__ pos0, const int* __restrict__ rpos,
                                                 const int* __restrict__ rbase, const int* __restrict__ sel,
                                                 const int* __restrict__ nsel, int lbmax, Plan p, int toff = 0,
                                                 int* __restrict__ psel = nullptr) {
    const unsigned id = __ldcg(kp.ctl) + 1;
    const int t = blockIdx.y + toff;
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const size_t rb = rbase ? (size_t)rbase[t] : 0;
    int ns = sel ? nsel[t] : -1, tb0, tb1;
    kv_need_range(p, pos, ns, tb0, tb1);
    if (ns < 0) ns = 0;
    kv_need_ents(kp, id, rb, sel ? sel + (size_t)t * lbmax : nullptr, ns, tb0, tb1, blockIdx.x * 8 + (threadIdx.x >> 5), gridDim.x * 8,
                 psel ? psel + (size_t)blockIdx.y * lbmax : nullptr);
    __syncthreads();
    if (threadIdx.x == 0) kv_need_done(kp, id, gridDim.x * gridDim.y);
}
// the cache may use physical blocks [0, pe) from now on: blocks >= pe are dropped (lent to the expert cache)
__global__ void k_kv_trim(KvPool kp, int pe) {
    if (blockIdx.x == 0 && threadIdx.x == 0) kp.ctl[6] = (unsigned)pe;
    for (int i = pe + blockIdx.x * blockDim.x + threadIdx.x; i < kp.P; i += gridDim.x * blockDim.x) {
        const unsigned long long w = kp.st[i];
        const unsigned o = (unsigned)w;
        if (o != 0xffffffffu && kp.pt[o] == i) kp.pt[o] = -1;
        kp.st[i] = 0xffffffffull;
    }
}
// drop the cached copies of logical blocks [b0, b1) (their host rows changed: archive restore, region move)
__global__ void k_kv_inval(KvPool kp, int b0, int b1) {
    for (int b = b0 + blockIdx.x * blockDim.x + threadIdx.x; b < b1; b += gridDim.x * blockDim.x) {
        const int c = kp.pt[b];
        if (c >= 0) { kp.st[c] = 0xffffffffull; kp.pt[b] = -1; }
    }
}
// scores[t][lb] = sum_h relu(iq_h . K_lb) / sqrt(128) of this card's complete visible blocks (when the row selects:
// more than IDX_TOPB complete blocks visible). grid (ceil(lbmax / 256), m)
__global__ void k_idx_score(const bf16* __restrict__ ikb, const float* __restrict__ iq, const int* __restrict__ pos0,
                            Plan p, int lbmax, float* __restrict__ scores, const int* __restrict__ rpos = nullptr,
                            const int* __restrict__ rbase = nullptr) {
    __shared__ float qs[IDX_NH * IDX_HD];
    const int t = blockIdx.y;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (rbase) ikb += (size_t)(rbase[t] / IDX_R) * IDX_HD;
    if (nbg <= IDX_TOPB) return;
    for (int i = threadIdx.x; i < IDX_NH * IDX_HD; i += blockDim.x) qs[i] = iq[(size_t)t * IDX_NH * IDX_HD + i];
    __syncthreads();
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    const int lb = blockIdx.x * blockDim.x + threadIdx.x;
    if (lb >= nlb) return;
    const uint4* kp = reinterpret_cast<const uint4*>(ikb + (size_t)lb * IDX_HD);
    float acc[IDX_NH] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int c = 0; c < IDX_HD / 8; c++) {
        const uint4 v = kp[c];
        const bf16* kb = reinterpret_cast<const bf16*>(&v);
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const float kf = __bfloat162float(kb[e]);
#pragma unroll
            for (int h = 0; h < IDX_NH; h++) acc[h] += qs[h * IDX_HD + c * 8 + e] * kf;
        }
    }
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < IDX_NH; h++) sc += fmaxf(acc[h], 0.f);
    scores[(size_t)t * lbmax + lb] = sc * rsqrtf((float)IDX_HD);
}
// the same scores for a tile of 16 rows x 64 blocks per block: the 16 rows' queries and the 64 blocks' keys staged in
// shared memory once (keys read once per 16 rows instead of once per row). grid (ceil(lbmax / 64), ceil(m / 16)),
// 256 threads, dynamic smem IS_SMEM. Same arithmetic per score as k_idx_score (fp32, heads summed in order).
constexpr int IS_ROWS = 16, IS_BLK = 64;
constexpr size_t IS_SMEM = (size_t)(IS_ROWS * IDX_NH * IDX_HD + IDX_HD * (IS_BLK + 1)) * 4;
// R rows per tile (16, or 8 / 4 for decode rows: 256 / R threads per row, IS_BLK * R / 256 blocks each);
// every R gives each score the same chain (k ascending, fp32 FMA per head, heads summed in order)
template <int R = IS_ROWS>
__global__ void __launch_bounds__(256) k_idx_score_t(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                     const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                     float* __restrict__ scores, const int* __restrict__ kvb0 = nullptr) {
    extern __shared__ float is_sm[];
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;  // slot region (rows, uniform)
    constexpr int TPR = 256 / R, JB = IS_BLK / TPR;  // threads per row, blocks per thread (R 16: 16, 4)
    float* qs = is_sm;                                // [R rows][4 heads][128]
    float* ks = is_sm + R * IDX_NH * IDX_HD;          // [128][65] (transposed, padded)
    const int r0 = blockIdx.y * R, b0 = blockIdx.x * IS_BLK, tid = threadIdx.x;
    // the tile's largest block count (its last valid row)
    const int rl = min(m, r0 + R) - 1;
    const int posl = *pos0 + rl, nbgl = (posl + 1) / IDX_R;
    const int nlbl = nbgl > IDX_TOPB ? owned_upto(p, IDX_R * nbgl - 1) / IDX_R : 0;
    if (b0 >= nlbl) return;
    for (int i = tid; i < R * IDX_NH * IDX_HD; i += 256) {
        const int r = i / (IDX_NH * IDX_HD);
        qs[i] = r0 + r < m ? iq[(size_t)(r0 + r) * IDX_NH * IDX_HD + i % (IDX_NH * IDX_HD)] : 0.f;
    }
    for (int i = tid; i < IS_BLK * IDX_HD / 8; i += 256) {
        const int b = i / (IDX_HD / 8), c = i % (IDX_HD / 8);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (b0 + b < nlbl) v = *reinterpret_cast<const uint4*>(ikb + (size_t)(b0 + b) * IDX_HD + c * 8);  // (visible blocks only: past them a slot region near the top of the pool ends; fix)
        const bf16* kb = reinterpret_cast<const bf16*>(&v);
#pragma unroll
        for (int e = 0; e < 8; e++) ks[(c * 8 + e) * (IS_BLK + 1) + b] = __bfloat162float(kb[e]);
    }
    __syncthreads();
    const int r = tid / TPR, bq = tid % TPR;  // row r, blocks bq + TPR j
    float acc[JB][IDX_NH];
#pragma unroll
    for (int j = 0; j < JB; j++)
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) acc[j][h] = 0.f;
    const float* qr = qs + r * IDX_NH * IDX_HD;
#pragma unroll 4
    for (int k = 0; k < IDX_HD; k++) {
        float kk[JB];
#pragma unroll
        for (int j = 0; j < JB; j++) kk[j] = ks[k * (IS_BLK + 1) + bq + TPR * j];
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) {
            const float qv = qr[h * IDX_HD + k];
#pragma unroll
            for (int j = 0; j < JB; j++) acc[j][h] += qv * kk[j];
        }
    }
    const int t = r0 + r;
    if (t >= m) return;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg <= IDX_TOPB) return;
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
#pragma unroll
    for (int j = 0; j < JB; j++) {
        const int lb = b0 + bq + TPR * j;
        if (lb >= nlb) continue;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_NH; h++) sc += fmaxf(acc[j][h], 0.f);
        scores[(size_t)t * lbmax + lb] = sc * rsqrtf((float)IDX_HD);
    }
}
// the same scores on tensor cores: bf16 MMA (fp32 accumulation) with q split into bf16 hi + lo (the keys
// are bf16 already), so each product carries q to ~2^-16 relative; summation order differs from the fp32 SIMT kernels
// (scores equal to ~1e-6 relative, not bit-identical: a top-512 pick can change on near-ties). Block: 8 warps x 4 rows
// (an m16 tile = 4 rows x 4 heads, q-row = row * 4 + head) against IT_BLK key blocks staged once in shared memory;
// per head relu, then the head sum across the lanes holding the 4 heads. grid (ceil(lbmax / IT_BLK), ceil(m / 32)).
__device__ __forceinline__ void ta_ldsm4(uint32_t r[4], const void* p);
__device__ __forceinline__ void mma_bf(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1);
constexpr int IT_BLK = 128, IT_ROWS = 32, IT_SROW = IDX_HD + 8;
constexpr size_t IT_SMEM = (size_t)IT_BLK * IT_SROW * 2;
__device__ __forceinline__ uint32_t bf2_pack(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__global__ void __launch_bounds__(256) k_idx_score_mma(const bf16* __restrict__ ikb, const float* __restrict__ iq,
                                                       const int* __restrict__ pos0, Plan p, int lbmax, int m,
                                                       float* __restrict__ scores, const int* __restrict__ kvb0 = nullptr) {
    extern __shared__ __align__(16) unsigned char it_sm[];
    bf16* Ks = reinterpret_cast<bf16*>(it_sm);  // [IT_BLK][IT_SROW]
    if (kvb0) ikb += (size_t)(*kvb0 / IDX_R) * IDX_HD;
    const int r0 = blockIdx.y * IT_ROWS, b0 = blockIdx.x * IT_BLK, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int rl = min(m, r0 + IT_ROWS) - 1;
    const int posl = *pos0 + rl, nbgl = (posl + 1) / IDX_R;
    const int nlbl = nbgl > IDX_TOPB ? owned_upto(p, IDX_R * nbgl - 1) / IDX_R : 0;
    if (b0 >= nlbl) return;
    // keys: IT_BLK x 128 bf16 (16 pieces of 16 B per key), zero past lbmax
    for (int i = tid; i < IT_BLK * (IDX_HD / 8); i += 256) {
        const int b = i >> 4, c = i & 15;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(Ks + b * IT_SROW + c * 8);
        if (b0 + b < min(lbmax, nlbl))  // (live blocks only: no read past the tile's last visible block, review L1)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(ikb + (size_t)(b0 + b) * IDX_HD + c * 8));
        else
            *reinterpret_cast<uint4*>(Ks + b * IT_SROW + c * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;");
    // q fragments while the keys land: q-rows g (row rr0 = g >> 2, head g & 3) and g + 8 (row 2 + (g >> 2))
    const int rw0 = r0 + 4 * warp;  // this warp's first row
    const int h = g & 3, ra = rw0 + (g >> 2), rb = rw0 + 2 + (g >> 2);
    const float* qa_p = ra < m ? iq + ((size_t)ra * IDX_NH + h) * IDX_HD : nullptr;
    const float* qb_p = rb < m ? iq + ((size_t)rb * IDX_NH + h) * IDX_HD : nullptr;
    uint32_t ah[IDX_HD / 16][4], al[IDX_HD / 16][4];
#pragma unroll
    for (int kk = 0; kk < IDX_HD / 16; kk++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float* qp = (e & 1) ? qb_p : qa_p;
            const int c = kk * 16 + 2 * t4 + ((e & 2) ? 8 : 0);
            const float2 v = qp ? *reinterpret_cast<const float2*>(qp + c) : make_float2(0.f, 0.f);
            const float hx = __bfloat162float(__float2bfloat16_rn(v.x)), hy = __bfloat162float(__float2bfloat16_rn(v.y));
            ah[kk][e] = bf2_pack(hx, hy);
            al[kk][e] = bf2_pack(v.x - hx, v.y - hy);
        }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    const float rs = rsqrtf((float)IDX_HD);
    const int posa = *pos0 + ra, posb = *pos0 + rb;
    const int nbga = (posa + 1) / IDX_R, nbgb = (posb + 1) / IDX_R;
    const int nlba = ra < m && nbga > IDX_TOPB ? owned_upto(p, IDX_R * nbga - 1) / IDX_R : 0;
    const int nlbb = rb < m && nbgb > IDX_TOPB ? owned_upto(p, IDX_R * nbgb - 1) / IDX_R : 0;
#pragma unroll 2
    for (int kg = 0; kg < IT_BLK / 16; kg++) {  // 16 key blocks per step: two n8 tiles
        float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int kk = 0; kk < IDX_HD / 16; kk++) {
            uint32_t b[4];
            ta_ldsm4(b, Ks + (kg * 16 + (lane & 7) + ((lane >> 4) << 3)) * IT_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
            mma_bf(c[0], ah[kk], b[0], b[1]);
            mma_bf(c[1], ah[kk], b[2], b[3]);
            mma_bf(c[0], al[kk], b[0], b[1]);
            mma_bf(c[1], al[kk], b[2], b[3]);
        }
        // relu per head, then the sum over the 4 heads (lanes g, g ^ 1.. differ in bits 2-3 of the lane)
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = fmaxf(c[j][e], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                c[j][e] = v;
            }
        if (h == 0) {  // lanes of head 0 store: c[j][0..1] row ra, c[j][2..3] row rb, blocks kg*16 + 8 j + 2 t4 (+1)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lb = b0 + kg * 16 + 8 * j + 2 * t4;
                if (lb < nlba) scores[(size_t)ra * lbmax + lb] = c[j][0] * rs;
                if (lb + 1 < nlba) scores[(size_t)ra * lbmax + lb + 1] = c[j][1] * rs;
                if (lb < nlbb) scores[(size_t)rb * lbmax + lb] = c[j][2] * rs;
                if (lb + 1 < nlbb) scores[(size_t)rb * lbmax + lb + 1] = c[j][3] * rs;
            }
        }
    }
}
// the digit of the k-th largest key from a 256-bin histogram, by warp 0 (blockDim >= 32): lane l sums bins 255 - 8 l
// .. 248 - 8 l, a shuffle scan finds the lane where the count from the top reaches k, that lane walks its 8 bins. The
// same digit and remainder as the serial scan it replaced (d from 255 down to 1, the first with acc + hist[d] >= k,
// else 0), ~30x shorter on the block's critical path
// Requires blockDim.x >= 32 with warp 0 complete (full-mask shuffles / ballot; every caller launches >= 64 threads).
// No off-switch: it is not a tuning choice, and it is equal to the serial scan for every histogram and k (hand proof
// and a 20M-case host emulation in; tools/mb/mb_idxsel.cu checks it against a serial copy).
__device__ __forceinline__ void radix_digit_w(const unsigned* hist, unsigned k, unsigned* s_digit, unsigned* s_rem) {
    assert(blockDim.x >= 32);  // (debug builds; NDEBUG in Release)
    const int lane = threadIdx.x & 31;
    unsigned h[8], c = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) { h[i] = hist[255 - 8 * lane - i]; c += h[i]; }
    unsigned inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    const unsigned bal = __ballot_sync(0xffffffffu, inc >= k);
    const int L = bal ? __ffs(bal) - 1 : 31;
    if (lane == L) {
        unsigned acc = inc - c;
        int d = 255 - 8 * L;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            d = 255 - 8 * L - i;
            if (d == 0 || acc + h[i] >= k) break;
            acc += h[i];
        }
        *s_digit = d;
        *s_rem = k - acc;
    }
}
// k-th largest key (1-based) of n keys in smem via 4 passes of 8-bit radix (block-wide); returns the key
// the same over keys in global memory written by this block (k_idx_local<true>): coherent (L2) loads
__device__ unsigned radix_kth_g(const unsigned* keys, int n, int k, unsigned* hist) {
    unsigned prefix = 0u, mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned kk = __ldcg(keys + i);
            if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
        }
        __syncthreads();
        __shared__ unsigned s_digit, s_rem;
        if (threadIdx.x < 32) radix_digit_w(hist, (unsigned)k, &s_digit, &s_rem);
        __syncthreads();
        prefix |= s_digit << shift;
        mask |= 255u << shift;
        k = s_rem;
        __syncthreads();
    }
    return prefix;
}
__device__ unsigned radix_kth(const unsigned* __restrict__ keys, int n, int k, unsigned* hist) {
    unsigned prefix = 0u, mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned kk = keys[i];
            if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
        }
        __syncthreads();
        __shared__ unsigned s_digit, s_rem;
        if (threadIdx.x < 32) radix_digit_w(hist, (unsigned)k, &s_digit, &s_rem);
        __syncthreads();
        prefix |= s_digit << shift;
        mask |= 255u << shift;
        k = s_rem;
        __syncthreads();
    }
    return prefix;
}
// local top-IDX_TOPB scores of row t -> send buffer (as keys; fewer blocks: all of them, pad 0 = -inf).
// One block per row, dynamic smem lbmax keys; GK (the keys of a card's whole context do not fit shared memory: 2 cards
// own 1/2 of the positions, 262144 -> 32768 blocks = 128 KB): the keys replace the row's scores in place (global
// memory), k_idx_select then reads them as keys (skeys)
template <bool GK = false>
__global__ void k_idx_local(float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                            unsigned* __restrict__ out, const int* __restrict__ rpos = nullptr) {
    extern __shared__ unsigned keys_sm[];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    const int t = blockIdx.x;
    unsigned* keys = GK ? reinterpret_cast<unsigned*>(scores + (size_t)t * lbmax) : keys_sm;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    unsigned* o = out + (size_t)t * IDX_TOPB;
    if (nbg <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = 0u;
        return;
    }
    const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    for (int i = threadIdx.x; i < nlb; i += blockDim.x) keys[i] = fkey(scores[(size_t)t * lbmax + i]);
    if (GK) __threadfence_block();
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    if (nlb <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = i < nlb ? (GK ? __ldcg(keys + i) : keys[i]) : 0u;
        return;
    }
    if (GK) {
        const unsigned kth = radix_kth_g(keys, nlb, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
            const unsigned kk = __ldcg(keys + i);
            if (kk > kth) o[atomicAdd(&s_cnt, 1)] = kk;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (__ldcg(keys + i) == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
        return;
    }
    const unsigned kth = radix_kth(keys, nlb, IDX_TOPB, hist);
    // keys > kth first, then == kth until IDX_TOPB
    for (int i = threadIdx.x; i < nlb; i += blockDim.x)
        if (keys[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys[i];
    __syncthreads();
    for (int i = threadIdx.x; i < nlb; i += blockDim.x)
        if (keys[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
}
constexpr int IDX_SEG = 2048, IDX_SMALL = 4096;  // segment size; rows up to IDX_SMALL blocks: one block (k_idx_local_seg1)
// The best IDX_TOPB keys of a step's rows, each row split over S blocks of IDX_SEG keys. A block writes its own best keys to
// cand [t][S][IDX_TOPB]; the last one of a row to arrive (counter ctr[t], which it resets) takes the best of those. It keeps the
// same keys as k_idx_local, so threshold and list are the same. grid (S, rows); dynamic shared memory: S x IDX_TOPB keys
__global__ void __launch_bounds__(512) k_idx_local_seg1(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p,
                                                        int lbmax, int S, unsigned* __restrict__ cand, unsigned* __restrict__ ctr,
                                                        unsigned* __restrict__ out, const int* __restrict__ rpos = nullptr,
                                                        int gm = 0) {
    // gm (): the merge reads the S x IDX_TOPB candidates from global memory (L2, __ldcg) instead of shared
    // memory, for S beyond the opt-in (1M context on 2 cards: 64 segments, 128 KB); same keys, same threshold
    extern __shared__ unsigned mk[];
    __shared__ unsigned keys[IDX_SEG];
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    __shared__ unsigned s_last;
    const int s = blockIdx.x, t = blockIdx.y;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    const int nlb = nbg <= IDX_TOPB ? 0 : owned_upto(p, IDX_R * nbg - 1) / IDX_R;
    if (nlb <= IDX_SMALL) {  // shallow rows: one block, one radix over all keys (as k_idx_local; two passes cost more)
        if (s != 0) return;
        unsigned* ot = out + (size_t)t * IDX_TOPB;
        if (nbg <= IDX_TOPB) {
            for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = 0u;
            return;
        }
        for (int i = threadIdx.x; i < nlb; i += blockDim.x) mk[i] = fkey(scores[(size_t)t * lbmax + i]);
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        if (nlb <= IDX_TOPB) {
            for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = i < nlb ? mk[i] : 0u;
            return;
        }
        const unsigned kth = radix_kth(mk, nlb, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (mk[i] > kth) ot[atomicAdd(&s_cnt, 1)] = mk[i];
        __syncthreads();
        for (int i = threadIdx.x; i < nlb; i += blockDim.x)
            if (mk[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
        return;
    }
    const int sr = min(S, (nlb + IDX_SEG - 1) / IDX_SEG);  // segments this row uses
    if (s >= sr) return;  // (an empty segment takes no part in the count)
    unsigned* o = cand + ((size_t)t * S + s) * IDX_TOPB;
    const int lo = s * IDX_SEG, n = max(0, min(nlb, lo + IDX_SEG) - lo);
    for (int i = threadIdx.x; i < n; i += blockDim.x) keys[i] = fkey(scores[(size_t)t * lbmax + lo + i]);
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    if (n <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) o[i] = i < n ? keys[i] : 0u;
    } else {
        const unsigned kth = radix_kth(keys, n, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (keys[i] > kth) o[atomicAdd(&s_cnt, 1)] = keys[i];
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (keys[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) o[j] = kth; }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(ctr + t, 1u) == (unsigned)(sr - 1);
    __syncthreads();
    if (!s_last) return;
    unsigned* ot = out + (size_t)t * IDX_TOPB;
    if (threadIdx.x == 0) ctr[t] = 0u;
    if (nbg <= IDX_TOPB) {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) ot[i] = 0u;
        return;
    }
    const int nm = sr * IDX_TOPB;
    if (gm) {
        const unsigned* cg = cand + (size_t)t * S * IDX_TOPB;
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();
        const unsigned kth = radix_kth_g(cg, nm, IDX_TOPB, hist);
        for (int i = threadIdx.x; i < nm; i += blockDim.x) { const unsigned kk = __ldcg(cg + i); if (kk > kth) ot[atomicAdd(&s_cnt, 1)] = kk; }
        __syncthreads();
        for (int i = threadIdx.x; i < nm; i += blockDim.x)
            if (__ldcg(cg + i) == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
        return;
    }
    for (int i = threadIdx.x; i < nm; i += blockDim.x) mk[i] = __ldcg(cand + (size_t)t * S * IDX_TOPB + i);
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    const unsigned kth = radix_kth(mk, nm, IDX_TOPB, hist);
    for (int i = threadIdx.x; i < nm; i += blockDim.x)
        if (mk[i] > kth) ot[atomicAdd(&s_cnt, 1)] = mk[i];
    __syncthreads();
    for (int i = threadIdx.x; i < nm; i += blockDim.x)
        if (mk[i] == kth) { const int j = atomicAdd(&s_cnt, 1); if (j < IDX_TOPB) ot[j] = kth; }
}
// every card sends its local top keys of all rows to both peers ([2 slots][ngpu][MAXM][IDX_TOPB] keys)
// pace > 0 (test, slow-link emulation of the SM-store path): the stores are spread over bytes * pace ns, so they are in
// flight (and tax the card's other kernels) as long as on a link of 1 / pace GB/s
__global__ void k_idx_send(const unsigned* __restrict__ loc, int m, const __grid_constant__ Xchg xc, Plan p, float pace = 0.f,
                           unsigned long long* busy = nullptr) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    unsigned* dst = reinterpret_cast<unsigned*>(xc.recv[peer]) + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * IDX_TOPB;
    if (pace > 0.f) {
        __shared__ unsigned long long s_t0;
        if (threadIdx.x == 0) {  // this peer's bytes take their turn on the card's emulated egress link (FIFO, as the copies)
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            unsigned long long st = now;
            if (busy) {
                const unsigned long long d = (unsigned long long)((double)m * IDX_TOPB * 4 * pace);
                unsigned long long old = *(volatile unsigned long long*)busy;
                for (;;) {
                    st = old > now ? old : now;
                    const unsigned long long seen = atomicCAS(busy, old, st + d);
                    if (seen == old) break;
                    old = seen;
                }
            }
            s_t0 = st;
        }
        __syncthreads();
        const unsigned long long t0 = s_t0;
        constexpr int CH = 4096;  // words per paced piece
        for (int c0 = 0; c0 < m * IDX_TOPB; c0 += CH) {
            if (threadIdx.x == 0)
                for (;;) {
                    unsigned long long t;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                    if (t >= t0 + (unsigned long long)((double)c0 * 4 * pace)) break;
                    __nanosleep(500);
                }
            __syncthreads();
            for (int idx = c0 + threadIdx.x; idx < min(m * IDX_TOPB, c0 + CH); idx += blockDim.x) dst[idx] = loc[idx];
        }
    } else
    for (int idx = threadIdx.x; idx < m * IDX_TOPB; idx += blockDim.x) dst[idx] = loc[idx];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        fc_st_release_sys(xc.flags[peer] + p.rank, s);
    }
}
// k_idx_send over gridDim.y blocks per peer with 16-byte stores (perf F.2: the single 256-thread block per peer moved
// the 2 MB of a 512-row chunk at ~7 GB/s); the last block of a peer raises its flag (xsend_done, scnt counters)
__global__ void k_idx_send16(const unsigned* __restrict__ loc, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<unsigned*>(xc.recv[peer]) +
                                          ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * IDX_TOPB);
    const uint4* src = reinterpret_cast<const uint4*>(loc);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * IDX_TOPB / 4; idx += gridDim.y * blockDim.x) dst[idx] = src[idx];
    xsend_done(xc, peer, s, p);
}
// global threshold = IDX_TOPB-th largest of the ngpu x IDX_TOPB gathered keys (ngpu <= kMaxTp); compact this card's selected blocks
// (score key >= threshold) into sel[t][0..nsel[t]). One block per row; the last block bumps the exchange.
__global__ void k_idx_select(const float* __restrict__ scores, const unsigned* __restrict__ loc, const int* __restrict__ pos0,
                             Plan p, int lbmax, const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel,
                             const int* __restrict__ rpos = nullptr, bool skeys = false, KvPool kp = KvPool(),
                             const int* __restrict__ rbase = nullptr, int* __restrict__ psel = nullptr) {
    __shared__ unsigned keys[kMaxTp * IDX_TOPB];  // ngpu <= kMaxTp (make_plan)
    __shared__ unsigned hist[256];
    __shared__ unsigned s_s;
    __shared__ int s_cnt;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { fc_wsleep(20); FC_WD_POLL(ws_, kWdQsaX, g, s, fc_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
        s_cnt = 0;
    }
    __syncthreads();
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg > IDX_TOPB) {
        const unsigned* rb = reinterpret_cast<const unsigned*>(xc.recv[p.rank]) + (size_t)(s_s & (XSLOT - 1)) * p.ngpu * XROWS * IDX_TOPB;
        for (int i = threadIdx.x; i < p.ngpu * IDX_TOPB; i += blockDim.x) {
            const int g = i / IDX_TOPB, j = i % IDX_TOPB;
            keys[i] = g == p.rank ? loc[(size_t)t * IDX_TOPB + j] : __ldcg(rb + ((size_t)g * XROWS + t) * IDX_TOPB + j);
        }
        __syncthreads();
        const unsigned thr = radix_kth(keys, p.ngpu * IDX_TOPB, IDX_TOPB, hist);
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        // ordered compaction (ascending block index: the same list every run, no atomic order)
        __shared__ int wcnt[32];
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const float sv = i < nlb ? scores[(size_t)t * lbmax + i] : 0.f;
            const bool f = i < nlb && (skeys ? __float_as_uint(sv) : fkey(sv)) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = s_cnt;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            __syncthreads();
            if (threadIdx.x == 0) for (int w = 0; w < nw; w++) s_cnt += wcnt[w];
            __syncthreads();
        }
        if (threadIdx.x == 0) nsel[t] = min(s_cnt, lbmax);
    } else if (threadIdx.x == 0) {
        nsel[t] = -1;  // no selection: every visible key
    }
    __syncthreads();
    if (kp.ctl) {  // KV streaming: this row's keys resident (the selection just written by this block)
        const unsigned id = __ldcg(kp.ctl) + 1;
        int ns = nbg > IDX_TOPB ? min(s_cnt, lbmax) : -1, tb0, tb1;
        kv_need_range(p, pos, ns, tb0, tb1);
        if (ns < 0) ns = 0;
        kv_need_ents(kp, id, rbase ? (size_t)rbase[t] : 0, sel + (size_t)t * lbmax, ns, tb0, tb1, threadIdx.x >> 5, blockDim.x >> 5,
                     psel ? psel + (size_t)t * lbmax : nullptr);
        __syncthreads();
        if (threadIdx.x == 0) kv_need_done(kp, id, gridDim.x);
    }
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s_s;
            __threadfence();
        }
    }
}

// k_idx_select for decode rows on one rank without KV streaming, over segments of IDX_SEG blocks: grid
// (S, rows). Every block takes the threshold from the row's IDX_TOPB kept keys (loc), counts its segment's selected
// blocks, publishes the count (cnt[t][s] + 1, 0 = not yet), waits for the lower segments' counts (all blocks of the
// launch are resident: S x rows small), writes its indices at their place in the ascending list. The row's last block
// writes nsel and resets the counts; the launch's last block bumps the sequence as k_idx_select does. Same output.
__global__ void __launch_bounds__(512) k_idx_select_seg(const float* __restrict__ scores, const unsigned* __restrict__ loc,
                                                        const int* __restrict__ pos0, Plan p, int lbmax, int S,
                                                        const __grid_constant__ Xchg xc, int* __restrict__ sel,
                                                        int* __restrict__ nsel, unsigned* __restrict__ cnt,
                                                        unsigned* __restrict__ rowdone, const int* __restrict__ rpos = nullptr,
                                                        const unsigned* __restrict__ thr_in = nullptr) {
    __shared__ unsigned keys[IDX_TOPB];
    __shared__ unsigned hist[256];
    __shared__ int wcnt[16];
    __shared__ int s_n, s_base;
    __shared__ unsigned s_last;
    const int s = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int pos = rpos ? rpos[t] : *pos0 + t, nbg = (pos + 1) / IDX_R;
    const bool on = nbg > IDX_TOPB;
    const int nlb = on ? owned_upto(p, IDX_R * nbg - 1) / IDX_R : 0;
    const int sr = on ? max(1, min(S, (nlb + IDX_SEG - 1) / IDX_SEG)) : 1;
    if (s < sr && on) {
        unsigned thr;
        if (thr_in) thr = thr_in[t];  // TP ranks: the global threshold of k_idx_thr
        else {
        for (int i = threadIdx.x; i < IDX_TOPB; i += blockDim.x) keys[i] = loc[(size_t)t * IDX_TOPB + i];
        __syncthreads();
        thr = radix_kth(keys, IDX_TOPB, IDX_TOPB, hist);
        }
        const int lo = s * IDX_SEG, hi = min(nlb, lo + IDX_SEG);
        // pass 1: count
        int c = 0;
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) c += fkey(scores[(size_t)t * lbmax + i]) >= thr;
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0) wcnt[wid] = c;
        __syncthreads();
        if (threadIdx.x == 0) {
            int n = 0;
            for (int w = 0; w < nw; w++) n += wcnt[w];
            s_n = n;
            __threadfence();
            atomicExch(cnt + (size_t)t * S + s, (unsigned)n + 1u);
            int base = 0;  // the lower segments' counts (published by blocks of the same launch)
            for (int q = 0; q < s; q++) {
                unsigned v;
                while ((v = atomicAdd(cnt + (size_t)t * S + q, 0u)) == 0u) fc_wsleep(32);
                base += (int)v - 1;
            }
            s_base = base;
        }
        __syncthreads();
        // pass 2: ordered writes (as k_idx_select's compaction, from this segment's base)
        int run = s_base;
        for (int b0 = lo; b0 < hi; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const bool f = i < hi && fkey(scores[(size_t)t * lbmax + i]) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = run;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            int tot = 0;
            for (int w = 0; w < nw; w++) tot += wcnt[w];
            run += tot;
            __syncthreads();
        }
    }
    // row completion: the row's last block (of its sr) writes nsel and clears the counts
    if (threadIdx.x == 0) {
        __threadfence();
        if (s < sr) {
            s_last = atomicAdd(rowdone + t, 1u) == (unsigned)(sr - 1);
            if (s_last) {
                rowdone[t] = 0u;
                if (on) {
                    int tot = 0;
                    for (int q = 0; q < sr; q++) { tot += (int)atomicAdd(cnt + (size_t)t * S + q, 0u) - 1; cnt[(size_t)t * S + q] = 0u; }
                    nsel[t] = min(tot, lbmax);
                } else {
                    nsel[t] = -1;  // no selection: every visible key
                }
            }
        }
        const unsigned s0 = *xc.seq + 1;  // (one rank: no peer flags to wait for)
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s0;
            __threadfence();
        }
    }
}
// TP ranks, decode rows: the head of k_idx_select alone (wait for the peers' keys, the global threshold =
// IDX_TOPB-th largest of the ngpu x IDX_TOPB gathered keys) -> thr[t]; k_idx_select_seg(thr_in) then compacts the
// selected blocks over segments (k_idx_select did it in one block per row: 62 us per call at 504K). Same threshold,
// same ascending list. Does not bump the exchange (k_idx_select_seg does). One block per row, 1024 threads
__global__ void k_idx_thr(const unsigned* __restrict__ loc, const int* __restrict__ pos0, Plan p,
                          const __grid_constant__ Xchg xc, unsigned* __restrict__ thr) {
    __shared__ unsigned keys[kMaxTp * IDX_TOPB];
    __shared__ unsigned hist[256];
    __shared__ unsigned s_s;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { fc_wsleep(20); FC_WD_POLL(ws_, kWdQsaX, g, s, fc_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    if (nbg <= IDX_TOPB) return;
    const unsigned* rb = reinterpret_cast<const unsigned*>(xc.recv[p.rank]) + (size_t)(s_s & (XSLOT - 1)) * p.ngpu * XROWS * IDX_TOPB;
    for (int i = threadIdx.x; i < p.ngpu * IDX_TOPB; i += blockDim.x) {
        const int g = i / IDX_TOPB, j = i % IDX_TOPB;
        keys[i] = g == p.rank ? loc[(size_t)t * IDX_TOPB + j] : __ldcg(rb + ((size_t)g * XROWS + t) * IDX_TOPB + j);
    }
    __syncthreads();
    const unsigned th = radix_kth(keys, p.ngpu * IDX_TOPB, IDX_TOPB, hist);
    if (threadIdx.x == 0) thr[t] = th;
}
// one rank (every block of the context on this card): k_idx_local + k_idx_select in one kernel. The
// threshold of k_idx_select is the IDX_TOPB-th largest of the local top keys = the IDX_TOPB-th largest key of the row
// (radix over the scores, keys formed on the fly: no key array, no second radix), then the same ordered compaction of
// key >= threshold: the same sel / nsel (bit-identical), and the same exchange counter bump. One block per row, 1024
// threads. Not for KV streaming (kp) or several ranks.
__global__ void __launch_bounds__(1024) k_idx_sel1(const float* __restrict__ scores, const int* __restrict__ pos0, Plan p, int lbmax,
                                                   const __grid_constant__ Xchg xc, int* __restrict__ sel, int* __restrict__ nsel) {
    __shared__ unsigned hist[256];
    __shared__ int s_cnt;
    __shared__ int wcnt[32];
    const int t = blockIdx.x;
    if (threadIdx.x == 0) s_cnt = 0;
    const int pos = *pos0 + t, nbg = (pos + 1) / IDX_R;
    const float* sr = scores + (size_t)t * lbmax;
    if (nbg > IDX_TOPB) {
        const int nlb = owned_upto(p, IDX_R * nbg - 1) / IDX_R;
        unsigned thr = 0u;  // (<= IDX_TOPB blocks: the pads make the threshold 0, every block passes)
        if (nlb > IDX_TOPB) {
            unsigned prefix = 0u, mask = 0u, k = IDX_TOPB;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
                __syncthreads();
                for (int i = threadIdx.x; i < nlb; i += blockDim.x) {
                    const unsigned kk = fkey(sr[i]);
                    if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255u], 1u);
                }
                __syncthreads();
                __shared__ unsigned s_digit, s_rem;
                if (threadIdx.x < 32) radix_digit_w(hist, k, &s_digit, &s_rem);
                __syncthreads();
                prefix |= s_digit << shift;
                mask |= 255u << shift;
                k = s_rem;
                __syncthreads();
            }
            thr = prefix;
        }
        __syncthreads();
        const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
        for (int b0 = 0; b0 < nlb; b0 += blockDim.x) {
            const int i = b0 + threadIdx.x;
            const bool f = i < nlb && fkey(sr[i]) >= thr;
            const unsigned bal = __ballot_sync(0xffffffffu, f);
            if (lane == 0) wcnt[wid] = __popc(bal);
            __syncthreads();
            int base = s_cnt;
            for (int w = 0; w < wid; w++) base += wcnt[w];
            if (f) {
                const int j = base + __popc(bal & ((1u << lane) - 1u));
                if (j < lbmax) sel[(size_t)t * lbmax + j] = i;
            }
            __syncthreads();
            if (threadIdx.x == 0) for (int w = 0; w < nw; w++) s_cnt += wcnt[w];
            __syncthreads();
        }
        if (threadIdx.x == 0) nsel[t] = min(s_cnt, lbmax);
    } else if (threadIdx.x == 0) {
        nsel[t] = -1;
    }
    if (threadIdx.x == 0) {  // the exchange counter as k_idx_select (seq + 1 once per launch)
        const unsigned s = *xc.seq + 1;
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}

// QSA variant B: q is computed for the local heads only; every card sends its 8 heads' q rows ([MAXM][8][HD]) to
// both peers (receive buffer [2 slots][ngpu][MAXM][8][HD]); the attention waits for the peer's flag per block.
__global__ void k_qxsend(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * qper(p);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 4; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 4), r = idx % (qper(p) / 4);
        reinterpret_cast<float4*>(dst)[idx] = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + p.q0) * HD)[r];
    }
    xsend_done(xc, peer, s, p);
}
// fp16 exchange formats (prefill chunks, tensor-core attention only): q heads as fp16 * 1/16 ([t][8][HD] halves in the
// slot), partials as the normalized output in fp16 + (max, sum) fp32: a record of XP16 floats per (row, head)
constexpr int XP16 = HD / 2 + 4;  // 128 floats of halves, m, l, pad (16-byte aligned records)
__global__ void k_qxsend16(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    __half* dst = reinterpret_cast<__half*>(xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * qper(p));
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 8; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 8), r = idx % (qper(p) / 8);
        const float4* src = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + p.q0) * HD) + 2 * r;
        const float4 a = src[0], b = src[1];
        constexpr float k = 1.f / 16.f;
        reinterpret_cast<uint4*>(dst)[idx] = make_uint4(f2h2(a.x * k, a.y * k), f2h2(a.z * k, a.w * k), f2h2(b.x * k, b.y * k), f2h2(b.z * k, b.w * k));
    }
    xsend_done(xc, peer, s, p);
}
// SPEEDY_FC_QX_LOCAL: the q heads of owner `peer` (computed on this card into qb) in the fp16 format of k_qxsend16, into this
// card's own receive slot of that owner; the last block of an owner raises this card's own flag word for it
__global__ void k_qxlocal16(const float* __restrict__ qb, int m, const __grid_constant__ Xchg xc, Plan p) {
    const int owner = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1;
    __half* dst = reinterpret_cast<__half*>(xc.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p));
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qper(p) / 8; idx += gridDim.y * blockDim.x) {
        const int t = idx / (qper(p) / 8), r = idx % (qper(p) / 8);
        const float4* src = reinterpret_cast<const float4*>(qb + ((size_t)t * (NQ + 4) + qbeg(p, owner)) * HD) + 2 * r;
        const float4 a = src[0], b = src[1];
        constexpr float k = 1.f / 16.f;
        reinterpret_cast<uint4*>(dst)[idx] = make_uint4(f2h2(a.x * k, a.y * k), f2h2(a.z * k, a.w * k), f2h2(b.x * k, b.y * k), f2h2(b.z * k, b.w * k));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.scnt + owner, 1u) == gridDim.y - 1) {
            xc.scnt[owner] = 0u;
            __threadfence();
            fc_st_release_sys(xc.flags[p.rank] + owner, s);
        }
    }
}
// ahead: exchanges of this kind sent but not yet consumed here (pipelined QSA chunks, prefill-r3)
__global__ void k_xsend16(const float* __restrict__ part, int m, const __grid_constant__ Xchg xc, Plan p, int ahead = 0) {
    const int peer = blockIdx.x >= (unsigned)p.rank ? blockIdx.x + 1 : blockIdx.x;
    const unsigned s = *xc.seq + 1 + ahead;
    float* dst = xc.recv[peer] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + p.rank) * XROWS * xper(p);
    const int qpc = QPC(p), h0 = qbeg(p, peer);
    for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < m * qpc * 32; idx += gridDim.y * blockDim.x) {
        const int rec = idx >> 5, l8 = idx & 31, t = rec / qpc, hl = rec - t * qpc;
        const float* src = part + ((size_t)t * NQ + h0 + hl) * (HD + 2);
        const float L = src[HD + 1], inv = L > 0.f ? 1.f / L : 0.f;
        const float2* s2 = reinterpret_cast<const float2*>(src) + 4 * l8;  // records of HD + 2 floats: 8-byte aligned
        const float2 a0 = s2[0], a1 = s2[1], b0 = s2[2], b1 = s2[3];
        const float4 a = make_float4(a0.x, a0.y, a1.x, a1.y), b = make_float4(b0.x, b0.y, b1.x, b1.y);
        float* rd = dst + (size_t)rec * XP16;
        reinterpret_cast<uint4*>(rd)[l8] = make_uint4(f2h2(a.x * inv, a.y * inv), f2h2(a.z * inv, a.w * inv), f2h2(b.x * inv, b.y * inv), f2h2(b.z * inv, b.w * inv));
        if (l8 == 0) *reinterpret_cast<float2*>(rd + HD / 2) = make_float2(src[HD], L);
    }
    xsend_done(xc, peer, s, p);
}
// as k_qsa_comb2 with the peers' partials in the fp16 format
__global__ void k_qsa_comb16(const float* __restrict__ part, int m, const float* __restrict__ proj, int ld,
                             bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) {
    __shared__ unsigned s_s;
    __shared__ float xs[HD];
    if (threadIdx.x == 0) {
        const unsigned s = *xc.seq + 1;
        for (int g = 0; g < p.ngpu; g++)
            if (g != p.rank)
                for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(xc.flags[p.rank] + g) - s) < 0;) { fc_wsleep(20); FC_WD_POLL(ws_, kWdQsaX, g, s, fc_ld_acquire_sys(xc.flags[p.rank] + g)); }
        s_s = s;
    }
    __syncthreads();
    const unsigned s = s_s;
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const float* rb = xc.recv[p.rank] + (size_t)(s & (XSLOT - 1)) * p.ngpu * XROWS * xper(p);
    const float* own = part + ((size_t)t * NQ + h) * (HD + 2);
    float M = __ldcg(own + HD);
    for (int g = 0; g < p.ngpu; g++)
        if (g != p.rank) M = fmaxf(M, __ldcg(rb + ((size_t)g * XROWS * xper(p)) + ((size_t)t * QPC(p) + hl) * XP16 + HD / 2));
    float a = 0.f, L = 0.f;
    {
        const float mg = __ldcg(own + HD);
        if (mg != -INFINITY) {
            const float c = __expf(mg - M);
            a += c * __ldcg(own + d);
            L += c * __ldcg(own + HD + 1);
        }
    }
    for (int g = 0; g < p.ngpu; g++) {
        if (g == p.rank) continue;
        const float* rec = rb + ((size_t)g * XROWS * xper(p)) + ((size_t)t * QPC(p) + hl) * XP16;
        const float mg = __ldcg(rec + HD / 2);
        if (mg == -INFINITY) continue;
        const float w = __expf(mg - M) * __ldcg(rec + HD / 2 + 1);
        a += w * __half2float(reinterpret_cast<const __half*>(rec)[d]);
        L += w;
    }
    float v = a / L;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);  // (as k_qsa_comb2)
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = s;
            __threadfence();
        }
    }
}
constexpr int TA_SROW = HD + 8;  // halves of one key in the tiles of the prompt attention
__device__ __forceinline__ void ta_ldsm4(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ta_ldsm4t(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
// v2: block = 4 warps = 2 q heads of one kv head x 2 groups of 16 rows (32 rows), Q fragments in registers, K / V tiles
// of 32 owned rows widened once for both heads; the keys are split into gridDim.z ranges (more blocks for short
// prefill chunks), split z writes its partial to dst.o[z]; k_attn_merge combines the splits (z > 1).
struct AttnDst { float* o[8]; };
// 4 e4m3 bytes -> 4 fp16 values / 256 (exact, subnormals included): the e4m3 bits shifted into an fp16 word are the value
// times 2^-8 (exponent bias 7 vs 15); the 2^8 goes into the scales
__device__ __forceinline__ void f8x4_h(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t a = __byte_perm(w, 0, 0x4140), b = __byte_perm(w, 0, 0x4342);
    lo = ((a & 0x007F007Fu) << 7) | ((a & 0x00800080u) << 8);
    hi = ((b & 0x007F007Fu) << 7) | ((b & 0x00800080u) << 8);
}
constexpr int TB_KEYS = 32;
constexpr size_t TB_SMEM = (size_t)2 * TB_KEYS * TA_SROW * 2 + TB_KEYS * 4 + 2 * TB_KEYS * HD + 3 * TB_KEYS * 4;
// K4: 4-bit rows (kv4_mode): 128 nibble bytes + 8 fp16 group scales per (key, kv head) staged, widened to fp16
// (code - 7.5) s with one rounding (n4x8_h; the scales go into the values: key / value scales 1)
template <int RG, bool Q16 = false, bool K4 = false>  // 16-row groups per block (block = 2 heads x RG warps); Q16: peers' q in fp16
__global__ void __launch_bounds__(64 * RG) k_qsa_attn_tc2(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                      const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                      const float* __restrict__ vs, const int* __restrict__ pos0,
                                                      const __grid_constant__ AttnDst dst, Plan p, const __grid_constant__ Xchg xq, int m,
                                                      const int* __restrict__ kvb0 = nullptr, KvMap km = KvMap()) {
    extern __shared__ __align__(16) unsigned char ta_sm[];
    const size_t rb0 = kvb0 ? (size_t)*kvb0 : 0;
    if (kvb0 && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);  // slot region
    __half* Ks = reinterpret_cast<__half*>(ta_sm);
    __half* Vs = Ks + TB_KEYS * TA_SROW;
    float* kss = reinterpret_cast<float*>(Vs + TB_KEYS * TA_SROW);
    __shared__ unsigned s_s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * 2 + warp / RG, tb = blockIdx.y * 16 * RG, rg = warp % RG;
    const int kvh = (blockIdx.x * 2) / (NQ / NKV);
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        for (int hh = blockIdx.x * 2; hh < blockIdx.x * 2 + 2; hh++) {
            const int ow = qown(p, hh);
            if (ow != p.rank)
                for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { fc_wsleep(20); FC_WD_POLL(ws_, kWdQsaX, ow, s, fc_ld_acquire_sys(xq.flags[p.rank] + ow)); }
        }
        s_s = s;
    }
    __syncthreads();
    const int owner = qown(p, h);
    const int pos = *pos0;
    const int g = lane >> 2, t4 = lane & 3;
    const int r0 = rg * 16 + g, r1 = r0 + 8;  // rows of this lane within the block
    // Q fragments (fp16, * 1/16) of rows r0 / r1
    uint32_t qa[HD / 16][4];
    {
        auto qrow = [&](int t) -> const float* {
            if (tb + t >= m) return nullptr;
            const int tt = tb + t;
            return owner == p.rank ? qb + ((size_t)tt * (NQ + 4) + h) * HD
                                   : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + tt) * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        if (Q16 && owner != p.rank) {
            auto qrow16 = [&](int t) -> const __half* {
                if (tb + t >= m) return nullptr;
                return reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                       (size_t)(tb + t) * qper(p) + (h - qbeg(p, owner)) * HD;
            };
            const __half* h0 = qrow16(r0);
            const __half* h1 = qrow16(r1);
#pragma unroll
            for (int kk = 0; kk < HD / 16; kk++) {
                const int c = kk * 16 + 2 * t4;
                qa[kk][0] = h0 ? __ldcg(reinterpret_cast<const unsigned*>(h0 + c)) : 0u;
                qa[kk][1] = h1 ? __ldcg(reinterpret_cast<const unsigned*>(h1 + c)) : 0u;
                qa[kk][2] = h0 ? __ldcg(reinterpret_cast<const unsigned*>(h0 + c + 8)) : 0u;
                qa[kk][3] = h1 ? __ldcg(reinterpret_cast<const unsigned*>(h1 + c + 8)) : 0u;
            }
        } else {
        const float* q0 = qrow(r0);
        const float* q1 = qrow(r1);
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            float2 a = q0 ? __ldcg(reinterpret_cast<const float2*>(q0 + c)) : make_float2(0.f, 0.f);
            float2 b = q1 ? __ldcg(reinterpret_cast<const float2*>(q1 + c)) : make_float2(0.f, 0.f);
            float2 a8 = q0 ? __ldcg(reinterpret_cast<const float2*>(q0 + c + 8)) : make_float2(0.f, 0.f);
            float2 b8 = q1 ? __ldcg(reinterpret_cast<const float2*>(q1 + c + 8)) : make_float2(0.f, 0.f);
            qa[kk][0] = f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
            qa[kk][1] = f2h2(b.x * (1.f / 16.f), b.y * (1.f / 16.f));
            qa[kk][2] = f2h2(a8.x * (1.f / 16.f), a8.y * (1.f / 16.f));
            qa[kk][3] = f2h2(b8.x * (1.f / 16.f), b8.y * (1.f / 16.f));
        }
        }
    }
    const int kend = owned_upto(p, pos + min(tb + 16 * RG, m) - 1);
    const int nr0 = tb + r0 < m ? owned_upto(p, pos + tb + r0) : 0;
    const int nr1 = tb + r1 < m ? owned_upto(p, pos + tb + r1) : 0;
    const int wmax = __reduce_max_sync(0xffffffffu, max(nr0, nr1));
    const int ntile = (kend + TB_KEYS - 1) / TB_KEYS, S = gridDim.z, z = blockIdx.z;
    const int tile0 = z * ntile / S, tile1 = (z + 1) * ntile / S;
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    // raw fp8 tiles + scales staged by cp.async one tile ahead
    uint8_t* Kr = reinterpret_cast<uint8_t*>(kss + TB_KEYS);
    uint8_t* Vr = Kr + TB_KEYS * HD;
    float* ksr = reinterpret_cast<float*>(Vr + TB_KEYS * HD);
    float* vsr = ksr + TB_KEYS;
    float* vss = vsr + TB_KEYS;  // V scales * 256 of the current tile (applied to P)
    // K4 staging (inside the fp8 raw area): K nibbles [32][128], V nibbles [32][128], K scales [32][8], V scales [32][8]
    uint8_t* Kr4 = Kr;
    uint8_t* Vr4 = Kr + TB_KEYS * (HD / 2);
    unsigned short* Ks4 = reinterpret_cast<unsigned short*>(Vr4 + TB_KEYS * (HD / 2));
    unsigned short* Vs4 = Ks4 + TB_KEYS * 8;
    auto issue = [&](int tile) {
        const int k0 = tile * TB_KEYS;
        if constexpr (K4) {
            for (int c = threadIdx.x; c < TB_KEYS * 8; c += blockDim.x) {
                const int key = c >> 3, ch = c & 7, r = k0 + key;
                const bool ok = r < kend;
                const uint8_t *k8, *v8;
                const float *s0, *s1;
                kv_rowp<true>(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
                const unsigned sk = (unsigned)__cvta_generic_to_shared(Kr4 + key * (HD / 2) + ch * 16);
                const unsigned sv = (unsigned)__cvta_generic_to_shared(Vr4 + key * (HD / 2) + ch * 16);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk), "l"(k8 + ch * 16), "r"(ok ? 16 : 0));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sv), "l"(v8 + ch * 16), "r"(ok ? 16 : 0));
                if (ch == 0) {
                    const unsigned a = (unsigned)__cvta_generic_to_shared(Ks4 + key * 8);
                    const unsigned b = (unsigned)__cvta_generic_to_shared(Vs4 + key * 8);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(s0), "r"(ok ? 16 : 0));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(b), "l"(s1), "r"(ok ? 16 : 0));
                }
            }
            asm volatile("cp.async.commit_group;");
            return;
        }
        for (int c = threadIdx.x; c < TB_KEYS * (HD / 16); c += blockDim.x) {
            const int key = c / (HD / 16), ch = c % (HD / 16), r = k0 + key;
            const bool ok = r < kend;
            const uint8_t *k8, *v8;
            const float *s0, *s1;
            kv_rowp(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
            const unsigned sk = (unsigned)__cvta_generic_to_shared(Kr + key * HD + ch * 16);
            const unsigned sv = (unsigned)__cvta_generic_to_shared(Vr + key * HD + ch * 16);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk), "l"(k8 + ch * 16), "r"(ok ? 16 : 0));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sv), "l"(v8 + ch * 16), "r"(ok ? 16 : 0));
        }
        if (threadIdx.x < TB_KEYS) {
            const int r = k0 + threadIdx.x;
            const bool ok = r < kend;
            const uint8_t *k8, *v8;
            const float *s0, *s1;
            kv_rowp(km, kc, vc, ks, vs, rb0, ok ? r : 0, kvh, k8, v8, s0, s1);
            const unsigned a = (unsigned)__cvta_generic_to_shared(ksr + threadIdx.x);
            const unsigned b = (unsigned)__cvta_generic_to_shared(vsr + threadIdx.x);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(s0), "r"(ok ? 4 : 0));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(b), "l"(s1), "r"(ok ? 4 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    if (tile0 < tile1) issue(tile0);
    for (int tile = tile0; tile < tile1; tile++) {
        const int k0 = tile * TB_KEYS;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();  // staging complete; every warp is done with the previous fp16 tile
        if constexpr (K4) {
            for (int c = threadIdx.x; c < TB_KEYS * 8; c += blockDim.x) {  // (key, group of 32 dims)
                const int key = c >> 3, ch = c & 7;
                n4x32_st(*reinterpret_cast<const uint4*>(Kr4 + key * (HD / 2) + ch * 16), Ks4[key * 8 + ch], Ks + key * TA_SROW + ch * 32);
                n4x32_st(*reinterpret_cast<const uint4*>(Vr4 + key * (HD / 2) + ch * 16), Vs4[key * 8 + ch], Vs + key * TA_SROW + ch * 32);
            }
            if (threadIdx.x < TB_KEYS) { kss[threadIdx.x] = 1.f; vss[threadIdx.x] = 1.f; }
        } else {
        for (int c = threadIdx.x; c < TB_KEYS * (HD / 16); c += blockDim.x) {
            const int key = c / (HD / 16), ch = c % (HD / 16);
            const uint4 kw = *reinterpret_cast<const uint4*>(Kr + key * HD + ch * 16);
            const uint4 vw = *reinterpret_cast<const uint4*>(Vr + key * HD + ch * 16);
            uint32_t kh[8], vh[8];
            f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
            f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
            uint4* kd = reinterpret_cast<uint4*>(Ks + key * TA_SROW + ch * 16);
            uint4* vd = reinterpret_cast<uint4*>(Vs + key * TA_SROW + ch * 16);
            kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]);
            kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]);
            vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
        }
        if (threadIdx.x < TB_KEYS) { kss[threadIdx.x] = ksr[threadIdx.x] * 256.f; vss[threadIdx.x] = vsr[threadIdx.x] * 256.f; }
        }
        __syncthreads();  // fp16 tile ready, staging free
        if (tile + 1 < tile1) issue(tile + 1);
        if (wmax <= k0) continue;
        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
#pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t b[4];
                ta_ldsm4(b, Ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * TA_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
                mma16(s[2 * np], qa[kk], b[0], b[1]);
                mma16(s[2 * np + 1], qa[kk], b[2], b[3]);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = j * 8 + t4 * 2 + e, kg = k0 + key;
                const float sc = kss[key];
                s[j][e] = kg < nr0 ? s[j][e] * sc : -INFINITY;
                s[j][2 + e] = kg < nr1 ? s[j][2 + e] * sc : -INFINITY;
                mx0 = fmaxf(mx0, s[j][e]);
                mx1 = fmaxf(mx1, s[j][2 + e]);
            }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        const float c0 = nm0 == -INFINITY ? 1.f : __expf(m0 - nm0), c1 = nm1 == -INFINITY ? 1.f : __expf(m1 - nm1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                s[j][e] = nm0 == -INFINITY ? 0.f : __expf(s[j][e] - nm0);
                s[j][2 + e] = nm1 == -INFINITY ? 0.f : __expf(s[j][2 + e] - nm1);
                ls0 += s[j][e];
                ls1 += s[j][2 + e];
            }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < HD / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int j = 0; j < 4; j++) {  // P * V scale of its key (V is widened unscaled)
            const float va = vss[j * 8 + t4 * 2], vb = vss[j * 8 + t4 * 2 + 1];
            s[j][0] *= va; s[j][1] *= vb; s[j][2] *= va; s[j][3] *= vb;
        }
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
            uint32_t a[4];
            a[0] = f2h2(s[2 * s2][0], s[2 * s2][1]);
            a[1] = f2h2(s[2 * s2][2], s[2 * s2][3]);
            a[2] = f2h2(s[2 * s2 + 1][0], s[2 * s2 + 1][1]);
            a[3] = f2h2(s[2 * s2 + 1][2], s[2 * s2 + 1][3]);
#pragma unroll
            for (int dp = 0; dp < HD / 16; dp++) {
                uint32_t b[4];
                ta_ldsm4t(b, Vs + (s2 * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * TA_SROW + dp * 16 + (lane >> 4) * 8);
                mma16(o[2 * dp], a, b[0], b[1]);
                mma16(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    float* out = dst.o[z];
    if (tb + r0 < m) {
        float* ob = out + ((size_t)(tb + r0) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + t4 * 2) = make_float2(o[j][0], o[j][1]);
        if (t4 == 0) { ob[HD] = m0; ob[HD + 1] = l0; }
    }
    if (tb + r1 < m) {
        float* ob = out + ((size_t)(tb + r1) * NQ + h) * (HD + 2);
#pragma unroll
        for (int j = 0; j < HD / 8; j++) *reinterpret_cast<float2*>(ob + j * 8 + t4 * 2) = make_float2(o[j][2], o[j][3]);
        if (t4 == 0) { ob[HD] = m1; ob[HD + 1] = l1; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// fused partial send of k_attn_merge (2 ranks, decode): the blocks of the peer's heads also store their merged record's
// tagged words into the peer's slot (the words k_xsend_ll would store)
// fused partial send of k_attn_merge (the ranks of xll_ranks_ok): xd[g] = owner g's receive buffer
// (nullptr: this card / no send); heads split evenly, nh = QPC per owner
struct PllSend { float* xd[4] = {}; const unsigned* xseq = nullptr; size_t rank_off = 0, slot_floats = 0; unsigned slot_mask = 0; int nh = 0; };
// merge the key splits 1..S-1 into split 0 (dst.o[0]): grid (NQ, m), HD threads
__global__ void k_attn_merge(const __grid_constant__ AttnDst dst, int S, const PllSend ps = PllSend()) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const size_t off = ((size_t)t * NQ + h) * (HD + 2);
    float M = -INFINITY;
#pragma unroll
    for (int z = 0; z < 8; z++) if (z < S) M = fmaxf(M, dst.o[z][off + HD]);
    float a = 0.f, L = 0.f;
#pragma unroll
    for (int z = 0; z < 8; z++) {
        if (z >= S) break;
        const float mz = dst.o[z][off + HD];
        if (mz == -INFINITY) continue;
        const float c = __expf(mz - M);
        a += c * dst.o[z][off + d];
        L += c * dst.o[z][off + HD + 1];
    }
    __syncthreads();
    dst.o[0][off + d] = a;
    if (d == 0) { dst.o[0][off + HD] = M; dst.o[0][off + HD + 1] = L; }
    const int pow_ = ps.nh > 0 ? min(h / ps.nh, 3) : 0;  // the head's owner (even split)
    if (ps.xseq && ps.xd[pow_]) {  // (block-uniform)
        __shared__ float rec[HD + 4];
        rec[d] = a;
        if (d == 0) { rec[HD] = M; rec[HD + 1] = L; rec[HD + 2] = 0.f; rec[HD + 3] = 0.f; }
        __syncthreads();
        if (d < kPllHW) {
            const unsigned sq = *ps.xseq + 1;
            uint4* w = reinterpret_cast<uint4*>(ps.xd[pow_] + (size_t)(sq & ps.slot_mask) * ps.slot_floats + ps.rank_off) +
                       ((size_t)t * ps.nh + (h - pow_ * ps.nh)) * kPllHW + d;
            const uint4 v = make_uint4(__float_as_uint(rec[3 * d]), __float_as_uint(rec[3 * d + 1]),
                                       __float_as_uint(3 * d + 2 < HD + 2 ? rec[3 * d + 2] : 0.f), xll_tag(sq));
            asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(w), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    }
}
// one card: k_attn_merge + k_qsa_comb2 in one kernel (grid (NQ, m), HD threads). The merge's sums as
// k_attn_merge (same order); then the combine of the single (own) partial exactly as k_qsa_comb2 does it (c = exp(0)
// applied, the same division, rotation, gate and the exchange counters' bump): bit-identical outputs
__global__ void k_attn_mcomb1(const __grid_constant__ AttnDst dst, int S, int m, const float* __restrict__ proj, int ld,
                              bf16* __restrict__ out, int ldo, const __grid_constant__ Xchg xc, Plan p, int gate_off, bool rot = false) {
    __shared__ float xs[HD];
    const int hl = blockIdx.x, t = blockIdx.y, d = threadIdx.x, h = p.q0 + hl;
    const size_t off = ((size_t)t * NQ + h) * (HD + 2);
    float M = -INFINITY;
#pragma unroll
    for (int z = 0; z < 8; z++) if (z < S) M = fmaxf(M, dst.o[z][off + HD]);
    float a = 0.f, L = 0.f;
#pragma unroll
    for (int z = 0; z < 8; z++) {
        if (z >= S) break;
        const float mz = dst.o[z][off + HD];
        if (mz == -INFINITY) continue;
        const float c = __expf(mz - M);
        a += c * dst.o[z][off + d];
        L += c * dst.o[z][off + HD + 1];
    }
    // k_qsa_comb2 over the one partial (a, M, L)
    float a2 = 0.f, L2 = 0.f;
    if (M != -INFINITY) {
        const float c = __expf(M - M);
        a2 += c * a;
        L2 += c * L;
    }
    float v = a2 / L2;
    if (rot) v = kv4_fwht(v, d, xs) * kv4_sign(d);
    const float gate = proj[(size_t)t * ld + gate_off + hl * HD + d];
    out[(size_t)t * ldo + hl * HD + d] = __float2bfloat16(v * sigm(gate));
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xc.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xc.done = 0;
            *xc.seq = *xc.seq + 1;
            __threadfence();
        }
    }
}
// Decode / verify attention (m <= 32 rows): block = (kv head, row t, key split z) with 4 warps; the 12 q heads of the
// kv head are the 16-row MMA tile (rows 12..15 zero), so every K / V tile serves all 12 heads. Keys: all owned rows
// <= pos_t (sel == nullptr) or the row's selected blocks + its tail . Each warp walks its own
// 16-key tiles of the block's slice (fp8 -> fp16 in its smem), the 4 warps merge at the end; split z writes its
// partial to dst.o[z] (k_attn_merge combines the splits).
constexpr int QD_KEYS = 16, QD_SROW = HD + 8;
constexpr size_t QD_SMEM = (size_t)4 * 2 * QD_KEYS * QD_SROW * 2 + 4 * 2 * QD_KEYS * 4;
// KV1 (prefill rows, SPEEDY_FC_QD_KV1): one 16-key buffer per warp, K then V of the same tile in it, and the 4 warps merged
// one after another into one 16-row buffer: half the shared memory (2 blocks per SM instead of 1, the 255 registers
// still fit twice), the same tiles, the same order of every sum (bit-identical)
constexpr size_t QD_SMEM1 = (size_t)4 * QD_KEYS * QD_SROW * 2 + 4 * 2 * QD_KEYS * 4;
// KV1 merge buffer row stride: HD + 8 floats, so the 8 row groups of a warp's fragment start in different banks (stride HD
// put all 8 on one bank: 8-way conflicts in every merge access, )
constexpr int QD_MS = HD + 8;
static_assert((size_t)4 * QD_KEYS * QD_SROW * 2 >= (size_t)16 * QD_MS * 4, "KV1: the merge buffer reuses the K / V area");
// GATE (tools/mb/mb_qsa.cu only, timing, wrong outputs): 1 = a warp loads / widens every second of its tiles (the
// per-row conversion work of two rows sharing each tile), 2 = only its first tile (no load / widening cost at all),
// 3 = 2 + no softmax (scale, max, exp, rescale), 4 = 3 + one ldmatrix per phase (MMA issue only), 5 = 2 + P.V in
// fp16-accumulate MMA added to the fp32 o (lossy candidate, ), 6 = no tiles (the
// block's fixed cost: flag wait, q fragments, merge, output), 7 = 6 without the merge / output, 8 = 7 without the
// q-flag wait (launch, setup and the completion count only)
// (GATE != 0 compiles only where FC_MB_GATES is defined: tools/mb/mb_qsa.cu; the engine cannot instantiate a gate)
#ifndef FC_MB_GATES
#define FC_MB_GATES 0
#endif
// K4: 4-bit rows (kv4_mode): a lane's half row is 64 nibble bytes + 4 fp16 group scales, widened to fp16
// (code - 7.5) s with one rounding (n4x8_h; the key / value scales are 1)
template <bool KV1 = false, int GATE = 0, bool K4 = false>
__global__ void __launch_bounds__(128) k_qsa_dec(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                 const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                 const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                 Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                 int lbmax, const int* __restrict__ rpos = nullptr,
                                                 const int* __restrict__ rbase = nullptr, bool q16 = false,
                                                 KvMap km = KvMap(), const int* __restrict__ psel = nullptr, int mint = 0,
                                                 bool qll = false) {
    static_assert(GATE == 0 || FC_MB_GATES, "k_qsa_dec GATE variants are timing-only (tools/mb/mb_qsa.cu)");
    // qll (2 ranks, decode): the peer's q rows came as tagged words (k_qsa_prep: 6 fp16 + the exchange
    // number s); the block polls its row's words into shared memory instead of waiting on the flag
    __shared__ __align__(16) __half qls[(NQ / NKV) * HD];
    // q16: the peers' q rows arrived as fp16 (k_qxsend16: q / 16, the same values this kernel converts to)
    // mint > 0: the row uses Se = clamp(key tiles / mint, 1, S) of the S key splits (a short key list in 8 splits is
    // mostly per-block overhead: q loads, 16 KB of partials per block, the merge); blocks z >= Se only mark their
    // partial empty (M = -inf, which k_attn_merge skips). Se = S (long lists) gives the same work split as mint = 0.
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    const int kvh = blockIdx.x, t = blockIdx.y, z = blockIdx.z, S0 = gridDim.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int HPG0 = NQ / NKV;
    // the row's key list (batched rows: the row's own position and KV region)
    const int pos = rpos ? rpos[t] : *pos0 + t;
    const int ns = sel ? nsel[t] : -1;
    const int nrows_all = owned_upto(p, pos);
    const int rc = ns < 0 ? nrows_all : owned_upto(p, IDX_R * ((pos + 1) / IDX_R) - 1);
    const int nit = ns < 0 ? nrows_all : ns * IDX_R + (nrows_all - rc);
    const int ntile = (nit + QD_KEYS - 1) / QD_KEYS;
    // mint < 0 (chunks, M1): the keys are always cut into the S0 ranges of mint = 0 (chunk c = split c of
    // S0) and each of the Se = clamp(tiles / |mint|) blocks computes chunks [z S0 / Se, (z + 1) S0 / Se), one partial per
    // chunk: every partial (and so the merge) is bit-identical to mint = 0 whatever Se the launch size gave
    const bool chunk = mint < 0;
    const int mi = chunk ? -mint : mint;
    const int S = mi > 0 ? max(1, min(S0, ntile / mi)) : S0;
    if (z >= S) {  // unused split of a short key list: empty partial, then the completion count as every block
        if (threadIdx.x < HPG0 && !chunk) {
            float* out = dst.o[z] + ((size_t)t * NQ + kvh * HPG0 + threadIdx.x) * (HD + 2);
            out[HD] = -INFINITY;
            out[HD + 1] = 0.f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned s = *xq.seq + 1;
            __threadfence();
            if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
                *xq.done = 0;
                *xq.seq = s;
                __threadfence();
            }
        }
        return;
    }
    constexpr int NB = KV1 ? 1 : 2;  // K / V buffers per warp
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * NB * QD_KEYS * QD_SROW;
    __half* Vs = KV1 ? Ks : Ks + QD_KEYS * QD_SROW;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * NB * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
    constexpr int HPG = NQ / NKV;  // 12 q heads per kv head
    if (qll) {
        // per head of this kv group: its owner's tagged words (2 ranks: one owner = kv head kvh; more ranks:
        // a group's HPG heads can span two owners, own heads skipped); qls holds the group's heads in order
        const unsigned s = *xq.seq + 1;
        const int rw = QPC(p) * kQllHW;  // words per row of one owner's slot (as k_qsa_prep wrote them)
        {  // the other slot's tag words (rows 0..7, every peer), spread over the launch's blocks
            const int nb = gridDim.x * gridDim.y * gridDim.z, bi = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
            const int per = kXllRows * rw;
            for (int i = bi * blockDim.x + threadIdx.x; i < p.ngpu * per; i += nb * blockDim.x) {
                const int g = i / per;
                if (g == p.rank) continue;
                uint4* o = reinterpret_cast<uint4*>(xq.recv[p.rank] + ((size_t)((s + 1) & (XSLOT - 1)) * p.ngpu + g) * XROWS * qper(p));
                reinterpret_cast<unsigned*>(o + (i - g * per))[3] = 0u;
            }
        }
        __shared__ int s_qo[NQ / NKV][2];  // [review L4] per head of the group: owner, word offset in its row
        if (threadIdx.x < HPG) {
            const int h = kvh * HPG + threadIdx.x, ow = qown(p, h);
            s_qo[threadIdx.x][0] = ow;
            s_qo[threadIdx.x][1] = (h - qbeg(p, ow)) * kQllHW;
        }
        __syncthreads();
        for (int w = threadIdx.x; w < HPG * kQllHW; w += blockDim.x) {
            const int hh = w / kQllHW, wj = w % kQllHW, ow = s_qo[hh][0];
            if (ow == p.rank) continue;
            const uint4* src = reinterpret_cast<const uint4*>(xq.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + ow) * XROWS * qper(p)) +
                               (size_t)t * rw + s_qo[hh][1] + wj;
            uint4 v;
            unsigned ws_ = 0;
            do {
                asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
                FC_WD_POLL(ws_, kWdQsaX, ow, s, v.w);
            } while (v.w != xll_tag(s));
            const unsigned u[3] = {v.x, v.y, v.z};
#pragma unroll
            for (int k = 0; k < 3; k++)
                if (6 * wj + 2 * k < HD) *reinterpret_cast<unsigned*>(&qls[hh * HD + 6 * wj + 2 * k]) = u[k];
        }
        if (threadIdx.x == 0) s_s = s;
    } else
    if (threadIdx.x == 0) {
        const unsigned s = *xq.seq + 1;
        for (int ow = qown(p, kvh * HPG); ow < qown(p, kvh * HPG + HPG - 1); ow++)  // (the last owner: below)
            if (GATE != 8 && ow != p.rank) for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { fc_wsleep(20); FC_WD_POLL(ws_, kWdQsaX, ow, s, fc_ld_acquire_sys(xq.flags[p.rank] + ow)); }
        const int ow2 = qown(p, kvh * HPG + HPG - 1);
        if (GATE != 8 && ow2 != p.rank) for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(xq.flags[p.rank] + ow2) - s) < 0;) { fc_wsleep(20); FC_WD_POLL(ws_, kWdQsaX, ow2, s, fc_ld_acquire_sys(xq.flags[p.rank] + ow2)); }
        s_s = s;
    }
    __syncthreads();
    // Q fragments of heads kvh * 12 + g (rows g) and + g + 8 (rows g + 8 < 12)
    uint32_t qa[HD / 16][4];
    {
        auto qrow = [&](int h) -> const float* {
            const int owner = qown(p, h);
            return owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                   : xq.recv[p.rank] + (((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        auto qrow16 = [&](int h) -> const __half* {  // fp16 rows of a peer (nullptr: own head, fp32)
            const int owner = qown(p, h);
            if (qll) return owner == p.rank ? nullptr : qls + (h - kvh * HPG) * HD;  // (shared memory; group order)
            return owner == p.rank || !q16 ? nullptr
                 : reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s_s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                       (size_t)t * qper(p) + (h - qbeg(p, owner)) * HD;
        };
        const int h0 = kvh * HPG + g, h1 = kvh * HPG + g + 8;
        const float* q0 = qrow(h0);
        const float* q1 = g + 8 < HPG ? qrow(h1) : nullptr;
        const __half* q0h = qrow16(h0);
        const __half* q1h = g + 8 < HPG ? qrow16(h1) : nullptr;
        auto ld2 = [&](const float* f, const __half* hp, int c) -> uint32_t {
            if (hp) return qll ? *reinterpret_cast<const unsigned*>(hp + c) : __ldcg(reinterpret_cast<const unsigned*>(hp + c));
            if (!f) return 0u;
            const float2 a = __ldcg(reinterpret_cast<const float2*>(f + c));
            return f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
        };
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            qa[kk][0] = ld2(q0, q0h, c);
            qa[kk][1] = ld2(q1, q1h, c);
            qa[kk][2] = ld2(q0, q0h, c + 8);
            qa[kk][3] = ld2(q1, q1h, c + 8);
        }
    }
    const size_t rb0 = rbase ? (size_t)rbase[t] : 0;
    if (rbase && !km.pt) kv_region<K4>(rb0, kc, vc, ks, vs);
    auto key_row = [&](int it) { return ns < 0 ? it : (it < ns * IDX_R ? sel[(size_t)t * lbmax + it / IDX_R] * IDX_R + it % IDX_R : rc + it - ns * IDX_R); };
    const int cz0 = chunk ? z * S0 / S : z, cz1 = chunk ? (z + 1) * S0 / S : z + 1;
    for (int cz = cz0; cz < cz1; cz++) {
    if (cz > cz0) __syncthreads();  // the previous chunk's output reads of acc_s (the K / V area) are done
    const int SP = chunk ? S0 : S;
    const int tile0 = cz * ntile / SP, tile1 = GATE >= 6 ? tile0 : (cz + 1) * ntile / SP;  // (GATE 6: no tiles, the fixed cost)
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int tile = tile0 + warp; tile < tile1; tile += 4) {
        const int k0 = tile * QD_KEYS;
        const uint4* vrow = nullptr;  // (KV1: this lane's V half-row, loaded after Q.K)
        bool vok = false;
        uint2 vsc4 = make_uint2(0u, 0u);  // (K4, KV1: the V half-row's 4 group scales)
        const int wti = (tile - tile0 - warp) >> 2;  // (GATE: this warp's tile count)
        const bool gld = GATE == 0 || (GATE == 1 ? (wti & 1) == 0 : wti == 0);
        // 16 keys x 256 fp8 for K and V: lane owns key (lane >> 1), half (lane & 1) of the row = 128 bytes = 8 uint4
        if (gld) {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nit;
            const int r = ok ? key_row(it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            if (psel) {  // KV streaming, blocks resolved by the residency pass: entry it / 4 (selection, then the tail)
                constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
                const int bl = ok ? psel[(size_t)(sel ? t : 0) * lbmax + (it >> 2)] : 0;
                const size_t row = bl >= 0 ? (size_t)bl * 4 + (it & 3) : (size_t)(-bl - 1) * 4 + (it & 3);
                const uint8_t* kb_ = bl >= 0 ? kc : km.hk;
                const uint8_t* vb_ = bl >= 0 ? vc : km.hv;
                kr8 = kb_ + (row * NKV + kvh) * HB;
                vr8 = vb_ + (row * NKV + kvh) * HB;
                ksr = (bl >= 0 ? ks : km.hks) + (row * NKV + kvh) * SF;
                vsr = (bl >= 0 ? vs : km.hvs) + (row * NKV + kvh) * SF;
            } else
            kv_rowp<K4>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            if constexpr (K4) {  // half row hf: dims 128 hf .. + 127 = groups 4 hf .. 4 hf + 3 (16 nibble bytes each)
                const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 64);
                const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 64);
                const uint2 ksc = ok ? __ldg(reinterpret_cast<const uint2*>(ksr) + hf) : make_uint2(0u, 0u);
                vsc4 = ok ? __ldg(reinterpret_cast<const uint2*>(vsr) + hf) : make_uint2(0u, 0u);
                vrow = vp;
                vok = ok;
                if (KV1 && ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const unsigned short sk = (unsigned short)(((c & 2) ? ksc.y : ksc.x) >> (16 * (c & 1)));
                    n4x32_st(ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0), sk, Ks + key * QD_SROW + hf * 128 + c * 32);
                    if (!KV1) {
                        const unsigned short sv = (unsigned short)(((c & 2) ? vsc4.y : vsc4.x) >> (16 * (c & 1)));
                        n4x32_st(ok ? __ldg(vp + c) : make_uint4(0, 0, 0, 0), sv, Vs + key * QD_SROW + hf * 128 + c * 32);
                    }
                }
                if (hf == 0) {
                    kss[key] = ok ? 1.f : 0.f;
                    vss[key] = ok ? 1.f : 0.f;
                }
            } else {
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (KV1 && ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));  // V half-row (one 128 B line) during Q.K (review L2)
#pragma unroll
            for (int c = 0; c < 8; c++) {
                if (KV1) {  // K only now; V into the same buffer after Q.K
                    const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                    uint32_t kh[8];
                    f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                    uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                    kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
                    continue;
                }
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0), vw = ok ? __ldg(vp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8], vh[8];
                f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * 256.f : 0.f;
                vss[key] = ok ? *vsr * 256.f : 0.f;
            }
            }  // (fp8)
        }
        __syncwarp();
        float sc[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        uint32_t bq[4];
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t* b = bq;
            if (GATE != 4 || kk == 0) ta_ldsm4(b, Ks + ((lane & 7) + ((lane >> 4) << 3)) * QD_SROW + kk * 16 + ((lane >> 3) & 1) * 8);
            mma16(sc[0], qa[kk], b[0], b[1]);
            mma16(sc[1], qa[kk], b[2], b[3]);
        }
        float c0 = 1.f, c1 = 1.f;
        if constexpr (GATE < 3 || GATE == 5) {
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int key = j * 8 + t4 * 2 + e;
                const bool ok = k0 + key < nit;
                const float kf = kss[key];
                sc[j][e] = ok ? sc[j][e] * kf : -INFINITY;
                sc[j][2 + e] = ok ? sc[j][2 + e] * kf : -INFINITY;
                mx0 = fmaxf(mx0, sc[j][e]);
                mx1 = fmaxf(mx1, sc[j][2 + e]);
            }
#pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        const float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        c0 = nm0 == -INFINITY ? 1.f : __expf(m0 - nm0);
        c1 = nm1 == -INFINITY ? 1.f : __expf(m1 - nm1);
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                sc[j][e] = nm0 == -INFINITY ? 0.f : __expf(sc[j][e] - nm0);
                sc[j][2 + e] = nm1 == -INFINITY ? 0.f : __expf(sc[j][2 + e] - nm1);
                ls0 += sc[j][e];
                ls1 += sc[j][2 + e];
            }
        l0 = l0 * c0 + ls0;
        l1 = l1 * c1 + ls1;
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int j = 0; j < HD / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float va = vss[j * 8 + t4 * 2], vb = vss[j * 8 + t4 * 2 + 1];
            sc[j][0] *= va; sc[j][1] *= vb; sc[j][2] *= va; sc[j][3] *= vb;
        }
        }  // (GATE 3 / 4: no softmax)
        if (KV1 && gld && K4) {  // (4-bit) V of the tile into the K buffer
            __syncwarp();
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const unsigned short sv = (unsigned short)(((c & 2) ? vsc4.y : vsc4.x) >> (16 * (c & 1)));
                n4x32_st(vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0), sv, Vs + key * QD_SROW + hf * 128 + c * 32);
            }
            __syncwarp();
        } else if (KV1 && gld) {  // V of the tile into the K buffer (every lane's Q.K fragments were read: ldmatrix before mma)
            __syncwarp();
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
            __syncwarp();
        }
        uint32_t a[4];
        a[0] = f2h2(sc[0][0], sc[0][1]);
        a[1] = f2h2(sc[0][2], sc[0][3]);
        a[2] = f2h2(sc[1][0], sc[1][1]);
        a[3] = f2h2(sc[1][2], sc[1][3]);
        uint32_t bv[4];
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t* b = bv;
            if (GATE != 4 || dp == 0) ta_ldsm4t(b, Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + dp * 16 + (lane >> 4) * 8);
            if constexpr (GATE == 5) {  // (spill-free form: the o *= c rescale above stays, only the MMA is swapped)
                uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
                xh_mma(h0, a, b[0], b[1]);
                xh_mma(h1, a, b[2], b[3]);
                const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
                const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
                const float2 e2 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
                const float2 e3 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
                o[2 * dp][0] += e0.x; o[2 * dp][1] += e0.y; o[2 * dp][2] += e1.x; o[2 * dp][3] += e1.y;
                o[2 * dp + 1][0] += e2.x; o[2 * dp + 1][1] += e2.y; o[2 * dp + 1][2] += e3.x; o[2 * dp + 1][3] += e3.y;
            } else {
                mma16(o[2 * dp], a, b[0], b[1]);
                mma16(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if constexpr (GATE < 7) {
    // merge the 4 warps: rows g (head g) and g + 8 (head g + 8 < 12)
    if (t4 == 0) { wm[warp][g] = m0; wm[warp][g + 8] = m1; wl[warp][g] = l0; wl[warp][g + 8] = l1; }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; w++) { M0 = fmaxf(M0, wm[w][g]); M1 = fmaxf(M1, wm[w][g + 8]); }
    const float f0 = m0 == -INFINITY ? 0.f : __expf(m0 - M0), f1 = m1 == -INFINITY ? 0.f : __expf(m1 - M1);
    float L0 = 0.f, L1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        L0 += wm[w][g] == -INFINITY ? 0.f : __expf(wm[w][g] - M0) * wl[w][g];
        L1 += wm[w][g + 8] == -INFINITY ? 0.f : __expf(wm[w][g + 8] - M1) * wl[w][g + 8];
    }
    // sum the warps' scaled accumulators through shared memory (reuses the K / V area: [4 warps][16 rows][HD])
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);
    if (KV1) {  // one 16-row buffer: warp 0 writes, warps 1..3 add in turn (((a0 + a1) + a2) + a3, as the 4-buffer sum)
        for (int w = 0; w < 4; w++) {
            if (warp == w) {
#pragma unroll
                for (int j = 0; j < HD / 8; j++) {
                    const int c = j * 8 + t4 * 2;
                    float2* r0 = reinterpret_cast<float2*>(acc_s + (size_t)g * QD_MS + c);
                    float2* r1 = reinterpret_cast<float2*>(acc_s + (size_t)(g + 8) * QD_MS + c);
                    // (explicit rounding: the 4-buffer path rounds o * f on its store, then adds; no FMA contraction here)
                    float2 a0 = make_float2(__fmul_rn(o[j][0], f0), __fmul_rn(o[j][1], f0));
                    float2 a1 = make_float2(__fmul_rn(o[j][2], f1), __fmul_rn(o[j][3], f1));
                    if (w != 0) {
                        const float2 p0 = *r0, p1 = *r1;
                        a0 = make_float2(__fadd_rn(p0.x, a0.x), __fadd_rn(p0.y, a0.y));
                        a1 = make_float2(__fadd_rn(p1.x, a1.x), __fadd_rn(p1.y, a1.y));
                    }
                    *r0 = a0;
                    *r1 = a1;
                }
            }
            __syncthreads();
        }
    } else {
#pragma unroll
    for (int j = 0; j < HD / 8; j++) {
        const int c = j * 8 + t4 * 2;
        acc_s[((size_t)warp * 16 + g) * HD + c] = o[j][0] * f0;
        acc_s[((size_t)warp * 16 + g) * HD + c + 1] = o[j][1] * f0;
        acc_s[((size_t)warp * 16 + g + 8) * HD + c] = o[j][2] * f1;
        acc_s[((size_t)warp * 16 + g + 8) * HD + c + 1] = o[j][3] * f1;
    }
    __syncthreads();
    }
    float* out = dst.o[cz];
    for (int idx = threadIdx.x; idx < HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD;
        const float v = KV1 ? acc_s[(size_t)row * QD_MS + d]
                            : acc_s[(size_t)row * HD + d] + acc_s[((size_t)16 + row) * HD + d] + acc_s[((size_t)32 + row) * HD + d] +
                                  acc_s[((size_t)48 + row) * HD + d];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + d] = v;
    }
    if (threadIdx.x < HPG) {
        const int row = threadIdx.x;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD] = M;
        out[((size_t)t * NQ + kvh * HPG + row) * (HD + 2) + HD + 1] = L;
    }
    (void)L0; (void)L1;
    }  // (GATE 7 / 8: no merge / output)
    }  // chunks
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
}
// TP ranks: the q rows of kv head kvh's 8 heads may belong to a peer (the q exchange, as k_qsa_dec):
// thread 0 waits for every owner's flag of exchange s; rp_qrow / rp_qrow16 address a head's row (own: qb fp32; peer: the
// receive slot, fp32 or fp16 = q / 16 as k_qxsend16 sent it). One rank: own rows only (the flag loop is empty).
__device__ __forceinline__ void rp_qwait(const Plan& p, const Xchg& xq, int kvh, unsigned s) {
    constexpr int HPG = NQ / NKV;
    for (int h = kvh * HPG; h < kvh * HPG + HPG; h++) {
        const int ow = qown(p, h);
        if (ow == p.rank || (h > kvh * HPG && qown(p, h - 1) == ow)) continue;
        for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(xq.flags[p.rank] + ow) - s) < 0;) { __nanosleep(20); FC_WD_POLL(ws_, kWdQsaX, ow, s, fc_ld_acquire_sys(xq.flags[p.rank] + ow)); }
    }
}
// Q^T fragments of row t, head kvh * 8 + g (dims kk * 16 + 2 t4 (+1) and + 8): bit-identical to the own-row load for
// fp32 rows; peer fp16 rows hold the same q / 16 values k_qsa_dec reads
__device__ __forceinline__ void rp_qfrag(uint32_t (*qf)[2], const float* qb, const Plan& p, const Xchg& xq, bool q16, unsigned s,
                                         int t, int h, int t4) {
    const int owner = qown(p, h);
    if (owner != p.rank && q16) {
        const __half* hp = reinterpret_cast<const __half*>(xq.recv[p.rank] + ((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS * qper(p)) +
                           (size_t)t * qper(p) + (h - qbeg(p, owner)) * HD;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            const int c = kk * 16 + 2 * t4;
            qf[kk][0] = __ldcg(reinterpret_cast<const unsigned*>(hp + c));
            qf[kk][1] = __ldcg(reinterpret_cast<const unsigned*>(hp + c + 8));
        }
        return;
    }
    const float* q0 = owner == p.rank ? qb + ((size_t)t * (NQ + 4) + h) * HD
                                      : xq.recv[p.rank] + (((size_t)(s & (XSLOT - 1)) * p.ngpu + owner) * XROWS + t) * qper(p) + (h - qbeg(p, owner)) * HD;
#pragma unroll
    for (int kk = 0; kk < HD / 16; kk++) {
        const int c = kk * 16 + 2 * t4;
        const float2 a = __ldcg(reinterpret_cast<const float2*>(q0 + c));
        const float2 b = __ldcg(reinterpret_cast<const float2*>(q0 + c + 8));
        qf[kk][0] = f2h2(a.x * (1.f / 16.f), a.y * (1.f / 16.f));
        qf[kk][1] = f2h2(b.x * (1.f / 16.f), b.y * (1.f / 16.f));
    }
}
// Prompt rows with a block list, 8-bit keys and values: the products transposed. 8 query heads share a pair of key / value
// heads and fill half of each 16-row tile; with the keys as rows and the heads as columns (m16n8k16) every tile is full, so
// half the products and half the registers for the sums.
// prefill rows in pairs (t0 = 2 blockIdx.y, t1 = t0 + 1) over their selected blocks split in three key
// streams: blocks both rows selected (one K / V load, both rows' MMAs), blocks only row 0 / only row 1 selected (one
// row's MMAs), each row's tail rows (< IDX_R keys) in its own stream. The loads per row drop to (union / 2) of a row's
// keys (unions of 2 rows: x1.37 at 12K, x1.50 at 86K) and the MMAs stay at one row's keys. The keys of a row come in
// the order of the streams, so its sums round differently from k_qsa_dec's. A row whose list does not fit RP_CAP (score
// ties) runs its blocks in its own stream from global memory (no sharing). grid (NKV, ceil(m / 2)), 128 threads, QD_SMEM1.
constexpr int RP_CAP = 640;
struct RpRow {
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
    float o[HD / 16][4];
};
__device__ __forceinline__ void rp_tile(RpRow& R, float sc[4], const float* kss, const float* vss, int k0, int nk, int g, int t4,
                                        __half (*ps)[8 + 2]) {
    // sc: S^T of 16 keys (rows g / g + 8) x heads 2 t4 (+1); keys k0 + key valid while < nk
    const bool okg = k0 + g < nk, okg8 = k0 + g + 8 < nk;
    {
        const float kg = kss[g], kg8 = kss[g + 8];
        sc[0] = okg ? sc[0] * kg : -INFINITY;
        sc[1] = okg ? sc[1] * kg : -INFINITY;
        sc[2] = okg8 ? sc[2] * kg8 : -INFINITY;
        sc[3] = okg8 ? sc[3] * kg8 : -INFINITY;
    }
    float mxa = fmaxf(sc[0], sc[2]), mxb = fmaxf(sc[1], sc[3]);
#pragma unroll
    for (int x = 4; x <= 16; x <<= 1) {
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
    }
    const float nma = fmaxf(R.ma, mxa), nmb = fmaxf(R.mb, mxb);
    const float ca = nma == -INFINITY ? 1.f : __expf(R.ma - nma);
    const float cb = nmb == -INFINITY ? 1.f : __expf(R.mb - nmb);
    sc[0] = nma == -INFINITY ? 0.f : __expf(sc[0] - nma);
    sc[1] = nmb == -INFINITY ? 0.f : __expf(sc[1] - nmb);
    sc[2] = nma == -INFINITY ? 0.f : __expf(sc[2] - nma);
    sc[3] = nmb == -INFINITY ? 0.f : __expf(sc[3] - nmb);
    {
        const float n0 = __shfl_down_sync(0xffffffffu, sc[0], 4), n1 = __shfl_down_sync(0xffffffffu, sc[1], 4);
        const float n2 = __shfl_down_sync(0xffffffffu, sc[2], 4), n3 = __shfl_down_sync(0xffffffffu, sc[3], 4);
        float lsa = 0.f, lsb = 0.f;
        lsa += sc[0]; lsa += n0; lsa += sc[2]; lsa += n2;
        lsb += sc[1]; lsb += n1; lsb += sc[3]; lsb += n3;
        R.la = R.la * ca + lsa;
        R.lb = R.lb * cb + lsb;
    }
    R.ma = nma;
    R.mb = nmb;
#pragma unroll
    for (int j = 0; j < HD / 16; j++) { R.o[j][0] *= ca; R.o[j][1] *= cb; R.o[j][2] *= ca; R.o[j][3] *= cb; }
    const float vg = vss[g], vg8 = vss[g + 8];
    ps[g][2 * t4] = __float2half_rn(sc[0] * vg);
    ps[g][2 * t4 + 1] = __float2half_rn(sc[1] * vg);
    ps[g + 8][2 * t4] = __float2half_rn(sc[2] * vg8);
    ps[g + 8][2 * t4 + 1] = __float2half_rn(sc[3] * vg8);
}
__global__ void __launch_bounds__(128, 2) k_qsa_rowp(const float* __restrict__ qb, const uint8_t* __restrict__ kc,
                                                     const uint8_t* __restrict__ vc, const float* __restrict__ ks,
                                                     const float* __restrict__ vs, const int* __restrict__ pos0, const __grid_constant__ AttnDst dst,
                                                     Plan p, const __grid_constant__ Xchg xq, const int* __restrict__ sel, const int* __restrict__ nsel,
                                                     int lbmax, int m, const int* __restrict__ rbase, KvMap km, bool q16 = false) {
    constexpr int HPG = 8;  // what the tiles are cut for; a model with another ratio never launches it (attention_choice.hpp)
    extern __shared__ __align__(16) unsigned char qd_sm[];
    __shared__ unsigned s_s;
    __shared__ float wm[4][16], wl[4][16];
    __shared__ __align__(16) __half ps[4][2][16][8 + 2];
    __shared__ int lst[3][RP_CAP];  // block ids: both, only row 0, only row 1
    __shared__ int s_n[3], s_wc[4], s_full;
    const int kvh = blockIdx.x, t0 = 2 * blockIdx.y;
    const bool two = t0 + 1 < m;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    int pos[2], ns[2], nb[2], rc[2], tl[2];
    for (int r = 0; r < 2; r++) {
        const int t = two || r == 0 ? t0 + r : t0;
        pos[r] = *pos0 + t;
        const int nbg = (pos[r] + 1) / IDX_R;
        ns[r] = sel ? nsel[t] : -1;
        rc[r] = owned_upto(p, IDX_R * nbg - 1);
        nb[r] = ns[r] < 0 ? rc[r] / IDX_R : ns[r];  // no selection: every complete block
        tl[r] = owned_upto(p, pos[r]) - rc[r];
    }
    if (!two) { nb[1] = 0; tl[1] = 0; }
    auto blk = [&](int r, int i) { return ns[r] < 0 ? i : sel[(size_t)(t0 + r) * lbmax + i]; };
    const bool fit = nb[0] <= RP_CAP && nb[1] <= RP_CAP;
    if (threadIdx.x == 0) {
        s_s = *xq.seq + 1;
        s_n[0] = s_n[1] = s_n[2] = 0;
        if (p.ngpu > 1) rp_qwait(p, xq, kvh, s_s);
    }
    __syncthreads();
    if (fit) {  // categories, ascending block order (ordered ballot compaction)
        for (int r = 0; r < 2; r++) {
            const int o = 1 - r;
            for (int i0 = 0; i0 < nb[r]; i0 += 128) {
                const int i = i0 + threadIdx.x;
                bool in_o = false;
                int b = 0;
                if (i < nb[r]) {
                    b = blk(r, i);
                    int lo = 0, hi = nb[o];
                    while (lo < hi) { const int mid = (lo + hi) >> 1; if (blk(o, mid) < b) lo = mid + 1; else hi = mid; }
                    in_o = lo < nb[o] && blk(o, lo) == b;
                }
                // row 0 writes "both" (in_o) and "only 0"; row 1 writes only "only 1"
                for (int c = 0; c < 2; c++) {
                    const bool f = i < nb[r] && (r == 0 ? (c == 0 ? in_o : !in_o) : (c == 1 && !in_o));
                    const int cat = r == 0 ? c : 2;
                    if (r == 1 && c == 0) continue;
                    const unsigned bal = __ballot_sync(0xffffffffu, f);
                    if (lane == 0) s_wc[warp] = __popc(bal);
                    __syncthreads();
                    int base = s_n[cat];
                    for (int w = 0; w < warp; w++) base += s_wc[w];
                    if (f) lst[cat][base + __popc(bal & ((1u << lane) - 1u))] = b;
                    __syncthreads();
                    if (threadIdx.x == 0) s_n[cat] += s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
                    __syncthreads();
                }
            }
        }
    }
    // key streams: 0 both, 1 only row 0 (+ its tail), 2 only row 1 (+ its tail)
    const int nbo = fit ? s_n[0] : 0;
    const int nk[3] = {nbo * IDX_R, (fit ? s_n[1] : nb[0]) * IDX_R + tl[0], (fit ? s_n[2] : nb[1]) * IDX_R + tl[1]};
    const int nbs[3] = {nbo, fit ? s_n[1] : nb[0], fit ? s_n[2] : nb[1]};
    auto key_pos = [&](int st, int it) {
        if (it < nbs[st] * IDX_R) {
            const int i = it / IDX_R;
            const int b = fit ? lst[st][i] : blk(st - 1, i);
            return b * IDX_R + it % IDX_R;
        }
        return rc[st - 1] + it - nbs[st] * IDX_R;
    };
    __half* Ks = reinterpret_cast<__half*>(qd_sm) + (size_t)warp * QD_KEYS * QD_SROW;
    __half* Vs = Ks;
    float* kss = reinterpret_cast<float*>(reinterpret_cast<__half*>(qd_sm) + (size_t)4 * QD_KEYS * QD_SROW) + warp * 2 * QD_KEYS;
    float* vss = kss + QD_KEYS;
    uint32_t qf[2][HD / 16][2];
#pragma unroll
    for (int r = 0; r < 2; r++) rp_qfrag(qf[r], qb, p, xq, q16, s_s, t0 + (two ? r : 0), kvh * HPG + g, t4);
    const size_t rb0 = rbase ? (size_t)rbase[t0] : 0;
    if (rbase && !km.pt) kv_region<false>(rb0, kc, vc, ks, vs);
    RpRow st[2];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int j = 0; j < HD / 16; j++) st[r].o[j][0] = st[r].o[j][1] = st[r].o[j][2] = st[r].o[j][3] = 0.f;
    const int nt0 = (nk[0] + QD_KEYS - 1) / QD_KEYS, nt1 = (nk[1] + QD_KEYS - 1) / QD_KEYS, nt2 = (nk[2] + QD_KEYS - 1) / QD_KEYS;
    for (int T = warp; T < nt0 + nt1 + nt2; T += 4) {
        const int sm = T < nt0 ? 0 : T < nt0 + nt1 ? 1 : 2;
        const int k0 = (T - (sm == 0 ? 0 : sm == 1 ? nt0 : nt0 + nt1)) * QD_KEYS;
        const int nks = nk[sm];
        const uint4* vrow = nullptr;
        bool vok = false;
        {
            const int key = lane >> 1, hf = lane & 1, it = k0 + key;
            const bool ok = it < nks;
            const int r = ok ? key_pos(sm, it) : 0;
            const uint8_t *kr8, *vr8;
            const float *ksr, *vsr;
            kv_rowp<false>(km, kc, vc, ks, vs, rb0, r, kvh, kr8, vr8, ksr, vsr);
            const uint4* kp = reinterpret_cast<const uint4*>(kr8 + hf * 128);
            const uint4* vp = reinterpret_cast<const uint4*>(vr8 + hf * 128);
            vrow = vp;
            vok = ok;
            if (ok) asm volatile("prefetch.global.L2 [%0];" ::"l"(vp));
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 kw = ok ? __ldg(kp + c) : make_uint4(0, 0, 0, 0);
                uint32_t kh[8];
                f8x4_h(kw.x, kh[0], kh[1]); f8x4_h(kw.y, kh[2], kh[3]); f8x4_h(kw.z, kh[4], kh[5]); f8x4_h(kw.w, kh[6], kh[7]);
                uint4* kd = reinterpret_cast<uint4*>(Ks + key * QD_SROW + hf * 128 + c * 16);
                kd[0] = make_uint4(kh[0], kh[1], kh[2], kh[3]); kd[1] = make_uint4(kh[4], kh[5], kh[6], kh[7]);
            }
            if (hf == 0) {
                kss[key] = ok ? *ksr * 256.f : 0.f;
                vss[key] = ok ? *vsr * 256.f : 0.f;
            }
        }
        __syncwarp();
        const bool r0 = sm != 2, r1 = sm != 1;  // rows that use this tile
        float sc0[4] = {0.f, 0.f, 0.f, 0.f}, sc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            uint32_t a[4];
            ta_ldsm4(a, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * QD_SROW + kk * 16 + (lane >> 4) * 8);
            if (r0) mma16(sc0, a, qf[0][kk][0], qf[0][kk][1]);
            if (r1) mma16(sc1, a, qf[1][kk][0], qf[1][kk][1]);
        }
        if (r0) rp_tile(st[0], sc0, kss, vss, k0, nks, g, t4, ps[warp][0]);
        if (r1) rp_tile(st[1], sc1, kss, vss, k0, nks, g, t4, ps[warp][1]);
        __syncwarp();
        {  // V of the tile into the K buffer
            const int key = lane >> 1, hf = lane & 1;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint4 vw = vok ? __ldg(vrow + c) : make_uint4(0, 0, 0, 0);
                uint32_t vh[8];
                f8x4_h(vw.x, vh[0], vh[1]); f8x4_h(vw.y, vh[2], vh[3]); f8x4_h(vw.z, vh[4], vh[5]); f8x4_h(vw.w, vh[6], vh[7]);
                uint4* vd = reinterpret_cast<uint4*>(Vs + key * QD_SROW + hf * 128 + c * 16);
                vd[0] = make_uint4(vh[0], vh[1], vh[2], vh[3]); vd[1] = make_uint4(vh[4], vh[5], vh[6], vh[7]);
            }
        }
        __syncwarp();
        uint32_t pb[2][2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const __half2 x0 = __halves2half2(ps[warp][r][2 * t4][g], ps[warp][r][2 * t4 + 1][g]);
            const __half2 x1 = __halves2half2(ps[warp][r][2 * t4 + 8][g], ps[warp][r][2 * t4 + 9][g]);
            pb[r][0] = *reinterpret_cast<const uint32_t*>(&x0);
            pb[r][1] = *reinterpret_cast<const uint32_t*>(&x1);
        }
#pragma unroll
        for (int dp = 0; dp < HD / 16; dp++) {
            uint32_t a[4];
            ta_ldsm4t(a, Vs + ((lane & 7) + (lane >> 4) * 8) * QD_SROW + dp * 16 + ((lane >> 3) & 1) * 8);
            if (r0) mma16(st[0].o[dp], a, pb[0][0], pb[0][1]);
            if (r1) mma16(st[1].o[dp], a, pb[1][0], pb[1][1]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, 8);
        st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, 8);
        st[r].la += __shfl_xor_sync(0xffffffffu, st[r].la, 16);
        st[r].lb += __shfl_xor_sync(0xffffffffu, st[r].lb, 16);
        if (g == 0) {
            wm[warp][8 * r + 2 * t4] = st[r].ma; wm[warp][8 * r + 2 * t4 + 1] = st[r].mb;
            wl[warp][8 * r + 2 * t4] = st[r].la; wl[warp][8 * r + 2 * t4 + 1] = st[r].lb;
        }
    }
    __syncthreads();
    float* acc_s = reinterpret_cast<float*>(qd_sm);  // [row * 8 + head][QD_MS]
    float fa[2], fb[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        float Ma = -INFINITY, Mb = -INFINITY;
        for (int w = 0; w < 4; w++) { Ma = fmaxf(Ma, wm[w][8 * r + 2 * t4]); Mb = fmaxf(Mb, wm[w][8 * r + 2 * t4 + 1]); }
        fa[r] = st[r].ma == -INFINITY ? 0.f : __expf(st[r].ma - Ma);
        fb[r] = st[r].mb == -INFINITY ? 0.f : __expf(st[r].mb - Mb);
    }
    __syncthreads();
    for (int w = 0; w < 4; w++) {
        if (warp == w) {
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int dp = 0; dp < HD / 16; dp++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int d = dp * 16 + g + (e >> 1) * 8, h = 8 * r + 2 * t4 + (e & 1);
                        float* q = acc_s + (size_t)h * QD_MS + d;
                        float a = __fmul_rn(st[r].o[dp][e], (e & 1) ? fb[r] : fa[r]);
                        if (w != 0) a = __fadd_rn(*q, a);
                        *q = a;
                    }
        }
        __syncthreads();
    }
    float* out = dst.o[0];
    for (int idx = threadIdx.x; idx < (two ? 2 : 1) * HPG * HD; idx += 128) {
        const int row = idx / HD, d = idx % HD, r = row / HPG;
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + d] = acc_s[(size_t)row * QD_MS + d];
    }
    if (threadIdx.x < (two ? 2 : 1) * HPG) {
        const int row = threadIdx.x, r = row / HPG;
        float M = -INFINITY, L = 0.f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][row]);
        for (int w = 0; w < 4; w++) if (wm[w][row] != -INFINITY) L += __expf(wm[w][row] - M) * wl[w][row];
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + HD] = M;
        out[((size_t)(t0 + r) * NQ + kvh * HPG + row % HPG) * (HD + 2) + HD + 1] = L;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(xq.done, 1u) == gridDim.x * gridDim.y - 1) {
            *xq.done = 0;
            *xq.seq = s_s;
            __threadfence();
        }
    }
    (void)s_full;
}
// Many-row GEMV for prefill chunks: y[t][n] = sum_k x[t][k] W[n][k] over m rows in one launch, grid (N / 16 tiles,
// ceil(m / 32) row groups), 4 warps split K; W8 (int8 g128, fp16 mma on exact int8 values, x widened bf16 -> fp16)
// or W16 (bf16 mma). The decode GEMVs cover <= 32 rows with N / 16 blocks; here the row groups fill the GPU.
__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_bf(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool W8M, int NT = 4, int NW = 4>
__global__ void __launch_bounds__(NW * 32) k_rows_gemv(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K,
                                                   const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) {
    const int r = blockIdx.x, t0 = blockIdx.y * 8 * NT, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t4 = lane & 3;
    const int nks = K >> 4;  // k-steps
    const int kb = warp * nks / NW, ke = (warp + 1) * nks / NW;
    const uint32_t* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int t = t0 + 8 * j + g;
        xr[j] = reinterpret_cast<const uint32_t*>(x + (size_t)(t < m ? t : t0) * ldx) + t4;
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if constexpr (W8M) {
        // [N/16][K/32][32][16 B]: one load = two k-steps; scales per 128-k group (8 k-steps)
        const uint4* qp = wq + (size_t)r * (K >> 5) * 32 + lane;
        const bf16* sp = ws + (size_t)r * (K >> 7) * 16;
        for (int k2 = kb >> 1; k2 < (ke >> 1); k2 += 4) {  // one 128-k group per iteration (kb, ke multiples of 8)
            const int gi = k2 >> 2;
            float c[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint4 w = __ldg(qp + (size_t)(k2 + i) * 32);
                const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint32_t a[4];
                    a_from_w8(wv[h * 2], wv[h * 2 + 1], a);
                    const int k0 = ((k2 + i) * 2 + h) * 8;  // in bf16 pairs
#pragma unroll
                    for (int j = 0; j < NT; j++) mma16(c[j], a, bf2_to_h2(__ldg(xr[j] + k0)), bf2_to_h2(__ldg(xr[j] + k0 + 4)));
                }
            }
            const float sg = __bfloat162float(sp[gi * 16 + g]), sg8 = __bfloat162float(sp[gi * 16 + g + 8]);
#pragma unroll
            for (int j = 0; j < NT; j++) { acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8; }
        }
    } else {
        const uint4* wp = wq + (size_t)r * nks * 32 + lane;
        for (int ks = kb; ks < ke; ks++) {
            const uint4 w = __ldg(wp + (size_t)ks * 32);
            const uint32_t a[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < NT; j++) mma_bf(acc[j], a, __ldg(xr[j] + ks * 8), __ldg(xr[j] + ks * 8 + 4));
        }
    }
    __shared__ float red[NW][NT][4][32];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][i][lane] = acc[j][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < NW; w++) v += red[w][j][i][lane];
            acc[j][i] = v;
        }
        const int n0 = t0 + 8 * j + 2 * t4, n1 = n0 + 1, row0 = r * 16;
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[j][2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[j][3]; }
    }
}
// Prefill GEMM for W8 / W16 matrices: block = 4 warps x one 16-row weight tile each (64 outputs), 32 rows; the x rows are
// staged per 128-k chunk in shared memory (cp.async, 2 stages) and shared by the 4 warps; bf16 mma (int8 weights widened
// exactly to bf16). grid (N / 64, ceil(m / 32)). N must be a multiple of 64, K of 128, ldx of 8.
constexpr int RG_XS = 128 + 8;  // smem row (bf16)
__device__ __forceinline__ uint32_t s8x2_bf16(uint32_t v) {  // two int8 (bytes 0, 1 of v) -> bf16x2 (exact)
    const int a = (int)(signed char)(v & 0xFF), b = (int)(signed char)((v >> 8) & 0xFF);
    const __nv_bfloat162 h = __floats2bfloat162_rn((float)a, (float)b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
template <bool W8M, int RM = 32>  // RM rows per block (32 / 64)
__global__ void __launch_bounds__(128) k_rows_gemm(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int K, int N,
                                                   const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) {
    __shared__ __align__(16) bf16 xs[2][RM][RG_XS];
    constexpr int NTT = RM / 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int Tr = blockIdx.x * 4 + warp, t0 = blockIdx.y * RM;
    const bool live = Tr * 16 < N;  // N % 64 != 0: the last block's extra warps only help staging
    const int T = live ? Tr : 0;
    const int nchunk = K / 128;
    auto stage = [&](int ck, int buf) {
        for (int i = threadIdx.x; i < RM * 16; i += 128) {  // RM rows x 16 chunks of 16 bytes
            const int r = i >> 4, c = i & 15, t = t0 + r;
            const bool ok = t < m;
            const unsigned sa = (unsigned)__cvta_generic_to_shared(&xs[buf][r][c * 8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa),
                         "l"(x + (size_t)(ok ? t : t0) * ldx + ck * 128 + c * 8), "r"(ok ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[NTT][4];
#pragma unroll
    for (int j = 0; j < NTT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    stage(0, 0);
    for (int ck = 0; ck < nchunk; ck++) {
        const int buf = ck & 1;
        // this warp's weights of the chunk (issued before the wait: their latency overlaps it)
        uint4 w[W8M ? 4 : 8];
        if constexpr (W8M) {
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = __ldg(wq + ((size_t)T * (K >> 5) + ck * 4 + i) * 32 + lane);
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++) w[i] = __ldg(wq + ((size_t)T * (K >> 4) + ck * 8 + i) * 32 + lane);
        }
        if (ck + 1 < nchunk) { stage(ck + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;"); }
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        float c[NTT][4];
#pragma unroll
        for (int j = 0; j < NTT; j++) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
        for (int kp = 0; kp < 4; kp++) {  // pairs of k-steps (32 k)
            uint32_t b[NTT][4];
#pragma unroll
            for (int j = 0; j < NTT; j++) ta_ldsm4(b[j], &xs[buf][j * 8 + (lane & 7)][kp * 32 + (lane >> 3) * 8]);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                uint32_t a[4];
                if constexpr (W8M) {
                    const uint4 wv = w[kp];
                    const uint32_t lo = h ? wv.z : wv.x, hi = h ? wv.w : wv.y;
                    a[0] = s8x2_bf16(lo); a[1] = s8x2_bf16(lo >> 16); a[2] = s8x2_bf16(hi); a[3] = s8x2_bf16(hi >> 16);
                } else {
                    const uint4 wv = w[kp * 2 + h];
                    a[0] = wv.x; a[1] = wv.y; a[2] = wv.z; a[3] = wv.w;
                }
#pragma unroll
                for (int j = 0; j < NTT; j++) mma_bf(c[j], a, b[j][2 * h], b[j][2 * h + 1]);
            }
        }
        if constexpr (W8M) {
            const float sg = __bfloat162float(ws[((size_t)T * nchunk + ck) * 16 + g]), sg8 = __bfloat162float(ws[((size_t)T * nchunk + ck) * 16 + g + 8]);
#pragma unroll
            for (int j = 0; j < NTT; j++) { acc[j][0] += c[j][0] * sg; acc[j][1] += c[j][1] * sg; acc[j][2] += c[j][2] * sg8; acc[j][3] += c[j][3] * sg8; }
        } else {
#pragma unroll
            for (int j = 0; j < NTT; j++) { acc[j][0] += c[j][0]; acc[j][1] += c[j][1]; acc[j][2] += c[j][2]; acc[j][3] += c[j][3]; }
        }
        __syncthreads();  // the buffer is restaged two chunks later
    }
    if (!live) return;
    const int row0 = T * 16;
#pragma unroll
    for (int j = 0; j < NTT; j++) {
        const int n0 = t0 + 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[j][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[j][2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[j][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[j][3]; }
    }
}
