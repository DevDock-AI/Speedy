// one block per local value head, 128 threads (thread j = value column j); S [128 k][128 v] in smem.
// cv rows: [q kl*128][k kl*128][v vl*128]; ab rows [b vl][a vl]; o [m][vl][128]
__global__ void __launch_bounds__(128) k_dn_rec(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                const float* __restrict__ dtb, float* __restrict__ S,
                                                float* __restrict__ o, int m) {
    extern __shared__ float sm[];
    float* Ss = sm;               // 128 x 128
    float* qs = sm + 128 * 128;   // 128
    float* ks = qs + 128;         // 128
    __shared__ float red[32];
    const int hv = blockIdx.x, j = threadIdx.x;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;  // local key head
    float* Sg = S + (size_t)hv * 128 * 128;
    for (int i = j; i < 128 * 128; i += 128) Ss[i] = Sg[i];
    const float Ah = A[hv], dt = dtb[hv];
    for (int t = 0; t < m; t++) {
        const float* row = cv + (size_t)t * ch;
        const float q = row[kh * 128 + j], k = row[kl * 128 + kh * 128 + j], v = row[2 * kl * 128 + hv * 128 + j];
        const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
        qs[j] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[j] = k * rsqrtf(kk + 1e-6f);
        const float b = ab[(size_t)t * dn_ab_ld(vl) + hv], a = ab[(size_t)t * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float sp = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * sp);
        __syncthreads();
        float mem = 0.f;
        for (int kk2 = 0; kk2 < 128; kk2++) {
            const float s = Ss[kk2 * 128 + j] * decay;
            Ss[kk2 * 128 + j] = s;
            mem += s * ks[kk2];
        }
        const float delta = (v - mem) * beta;
        float out = 0.f;
        for (int kk2 = 0; kk2 < 128; kk2++) {
            const float s = Ss[kk2 * 128 + j] + ks[kk2] * delta;
            Ss[kk2 * 128 + j] = s;
            out += s * qs[kk2];
        }
        o[((size_t)t * vl + hv) * 128 + j] = out;
        __syncthreads();
    }
    for (int i = j; i < 128 * 128; i += 128) Sg[i] = Ss[i];
}
// ---- deferred commit (speculative verify): a forward never commits its rows to the recurrent state; the next
// forward first commits the `*pn` accepted rows of the previous one from their saved inputs, then computes its
// own rows from that state. Plain decoding commits every row one step late (no cost).
// conv: hist [3][ch] = state; pend [MAXM][ch] raw inputs of the last forward (per channel: same thread -> no race)
__global__ void k_dn_conv_d(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                            float* __restrict__ hist, float* __restrict__ pend, const int* __restrict__ pn,
                            float* __restrict__ out, int m, bool now = false) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0 = hist[c], h1 = hist[ch + c], h2 = hist[2 * ch + c];
    const int n = *pn;
    for (int r = 0; r < n; r++) {
        const float x = pend[(size_t)r * ch + c];
        h0 = h1; h1 = h2; h2 = x;
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = 0; t < m; t++) {
        const float x = proj[(size_t)t * ld + c];
        if (!now) pend[(size_t)t * ch + c] = x;
        out[(size_t)t * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
    if (now) { hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2; }  // prefill: rows committed at once
}
// row-parallel k_dn_conv_d for prefill chunks (rows committed at once): grid (ceil(ch / 256), ceil(m / 16)); the
// history (after the pending rows of a previous forward) is only read here, k_dn_conv_hist writes the new one after
__device__ __forceinline__ void dn_hist_after_pend(const float* hist, const float* pend, int n, int ch, int c, float& h0,
                                                   float& h1, float& h2) {
    h0 = hist[c]; h1 = hist[ch + c]; h2 = hist[2 * ch + c];
    for (int r = 0; r < n; r++) { const float x = pend[(size_t)r * ch + c]; h0 = h1; h1 = h2; h2 = x; }
}
__global__ void k_dn_conv_par(const float* __restrict__ proj, int ld, int ch, const bf16* __restrict__ cw,
                              const float* __restrict__ hist, const float* __restrict__ pend, const int* __restrict__ pn,
                              float* __restrict__ out, int m) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int t0 = blockIdx.y * 16, t1 = min(m, t0 + 16);
    float h0, h1, h2;
    if (t0 >= 3) {
        h0 = proj[(size_t)(t0 - 3) * ld + c]; h1 = proj[(size_t)(t0 - 2) * ld + c]; h2 = proj[(size_t)(t0 - 1) * ld + c];
    } else {
        float a0, a1, a2;
        dn_hist_after_pend(hist, pend, *pn, ch, c, a0, a1, a2);
        float w[6] = {a0, a1, a2, 0.f, 0.f, 0.f};
        for (int t = 0; t < t0; t++) w[3 + t] = proj[(size_t)t * ld + c];
        h0 = w[t0]; h1 = w[t0 + 1]; h2 = w[t0 + 2];
    }
    const float w0 = __bfloat162float(cw[c * 4]), w1 = __bfloat162float(cw[c * 4 + 1]);
    const float w2 = __bfloat162float(cw[c * 4 + 2]), w3 = __bfloat162float(cw[c * 4 + 3]);
    for (int t = t0; t < t1; t++) {
        const float x = proj[(size_t)t * ld + c];
        out[(size_t)t * ch + c] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        h0 = h1; h1 = h2; h2 = x;
    }
}
__global__ void k_dn_conv_hist(const float* __restrict__ proj, int ld, int ch, float* __restrict__ hist,
                               const float* __restrict__ pend, const int* __restrict__ pn, int m) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float h0, h1, h2;
    if (m >= 3) {
        h0 = proj[(size_t)(m - 3) * ld + c]; h1 = proj[(size_t)(m - 2) * ld + c]; h2 = proj[(size_t)(m - 1) * ld + c];
    } else {
        dn_hist_after_pend(hist, pend, *pn, ch, c, h0, h1, h2);
        for (int t = 0; t < m; t++) { const float x = proj[(size_t)t * ld + c]; h0 = h1; h1 = h2; h2 = x; }
    }
    hist[c] = h0; hist[ch + c] = h1; hist[2 * ch + c] = h2;
}
// inputs of the chunked delta rule (as dn_qk_kernel of the 27B engine, same arithmetic as k_dn_rec_d): per row
// L2-normalized q (/ sqrt(128)) and k of the local key heads -> qk [m][2][kl][128], decay and beta of the local value
// heads -> gb [m][2][vl]. grid (m, kl + 1), 128 threads
__global__ void k_dn_qk(const float* __restrict__ cv, int ch, int kl, int vl, int k_first, int v_first,
                        const float* __restrict__ ab, const float* __restrict__ A, const float* __restrict__ dtb,
                        float* __restrict__ qk, float* __restrict__ gb, int abn = 1, size_t abst = 0) {
    __shared__ float red[32];
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    if (kh == kl) {
        for (int hv = t; hv < vl; hv += blockDim.x) {
            // abn K-slice partials of the a / b GEMV (stride abst), summed in slice order
            float b = ab[(size_t)r * dn_ab_ld(vl) + hv], a = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
            for (int sp = 1; sp < abn; sp++) { b += ab[sp * abst + (size_t)r * dn_ab_ld(vl) + hv]; a += ab[sp * abst + (size_t)r * dn_ab_ld(vl) + vl + hv]; }
            const float xa = a + dtb[hv];
            const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
            gb[(size_t)r * 2 * vl + hv] = __expf(A[hv] * spl);
            gb[(size_t)r * 2 * vl + vl + hv] = sigm(b);
        }
        return;
    }
    const float* row = cv + (size_t)r * ch;
    const float q = row[kh * 128 + t], k = row[kl * 128 + kh * 128 + t];
    const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
    float* o = qk + (size_t)r * 2 * kl * 128;
    o[kh * 128 + t] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
    o[kl * 128 + kh * 128 + t] = k * rsqrtf(kk + 1e-6f);
}
// recurrence with deferred commit. pend: 2 parity buffers [MAXM][vl][DREC] (k 128, v 128, beta, decay) ; par = this
// forward's parity (the previous forward wrote 1 - par). Blocks of one head share pend, hence the parity buffers.
constexpr int DREC = 2 * 128 + 2;
#define DNP(t) (((t) >> 3) * 12 + ((t) & 7))  // padded index of a q / k entry
constexpr int DNREC_R = 4;  // rows of the barrier-free row loop (4 rows x 2 norms x 4 warps = red[32])
// OUT: k_dn_out fused in (decode). Each block writes its o columns, the head's last block (ctr[hv], reset by
// it) applies k_dn_out's gated RMSNorm to the head's rows with the same arithmetic (bf16 out to outb); every block
// prefetches its slice of the next weights (pf) as k_dn_out's blocks did
template <bool OUT = false>
__global__ void __launch_bounds__(128) k_dn_rec_d(const float* __restrict__ cv, int ch, int kl, int vl, int k_first,
                                                  int v_first, const float* __restrict__ ab, const float* __restrict__ A,
                                                  const float* __restrict__ dtb, float* __restrict__ ST,
                                                  float* __restrict__ pend, const int* __restrict__ pn,
                                                  const unsigned* __restrict__ step, float* __restrict__ o, int m,
                                                  bool now = false, const float* __restrict__ z = nullptr, int ldz = 0,
                                                  const bf16* __restrict__ nw = nullptr, bf16* __restrict__ outb = nullptr,
                                                  int ldo = 0, unsigned* __restrict__ ctr = nullptr,
                                                  const char* __restrict__ pf = nullptr, size_t pfb = 0) {
    // q / k rows padded: lane group (t & 15) reads its 8 entries at a 12-float stride (was 8: a 2-4-way
    // shared-memory bank conflict on the 16 lane groups); same values, same order
    __shared__ __align__(16) float qs[16 * 12], ks[16 * 12];
    __shared__ __align__(16) float qs4[DNREC_R][16 * 12], ks4[DNREC_R][16 * 12];  // 
    __shared__ float red[32];
    const int hv = blockIdx.x, cg = blockIdx.y, t = threadIdx.x;
    const int col = cg * 8 + (t >> 4), kb = (t & 15) * 8, kbp = (t & 15) * 12;
    const int kh = (v_first + hv) / (LNV / LNK) - k_first;
    const unsigned par = *step & 1u;
    const float* pold = pend + (size_t)(1u - par) * MAXP * vl * DREC;
    float* pnew = pend + (size_t)par * MAXP * vl * DREC;
    float* sp = ST + ((size_t)hv * 128 + col) * 128 + kb;
    float s[8];
    {
        const float4 a = *reinterpret_cast<const float4*>(sp), b = *reinterpret_cast<const float4*>(sp + 4);
        s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w; s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
    }
    // commit the accepted rows of the previous forward
    const int n = *pn;
    for (int r = 0; r < n; r++) {
        const float* pr = pold + ((size_t)r * vl + hv) * DREC;
        const float beta = pr[256], decay = pr[257];
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * pr[kb + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (pr[128 + col] - mem) * beta;
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] += pr[kb + i] * delta;
    }
    *reinterpret_cast<float4*>(sp) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
    const float Ah = A[hv], dt = dtb[hv];
    // up to 4 rows (decode / verify): every row's q / k / v / a / b loaded and both norms of all rows reduced
    // in one pass (the same shuffle tree and warp order as block_sum<128>: bitwise), q / k rows kept per row in shared
    // memory, so the row loop has no barrier (was 6 per row)
    if (m <= DNREC_R && !now) {
        float qv[DNREC_R], kv[DNREC_R], vv[DNREC_R], bb[DNREC_R], aa[DNREC_R], sq[2 * DNREC_R];
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            const float* row = cv + (size_t)r * ch;
            qv[r] = row[kh * 128 + t];
            kv[r] = row[kl * 128 + kh * 128 + t];
            vv[r] = row[2 * kl * 128 + hv * 128 + col];
            bb[r] = ab[(size_t)r * dn_ab_ld(vl) + hv];
            aa[r] = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        }
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) { sq[2 * r] = r < m ? qv[r] * qv[r] : 0.f; sq[2 * r + 1] = r < m ? kv[r] * kv[r] : 0.f; }
#pragma unroll
        for (int u = 0; u < 2 * DNREC_R; u++)
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq[u] += __shfl_xor_sync(0xffffffffu, sq[u], off);
        const int w = t >> 5, l = t & 31;
        if (l == 0)
#pragma unroll
            for (int u = 0; u < 2 * DNREC_R; u++) red[u * 4 + w] = sq[u];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            float qq = 0.f, kk = 0.f;
            for (int i = 0; i < 4; i++) qq += red[(2 * r) * 4 + i];
            for (int i = 0; i < 4; i++) kk += red[(2 * r + 1) * 4 + i];
            qs4[r][DNP(t)] = qv[r] * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
            ks4[r][DNP(t)] = kv[r] * rsqrtf(kk + 1e-6f);
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < DNREC_R; r++) {
            if (r >= m) break;
            const float beta = sigm(bb[r]);
            const float xa = aa[r] + dt;
            const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
            const float decay = __expf(Ah * spl);
            const float v = vv[r];
            {
                float* pw = pnew + ((size_t)r * vl + hv) * DREC;
                if (cg == 0) {
                    pw[t] = ks4[r][DNP(t)];
                    if (t == 0) { pw[256] = beta; pw[257] = decay; }
                }
                if ((t & 15) == 0) pw[128 + col] = v;
            }
            float mem = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks4[r][kbp + i]; }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
            const float delta = (v - mem) * beta;
            float out = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) { s[i] += ks4[r][kbp + i] * delta; out += s[i] * qs4[r][kbp + i]; }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
            if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
        }
    } else
    for (int r = 0; r < m; r++) {
        const float* row = cv + (size_t)r * ch;
        const float q = row[kh * 128 + t], k = row[kl * 128 + kh * 128 + t];
        const float qq = block_sum<128>(q * q, red), kk = block_sum<128>(k * k, red);
        qs[DNP(t)] = q * rsqrtf(qq + 1e-6f) * rsqrtf(128.f);
        ks[DNP(t)] = k * rsqrtf(kk + 1e-6f);
        __syncthreads();
        const float b = ab[(size_t)r * dn_ab_ld(vl) + hv], a = ab[(size_t)r * dn_ab_ld(vl) + vl + hv];
        const float beta = sigm(b);
        const float xa = a + dt;
        const float spl = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(Ah * spl);
        const float v = row[2 * kl * 128 + hv * 128 + col];
        if (!now) {
            float* pw = pnew + ((size_t)r * vl + hv) * DREC;
            if (cg == 0) {
                pw[t] = ks[DNP(t)];
                if (t == 0) { pw[256] = beta; pw[257] = decay; }
            }
            if ((t & 15) == 0) pw[128 + col] = v;
        }
        float mem = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] *= decay; mem += s[i] * ks[kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mem += __shfl_xor_sync(0xffffffffu, mem, off);
        const float delta = (v - mem) * beta;
        float out = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { s[i] += ks[kbp + i] * delta; out += s[i] * qs[kbp + i]; }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) out += __shfl_xor_sync(0xffffffffu, out, off);
        if ((t & 15) == 0) o[((size_t)r * vl + hv) * 128 + col] = out;
        __syncthreads();
    }
    if (now) {  // prefill: the rows are committed at once
        *reinterpret_cast<float4*>(sp) = make_float4(s[0], s[1], s[2], s[3]);
        *reinterpret_cast<float4*>(sp + 4) = make_float4(s[4], s[5], s[6], s[7]);
    }
    if constexpr (OUT) {
        __shared__ unsigned s_last;
        __threadfence();
        __syncthreads();
        if (t == 0) s_last = atomicAdd(ctr + hv, 1u) == gridDim.y - 1;
        __syncthreads();
        if (s_last) {
            if (t == 0) ctr[hv] = 0u;
            for (int r = 0; r < m; r++) {  // = k_dn_out of (hv, r): j = t
                const float v = __ldcg(o + ((size_t)r * vl + hv) * 128 + t);
                const float ss = block_sum<128>(v * v, red);
                const float nn = __bfloat162float(__float2bfloat16(v * rsqrtf(ss / 128.f + EPS)));
                const float rr = __bfloat162float(nw[t]) * nn * sigm(z[(size_t)r * ldz + hv * 128 + t]);
                outb[(size_t)r * ldo + hv * 128 + t] = __float2bfloat16(rr);
            }
        }
        tail_prefetch_l2(pf, pfb);
    }
}
// step s (1-based count of spec steps on this card) may write em_ only after the host has read step s-1's
// tokens (*ack = steps the host finished): a launched-ahead step never overwrites tokens the host has not read
__global__ void k_ack_wait(unsigned* __restrict__ seq, const volatile unsigned* ack) {
    if (threadIdx.x != 0) return;
    const unsigned s = atomicAdd(seq, 1u) + 1u;
    while ((int)(*ack + 1u - s) < 0) {}
}
__global__ void k_step_bump(unsigned* step) { *step += 1u; }
// gated RMSNorm per value head: bf16(w * bf16(rms(o))) * sigmoid(z) -> XH (row stride ldo halves)
__global__ void k_dn_out(const float* __restrict__ o, const float* __restrict__ z, int ldz, const bf16* __restrict__ w,
                         int vl, __half* __restrict__ out, int ldo, bf16* __restrict__ outb = nullptr,
                         const char* __restrict__ pf = nullptr, size_t pfb = 0) {
    __shared__ float red[32];
    const int hv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const float v = o[((size_t)t * vl + hv) * 128 + j];
    const float ss = block_sum<128>(v * v, red);
    const float n = __bfloat162float(__float2bfloat16(v * rsqrtf(ss / 128.f + EPS)));
    const float r = __bfloat162float(w[j]) * n * sigm(z[(size_t)t * ldz + hv * 128 + j]);
    if (outb) outb[(size_t)t * ldo + hv * 128 + j] = __float2bfloat16(r);
    else store_xh(out + (size_t)t * ldo, hv * 128 + j, r);
    tail_prefetch_l2(pf, pfb);  // 
}

// ------------------------------------------------------------------ QSA
__device__ __forceinline__ int own_row(const Plan& p, int pos) {  // -1: not owned
    const int r = pos % p.period - p.own0;
    if (r < 0 || r >= p.own) return -1;
    return pos / p.period * p.own + r;
}
// ---- KV streaming (SPEEDY_FC_KV_STREAM): the K / V rows + scales of every logical row live in mapped pinned host memory
// (hk / hv / hks / hvs, [logical rows][2][256] as the device arrays), VRAM keeps a block cache per layer: physical
// block i = device rows [4 i, 4 i + 4) of kc / vc / ks / vs. pt[logical block] = physical block or -1 (not cached:
// readers fall back to the host row). Logical row g = region start row + owned row of the sequence. pt == nullptr:
// no streaming (device rows = logical rows, as before).
// K / V row pointers and scales of the sequence row r (region start rb) for kv head kvh. K4 (4-bit rows, kv4_mode):
// 128 bytes of nibbles per (row, kv head), the scale pointer at its 8 fp16 group scales (4 floats)
template <bool K4 = false>
__device__ __forceinline__ void kv_rowp(const KvMap& km, const uint8_t* kc, const uint8_t* vc, const float* ks,
                                        const float* vs, size_t rb, int r, int kvh, const uint8_t*& kp,
                                        const uint8_t*& vp, const float*& ksp, const float*& vsp) {
    constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
    size_t row = (size_t)r;
    if (km.pt) {
        const size_t g = rb + (size_t)r;
        const int b = km.pt[g >> 2];
        if (b >= 0) row = (size_t)b * 4 + (g & 3);
        else { kc = km.hk; vc = km.hv; ks = km.hks; vs = km.hvs; row = g; }
    }
    kp = kc + (row * NKV + kvh) * HB;
    vp = vc + (row * NKV + kvh) * HB;
    ksp = ks + (row * NKV + kvh) * SF;
    vsp = vs + (row * NKV + kvh) * SF;
}
// a slot region's K / V / scale arrays (region start row rb)
template <bool K4 = false, typename P8, typename PF>  // (P8 / PF: the kernels' __restrict__ pointer parameters)
__device__ __forceinline__ void kv_region(size_t rb, P8& kc, P8& vc, PF& ks, PF& vs) {
    constexpr size_t HB = K4 ? HD / 2 : HD, SF = K4 ? 4 : 1;
    kc += rb * NKV * HB; vc += rb * NKV * HB; ks += rb * NKV * SF; vs += rb * NKV * SF;
}
// ---- 4-bit K / V (; design from the gate )
// 8 nibbles (one 32-bit word: byte i = code 2i | code 2i + 1 << 4) -> 8 fp16 values (code - 7.5) x s in 4 half2 words,
// dims in order. 1024 + code is exact in fp16 (0x6400 | code), minus 1032 = code - 8 exact, then one rounding: (code - 8)
// s + s / 2 (hs = s / 2, exact)
__device__ __forceinline__ void n4x8_h(uint32_t w, __half2 s, __half2 hs, uint32_t* o) {
    const uint32_t x = w & 0x0F0F0F0Fu, y = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t lo = __byte_perm(x, y, 0x5140), hi = __byte_perm(x, y, 0x7362);  // codes 0..3 / 4..7 as bytes
    const uint32_t p[4] = {__byte_perm(lo, 0x64u, 0x4140), __byte_perm(lo, 0x64u, 0x4342), __byte_perm(hi, 0x64u, 0x4140),
                           __byte_perm(hi, 0x64u, 0x4342)};
    const __half2 c8 = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));  // 1032
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const __half2 v = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&p[i]), c8), s, hs);
        o[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
}
// one 32-dim group (16 bytes of nibbles) with its fp16 scale -> 32 fp16 values at dst (4 uint4, 16-byte aligned)
__device__ __forceinline__ void n4x32_st(uint4 w, unsigned short sb, __half* dst) {
    const __half sh = __ushort_as_half(sb);
    const __half2 s = __halves2half2(sh, sh), hs = __hmul2(s, __float2half2_rn(0.5f));
    uint32_t o[16];
    n4x8_h(w.x, s, hs, o); n4x8_h(w.y, s, hs, o + 4); n4x8_h(w.z, s, hs, o + 8); n4x8_h(w.w, s, hs, o + 12);
    uint4* d = reinterpret_cast<uint4*>(dst);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
    d[2] = make_uint4(o[8], o[9], o[10], o[11]); d[3] = make_uint4(o[12], o[13], o[14], o[15]);
}
// q (24 heads), k, v (2 heads) of row t: RMSNorm (1 + w) + partial RoPE (64 dims, rotate_half) -> qb [m][24 + 4][256]
// one 256-value row through the 4-bit format and back (SPEEDY_FC_KV4_EMU), thread d holds value d; xs: 256 floats of smem.
// Block-uniform call (every thread of the block). Rotation: y = H D x / 16 (H Walsh-Hadamard, D random signs), its
// inverse x = D H y / 16.
__device__ __forceinline__ float kv4_sign(int d) { return ((unsigned)(d + 1) * 2654435761u) >> 31 ? -1.f : 1.f; }
__device__ float kv4_fwht(float v, int d, float* xs) {
    __syncthreads();
    xs[d] = v;
    for (int b = 1; b < HD; b <<= 1) {
        __syncthreads();
        const float a = xs[d], c = xs[d ^ b];
        __syncthreads();
        xs[d] = (d & b) ? c - a : a + c;
    }
    __syncthreads();
    return xs[d] * (1.f / 16.f);
}
#if FC_KV4_EMU
__device__ float kv4_emu_row(float x, int d, bool rot, float* xs, bool l8 = false) {
    const float hl = l8 ? 127.5f : 7.5f, top = l8 ? 255.f : 15.f;
    float y = rot ? kv4_fwht(x * kv4_sign(d), d, xs) : x;
    // group of 32 = this warp: absmax, then the clip ratio with the least squared error
    float am = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float best = INFINITY, out = 0.f;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const float s = __half2float(__float2half(am * (1.f - 0.1f * c) / hl));
        float q = 0.f;
        if (s > 0.f) {
            const float n = fminf(fmaxf(floorf(y / s) + hl + 0.5f, 0.f), top);
            q = (n - hl) * s;
        }
        float e = (q - y) * (q - y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (e < best) { best = e; out = q; }
    }
    return rot ? kv4_fwht(out, d, xs) * kv4_sign(d) : out;
}
#endif
// the 4-bit code of value y (thread d of a 256-thread block holding dim d, rotated) in its group of 32 (= this warp):
// absmax, then the clip ratio (1, 0.9, 0.8, 0.7) whose fp16 scale gives the least squared error over the group; levels
// (code - 7.5) s, code = clamp(floor(y / s) + 8, 0, 15). A zero group: scale 0 (reads as zeros). A group with a NaN /
// Inf value: scale NaN, so the whole group reads as NaN and the fault propagates as in FP8 (guards see it). The
// warp sums are butterflies (every lane the same value: a + b = b + a), so the lanes agree on the clip.
// Saturating by construction: the group range is capped at KV4_VMAX (larger values clamp to the top level), so every
// dequantised K / V value has |x| <= 7.5 s <= KV4_VMAX = 2048 and the fp16 scale is finite. The readers' fp16 sums:
// k_qsa_pfsel's PVH tile (16 keys, P <= 1) <= 16 x 2048 = 32,768 < 65,504; its fp16 Q.K chains (QKH) are bounded by
// the q / k norm weights, checked at load (CardCore::alloc_state, kv4_qkh_ok_; fp32 Q.K where the bound fails)
constexpr float KV4_VMAX = 2048.f;
__device__ __forceinline__ void kv4_code(float y, int& code, unsigned short& sb) {
    float am = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    am = fminf(am, KV4_VMAX);
    float best = INFINITY;
    code = 8;
    sb = 0;
    if (__any_sync(0xffffffffu, !isfinite(y))) {  // (fmaxf / fminf drop NaN, the cap drops Inf: test the values themselves)
        sb = 0x7e00u;  // fp16 NaN
        return;
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const __half sh = __float2half(am * (1.f - 0.1f * c) / 7.5f);
        const float s = __half2float(sh);
        int n = 8;
        float q = 0.f;
        if (s > 0.f) {
            n = (int)fminf(fmaxf(floorf(y / s) + 8.f, 0.f), 15.f);
            q = ((float)n - 7.5f) * s;
        }
        float e = (q - y) * (q - y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (e < best) { best = e; code = n; sb = __half_as_ushort(sh); }
    }
}
// (q heads, k0, k1, v0, v1); owned rows also go to the fp8 cache. grid (28, m), 256 threads
// K4 (SPEEDY_FC_KV_BITS=4): every row (q, k, v) is rotated after RoPE (kv4_fwht: q.k unchanged, V rotated back in the
// combine), owned k / v rows go to the 4-bit cache (K4 = false: master's FP8 writer)
// q word format, head-aligned: per q head 43 words of 6 fp16 values (q / 16) + the exchange number s
// the tagged-word exchanges share their slots with the flag-based ones (raw fp16 / fp32 data): the tag
// word is a NaN pattern (0x7FC00000 | 22 bits of s) that finite data can never produce (fp32 quiet NaN, or an fp16 NaN in
// the high half of an fp16 pair); stale tagged words hold s - 2's tag
__device__ __forceinline__ unsigned xll_tag(unsigned s) { return 0x7FC00000u | (s & 0x003FFFFFu); }
constexpr int kQllHW = (HD + 5) / 6;                // words per head (43)
static_assert(NKV == 2, "[q4int2-review L15] the tagged q path assumes NKV == 2 (k_qsa_dec's group of NQ / NKV heads in qls)");
// review L2: the tag holds 22 bits of s, so a word left in a slot from exchange s0 would pass as s0 +
// k 2^22 (same parity). Each tagged consumer of exchange s clears the tag words of the OTHER slot (written at s - 1,
// read by then on this card; the peers write it again only at s + 1, after this card's output of s), rows 0..7, so a
// slot only holds words of its last exchange (left: a run of > 2^22 exchanges with no tagged exchange of one parity)
constexpr int kXllRows = 8;  // rows of a tagged exchange (mr <= 8)
// fused q send of k_qsa_prep (decode, the ranks of xll_ranks_ok): the q-head blocks also store their head's
// tagged words into every peer's slot (the fp16 values of k_qxsend16)
// xd[g] = peer g's receive buffer (nullptr: this card / no send); rw = words per row (QPC x kQllHW)
struct QllSend { float* xd[4] = {}; const unsigned* xseq = nullptr; size_t rank_off = 0, slot_floats = 0; unsigned slot_mask = 0; int rw = 0; };
