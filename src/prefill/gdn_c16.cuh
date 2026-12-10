// src/prefill/gdn_c16.cuh - the prompt path's DeltaNet recurrence in chunks of 16 tokens on the tensor cores
// (STRATA_GDN_FUSED16=1, opt-in), sm_80+, about 38 KB of shared memory a block: it fits the 99-KB cards (sm_86).
//
// Derived from NInfer (https://github.com/Neroued/ninfer, commit dc60e8e9), Copyright (c) Neroued and the NInfer
// contributors, licensed under the Apache License, Version 2.0 (licenses/NInfer-Apache-2.0.txt):
// src/ops/linear_attention/gated_delta_net/recurrence/chunked/{workspace.h, chunk_prepare.cuh, chunk_recurrence.cuh}
// and the helpers of src/ops/common/{cuda/mma.cuh, cuda/pipeline.cuh, numeric/math.cuh, numeric/convert.cuh}.
// Modified by the Speedy contributors (2026-12-09):
//   * Speedy's operands: q / k / v read in FP32 from the conv output h [T][C] (q | k | v, value head vh on key head
//     vh % HK), log gates and betas as [T][HV], the FP32 state as [key row][HV][value column] (the layout every other
//     recurrence kernel here keeps), the FP32 output y [T][HV][S] scaled by 1/sqrt(S) (the norm kernel follows);
//   * q / k already L2-normalized by gdn_conv (no in-kernel normalization, so no key / query scale terms);
//   * v staged in FP32 instead of BF16; the stages 3 (sm_86: two blocks an SM) and a fixed value tile of 32;
//   * the mbarrier pipeline in its sm_80 form (test_wait polling, init made visible by __syncthreads), no ragged
//     segments / packed index / short-sequence path; T runs in super-blocks of G16_SB tokens, the state carried in
//     global memory between them (and between prompt chunks, as with every other path).
//
// Included inside the anonymous namespace of src/prefill/kernels.cu after gdn_tc.cuh (it uses S, HK, HV, C, VPK and
// STRATA_GDN_TC_SM80 from there).  Numerics: q, k and the state enter the products as BF16 (the products accumulate in
// FP32), the triangular solves as TF32; gdn_c16_parity holds it to 3e-2 of the FP32 recurrence (largest |difference|
// over largest |value|, the output and the state).
#if !defined(__HIPCC__)
static_assert(S == 128, "gdn_c16.cuh: a 128-wide state (the register tiling assumes it)");

constexpr int G16_CH = 16;       // tokens per chunk (one m16 tile)
constexpr int G16_DV = 32;       // value columns per block: 4 consumer warps of 8 columns + 1 producer warp
constexpr int G16_STAGES = 3;    // staged chunks in flight
constexpr int G16_SB = 1024;     // tokens per super-block (the packets' scratch: HK x 64 x 8 KB + HV x 64 x 2.3 KB)
constexpr int G16_THREADS = (G16_DV / 8 + 1) * 32;

// q / k of a chunk, BF16, per key head; swizzled rows (g16_vidx)
struct alignas(256) G16Qk {
    uint16_t q[G16_CH * S];
    uint16_t k[G16_CH * S];
};
// per value head and chunk.  With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i), both in the TF32 A-fragment order
struct alignas(256) G16Ctl {
    float solve[G16_CH * G16_CH];
    float mqk[G16_CH * G16_CH];
    float prefix[G16_CH];   // exp(G_i)
    float suffix[G16_CH];   // exp(G_last - G_i)
};
struct G16Shared {
    struct alignas(256) Stage {
        G16Qk qk;
        G16Ctl ctl;
        float value[G16_CH * G16_DV];
    } stage[G16_STAGES];
    unsigned long long full[G16_STAGES], empty[G16_STAGES];
};
constexpr size_t kG16ScanSmem = sizeof(G16Shared);

__host__ __device__ constexpr int g16_vidx(int row, int col) { return row * S + (col ^ (row * 8)); }
__device__ constexpr int g16_frag(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    return (col / 8 * 32 + lane) * 4 + (col % 2) * 2 + row / 8;
}

#if STRATA_GDN_TC_SM80
__device__ __forceinline__ unsigned g16_sa(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void g16_ldm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void g16_ldm_x4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void g16_ldm_x4_t(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void g16_mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void g16_mma_tf32(float (&c)[4], uint4 a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned g16_bf16x2(float lo, float hi) {
    unsigned out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}
__device__ __forceinline__ float g16_exp2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
constexpr float G16_LOG2E = 1.4426950408889634f;
__device__ __forceinline__ void g16_cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(g16_sa(dst)), "l"(src), "r"(bytes));
}
// the sm_80 mbarrier forms (try_wait and fence.mbarrier_init are sm_90)
__device__ __forceinline__ void g16_bar_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(g16_sa(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void g16_bar_wait(unsigned long long* b, unsigned phase) {
    asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
                 ::"r"(g16_sa(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ void g16_bar_arrive(unsigned long long* b) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(g16_sa(b)) : "memory");
}
__device__ __forceinline__ void g16_bar_arrive_cp(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(g16_sa(b)) : "memory");
}
__device__ __forceinline__ unsigned g16_tr(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
__device__ __forceinline__ unsigned g16_tr_pair(float x, float y) { return g16_tr(g16_bf16x2(x, y)); }
// transpose the two 16-bit halves separately: FP32 bits reach the two TF32 B registers intact
__device__ __forceinline__ void g16_tr_f32(float x, float y, unsigned& lo, unsigned& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned l = g16_tr(__byte_perm(a, b, 0x5410)), h = g16_tr(__byte_perm(a, b, 0x7632));
    lo = __byte_perm(l, h, 0x5410);
    hi = __byte_perm(l, h, 0x7632);
}
// c += M . v over the chunk's 16 tokens (M a G16Ctl matrix in fragment order, v the warp's accumulator tile)
__device__ __forceinline__ void g16_warp_product(float (&c)[4], const float (&v)[4], const float* m, int lane) {
    unsigned b[4];
    g16_tr_f32(v[0], v[1], b[0], b[1]);
    g16_tr_f32(v[2], v[3], b[2], b[3]);
#pragma unroll
    for (int k = 0; k < 2; ++k) g16_mma_tf32(c, *reinterpret_cast<const uint4*>(m + (k * 32 + lane) * 4), b[2 * k], b[2 * k + 1]);
}
#endif

// prep: one block per (key head, chunk) of the super-block.  The q / k BF16 packet once per key head, then for each of
// its value heads the gate prefixes, the decayed Gram matrices and the triangular solve.
__global__ void __launch_bounds__(256, 2) gdn_c16_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                              const float* __restrict__ beta, G16Qk* __restrict__ qkw,
                                                              G16Ctl* __restrict__ ctlw, int tokens, int chunks) {
#if STRATA_GDN_TC_SM80
    __shared__ __align__(16) uint16_t sq[G16_CH * S];
    __shared__ __align__(16) uint16_t sk[G16_CH * S];
    __shared__ float kk[G16_CH * G16_CH], qkd[G16_CH * G16_CH], pre[2][G16_CH], bet[2][G16_CH], low[2][G16_CH * G16_CH];
    const int tid = threadIdx.x, lane = tid & 31;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = chunk * G16_CH, length = min(G16_CH, tokens - start);
    const int row = tid / 16, col = (tid % 16) * 8;
    float q[8] = {}, k[8] = {};
    if (row < length) {
        const float* hp = h + (size_t) (start + row) * C;
        const float4 q0 = *reinterpret_cast<const float4*>(hp + qh * S + col), q1 = *reinterpret_cast<const float4*>(hp + qh * S + col + 4);
        const float4 k0 = *reinterpret_cast<const float4*>(hp + HK * S + qh * S + col),
                     k1 = *reinterpret_cast<const float4*>(hp + HK * S + qh * S + col + 4);
        q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w; q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
        k[0] = k0.x; k[1] = k0.y; k[2] = k0.z; k[3] = k0.w; k[4] = k1.x; k[5] = k1.y; k[6] = k1.z; k[7] = k1.w;
    }
    uint4 qv, kv;
    qv.x = g16_bf16x2(q[0], q[1]); qv.y = g16_bf16x2(q[2], q[3]); qv.z = g16_bf16x2(q[4], q[5]); qv.w = g16_bf16x2(q[6], q[7]);
    kv.x = g16_bf16x2(k[0], k[1]); kv.y = g16_bf16x2(k[2], k[3]); kv.z = g16_bf16x2(k[4], k[5]); kv.w = g16_bf16x2(k[6], k[7]);
    G16Qk& packet = qkw[(size_t) qh * chunks + chunk];
    const int idx = g16_vidx(row, col);
    *reinterpret_cast<uint4*>(sq + idx) = qv;
    *reinterpret_cast<uint4*>(sk + idx) = kv;
    *reinterpret_cast<uint4*>(packet.q + idx) = qv;
    *reinterpret_cast<uint4*>(packet.k + idx) = kv;
    __syncthreads();
    // K K^T and Q K^T (16 x 16 each) once per key head: warps 0-1 the two n8 halves of K K^T, warps 2-3 of Q K^T
    if (tid < 128) {
        const int tile = tid / 32;
        const bool query = tile >= 2;
        const int c0 = (tile % 2) * 8;
        const uint16_t* left = query ? sq : sk;
        float acc[4] = {};
#pragma unroll
        for (int kq = 0; kq < S; kq += 16) {
            unsigned af[4], b0, b1;
            g16_ldm_x4(af, g16_sa(left + g16_vidx(lane & 15, kq + (lane >> 4) * 8)));
            g16_ldm_x2(b0, b1, g16_sa(sk + g16_vidx(c0 + (lane & 7), kq + ((lane >> 3) & 1) * 8)));
            g16_mma_bf16(acc, af, b0, b1);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane / 4 + (i / 2) * 8, c = c0 + (lane & 3) * 2 + i % 2;
            (query ? qkd : kk)[r * G16_CH + c] = acc[i];
        }
    }
    // the value heads of this key head (vh % HK == qh), two at a time: half hh of the block takes one
    const int hh = tid / 128, lt = tid % 128;
    for (int base = 0; base < VPK; base += 2) {
        const int j = base + hh;
        const bool live = j < VPK;
        const int head = (live ? j : base) * HK + qh;
        G16Ctl* ctl = ctlw + (size_t) head * chunks + chunk;
        if (live && lt < G16_CH) {
            const size_t off = (size_t) (start + (lt < length ? lt : 0)) * HV + head;
            float g = lt < length ? gate[off] : 0.0f;
            bet[hh][lt] = lt < length ? beta[off] : 0.0f;
#pragma unroll
            for (int stride = 1; stride < 16; stride *= 2) {
                const float prev = __shfl_up_sync(0xffffu, g, stride, 16);
                if (lt >= stride) g += prev;
            }
            pre[hh][lt] = g;
            ctl->prefix[lt] = g16_exp2(g * G16_LOG2E);
            const float last = __shfl_sync(0xffffu, g, 15, 16);
            ctl->suffix[lt] = g16_exp2((last - g) * G16_LOG2E);
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int r = lt / 16 + n * 8, c = lt % 16;
                const float decay = r >= c ? g16_exp2((pre[hh][r] - pre[hh][c]) * G16_LOG2E) : 0.0f;
                low[hh][r * 16 + c] = r > c ? bet[hh][r] * kk[r * 16 + c] * decay : 0.0f;
                ctl->mqk[g16_frag(r, c)] = qkd[r * 16 + c] * decay;
            }
        }
        __syncthreads();
        if (live) {
            const int c = lt % 16;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int r = lt / 16 + n * 8;
                float v = float(c == r);
                for (int jj = r; jj > 0; --jj) {
                    const float coeff = __shfl_sync(0xffffu << (lane & 16), v, jj, 16);
                    v = fmaf(-coeff, low[hh][jj * 16 + c], v);
                }
                ctl->solve[g16_frag(r, c)] = v * bet[hh][c];
            }
        }
        __syncthreads();
    }
#else
    __trap();
#endif
}

// scan: one block per (value head, 32 value columns).  Warp G16_DV / 8 stages the chunks (cp.async, mbarriers); each
// consumer warp holds S^T for all 128 keys of its 8 value columns in registers (8 m16n8 accumulator tiles) for the
// whole super-block, so no product couples two warps.
__global__ void __launch_bounds__(G16_THREADS, 2) gdn_c16_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                       const G16Qk* __restrict__ qkw,
                                                                       const G16Ctl* __restrict__ ctlw, float* __restrict__ y,
                                                                       int tokens, int chunks) {
#if STRATA_GDN_TC_SM80
    extern __shared__ __align__(256) unsigned char g16_backing[];
    G16Shared& sm = *reinterpret_cast<G16Shared*>(g16_backing);
    constexpr int consumers = G16_DV / 8;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int head = blockIdx.x / (S / G16_DV), vstart = blockIdx.x % (S / G16_DV) * G16_DV;
    const int qh = head % HK;
    const G16Qk* qkp = qkw + (size_t) qh * chunks;
    const G16Ctl* ctlp = ctlw + (size_t) head * chunks;
    if (tid == 0)
        for (int j = 0; j < G16_STAGES; ++j) {
            g16_bar_init(&sm.full[j], 32);
            g16_bar_init(&sm.empty[j], consumers);
        }
    __syncthreads();
    if (warp == consumers) {   // the producer
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % G16_STAGES;
            if (chunk >= G16_STAGES) {
                const unsigned prev_p = ((chunk / G16_STAGES) - 1) & 1;
                g16_bar_wait(&sm.empty[slot], prev_p);
                g16_bar_wait(&sm.full[slot], prev_p);   // already complete; gives each thread arrive -> wait order
            }
            G16Shared::Stage& st = sm.stage[slot];
            const uint4* qs = reinterpret_cast<const uint4*>(qkp + chunk);
            uint4* qd = reinterpret_cast<uint4*>(&st.qk);
            for (int i = lane; i < (int) (sizeof(G16Qk) / 16); i += 32) g16_cp16(qd + i, qs + i, 16);
            const uint4* cs = reinterpret_cast<const uint4*>(ctlp + chunk);
            uint4* cd = reinterpret_cast<uint4*>(&st.ctl);
            for (int i = lane; i < (int) (sizeof(G16Ctl) / 16); i += 32) g16_cp16(cd + i, cs + i, 16);
            for (int i = lane; i < G16_CH * G16_DV / 4; i += 32) {
                const int r = i / (G16_DV / 4), c = i % (G16_DV / 4) * 4;
                const int t = chunk * G16_CH + r;
                const float* src = h + (size_t) (t < tokens ? t : 0) * C + 2 * HK * S + head * S + vstart + c;
                g16_cp16(st.value + r * G16_DV + c, src, t < tokens ? 16 : 0);
            }
            g16_bar_arrive_cp(&sm.full[slot]);
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    } else {   // a consumer: value columns vstart + 8 warp .. + 7
        const int g = lane / 4, t4 = lane & 3;
        const size_t rs = (size_t) HV * S;
        const int value = vstart + warp * 8 + 2 * t4;
        float* sbase = state + (size_t) head * S + value;
        float st[S / 16][4];   // S^T[key][value]: tile mi holds keys 16 mi + g (+8), values value (+1)
#pragma unroll
        for (int mi = 0; mi < S / 16; ++mi)
#pragma unroll
            for (int i = 0; i < 4; ++i) st[mi][i] = sbase[(size_t) (mi * 16 + g + (i / 2) * 8) * rs + (i % 2)];
        const float scale = rsqrtf((float) S);
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % G16_STAGES;
            g16_bar_wait(&sm.full[slot], (chunk / G16_STAGES) & 1);
            if (lane == 0 && chunk >= G16_STAGES) g16_bar_wait(&sm.empty[slot], ((chunk / G16_STAGES) - 1) & 1);
            const G16Shared::Stage& sg = sm.stage[slot];
            const G16Ctl& p = sg.ctl;
            float pred[4] = {}, hist[4] = {};
#pragma unroll
            for (int mi = 0; mi < S / 16; ++mi) {
                unsigned ka[4], qa[4];
                const int kq = mi * 16;
                g16_ldm_x4(ka, g16_sa(sg.qk.k + g16_vidx((lane & 7) + ((lane >> 3) & 1) * 8, kq + (lane >> 4) * 8)));
                g16_ldm_x4(qa, g16_sa(sg.qk.q + g16_vidx((lane & 7) + ((lane >> 3) & 1) * 8, kq + (lane >> 4) * 8)));
                const unsigned b0 = g16_tr_pair(st[mi][0], st[mi][1]), b1 = g16_tr_pair(st[mi][2], st[mi][3]);
                g16_mma_bf16(pred, ka, b0, b1);
                g16_mma_bf16(hist, qa, b0, b1);
            }
            const int col = warp * 8 + 2 * t4;
            const float2 v0 = *reinterpret_cast<const float2*>(sg.value + g * G16_DV + col);
            const float2 v1 = *reinterpret_cast<const float2*>(sg.value + (g + 8) * G16_DV + col);
            const float r[4] = {v0.x - p.prefix[g] * pred[0], v0.y - p.prefix[g] * pred[1],
                                v1.x - p.prefix[g + 8] * pred[2], v1.y - p.prefix[g + 8] * pred[3]};
            float delta[4] = {};
            g16_warp_product(delta, r, p.solve, lane);
            hist[0] *= p.prefix[g];
            hist[1] *= p.prefix[g];
            hist[2] *= p.prefix[g + 8];
            hist[3] *= p.prefix[g + 8];
            g16_warp_product(hist, delta, p.mqk, lane);
            {   // the output rows g and g + 8 of the chunk
                const int t0 = chunk * G16_CH + g;
                float* o = y + (size_t) t0 * HV * S + head * S + vstart + col;
                if (t0 < tokens) *reinterpret_cast<float2*>(o) = make_float2(hist[0] * scale, hist[1] * scale);
                if (t0 + 8 < tokens) *reinterpret_cast<float2*>(o + (size_t) 8 * HV * S) = make_float2(hist[2] * scale, hist[3] * scale);
            }
            const unsigned d0 = g16_tr_pair(delta[0] * p.suffix[g], delta[1] * p.suffix[g]);
            const unsigned d1 = g16_tr_pair(delta[2] * p.suffix[g + 8], delta[3] * p.suffix[g + 8]);
            const float decay = p.prefix[G16_CH - 1];
#pragma unroll
            for (int mi = 0; mi < S / 16; ++mi) {
#pragma unroll
                for (int i = 0; i < 4; ++i) st[mi][i] *= decay;
                unsigned af[4];
                g16_ldm_x4_t(af, g16_sa(sg.qk.k + g16_vidx((lane & 7) + (lane >> 4) * 8, mi * 16 + ((lane >> 3) & 1) * 8)));
                g16_mma_bf16(st[mi], af, d0, d1);
            }
            __syncwarp();
            // no arrive the producer never waits for: a phase left pending at exit is what synccheck reports
            if (lane == 0 && chunk + G16_STAGES < chunks) g16_bar_arrive(&sm.empty[slot]);
        }
#pragma unroll
        for (int mi = 0; mi < S / 16; ++mi)
#pragma unroll
            for (int i = 0; i < 4; ++i) sbase[(size_t) (mi * 16 + g + (i / 2) * 8) * rs + (i % 2)] = st[mi][i];
    }
    __syncthreads();   // no warp leaves while another still uses the block's barriers
#else
    __trap();
#endif
}

// the packets' scratch for one super-block, one a device, allocated on first use and kept (as gdn_chunk_scratch)
struct G16Scratch {
    G16Qk* qk;
    G16Ctl* ctl;
};
inline G16Scratch gdn_c16_scratch() {
    static G16Scratch bufs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return {}; }
    if (bufs[dev].qk == nullptr) {
        constexpr int nch = G16_SB / G16_CH;
        void* p = nullptr;
        const size_t qb = sizeof(G16Qk) * (size_t) HK * nch, cb = sizeof(G16Ctl) * (size_t) HV * nch;
        if (cudaMalloc(&p, qb + cb) != cudaSuccess) { cudaGetLastError(); return {}; }
        bufs[dev].qk = static_cast<G16Qk*>(p);
        bufs[dev].ctl = reinterpret_cast<G16Ctl*>(static_cast<unsigned char*>(p) + qb);
    }
    return bufs[dev];
}

// STRATA_GDN_FUSED16=1: the whole recurrence of T tokens (y unnormalized, [T][HV][S]; the state updated in place).  An
// error return means nothing was launched: the card is below sm_80, its shared memory is too small, or the scratch
// could not be had.
cudaError_t gdn_rec_c16(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                        cudaStream_t s) {
    if (T <= 0) return cudaSuccess;
    {
        int dev = 0, major = 0, smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            cudaGetLastError();
            return cudaErrorNotSupported;
        }
        if (strata::cc_major_of(major) < 8 || (size_t) strata::smem_optin_of(smem) < kG16ScanSmem) return cudaErrorNotSupported;
    }
    const G16Scratch sc = gdn_c16_scratch();
    if (sc.qk == nullptr) return cudaErrorMemoryAllocation;
    {   // once a device
        static bool attrs[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attrs[dev]) {
            cudaFuncSetAttribute(gdn_c16_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kG16ScanSmem);
            attrs[dev] = true;
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += G16_SB) {
        const int tokens = (int) std::min<int64_t>(G16_SB, T - t0);
        const int chunks = (tokens + G16_CH - 1) / G16_CH;
        gdn_c16_prep_kernel<<<(unsigned) (HK * chunks), 256, 0, s>>>(h + t0 * C, gate + t0 * HV, beta + t0 * HV, sc.qk, sc.ctl,
                                                                     tokens, chunks);
        gdn_c16_scan_kernel<<<(unsigned) (HV * (S / G16_DV)), G16_THREADS, kG16ScanSmem, s>>>(
            state, h + t0 * C, sc.qk, sc.ctl, y + t0 * (int64_t) HV * S, tokens, chunks);
    }
    return cudaSuccess;
}
#endif
