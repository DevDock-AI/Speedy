// src/fastcore/kernels_embed.cuh - part of core_kernels.cuh (included there, inside namespace speedy::fastcore)

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ unsigned fkey(float f) {  // order-preserving float -> uint (larger float, larger key)
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float kfloat(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}


template <int NT>
__device__ __forceinline__ float block_sum(float v, float* sh) {  // NT threads, sh >= 32 floats
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < NT / 32; i++) r += sh[i];
    return r;
}
template <int NT>
__device__ __forceinline__ float block_max(float v, float* sh) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = -INFINITY;
    for (int i = 0; i < NT / 32; i++) r = fmaxf(r, sh[i]);
    return r;
}

// ------------------------------------------------------------------ multimodal prompts
// Image rows: device-side ids >= kImgToken select rows of the image embedding table (vision encoder output, mapped
// host memory; CardCore::set_image_table) in place of the token embedding, for the trunk and the MTP input.
__device__ const bf16* g_img = nullptr;
__device__ __forceinline__ const bf16* emb_row(const bf16* emb, int tok) {
    return tok >= kImgToken ? g_img + (size_t)(tok - kImgToken) * H : emb + (size_t)tok * H;
}
// Qwen M-RoPE positions (CardCore::set_rope_slot / set_rope_chunk): rows of a multimodal prompt chunk take the (t, h, w)
// position of their table row, every other cache index p of slot s the text position p + shift(s) (text after
// images; 0 for text-only sequences, so text rows are bit-identical to the plain RoPE). The bound slot (cur) serves
// the single-sequence kernels, del[slot] the batched ones.
struct MmPos {
    const int* cur = nullptr;  // [2] bound slot, its shift
    const int* del = nullptr;  // [slots] shift
    const int* tab = nullptr;  // [3 + 3 * rows]: rows, first cache index, slot (-1: none), then (t, h, w) per row
};
__device__ MmPos g_mm;
// YaRN RoPE scaling (opt-in, CardCore::set_yarn): per-frequency inverse frequencies (NTK-by-parts blend of the
// interpolated / extrapolated ones) and the attention factor; on = 0 keeps the native RoPE
struct YarnTab {
    int on = 0;
    float m = 1.f;
    float inv[ROT / 2] = {};
};
__device__ YarnTab g_yarn;
// FC_KV4_EMU (compile-time, off in the engine; tools/mb/kv4_rt.cu and gate builds define it): the FP8 writer can round
// rows through the 4-bit format (SPEEDY_FC_KV4_EMU, ); without it the default FP8 k_qsa_prep is master's
#ifndef FC_KV4_EMU
#define FC_KV4_EMU 0
#endif
#if FC_KV4_EMU
// SPEEDY_FC_KV4_EMU (quality gate only, ): the KV writer rounds each K / V row through the planned 4-bit format
// before the fp8 store: randomised 256-point Hadamard, groups of 32 with fp16 scales, 16 levels at half offsets
// ((n - 7.5) s, n = 0..15), the best of 4 clip ratios, then rotated back. Bit 0: K, bit 1: V, bit 2: no rotation,
// bit 3: 256 levels instead of 16 (sanity check of the rotation path: KL ~ fp8's own rounding), bit 4: V without
// rotation (K rotated: q.k needs no rotate-back; V rotated needs it before the output gate)
__device__ int g_kv4emu;
#endif
// angle of rotary frequency i (of ROT / 2) at cache index pos of slot `slot` (-1: the bound slot). Interleaved
// sections 11/11/10: frequency i uses the h position if i % 3 == 1, w if i % 3 == 2 (i < 30), else t
__device__ __forceinline__ float rope_freq(int pos, int i, int slot = -1) {
    int rp = pos;
    const MmPos m = g_mm;
    if (m.cur) {
        const int s = slot < 0 ? m.cur[0] : slot;
        const int r = pos - m.tab[1];
        if (m.tab[2] == s && r >= 0 && r < m.tab[0]) rp = m.tab[3 + 3 * r + (i % 3 == 1 ? 1 : (i % 3 == 2 && i < 30 ? 2 : 0))];
        else rp = pos + (slot < 0 ? m.cur[1] : m.del[slot]);
    }
    if (g_yarn.on) return (float)rp * g_yarn.inv[i];
    return (float)rp * powf((float)THETA, -2.f * i / ROT);
}
// sin / cos of a RoPE angle. YaRN (opt-in, SPEEDY_FC_YARN / a context above 262,144): the fp32 angle reduced in double
// (the fast-math sincosf loses the phase of the high-frequency dims at 1M positions), times the attention factor
// (mscale) on both q and k as the reference applies it to cos / sin; off: the plain sincosf (bit-identical)
__device__ __forceinline__ void rope_sc(float f, float* sn, float* cs) {
    if (g_yarn.on) {
        double s, c;
        sincos((double)f, &s, &c);
        *sn = (float)s * g_yarn.m;
        *cs = (float)c * g_yarn.m;
        return;
    }
    sincosf(f, sn, cs);
}

// ------------------------------------------------------------------ embedding
// R[t][i * H + d] = embed[tok][d] for the 4 streams (embed: mapped host memory)
__global__ void k_embed(const bf16* __restrict__ emb, const int* __restrict__ tok, float* __restrict__ R) {
    const int t = blockIdx.x;
    const bf16* e = emb_row(emb, tok[t]);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(e[d]);
#pragma unroll
        for (int i = 0; i < HC; i++) R[(size_t)t * RW + i * H + d] = v;
    }
}

// ------------------------------------------------------------------ MTP input
// blockIdx.y == 0: en[t] = bf16(rms(embed[tok]) * (1 + we)); y = 1..4: hn[t * 4 + s] = bf16(rms(h[t][s]) * (1 + wh[s]))
static_assert(H % 256 == 0, "k_mtp_prep: 256 threads x H / 256 columns");
__global__ void k_mtp_prep(const bf16* __restrict__ emb, const int* __restrict__ tok, const float* __restrict__ h,
                           const bf16* __restrict__ we, const bf16* __restrict__ wh, bf16* __restrict__ en,
                           bf16* __restrict__ hn) {
    __shared__ float sh[32];
    const int t = blockIdx.x, y = blockIdx.y;
    float v[H / 256];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        const int d = threadIdx.x + j * 256;
        v[j] = y == 0 ? __bfloat162float(emb_row(emb, tok[t])[d]) : h[(size_t)t * RW + (y - 1) * H + d];
        ss += v[j] * v[j];
    }
    ss = block_sum<256>(ss, sh);
    const float r = rsqrtf(ss / H + EPS);
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        const int d = threadIdx.x + j * 256;
        if (y == 0) en[(size_t)t * H + d] = __float2bfloat16(v[j] * r * (1.f + __bfloat162float(we[d])));
        else hn[((size_t)t * HC + y - 1) * H + d] = __float2bfloat16(v[j] * r * (1.f + __bfloat162float(wh[(y - 1) * H + d])));
    }
}
// R[t][s] = fc_embedding(en[t]) + fc_hidden(hn[t][s])
__global__ void k_mtp_comb(const float* __restrict__ fe, const float* __restrict__ fh, float* __restrict__ R) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < H; d += blockDim.x)
#pragma unroll
        for (int s = 0; s < HC; s++) R[(size_t)t * RW + s * H + d] = fe[(size_t)t * H + d] + fh[((size_t)t * HC + s) * H + d];
}

