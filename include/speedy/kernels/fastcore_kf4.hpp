// include/speedy/kernels/fastcore_kf4.hpp - the fast core's expert format: 4-bit codes on the 16-level "kf" grid, one fp16 scale
// per 128 weights, stored in the order the tensor cores read (host + device code, the same bits on both).

#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define KF4_HD __host__ __device__ __forceinline__
#else
#define KF4_HD inline
#endif

namespace speedy::kernels::fc::kf4 {

// One group = 128 ff units: gate_up (256 rows x 2048, gate and up rows interleaved by 8), then down (2048 rows x 128).
inline constexpr int kH = 2048, kG = 128;
inline constexpr size_t kGuCodes = (size_t) 2 * kG * kH / 2, kGuScales = (size_t) 2 * kG * (kH / 128) * 2,
                        kDnCodes = (size_t) kH * kG / 2, kDnScales = (size_t) kH * 2,
                        kBytes = kGuCodes + kGuScales + kDnCodes + kDnScales;
static_assert(kBytes == 405504 && kBytes % 256 == 0);

// Float steps one IEEE operation at a time: the host and the device must pick the same codes.
KF4_HD float mul(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
KF4_HD float add(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
KF4_HD float quot(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
KF4_HD uint32_t bits_of(float f) { union { float f; uint32_t u; } v; v.f = f; return v.u; }
KF4_HD float float_of(uint32_t u) { union { uint32_t u; float f; } v; v.u = u; return v.f; }
KF4_HD float absf(float a) { return float_of(bits_of(a) & 0x7fffffffu); }
KF4_HD float from_half(uint32_t h) {
    const uint32_t e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? mul((float) m, 5.9604644775390625e-08f) : float_of(((e + 112) << 23) | (m << 13));
    return (h & 0x8000u) ? -v : v;
}
KF4_HD uint32_t to_half(float f) {   // round to nearest even; finite input below 65520
    const uint32_t u = bits_of(f), sign = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a < 0x38800000u) return sign | (bits_of(add(float_of(a), 0.5f)) - 0x3f000000u);   // subnormal: 0.5's ulp is 2^-24
    return sign | ((a + 0x0fffu + ((a >> 13) & 1u) - 0x38000000u) >> 13);
}

// The grid: sign and 8 magnitudes (8 x level, fp16), no zero.  A code c: 0..7 = -magnitude 7 - c, 8..15 = +magnitude c - 8.
KF4_HD uint32_t level_half(int m) {
    constexpr uint16_t v[8] = {0x35e3, 0x3c78, 0x3f99, 0x417a, 0x4354, 0x44bb, 0x4610, 0x4800};
    return v[m];
}
KF4_HD float level(int m) {
    constexpr float v[8] = {0.36791992f, 1.1171875f, 1.8994141f, 2.7382812f, 3.6640625f, 4.7304688f, 6.0625f, 8.0f};
    return v[m];
}
KF4_HD float value_of(int code) { return code < 8 ? -level(7 - code) : level(code - 8); }
KF4_HD int nearest(float v) {   // v in units of the scale; 0 takes +magnitude 0
    const float a = absf(v);
    int m = 0;
    for (int i = 0; i < 7; ++i) m += a > mul(add(level(i), level(i + 1)), 0.5f);
    return v < 0.0f ? 7 - m : 8 + m;
}

// 128 weights -> the fp16 scale and codes: the candidate of the official A-KF scale search (absmax x clip ratio) with the least squared error
KF4_HD uint32_t quantize128(const float* x, uint8_t* code) {
    constexpr float clip[11] = {1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.72f, 0.875f, 0.8225f, 0.77f};
    float amax = 0.0f;
    for (int i = 0; i < kG; ++i) { const float a = absf(x[i]); if (a > amax) amax = a; }
    uint32_t best = 0;
    float be = 0.0f;
    for (int c = 0; c < 11 && amax > 1e-12f; ++c) {
        const uint32_t h = to_half(mul(mul(amax, clip[c]), 0.125f));
        const float s = from_half(h);
        if (s == 0.0f) continue;
        float e = 0.0f;
        for (int i = 0; i < kG; ++i) {
            const float r = add(x[i], -mul(s, value_of(nearest(quot(x[i], s)))));
            e = add(e, mul(r, r));
        }
        if (best == 0 || e < be) { be = e; best = h; }
    }
    const float s = from_half(best);
    for (int i = 0; i < kG; ++i) code[i] = (uint8_t) (best ? nearest(quot(x[i], s)) : 8);
    return best;
}

// 128 weights -> the fp16 scale and 6-bit codes c = w + 32, x = w * scale, w = -32 .. 31:
// the best of 12 clip ratios and both signs
KF4_HD int nearest_i6(float v) {
    const float a = v < -32.0f ? -32.0f : v > 31.0f ? 31.0f : v;
    const int n = (int) (a < 0 ? add(a, -0.5f) : add(a, 0.5f));
    return n + 32;
}
KF4_HD uint32_t quantize128_i6(const float* x, uint8_t* code) {
    float amax = 0.0f;
    for (int i = 0; i < kG; ++i) { const float a = absf(x[i]); if (a > amax) amax = a; }
    uint32_t best = 0;
    float be = 0.0f;
    for (int c = 0; c < 24 && amax > 1e-12f; ++c) {
        const uint32_t h = to_half(mul(mul(amax, add(1.04f, -mul(0.02f, (float) (c % 12)))), 1.0f / 32.0f)) | (c < 12 ? 0u : 0x8000u);
        const float s = from_half(h);
        if (s == 0.0f) continue;
        float e = 0.0f;
        for (int i = 0; i < kG; ++i) {
            const float r = add(x[i], -mul(s, (float) (nearest_i6(quot(x[i], s)) - 32)));
            e = add(e, mul(r, r));
        }
        if (best == 0 || e < be) { be = e; best = h; }
    }
    const float s = from_half(best);
    for (int i = 0; i < kG; ++i) code[i] = (uint8_t) (best ? nearest_i6(quot(x[i], s)) : 32);
    return best;
}

// Where weight (row, k) of a matrix with K columns lies.  A tile of 16 rows x 64 k is 32 lanes x 4 words; word q of a lane feeds
// tensor-core step q (16 k): rows g and g + 8, k = 16 q + 2 t + {0, 1, 8, 9}.  In the word a 3-bit magnitude and a sign per weight.
struct Slot { size_t word; int mag, sign; };
KF4_HD Slot slot_of(int row, int k, int K) {
    const int lane = (row & 7) * 4 + ((k >> 1) & 3), hi = (k >> 3) & 1, kk = ((row >> 3) & 1) * 2 + (k & 1);
    const size_t tile = (size_t) (row >> 4) * (K / 64) + (k >> 6);
    return {(tile * 32 + lane) * 4 + ((k >> 4) & 3), 16 * hi + 4 * kk, 8 * kk + (hi ? 3 : 7)};
}
KF4_HD uint32_t place(const Slot& s, int code) {
    const uint32_t neg = code < 8, m = neg ? 7 - code : code - 8;
    return (m << s.mag) | (neg << s.sign);
}
KF4_HD int code_at(uint32_t w, const Slot& s) {
    const int m = (int) ((w >> s.mag) & 7);
    return ((w >> s.sign) & 1) ? 7 - m : 8 + m;
}
KF4_HD size_t scale_at(int row, int k, int K) { return (size_t) (row >> 4) * (K / 128) * 16 + (k >> 7) * 16 + (row & 15); }
// gate_up's row of gate (up = 0) or up (1) unit i of the group
KF4_HD int gu_row(int up, int i) { return (i >> 3) * 16 + up * 8 + (i & 7); }

// 128 weights of a GGUF block, in GGUF's layouts.  A block here is what one step in a row takes: the 256 weights of Q4_K / Q5_K / Q6_K /
// IQ4_XS (half 0 or 1), or 128 weights in smaller blocks (half 0): four of Q5_1 / Q8_0 / IQ4_NL, two of Q2_0.
KF4_HD void gguf128(int type, const uint8_t* b, int half, float* x) {
    if (type == 42) {
        for (int i = 0; i < 128; ++i) {
            const uint8_t* p = b + (i >> 6) * 18;
            const int j = i & 63;
            x[i] = mul((float) (((p[2 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1), from_half(p[0] | (uint32_t) p[1] << 8));
        }
        return;
    }
    if (type == 7 || type == 8) {
        for (int i = 0; i < 128; ++i) {
            const uint8_t* p = b + (i >> 5) * (type == 7 ? 24 : 34);
            const int j = i & 31;
            const float d = from_half(p[0] | (uint32_t) p[1] << 8);
            if (type == 8) x[i] = mul((float) (int8_t) p[2 + j], d);
            else x[i] = add(mul((float) (((p[8 + (j & 15)] >> (j >> 4 << 2)) & 15) | ((p[4 + (j >> 3)] >> (j & 7)) & 1) << 4), d),
                            from_half(p[2] | (uint32_t) p[3] << 8));
        }
        return;
    }
    if (type == 20 || type == 23) {   // the same 16 levels; IQ4_XS: one fp16 scale for 256 weights and 6 bits for each run of 32
        constexpr float level[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        for (int i = 0; i < 128; ++i) {
            const int r = i >> 5, j = i & 31, run = 4 * half + r;
            const uint8_t* q = type == 20 ? b + 18 * r + 2 : b + 8 + 16 * run;
            float s = from_half(type == 20 ? b[18 * r] | (uint32_t) b[18 * r + 1] << 8 : b[0] | (uint32_t) b[1] << 8);
            if (type == 23) {
                const int lo = (b[4 + (run >> 1)] >> (4 * (run & 1))) & 15, hi = ((b[2] | (uint32_t) b[3] << 8) >> (2 * run)) & 3;
                s = mul(s, (float) ((lo | hi << 4) - 32));
            }
            x[i] = mul(s, level[(q[j & 15] >> (j >> 4 << 2)) & 15]);
        }
        return;
    }
    if (type == 14) {
        const float d = from_half(b[208] | (uint32_t) b[209] << 8);
        const uint8_t *ql = b + 64 * half, *qh = b + 128 + 32 * half, *sc = b + 192 + 8 * half;
        for (int i = 0; i < 128; ++i) {
            const int j = i & 31, p = i >> 5, lo = (ql[(p & 1) * 32 + j] >> (p & 2 ? 4 : 0)) & 15, q = lo | ((qh[j] >> (2 * p)) & 3) << 4;
            x[i] = mul(mul(d, (float) (int8_t) sc[i >> 4]), (float) (q - 32));
        }
        return;
    }
    const float d = from_half(b[0] | (uint32_t) b[1] << 8), dm = from_half(b[2] | (uint32_t) b[3] << 8);
    const uint8_t* s = b + 4;
    for (int i = 0; i < 128; ++i) {
        const int c = 2 * half + (i >> 6), hi = (i >> 5) & 1, j = i & 31, sb = 2 * c + hi;   // 64-run, nibble, byte, 32-run
        const int sc = sb < 4 ? s[sb] & 63 : (s[sb + 4] & 15) | (s[sb - 4] >> 6) << 4;
        const int mn = sb < 4 ? s[sb + 4] & 63 : (s[sb + 4] >> 4) | (s[sb] >> 6) << 4;
        int q;
        if (type == 12) q = (b[16 + 32 * c + j] >> (4 * hi)) & 15;
        else q = ((b[48 + 32 * c + j] >> (4 * hi)) & 15) | ((b[16 + j] >> sb) & 1) << 4;
        x[i] = add(mul(mul(d, (float) sc), (float) q), -mul(dm, (float) mn));
    }
}
KF4_HD int gguf_block_bytes(int type) { return type == 42 ? 36 : type == 7 ? 96 : type == 8 ? 136 : type == 12 ? 144 : type == 13 ? 176 : type == 20 ? 72 : type == 23 ? 136 : 210; }
KF4_HD int gguf_block_runs(int type) { return type == 7 || type == 8 || type == 20 || type == 42 ? 1 : 2; }   // 128-weight runs in a block
inline int gguf_type(const char* name) {   // the expert types the fast core reads, 0: not one of them
    constexpr struct { const char* n; int t; } k[8] = {{"IQ4_NL", 20}, {"IQ4_XS", 23}, {"Q2_0", 42}, {"Q5_1", 7}, {"Q8_0", 8}, {"Q4_K", 12}, {"Q5_K", 13}, {"Q6_K", 14}};
    for (const auto& x : k) if (!strcmp(name, x.n)) return x.t;
    return 0;
}

// Unit u of group g: one run of 128 weights.  Units 0..4095 are gate_up (row x 16 runs), 4096..6143 the down rows.
inline constexpr int kUnits = 2 * kG * (kH / 128) + kH;
struct Unit { int part, src_row, src_col, row, k, K; };   // part 0 gate, 1 up, 2 down; source position; place in the group's matrix
KF4_HD Unit unit_of(int u, int g) {
    if (u >= 4096) { const int r = u - 4096; return {2, r, kG * g, r, 0, kG}; }
    const int i = u >> 5, up = (u >> 4) & 1, run = u & 15;
    return {up, kG * g + i, run * 128, gu_row(up, i), run * 128, kH};
}
}  // namespace speedy::kernels::fc::kf4
