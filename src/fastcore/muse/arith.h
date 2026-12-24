// The number formats of Muse, one text for host and cards (no CUDA names): fp16, activations in INT8 with one scale per row, 4-bit weights with an offset, 4-bit K/V. tests/fastcore/muse_arith_test.cpp.
// From the model's qat_quantization_spec.json; the formulas there are in fp32 with fp16 scales, rounding to nearest, ties to even. Only + - * /, comparisons and bit operations: the same bits everywhere.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#define MUSE_HD __host__ __device__ __forceinline__
#else
#define MUSE_HD inline
#endif

namespace muse {
MUSE_HD uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
MUSE_HD float of_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
MUSE_HD float from_half(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16, e = h >> 10 & 31, m = h & 0x3ff;
    if (e == 31) return of_bits(s | 0x7f800000u | m << 13);
    if (e) return of_bits(s | (e + 112) << 23 | m << 13);
    const float v = (float) m * 5.9604644775390625e-8f;      // m 2^-24
    return s ? -v : v;
}
MUSE_HD uint16_t to_half(float f) {            // to nearest, ties to even; too large: infinity
    const uint32_t u = bits_of(f), s = u >> 16 & 0x8000, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (s | 0x7c00 | (a > 0x7f800000u ? 0x200 : 0));
    if (a >= 0x477ff000u) return (uint16_t) (s | 0x7c00);    // 65,520 and more
    if (a < 0x38800000u) {                     // below 2^-14: steps of 2^-24. The sum's last bit is one such step, so the addition rounds
        const float r = of_bits(a) + 0.5f;
        return (uint16_t) (s | (bits_of(r) - 0x3f000000u));
    }
    const uint32_t r = a - 0x38000000u, h = r >> 13, rest = r & 0x1fff;
    return (uint16_t) (s | (h + (rest > 0x1000 || (rest == 0x1000 && (h & 1)))));
}
MUSE_HD float round_half(float f) { return from_half(to_half(f)); }
// to the nearest whole number, ties to even, for |x| < 2^22
MUSE_HD int round_even(float x) { return (int) (bits_of(x + 12582912.f) - 0x4b400000u); }

// ---- activations: codes -127 .. 127, one scale per row (over the whole row, on both cards)
MUSE_HD float act_scale(float amax) { const float s = amax / 127.f; return round_half(s > 5.9604644775390625e-8f ? s : 5.9604644775390625e-8f); }
MUSE_HD int act_code(float x, float scale) { const int q = round_even(x / scale); return q < -127 ? -127 : q > 127 ? 127 : q; }

// ---- weights: code 0 .. 15, w = (code + offset) scale. A row of the product over a group: scale (sum of code x + offset sum of x), both sums whole numbers with INT8 inputs
MUSE_HD float group_part(int code_x, int sum_x, uint16_t scale, uint16_t offset) { return from_half(scale) * ((float) code_x + from_half(offset) * (float) sum_x); }
// what every product on the cards does, one row or many: the groups one after the other, each added with one rounding. The same bits whatever the number of rows
MUSE_HD float group_add(float acc, float code_x, float sum_x, float scale, float offset) { return fmaf(scale, fmaf(offset, sum_x, code_x), acc); }

// ---- K/V of the global layers: groups of 32 values, 16 bytes of codes (low nibble first), fp16 scale and offset
struct Kv4 { uint8_t code[16]; uint16_t scale, offset; };
static_assert(sizeof(Kv4) == 20, "32 values in 20 bytes");
MUSE_HD uint16_t kv4_scale(float lo, float hi) {
    float s = hi - lo;
    s = (s > 0.f ? s : hi < 0.f ? -hi : hi) / 15.f;
    return to_half(s > 5.9604644775390625e-8f ? s : 5.9604644775390625e-8f);
}
MUSE_HD int kv4_code(float x, float scale, float offset) { const float v = x / scale - offset; return v > 15.f ? 15 : v > 0.f ? round_even(v) : 0; }
MUSE_HD Kv4 kv4_pack(const float* x) {
    float lo = x[0], hi = x[0];
    for (int i = 1; i < 32; i++) lo = x[i] < lo ? x[i] : lo, hi = x[i] > hi ? x[i] : hi;
    Kv4 g;
    g.scale = kv4_scale(lo, hi);
    const float sc = from_half(g.scale);
    g.offset = to_half(lo / sc);
    const float of = from_half(g.offset);
    for (int i = 0; i < 16; i++) g.code[i] = (uint8_t) (kv4_code(x[2 * i], sc, of) | kv4_code(x[2 * i + 1], sc, of) << 4);
    return g;
}
MUSE_HD float kv4_get(const Kv4& g, int i) { return ((float) (g.code[i >> 1] >> (i & 1) * 4 & 15) + from_half(g.offset)) * from_half(g.scale); }

// bf16, to nearest, ties to even
MUSE_HD uint16_t to_bf16(float f) { const uint32_t u = bits_of(f); return (uint16_t) ((u + 0x7fffu + (u >> 16 & 1u)) >> 16); }
MUSE_HD float from_bf16(uint32_t b) { return of_bits(b << 16); }

MUSE_HD float soft_cap(float z) { return 20.f * tanhf(z * (0.19611613513818404f / 20.f)); }      // the head's values -> logits
}  // namespace muse
