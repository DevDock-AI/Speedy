// The 6-bit form's kernel for processors with AVX2, FMA and F16C (host_experts.hpp). Its products are the plain code's, bit for bit;
// SiLU's exponential is another one, so activations may differ in their last bits.
// Both kernels read a group front to back once and keep the sums of 16 rows beside it: main memory sets the pace, not the arithmetic.
#include "host_experts.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__)
#pragma GCC target("avx2,fma,f16c")
#define FC_INLINE inline __attribute__((always_inline))
#else
#include <intrin.h>
#define FC_INLINE __forceinline
#endif
#include <immintrin.h>

#include <algorithm>

namespace fc_host {
namespace {

FC_INLINE __m256i load(const void* p) { return _mm256_loadu_si256((const __m256i*)p); }

// 64 weights of two rows (g, g + 8 of a tile), as codes 0 to 63 in 16 bits. a: columns with bit 3 clear, b: set (place())
struct Codes { __m256i a[2], b[2]; };
struct Masks { __m256i low, byte, stay, move; };
FC_INLINE Masks masks() {
    return {_mm256_set1_epi8(15), _mm256_set1_epi16(255), _mm256_set1_epi64x(0x3000300000300030ll), _mm256_set1_epi64x(0x0030003030003000ll)};
}
FC_INLINE Codes codes(__m256i low, __m256i high, const Masks& m) {
    const __m256i first = _mm256_or_si256(_mm256_and_si256(low, m.low),
        _mm256_or_si256(_mm256_and_si256(high, m.stay), _mm256_and_si256(_mm256_slli_epi32(high, 4), m.move)));
    const __m256i second = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(low, 4), m.low),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(high, 2), m.stay), _mm256_and_si256(_mm256_slli_epi32(high, 2), m.move)));
    return {{_mm256_and_si256(first, m.byte), _mm256_and_si256(second, m.byte)}, {_mm256_srli_epi16(first, 8), _mm256_srli_epi16(second, 8)}};
}
// the high bits of 128 weights for the two halves of their low ones
FC_INLINE __m256i high_half(__m256i h, int half) {
    return _mm256_permutevar8x32_epi32(h, half ? _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7) : _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
}
// 128 columns of two rows times those of N inputs
template <int N>
FC_INLINE void products(const char* low, const char* high, size_t next_low, size_t next_high, const int16_t* const* x, const Masks& m, __m256i (&sum)[2][N]) {
    for (int c = 0; c < 2; c++) {
        const __m256i h = load(high + c * next_high);
        for (int half = 0; half < 2; half++) {
            const Codes w = codes(load(low + c * next_low + 32 * half), high_half(h, half), m);
            for (int i = 0; i < N; i++) {
                const __m256i xa = load(x[i] + 64 * c + 32 * half), xb = load(x[i] + 64 * c + 32 * half + 16);
                for (int k = 0; k < 2; k++)
                    sum[k][i] = _mm256_add_epi32(sum[k][i], _mm256_add_epi32(_mm256_madd_epi16(w.a[k], xa), _mm256_madd_epi16(w.b[k], xb)));
            }
        }
    }
}
// the codes are 32 too large
FC_INLINE __m256i minus_32(int total) { return _mm256_zextsi128_si256(_mm_cvtsi32_si128(-32 * total)); }
FC_INLINE __m256i across(const __m256i (&v)[8]) {  // the sum of each
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}
FC_INLINE void ahead(const char* low, const char* high) {
    _mm_prefetch(low + 3072, _MM_HINT_T0);
    _mm_prefetch(high + 1536, _MM_HINT_T0);
}

// the first bytes of a piece, that ahead() is too late for, and no further than the piece goes
FC_INLINE void first(const char* low, const char* high, size_t bytes) {
    for (size_t b = 0; b < std::min<size_t>(bytes, 3072); b += 64) _mm_prefetch(low + b, _MM_HINT_T0);
    for (size_t b = 0; b < std::min<size_t>(bytes, 3072) / 2; b += 64) _mm_prefetch(high + b, _MM_HINT_T0);
}

template <int N>
void gate_up_rows(const char* group, int width, const Rows16& in, const int* rows, int u0, int u1, float* out) {
    const Six at(width);
    const Masks m = masks();
    const int parts = width / 128;
    first(group + (size_t)(u0 / 8) * parts * 1024, group + at.gate_high + (size_t)(u0 / 8) * parts * 512, (size_t)(u1 - u0) / 8 * parts * 1024);
    for (int tile = u0 / 8; tile < u1 / 8; tile++) {
        const char *low = group + (size_t)tile * parts * 1024, *high = group + at.gate_high + (size_t)tile * parts * 512;
        const char* scales = group + at.gate_scales + (size_t)tile * parts * 32;
        __m256 sum[2][N];
        for (auto& k : sum) for (auto& s : k) s = _mm256_setzero_ps();
        for (int q = 0; q < parts; q++, low += 1024, high += 512, scales += 32) {
            const int16_t* x[N];
            for (int i = 0; i < N; i++) x[i] = in.x + (size_t)rows[i] * in.stride + (size_t)q * 128;
            __m256i whole[2][N][8];
            for (int g = 0; g < 8; g++) {
                ahead(low + 64 * g, high + 32 * g), ahead(low + 512 + 64 * g, high + 256 + 32 * g);
                __m256i s[2][N];
                for (int i = 0; i < N; i++) s[0][i] = s[1][i] = minus_32(in.total[(size_t)rows[i] * in.parts + q]);
                products<N>(low + 64 * g, high + 32 * g, 512, 256, x, m, s);
                for (int k = 0; k < 2; k++) for (int i = 0; i < N; i++) whole[k][i][g] = s[k][i];
            }
            for (int k = 0; k < 2; k++) {
                const __m256 sw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(scales + 16 * k)));
                for (int i = 0; i < N; i++) {
                    const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(across(whole[k][i])), _mm256_set1_ps(in.scale[(size_t)rows[i] * in.parts + q]));
                    sum[k][i] = _mm256_fmadd_ps(v, sw, sum[k][i]);
                }
            }
        }
        for (int i = 0; i < N; i++) for (int k = 0; k < 2; k++) _mm256_storeu_ps(out + (size_t)(2 * i + k) * kSlice + tile * 8, sum[k][i]);
    }
}
template <int N>
void down_rows(const char* group, int width, const Rows16& act, int c0, int c1, float* const* sum) {
    const Six at(width);
    const Masks m = masks();
    const int16_t* x[N];
    for (int i = 0; i < N; i++) x[i] = act.x + (size_t)i * act.stride;
    first(group + at.down + (size_t)(c0 / 16) * 1024, group + at.down_high + (size_t)(c0 / 16) * 512, (size_t)(c1 - c0) / 16 * 1024);
    for (int tile = c0 / 16; tile < c1 / 16; tile++) {
        const char *low = group + at.down + (size_t)tile * 1024, *high = group + at.down_high + (size_t)tile * 512, *scales = group + at.down_scales + (size_t)tile * 32;
        __m256i whole[2][N][8];
        for (int g = 0; g < 8; g++) {
            ahead(low + 64 * g, high + 32 * g), ahead(low + 512 + 64 * g, high + 256 + 32 * g);
            __m256i s[2][N];
            for (int i = 0; i < N; i++) s[0][i] = s[1][i] = minus_32(act.total[i]);
            products<N>(low + 64 * g, high + 32 * g, 512, 256, x, m, s);
            for (int k = 0; k < 2; k++) for (int i = 0; i < N; i++) whole[k][i][g] = s[k][i];
        }
        for (int k = 0; k < 2; k++) {
            const __m256 sw = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(scales + 16 * k)));
            for (int i = 0; i < N; i++) {
                float* to = sum[i] + tile * 16 - c0 + 8 * k;
                const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(across(whole[k][i])), _mm256_set1_ps(act.scale[i]));
                _mm256_storeu_ps(to, _mm256_fmadd_ps(v, sw, _mm256_loadu_ps(to)));
            }
        }
    }
}
void gate_up(const char* group, int width, const Rows16& in, const int* rows, int n, int u0, int u1, float* out) {
    for (; n > 0; rows += 4, n -= 4, out += 8 * kSlice) {
        constexpr decltype(&gate_up_rows<1>) with[4] = {gate_up_rows<1>, gate_up_rows<2>, gate_up_rows<3>, gate_up_rows<4>};
        with[std::min(n, 4) - 1](group, width, in, rows, u0, u1, out);
    }
}
void down(const char* group, int width, const Rows16& act, int n, int c0, int c1, float* const* sum) {
    for (Rows16 a = act; n > 0; sum += 4, n -= 4, a.x += 4 * a.stride, a.scale += 4, a.total += 4) {
        constexpr decltype(&down_rows<1>) with[4] = {down_rows<1>, down_rows<2>, down_rows<3>, down_rows<4>};
        with[std::min(n, 4) - 1](group, width, a, c0, c1, sum);
    }
}

FC_INLINE float largest_of(__m256 v) {
    const __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)), b = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(b, _mm_movehdup_ps(b)));
}
void rows_in(const uint16_t* card, int width, int16_t* x, float* scale, int* total) {
    const __m256 sign = _mm256_set1_ps(-0.f);
    for (int q = 0; q < width / 128; q++, card += 128, x += 128) {
        __m256 v[16], top = _mm256_setzero_ps();
        for (int i = 0; i < 16; i++) {
            v[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(card + 8 * i)));
            top = _mm256_max_ps(top, _mm256_andnot_ps(sign, v[i]));
        }
        const float largest = largest_of(top), s = largest > 0.f ? largest / kFull : 1.f;
        const __m256 inverse = _mm256_set1_ps(largest > 0.f ? kFull / largest : 0.f);
        __m256i sum = _mm256_setzero_si256();
        for (int i = 0; i < 16; i += 4) {
            const auto whole = [&](int a) { return _mm256_cvtps_epi32(_mm256_mul_ps(v[i + a], inverse)); };
            // 32 columns in the card's order: pairs with bit 3 clear and set take turns
            const __m256 a = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_packs_epi32(whole(0), whole(1)), 0xD8));
            const __m256 b = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_packs_epi32(whole(2), whole(3)), 0xD8));
            const __m256i clear = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)), 0xD8);
            const __m256i set = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD)), 0xD8);
            _mm256_storeu_si256((__m256i*)(x + 8 * i), clear);
            _mm256_storeu_si256((__m256i*)(x + 8 * i + 16), set);
            const __m256i one = _mm256_set1_epi16(1);
            sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_madd_epi16(clear, one), _mm256_madd_epi16(set, one)));
        }
        const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)), h2 = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
        total[q] = _mm_cvtsi128_si32(_mm_add_epi32(h2, _mm_shuffle_epi32(h2, 0xB1)));
        scale[q] = s * 16.f;
    }
}
// e^v for -87 < v < 88, 2 units in the last place
FC_INLINE __m256 exponential(__m256 v) {
    v = _mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), v));
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    for (const float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
void activations(const float* gate, const float* up, float weight, int16_t* x, float* scale, int* total) {
    const __m256 sign = _mm256_set1_ps(-0.f), one = _mm256_set1_ps(1.f), most = _mm256_set1_ps(kMostActivation);
    __m256 v[kSlice / 8], top = _mm256_setzero_ps();
    for (int i = 0; i < kSlice / 8; i++) {
        const __m256 g = _mm256_loadu_ps(gate + 8 * i);
        const __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, exponential(_mm256_xor_ps(g, sign))));
        const __m256 a = _mm256_mul_ps(_mm256_mul_ps(silu, _mm256_loadu_ps(up + 8 * i)), _mm256_set1_ps(weight));
        v[i] = _mm256_max_ps(_mm256_min_ps(a, most), _mm256_xor_ps(most, sign));
        top = _mm256_max_ps(top, _mm256_andnot_ps(sign, v[i]));
    }
    const float largest = largest_of(top);
    const __m256 inverse = _mm256_set1_ps(largest > 0.f ? kFull / largest : 0.f);
    alignas(32) int whole[kSlice];
    for (int i = 0; i < kSlice / 8; i++) _mm256_store_si256((__m256i*)(whole + 8 * i), _mm256_cvtps_epi32(_mm256_mul_ps(v[i], inverse)));
    int sum = 0;
    for (int u = 0; u < kSlice; u++) x[place(u)] = (int16_t)whole[u], sum += whole[u];
    *total = sum;
    *scale = largest > 0.f ? largest / kFull : 1.f;
}
}  // namespace

bool has_avx2() {
#if defined(__GNUC__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const int need = 1 << 12 | 1 << 27 | 1 << 28 | 1 << 29;  // FMA, OSXSAVE, AVX, F16C
    if ((r[2] & need) != need || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & 1 << 5) != 0;
#endif
}
const Form kForm6Avx2 = {"6 bits, AVX2", kForm6Reference.bytes, rows_in, gate_up, activations, down};

}  // namespace fc_host
#else
namespace fc_host {
bool has_avx2() { return false; }
const Form kForm6Avx2 = kForm6Reference;
}
#endif
