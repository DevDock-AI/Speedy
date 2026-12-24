// CPU arithmetic of the Muse reference: 4-bit weights with a scale and an offset per 256 (fp16), rows of nibbles, low nibble = even column.
//   y = sum over the groups of scale * (sum of code * x + offset * sum of x)
// lin8: x rounded to INT8 with one fp16 scale per row (the trained arithmetic), sums exact in int32; linf: x in fp32.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "sample_rule.h"
static inline float hf(uint16_t h) { return _cvtsh_ss(h); }
static inline int hsum(__m256i v) { __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4e)); a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xb1)); return _mm_cvtsi128_si32(a); }
static inline float hsumf(__m256 v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_add_ps(a, _mm_movehl_ps(a, a)); a = _mm_add_ss(a, _mm_movehdup_ps(a)); return _mm_cvtss_f32(a); }
extern "C" {
// x[k] -> codes and scale; returns the scale
float quant_row(const float* x, int K, int8_t* q) {
    float a = 0; for (int i = 0; i < K; i++) a = std::max(a, std::fabs(x[i]));
    const float s = hf(_cvtss_sh(std::max(a / 127.f, 5.9604644775390625e-8f), 0));
    for (int i = 0; i < K; i++) q[i] = (int8_t)std::min(127.f, std::max(-127.f, std::nearbyintf(x[i] / s)));
    return s;
}
void lin8(const uint8_t* W, const uint16_t* S, const uint16_t* O, int N, int K, const float* X, int m, float* Y) {
    const int G = K / 256; std::vector<int8_t> xe((size_t)m * K / 2), xo((size_t)m * K / 2); std::vector<float> sx(m), gs((size_t)m * G);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < m; r++) {
        std::vector<int8_t> q(K); sx[r] = quant_row(X + (size_t)r * K, K, q.data());
        for (int i = 0; i < K / 2; i++) xe[(size_t)r * K / 2 + i] = q[2 * i], xo[(size_t)r * K / 2 + i] = q[2 * i + 1];
        for (int g = 0; g < G; g++) { int s = 0; for (int i = 0; i < 256; i++) s += q[g * 256 + i]; gs[(size_t)r * G + g] = (float)s; }
    }
    const __m256i M = _mm256_set1_epi8(15), one = _mm256_set1_epi16(1);
#pragma omp parallel for schedule(dynamic, 8)
    for (int b = 0; b < N; b += 8) for (int r = 0; r < m; r++) for (int n = b; n < std::min(N, b + 8); n++) {
        const uint8_t* w = W + (size_t)n * K / 2; const int8_t *e = &xe[(size_t)r * K / 2], *o = &xo[(size_t)r * K / 2]; const uint16_t *s = S + (size_t)n * G, *f = O + (size_t)n * G; const float* x1 = &gs[(size_t)r * G];
        double y = 0;
        for (int g = 0; g < G; g++, w += 128, e += 128, o += 128) {
            __m256i a = _mm256_setzero_si256();   // 8 products of at most 3,810: fits 16 bits
            for (int j = 0; j < 128; j += 32) {
                const __m256i v = _mm256_loadu_si256((const __m256i*)(w + j));
                a = _mm256_add_epi16(a, _mm256_maddubs_epi16(_mm256_and_si256(v, M), _mm256_loadu_si256((const __m256i*)(e + j))));
                a = _mm256_add_epi16(a, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), M), _mm256_loadu_si256((const __m256i*)(o + j))));
            }
            y += (double)hf(s[g]) * ((double)hsum(_mm256_madd_epi16(a, one)) + (double)hf(f[g]) * x1[g]);
        }
        Y[(size_t)r * N + n] = (float)(y * sx[r]);
    }
}
void linf(const uint8_t* W, const uint16_t* S, const uint16_t* O, int N, int K, const float* X, int m, float* Y) {
    const int G = K / 256; std::vector<float> xe((size_t)m * K / 2), xo((size_t)m * K / 2), gs((size_t)m * G);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < m; r++) { const float* x = X + (size_t)r * K;
        for (int i = 0; i < K / 2; i++) xe[((size_t)(i >> 7) * m + r) * 128 + (i & 127)] = x[2 * i], xo[((size_t)(i >> 7) * m + r) * 128 + (i & 127)] = x[2 * i + 1];
        for (int g = 0; g < G; g++) { double s = 0; for (int i = 0; i < 256; i++) s += x[g * 256 + i]; gs[(size_t)r * G + g] = (float)s; } }
    const __m256i M = _mm256_set1_epi32(15);
#pragma omp parallel for schedule(dynamic, 8)
    for (int n = 0; n < N; n++) { std::vector<float> acc(m, 0.f); for (int g = 0; g < G; g++) {
        const uint8_t* w = W + (size_t)n * K / 2 + g * 128; alignas(32) float a[128], c[128];
        for (int j = 0; j < 128; j += 8) { const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(w + j))); _mm256_store_ps(a + j, _mm256_cvtepi32_ps(_mm256_and_si256(v, M))); _mm256_store_ps(c + j, _mm256_cvtepi32_ps(_mm256_srli_epi32(v, 4))); }
        const float s = hf(S[(size_t)n * G + g]), f = hf(O[(size_t)n * G + g]);
        for (int r = 0; r < m; r++) { const float *e = &xe[((size_t)g * m + r) * 128], *o = &xo[((size_t)g * m + r) * 128]; __m256 y0 = _mm256_setzero_ps(), y1 = y0, y2 = y0, y3 = y0;
            for (int j = 0; j < 128; j += 16) { y0 = _mm256_fmadd_ps(_mm256_load_ps(a + j), _mm256_loadu_ps(e + j), y0); y1 = _mm256_fmadd_ps(_mm256_load_ps(a + j + 8), _mm256_loadu_ps(e + j + 8), y1); y2 = _mm256_fmadd_ps(_mm256_load_ps(c + j), _mm256_loadu_ps(o + j), y2); y3 = _mm256_fmadd_ps(_mm256_load_ps(c + j + 8), _mm256_loadu_ps(o + j + 8), y3); }
            float& y = acc[r];
            y += s * (hsumf(_mm256_add_ps(_mm256_add_ps(y0, y1), _mm256_add_ps(y2, y3))) + f * gs[(size_t)r * G + g]); }
    }
    for (int r = 0; r < m; r++) Y[(size_t)r * N + n] = acc[r]; }
}
// noise of the sampling rule for n token ids at a position
void noise(uint64_t seed, int pos, const int32_t* ids, int n, float* out) { const auto k = m5::noise_key(seed, pos); for (int i = 0; i < n; i++) out[i] = m5::gumbel(k, (unsigned)ids[i]); }
}
