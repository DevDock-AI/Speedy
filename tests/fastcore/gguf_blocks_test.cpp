// tests/fastcore/gguf_blocks_test.cpp - the fast core's reader of GGUF expert blocks against Speedy's dequantizers, every type it takes, on
// random blocks: every value the same bits.
#include "speedy/artifact/dequant.hpp"
#include "speedy/kernels/fastcore_kf4.hpp"
#include <cstdio>
#include <cstring>
#include <random>
namespace kf = speedy::kernels::fc::kf4;

struct Type {
    const char* name;
    int type, bytes, values;              // GGUF's number, bytes and values of one of its blocks
    void (*reference)(const uint8_t*, float*);
    int scale[2];                         // where its fp16 scales lie (-1: none)
};
static const Type kTypes[] = {
    {"Q5_1", 7, 24, 32, speedy::dequantize_q5_1, {0, 2}},     {"Q8_0", 8, 34, 32, speedy::dequantize_q8_0, {0, -1}},
    {"Q4_K", 12, 144, 256, speedy::dequantize_q4_K, {0, 2}},  {"Q5_K", 13, 176, 256, speedy::dequantize_q5_K, {0, 2}},
    {"Q6_K", 14, 210, 256, speedy::dequantize_q6_K, {208, -1}}, {"IQ4_NL", 20, 18, 32, speedy::dequantize_iq4_nl, {0, -1}},
    {"IQ4_XS", 23, 136, 256, speedy::dequantize_iq4_xs, {0, -1}}, {"Q2_0", 42, 18, 64, speedy::dequantize_q2_0, {0, -1}},
};

int main() {
    std::mt19937 rnd(7);
    int failed = 0;
    for (const Type& t : kTypes) {
        const int runs = t.values > 128 ? 2 : 1, parts = runs * 128 / t.values;  // blocks of this type in one block of the reader
        int bad = 0;
        for (int n = 0; n < 20000; ++n) {
            uint8_t b[256];
            for (uint8_t& x : b) x = (uint8_t) rnd();
            for (int k = 0; k < parts; ++k)
                for (int at : t.scale) if (at >= 0) b[k * t.bytes + at + 1] &= 0xbb;   // finite scales
            float got[256], want[256];
            for (int h = 0; h < runs; ++h) kf::gguf128(t.type, b, h, got + 128 * h);
            for (int k = 0; k < parts; ++k) t.reference(b + k * t.bytes, want + t.values * k);
            for (int i = 0; i < runs * 128; ++i) bad += memcmp(&got[i], &want[i], 4) != 0 && !(got[i] == 0 && want[i] == 0);
        }
        if (t.bytes * parts != kf::gguf_block_bytes(t.type) || kf::gguf_block_runs(t.type) != runs || kf::gguf_type(t.name) != t.type) ++bad;
        printf("%s %s\n", t.name, bad ? "FAIL" : "same");
        failed += bad != 0;
    }
    for (const char* n : {"IQ3_S", "Q3_K", "Q4_0", "TQ1_0", ""}) if (kf::gguf_type(n)) { printf("%s is taken without a reader\n", n); ++failed; }
    printf(failed ? "FAIL\n" : "PASS\n");
    return failed != 0;
}
