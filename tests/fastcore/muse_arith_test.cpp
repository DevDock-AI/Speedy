// The number formats of Muse (arith.h) against the formulas of the model's specification written out in fp64, and fp16 against the processor's own conversion for every fp16 value and for fp32 values at
// every rounding edge. No cards. MUSE_DIR: with the model there, a row of a matrix by groups equals the sum over its unpacked weights.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#if defined(__F16C__)
#include <immintrin.h>
#endif

#include "arith.h"
#include "load.h"
#include "speedy/fastcore/os.hpp"

using namespace muse;
static int bad = 0;
static long long seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what); }
static double half(double x) {                 // to the nearest fp16, ties to even, without arith.h
    if (x == 0) return x;
    int e; std::frexp(std::fabs(x), &e);
    const double step = std::ldexp(1.0, std::max(e - 11, -24)), q = std::fabs(x) / step, f = std::floor(q), r = q - f;
    const double n = r > .5 || (r == .5 && std::fmod(f, 2) == 1) ? f + 1 : f;
    return std::copysign(n * step, x);
}
static double even(double x) { const double f = std::floor(x), r = x - f; return r > .5 || (r == .5 && std::fmod(f, 2) != 0) ? f + 1 : f; }

int main() {
    for (uint32_t h = 0; h < 65536; h++) {
        const float f = from_half((uint16_t) h);
        if ((h >> 10 & 31) == 31) { chk((h & 0x3ff) ? f != f : std::isinf(f), "fp16 infinity"); continue; }
        chk(to_half(f) == h, "fp16 there and back");
        for (int d = -2; d <= 2; d++) {        // around the middle between this value and the next one
            const float m = of_bits(bits_of((f + from_half((uint16_t) (h + 1))) / 2) + (uint32_t) d);
            if (!std::isfinite(m) || (h >> 10 & 31) == 30) continue;
            chk((double) from_half(to_half(m)) == half(m), "rounding to fp16");
#if defined(__F16C__)
            chk(to_half(m) == _cvtss_sh(m, 0), "fp16 of the processor");
#endif
        }
    }
    chk(from_half(to_half(65519.f)) == 65504.f && std::isinf(from_half(to_half(65520.f))), "largest fp16");
    std::mt19937 g(3);
    std::normal_distribution<float> n;
    for (int i = 0; i < 2000000; i++) { const float x = n(g) * 90; chk(round_even(x) == (int) even(x), "round_even"); }
    for (int k = -254; k <= 254; k++) chk(round_even((float) k / 2) == (int) even(k / 2.0), "ties");
    for (int t = 0; t < 40000; t++) {          // K/V groups
        float x[32];
        const float s = std::pow(10.f, (float) (t % 9) - 5), c = t % 3 ? 0.f : n(g) * s;
        for (float& v : x) v = t == 0 ? 0.f : t == 1 ? -3.f : t == 2 ? .7f : c + n(g) * s;
        double lo = x[0], hi = x[0];
        for (float v : x) lo = std::min(lo, (double) v), hi = std::max(hi, (double) v);
        const double span = (float) (x[0] * 0 + (float) hi - (float) lo) > 0 ? (double) ((float) hi - (float) lo) : std::fabs(hi), sc = half((float) std::max((float) span / 15.f, std::ldexp(1.f, -24))), of = half((float) ((float) lo / (float) sc));
        const Kv4 p = kv4_pack(x);
        chk(from_half(p.scale) == sc && from_half(p.offset) == of, "K/V scale and offset");
        for (int i = 0; i < 32; i++) {
            const double q = std::clamp(even((float) ((float) (x[i] / (float) sc) - (float) of)), 0.0, 15.0);
            chk((p.code[i / 2] >> (i % 2 * 4) & 15) == (int) q && kv4_get(p, i) == (float) ((float) (q + of) * (float) sc), "K/V code");
        }
    }
    for (int t = 0; t < 2000; t++) {           // activations
        std::vector<float> x(256);
        const float s = std::pow(10.f, (float) (t % 7) - 4);
        float a = 0;
        for (float& v : x) v = t ? n(g) * s : 0.f, a = std::max(a, std::fabs(v));
        const float sc = act_scale(a);
        chk(sc == half((float) std::max(a / 127.f, std::ldexp(1.f, -24))), "INT8 scale");
        for (float v : x) chk(act_code(v, sc) == (int) std::clamp(even(v / sc), -127.0, 127.0), "INT8 code");
    }
    const char* d = std::getenv("MUSE_DIR");
    const std::string dir = d ? d : "";
    fc_os::FileInfo fi;
    if (!dir.empty() && fc_os::file_info(dir + "/INT4/config.json", &fi)) {
        Files f(dir + "/INT4", "");
        const std::string m = "model.language_model.layers.30.mlp.down_proj.";
        const uint8_t* w = (const uint8_t*) f.data(m + "weight_packed", false);
        const uint16_t *s = (const uint16_t*) f.data(m + "weight_scale", false), *o = (const uint16_t*) f.data(m + "weight_offset", false);
        for (int r = 0; r < H; r += 211) {
            double whole = 0, size = 0;
            float parts = 0;
            for (int k = 0; k < FF / WGRP; k++) {
                int cx = 0, sx = 0;
                const size_t at = (size_t) r * (FF / WGRP) + (size_t) k;
                for (int i = 0; i < WGRP; i++) {
                    const int x = (int) (g() % 255) - 127, c = w[(size_t) r * FF / 2 + (size_t) (k * WGRP + i) / 2] >> (i % 2 * 4) & 15;
                    cx += c * x, sx += x, whole += (c + (double) from_half(o[at])) * from_half(s[at]) * x, size += std::fabs((c + (double) from_half(o[at])) * from_half(s[at]) * x);
                }
                parts += group_part(cx, sx, s[at], o[at]);
            }
            chk(std::fabs(parts - whole) <= 2e-6 * size, "a row by groups");
        }
    } else printf("no model at %s: its rows are not computed\n", dir.c_str());
    printf("muse_arith_test: %lld checks, %d failed\n", seen, bad);
    return bad != 0;
}
