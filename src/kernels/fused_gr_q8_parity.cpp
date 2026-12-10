// src/kernels/fused_gr_q8_parity.cpp - the bf16 -> Q8_0 pack quantizer (fused_gr_quantize_q8_0), byte-exact.
//
// CUDA 12.9/13.0 ptxas lowered `__half_as_ushort(__float2half_rn(d))` followed by two u8 stores into
// F2I.U8.F16.TRUNC, i.e. it converted the fp16 scale NUMERICALLY to uint8 instead of storing its low byte:
// every block with d < 1 got a zero low byte (0x11bd -> 0x1100).  The kernel now builds the bits with
// f16_from_f32; this test checks all 34 bytes of every block against a host reference, with scales spread
// over many binades below and above 1.0 so a zeroed (or truncated) low byte cannot pass.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float bf16_to_f32(uint16_t b) {
    const uint32_t x = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

uint16_t f32_to_bf16_trunc(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    return (uint16_t) (x >> 16);
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    (void) argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("fused_gr_q8_parity: no CUDA device, skipped\n");
        return 0;
    }
    const int64_t nb = 4096;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<uint16_t> w((size_t) nb * 32);
    for (int64_t b = 0; b < nb; ++b) {
        const float scale = std::ldexp(1.0f, (int) (b % 24) - 16);   // amax from 2^-16 to 2^7
        for (int j = 0; j < 32; ++j) w[(size_t) b * 32 + j] = f32_to_bf16_trunc(u(rng) * scale);
        if (b % 7 == 0) w[(size_t) b * 32] = 0;
    }
    for (int j = 0; j < 32; ++j) w[j] = 0;   // block 0: all zero, d = 0

    std::vector<uint8_t> ref((size_t) nb * 34);
    for (int64_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(bf16_to_f32(w[(size_t) b * 32 + j])));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t h = strata::kernels::f16_from_f32(d);
        uint8_t* o = ref.data() + b * 34;
        o[0] = (uint8_t) (h & 255u);
        o[1] = (uint8_t) (h >> 8);
        for (int j = 0; j < 32; ++j)
            o[2 + j] = (uint8_t) (int8_t) std::lrintf(std::roundf(bf16_to_f32(w[(size_t) b * 32 + j]) * id));
    }

    uint16_t* dw = nullptr;
    uint8_t* dq = nullptr;
    check(cudaMalloc(&dw, w.size() * 2), "cudaMalloc w");
    check(cudaMalloc(&dq, ref.size()), "cudaMalloc q");
    check(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "copy w");
    check(cudaMemset(dq, 0xA5, ref.size()), "memset q");
    strata::kernels::fused_gr_quantize_q8_0(dw, dq, nb, nullptr);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    std::vector<uint8_t> got(ref.size());
    check(cudaMemcpy(got.data(), dq, got.size(), cudaMemcpyDeviceToHost), "copy q");
    cudaFree(dw);
    cudaFree(dq);

    int64_t bad_scale = 0, bad_q = 0, lowbyte_nonzero = 0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* r = ref.data() + b * 34;
        const uint8_t* g = got.data() + b * 34;
        if (r[0] != 0) ++lowbyte_nonzero;
        if (r[0] != g[0] || r[1] != g[1]) {
            if (bad_scale < 5)
                std::fprintf(stderr, "block %lld scale: want 0x%02x%02x got 0x%02x%02x\n", (long long) b, r[1], r[0], g[1], g[0]);
            ++bad_scale;
        }
        // q may differ by one step only where x*id is an exact .5 tie handled differently; demand exact bytes
        for (int j = 2; j < 34; ++j) bad_q += r[j] != g[j];
    }
    if (lowbyte_nonzero < nb / 2) {
        std::fprintf(stderr, "fixture too weak: only %lld blocks have a nonzero scale low byte\n", (long long) lowbyte_nonzero);
        return 1;
    }
    std::printf("fused_gr_q8_parity: %lld blocks, %lld scale mismatches, %lld q mismatches\n", (long long) nb,
                (long long) bad_scale, (long long) bad_q);
    return bad_scale == 0 && bad_q == 0 ? 0 : 1;
}
