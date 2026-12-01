// engine/src/inkling2/cuda/ink_prmt_decode_test.cu - the byte-permute weight decodes (sf4_decode16_h2_prmt, mx8_decode16_h2_prmt in
// ink_moe_cuda.cuh) against the float-path decodes (sf4_decode16_h2_ref, mx8_decode16_h2_ref), compared bit for bit.
//
// Coverage: every byte value in every byte position of both SF4 words (E2M1 pairs), every 16-bit pair in both halves of every
// MX8 word (E4M3FN pairs, NaN and -0 included), plus 4M random words for each format. Exit 0 and "PRMT-DECODE PASS" only when
// no FP16 bit differs; the first mismatches are printed.
//
// build: nvcc -O2 -std=c++20 --expt-relaxed-constexpr -arch=sm_86 -I engine/src/inkling2/cuda -I engine/include ink_prmt_decode_test.cu -lcublas -o ink_prmt_decode_test
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "ink_cuda.cuh"
#include "ink_kernels.cuh"
#include "ink_moe_cuda.cuh"

#include <cstdio>
#include <cstdlib>

namespace {

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}

__device__ __forceinline__ uint32_t h2_bits(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

struct Bad { unsigned int n; uint32_t in[8][4]; uint32_t got[8]; uint32_t want[8]; };

__device__ void report(Bad* bad, const uint32_t (&in)[4], uint32_t got, uint32_t want) {
    const unsigned int k = atomicAdd(&bad->n, 1u);
    if (k < 8) {
        for (int i = 0; i < 4; ++i) bad->in[k][i] = in[i];
        bad->got[k] = got; bad->want[k] = want;
    }
}

// thread i < 256: all four bytes of w0 and w1 = i (every byte value in every position); later threads: hashed words
__global__ void k_sf4(Bad* bad, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t in[4];
    if (i < 256) { in[0] = i * 0x01010101u; in[1] = (255u - i) * 0x01010101u; }
    else { in[0] = mix32(i * 2u); in[1] = mix32(i * 2u + 1u); }
    in[2] = in[3] = 0;
    __half2 a[8], b[8];
    strata::ink::sf4_decode16_h2_prmt(in[0], in[1], a);
    strata::ink::sf4_decode16_h2_ref(in[0], in[1], b);
    for (int k = 0; k < 8; ++k)
        if (h2_bits(a[k]) != h2_bits(b[k])) report(bad, in, h2_bits(a[k]), h2_bits(b[k]));
}

// thread i < 65536: every 16-bit pair in both halves of all four words; later threads: hashed words
__global__ void k_mx8(Bad* bad, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t in[4];
    if (i < 65536u) {
        const uint32_t j = 65535u - i;
        in[0] = i | (j << 16); in[1] = j | (i << 16); in[2] = i | (i << 16); in[3] = j | (j << 16);
    } else {
        for (int k = 0; k < 4; ++k) in[k] = mix32(i * 4u + k);
    }
    const uint4 wv = make_uint4(in[0], in[1], in[2], in[3]);
    __half2 a[8], b[8];
    strata::ink::mx8_decode16_h2_prmt(wv, a);
    strata::ink::mx8_decode16_h2_ref(wv, b);
    for (int k = 0; k < 8; ++k)
        if (h2_bits(a[k]) != h2_bits(b[k])) report(bad, in, h2_bits(a[k]), h2_bits(b[k]));
}

int run(const char* name, void (*kern)(Bad*, uint32_t), uint32_t n) {
    Bad* d = nullptr;
    Bad h{};
    if (cudaMalloc(&d, sizeof(Bad)) != cudaSuccess || cudaMemset(d, 0, sizeof(Bad)) != cudaSuccess) {
        std::printf("PRMT-DECODE %s: cudaMalloc failed\n", name);
        return 1;
    }
    kern<<<(n + 255) / 256, 256>>>(d, n);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess || cudaMemcpy(&h, d, sizeof(Bad), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("PRMT-DECODE %s: CUDA error %s\n", name, cudaGetErrorString(e));
        cudaFree(d);
        return 1;
    }
    cudaFree(d);
    std::printf("PRMT-DECODE %s: %u words, %u mismatching half2\n", name, n, h.n);
    for (unsigned int k = 0; k < h.n && k < 8; ++k)
        std::printf("  in %08x %08x %08x %08x got %08x want %08x\n", h.in[k][0], h.in[k][1], h.in[k][2], h.in[k][3], h.got[k], h.want[k]);
    return h.n == 0 ? 0 : 1;
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        std::printf("PRMT-DECODE FAIL: no CUDA device\n");
        return 1;
    }
    std::printf("PRMT-DECODE device %s sm_%d%d\n", p.name, p.major, p.minor);
    int rc = 0;
    rc |= run("sf4", k_sf4, (1u << 22) + 256u);
    rc |= run("mx8", k_mx8, (1u << 22) + 65536u);
    std::printf("PRMT-DECODE %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
