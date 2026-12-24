#pragma once
// Experimental: the LL16 all-reduce of one token row (P2P path) as a device function, so a consumer GEMV can
// run it in the blocks it already has resident (blocks 0 .. m-1) instead of a separate kernel that would
// need SM room beside the waiting GEMV. Same words, tags, slots and arithmetic as allreduce_ll16_kernel
// (comm.cu), including the norm's reduction tree (per word, xor butterfly over 32 consecutive words, then
// the 24 warp sums in order), so xh / resid are bit-identical for any block size.
#include "speedy/fastcore/kernels/comm.cuh"
#ifdef __CUDACC__
#include "speedy/fastcore/kernels/gemv_h16.cuh"
#include "speedy/fastcore/kernels/watchdog.cuh"
#endif

struct FusedAR {
    float* resid;
    const float* partial;
    int h, rank, idx, m;
    Comm c;
    const unsigned* epoch;
    const bf16* norm_w;
    float eps;
    __half* xh;
    unsigned* ready;  // [idx] tag, [1024 + idx] arrival counter, [2048..] guard timeouts
};

#ifdef __CUDACC__
namespace arf {

constexpr int kLL16Threads = 768;  // must match comm.cu (7 * 768 >= hidden; 24 warp sums)

__device__ __forceinline__ void st_ll16(uint4* p, uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld_ll16(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t bf16_bits(float v) {
    const bf16 b = __float2bfloat16(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float bits_bf16(uint32_t u) { return __uint_as_float(u << 16); }


// Work item b = blockIdx.x < 24 m: token row b / 24, chunk b % 24 = the 32 LL16 words of warp (b % 24) of the
// 768-thread kernel, handled by warp 0 of the block. Phase 1: send, receive, residual and the chunk's sum of
// squares (same xor butterfly) -> ss; phase 2 (after all 24 chunks of the row): the 24 sums in order -> rs,
// the chunk's normalized values -> xh. The last item publishes ready[idx]. Scratch in ready[3072 ..].
constexpr int kChunks = kLL16Threads / 32;
__device__ __forceinline__ int items(const FusedAR& a) { return a.m * kChunks; }


}  // namespace arf
#endif
