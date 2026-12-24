// What the kernels stand on: tensor-core products, warp sums, words between the cards, launches. With MUSE_CPU everything is compiled as C++ over tests/fastcore/muse_cpu/cuda_runtime.h, which runs the
// kernels thread by thread on the processor: the same source is checked without a card.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "arith.h"
#include "layout.h"

#define DI __device__ __forceinline__
#define MUSE_UNROLL _Pragma("unroll")

namespace muse {
typedef unsigned short u16;
typedef unsigned long long u64;
#ifndef MUSE_CPU
DI void mma_i8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void mma_h(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void mma_b(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {     // bf16
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void word_put(void* p, unsigned a, unsigned b, unsigned c, unsigned d) { asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory"); }
DI uint4 word_get(const void* p) {
    uint4 x;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(p) : "memory");
    return x;
}
DI u64 nanos() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DI u16 f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
DI float h2f(unsigned h) { return __half2float(__ushort_as_half((unsigned short) h)); }
DI void breathe() {}
DI unsigned rotl(unsigned x, int n) { return __funnelshift_l(x, x, (unsigned) n); }      // n modulo 32
#define RUN(st, grid, threads, kernel, ...) \
    do { (st).before(#kernel); kernel<<<(grid), (threads), 0, (st).s>>>(__VA_ARGS__); (st).after(); } while (0)
#else
using muse_cpu::mma_i8; using muse_cpu::mma_h; using muse_cpu::mma_b; using muse_cpu::word_put; using muse_cpu::word_get; using muse_cpu::nanos; using muse_cpu::breathe;
inline unsigned rotl(unsigned x, int n) { return n & 31 ? x << (n & 31) | x >> (32 - (n & 31)) : x; }
inline u16 f2h(float f) { return to_half(f); }
inline float h2f(unsigned h) { return from_half((u16) h); }
#define RUN(st, grid, threads, kernel, ...) \
    do { (st).before(#kernel); muse_cpu::launch((st).s, (grid), (threads), [](auto... a_) { kernel(a_...); }, __VA_ARGS__); (st).after(); } while (0)
#endif
constexpr u64 WAIT_NS = 4000000000ull;         // a word that does not come: the kernel stops, the engine is broken
// a word of 16 bytes from the other card: 12 bytes and the number of the exchange. The slot keeps the word of an older exchange until the new one is there
DI uint4 word_wait(const void* p, unsigned tag) {
    uint4 x = word_get(p);
    if (x.w == tag) return x;
    const u64 t0 = nanos();
    for (unsigned it = 1;; it++) {
        x = word_get(p);
        if (x.w == tag) return x;
        breathe();
        if ((it & 4095u) == 0 && nanos() - t0 > WAIT_NS) __trap();
    }
}
// a number from the other card that needs no tag: its place holds NOT_YET until it is there (all bits, a NaN that no sum gives), and again once it was taken
constexpr unsigned NOT_YET = 0xffffffffu;
DI unsigned number_take(void* p) {
    volatile unsigned* w = (volatile unsigned*) p;
    unsigned x = *w;
    if (x == NOT_YET) {
        const u64 t0 = nanos();
        for (unsigned it = 1; (x = *w) == NOT_YET; it++) { breathe(); if ((it & 4095u) == 0 && nanos() - t0 > WAIT_NS) __trap(); }
    }
    *w = NOT_YET;
    return x;
}
DI float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }      // the same bits on every lane
DI int wsum(int v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
DI float wmax(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); return v; }
DI float wmin(float v) { for (int o = 16; o; o >>= 1) v = fminf(v, __shfl_xor_sync(~0u, v, o)); return v; }
#ifndef MUSE_CPU
DI unsigned pack2(float a, float b) { const half2 h = __floats2half2_rn(a, b); return *(const unsigned*) &h; }      // one instruction for both
#else
inline unsigned pack2(float a, float b) { return (unsigned) f2h(a) | (unsigned) f2h(b) << 16; }
#endif
}  // namespace muse
