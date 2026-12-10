// src/prefill/dense_i8.cu - see include/strata/prefill/dense_i8.hpp (the Q8_0 dense prompt projections on int8
// tensor cores, CUDA sm_86+, opt-in STRATA_DENSE_I8=1).
//
// Tiling.  A block of 128 threads computes 64 tokens x 64 outputs; each warp 32 x 32 (2 x 4 m16n8 tiles).  A stage is
// four Q8_0 blocks (128 k): the int8 activations (64 rows x 128 B, row stride 144 B so the fragment loads of a warp
// hit 32 different banks), their 64 x 4 scales, and the weight rows as they lie in the tensor (64 rows x 4 blocks x
// 34 B, contiguous per row), all by cp.async, double-buffered.  The weight's FP16 scale and codes are read from that
// raw copy: a block's codes start 2 bytes past its scale, so a 4-byte fragment register is put together from two
// 16-bit loads.  Per block and tile the int32 mma result is scaled by d_x (row) * d_w (column) into the FP32 sum.
#include "strata/prefill/dense_i8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::dense_i8 {
namespace {

constexpr int BM = 64, BN = 64, KB = 4, THREADS = 128;
constexpr int QK = 32, Q8_BYTES = 34;
constexpr int SA = KB * QK + 16;        // 144: activation row stride in shared memory
constexpr int SB = KB * Q8_BYTES;       // 136: raw weight row stride (4-byte multiple)

size_t up256(size_t v) { return (v + 255) & ~(size_t) 255; }

__global__ void quant_kernel(const __half* __restrict__ x, int64_t rows, int64_t K, int8_t* __restrict__ q,
                             float* __restrict__ d) {
    const int64_t nkb = K / QK;
    const int64_t blk = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (blk >= rows * nkb) return;
    const int lane = threadIdx.x & 31;
    const int64_t r = blk / nkb, b = blk % nkb;
    const float v = __half2float(x[r * K + b * QK + lane]);
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const int qv = am > 0.0f ? __float2int_rn(v * (127.0f / am)) : 0;
    q[r * K + b * QK + lane] = (int8_t) qv;
    if (lane == 0) d[r * nkb + b] = am / 127.0f;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_DENSE_I8_DEVICE 1
#endif

__device__ __forceinline__ void cp16(void* dst, const void* src) {
#ifdef STRATA_DENSE_I8_DEVICE
    const unsigned s = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
#endif
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
#ifdef STRATA_DENSE_I8_DEVICE
    const unsigned s = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(src));
#endif
}
__device__ __forceinline__ void cp_commit() {
#ifdef STRATA_DENSE_I8_DEVICE
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N> __device__ __forceinline__ void cp_wait() {
#ifdef STRATA_DENSE_I8_DEVICE
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#ifdef STRATA_DENSE_I8_DEVICE
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// 4 bytes at a 2-byte aligned shared address
__device__ __forceinline__ uint32_t ld32_2(const uint8_t* p) {
    const uint16_t* h = (const uint16_t*) p;
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}

struct Stage {
    uint8_t a[BM * SA];
    uint8_t b[BN * SB];
    float sa[BM * KB];
};

__global__ void __launch_bounds__(THREADS) gemm_kernel(const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                       const uint8_t* __restrict__ w, float* __restrict__ y,
                                                       int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
    __shared__ __align__(16) Stage st[2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int64_t m0 = (int64_t) blockIdx.y * BM, n0 = (int64_t) blockIdx.x * BN;
    const int64_t nkb = K / QK;
    const int nst = (int) (nkb / KB);

    auto load = [&](int s, Stage& S) {
        const int64_t kb0 = (int64_t) s * KB;
        for (int i = tid; i < BM * (KB * QK / 16); i += THREADS) {
            const int r = i / (KB * QK / 16), c = i % (KB * QK / 16);
            const int64_t gr = m0 + r;
            if (gr < T) cp16(&S.a[r * SA + c * 16], xq + gr * K + kb0 * QK + c * 16);
            else *(uint4*) &S.a[r * SA + c * 16] = make_uint4(0, 0, 0, 0);
        }
        for (int i = tid; i < BM * KB; i += THREADS) {
            const int r = i / KB, j = i % KB;
            const int64_t gr = m0 + r;
            if (gr < T) cp4(&S.sa[i], xd + gr * nkb + kb0 + j);
            else S.sa[i] = 0.0f;
        }
        for (int i = tid; i < BN * (SB / 4); i += THREADS) {
            const int r = i / (SB / 4), c = i % (SB / 4);
            const int64_t gn = n0 + r;
            if (gn < N) cp4(&S.b[r * SB + c * 4], w + (gn * nkb + kb0) * Q8_BYTES + c * 4);
            else *(uint32_t*) &S.b[r * SB + c * 4] = 0u;
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    load(0, st[0]);
    cp_commit();
    for (int s = 0; s < nst; ++s) {
        if (s + 1 < nst) {
            load(s + 1, st[(s + 1) & 1]);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const Stage& S = st[s & 1];
#pragma unroll
        for (int blk = 0; blk < KB; ++blk) {
            uint32_t a[2][4];
            float da[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = wm * 32 + mt * 16 + g;
                const uint8_t* p = &S.a[r * SA + blk * QK + 4 * t];
                a[mt][0] = *(const uint32_t*) p;
                a[mt][1] = *(const uint32_t*) (p + 8 * SA);
                a[mt][2] = *(const uint32_t*) (p + 16);
                a[mt][3] = *(const uint32_t*) (p + 8 * SA + 16);
                da[mt][0] = S.sa[r * KB + blk];
                da[mt][1] = S.sa[(r + 8) * KB + blk];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nb = wn * 32 + nt * 8;
                const uint8_t* pb = &S.b[(nb + g) * SB + blk * Q8_BYTES + 2 + 4 * t];
                const uint32_t b0 = ld32_2(pb), b1 = ld32_2(pb + 16);
                const float dw0 = __half2float(*(const __half*) &S.b[(nb + 2 * t) * SB + blk * Q8_BYTES]);
                const float dw1 = __half2float(*(const __half*) &S.b[(nb + 2 * t + 1) * SB + blk * Q8_BYTES]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, a[mt], b0, b1);
                    acc[mt][nt][0] += (float) c[0] * (da[mt][0] * dw0);
                    acc[mt][nt][1] += (float) c[1] * (da[mt][0] * dw1);
                    acc[mt][nt][2] += (float) c[2] * (da[mt][1] * dw0);
                    acc[mt][nt][3] += (float) c[3] * (da[mt][1] * dw1);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int64_t row = m0 + wm * 32 + mt * 16 + g + (e >> 1) * 8;
                const int64_t col = n0 + wn * 32 + nt * 8 + 2 * t + (e & 1);
                if (row < T && col < N) {
                    float v = acc[mt][nt][e];
                    if (beta != 0.0f) v += beta * y[row * ldy + col];
                    y[row * ldy + col] = v;
                }
            }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill dense_i8: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DENSE_I8");
        return e && e[0] == '1';
    }();
    return on;
}

bool device_ok() {
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDev) { cudaGetLastError(); return false; }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    int ma = 0, mi = 0;
    bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
              cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
              ma * 10 + mi >= 86;
    if (ok) {   // the build carries device code for this card (an sm_75-only build does not)
        cudaFuncAttributes fa{};
        ok = cudaFuncGetAttributes(&fa, gemm_kernel) == cudaSuccess && fa.binaryVersion >= 80;
    }
    cudaGetLastError();
    cached[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

bool supported(int ggml_type, const void* W, int64_t N, int64_t K) {
    return ggml_type == kGgmlQ8_0 && N > 0 && K > 0 && K % (KB * QK) == 0 && ((uintptr_t) W & 3) == 0;
}

size_t act_bytes(int64_t rows, int64_t K) { return up256((size_t) rows * K) + up256((size_t) rows * (K / QK) * 4); }

void quantize(const uint16_t* X, int64_t rows, int64_t K, void* act, void* stream) {
    const int64_t nblk = rows * (K / QK);
    constexpr int warps = 8;
    int8_t* q = (int8_t*) act;
    float* d = (float*) ((uint8_t*) act + up256((size_t) rows * K));
    quant_kernel<<<(unsigned) ((nblk + warps - 1) / warps), 32 * warps, 0, (cudaStream_t) stream>>>(
        (const __half*) X, rows, K, q, d);
    ck(cudaGetLastError(), "quantize");
}

void gemm(const void* act, int64_t rows, int64_t K, const void* W, int64_t N, float* Y, int64_t ldy, float beta,
          void* stream) {
    if (ldy <= 0) ldy = N;
    const int8_t* q = (const int8_t*) act;
    const float* d = (const float*) ((const uint8_t*) act + up256((size_t) rows * K));
    const dim3 grid((unsigned) ((N + BN - 1) / BN), (unsigned) ((rows + BM - 1) / BM));
    gemm_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(q, d, (const uint8_t*) W, Y, rows, N, K, ldy, beta);
    ck(cudaGetLastError(), "gemm");
}

}  // namespace strata::prefill::dense_i8
