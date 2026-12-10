// include/strata/prefill/dense_i8.hpp - the dense prompt projections of Q8_0 weights on int8 tensor cores (CUDA,
// sm_86+, opt-in STRATA_DENSE_I8=1).  Default path: dequantize the weight to FP16, then cuBLAS FP16 (gemm.cu).
//
// The arithmetic.  A Q8_0 block is 32 weights w = d_w * q, q in -127..127 (ggml block_q8_0: an FP16 d, then 32 s8).
// The activations are rounded to int8 per 32 values the way the fused MoE kernels round them (moe_fused.cu
// quant_act_kernel): d_x = amax / 127, a = round_nearest(x * 127 / amax).  Over one block
//     sum w x ~= d_w * d_x * sum q a,
// with the int32 dot (|sum q a| <= 32 * 127 * 127 < 2^24) exact in a float; one mma.sync m16n8k32 s8 per 16x8 tile
// and block, accumulated in FP32.  Not bitwise the cuBLAS path: the activation rounding adds a relative error of
// about 2^-9 per value (tests/cuda/prefill_dense_i8_test.cpp bounds it).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill::dense_i8 {

constexpr int kGgmlQ8_0 = 8;

/// STRATA_DENSE_I8=1 (read once).
bool enabled();
/// The current device is sm_86 or newer and this build carries the kernels.
bool device_ok();
/// The shapes and formats the kernel takes: Q8_0, K a multiple of 128, a 4-byte aligned weight.
bool supported(int ggml_type, const void* W, int64_t N, int64_t K);
/// Bytes of the int8 activations of `rows` rows (codes, then one float scale per 32 values).
size_t act_bytes(int64_t rows, int64_t K);
/// X: rows x K FP16 (stride K) -> act (act_bytes(rows, K) bytes, 256-byte aligned).
void quantize(const uint16_t* X, int64_t rows, int64_t K, void* act, void* stream);
/// Y[t][n] = sum_k X[t][k] W[n][k] (+ beta * Y[t][n] when beta != 0), Y FP32 with row stride ldy; W Q8_0, N rows.
void gemm(const void* act, int64_t rows, int64_t K, const void* W, int64_t N, float* Y, int64_t ldy, float beta,
          void* stream);

}  // namespace strata::prefill::dense_i8
