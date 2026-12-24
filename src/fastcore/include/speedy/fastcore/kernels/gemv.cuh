#pragma once
#include <string>
#include <algorithm>

#include "speedy/fastcore/common.h"

// Weight matrices are stored "fragment-packed" so that one 16-byte load per lane yields
// ready-to-use mma.m16n8k16 A fragments. Activations (M <= 8 tokens) are the B operand,
// so for small batches the tensor cores do the math while the kernel streams weights at
// full memory bandwidth.
//
// W4 layout (symmetric INT4, group 128 along K, stored nibble u = w + 8):
//   qweight: [N/16][K/64][32 lanes][4 x u32]   (u32 j = k-step j of the 64-wide chunk)
//   scales : [N/16][K/128][16] bf16
// W16 layout (bf16):
//   weight : [N/16][K/16][32 lanes][4 x u32]   (one k-step per 16 bytes)
struct W4 {
    const uint4* q = nullptr;
    const bf16* s = nullptr;
    int n = 0, k = 0;
    // GLU layout (MLP gate_up): each 16-row tile holds 8 gate rows then the 8 matching up rows,
    // and the output is act[t][i] = bf16(silu(gate_i) * up_i) with n / 2 columns.
    bool glu = false;
    // 8: the Q8 layout of an INT8 checkpoint (q8_layout.h; q holds n * k bytes, s as for INT4). Every launcher that
    // takes a W4 dispatches on it: the H16 / bf16 decode GEMV and the prefill GEMM have Q8 kernels, the INT4-only
    // fast paths (skinny, wide gemv_w4hx, early GEMV, W4A8 prequantization) decline Q8 matrices.
    int bits = 4;
};
struct W16 {
    const uint4* w = nullptr;
    int n = 0, k = 0;
};
// W8 layout (symmetric INT8, group 128 along K):
//   q: [N/16][K/32][32 lanes][16 bytes]  (two k-steps per 16-byte load, 8 bytes = a0..a7 each)
//   s: [N/16][K/128][16] bf16
struct W8 {
    const uint4* q = nullptr;
    const bf16* s = nullptr;
    int n = 0, k = 0;
};
void gemv_w8(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st);
void gemv_w8_ks(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, int ks, size_t ystride);
// RTN INT8 (group 128) quantization of a row-major bf16 matrix straight into the W8 layout.
void quantize_w8(const bf16* src, int n, int k, uint4* dst_q, bf16* dst_s, cudaStream_t st);
// pre-quantized INT8 (row-major int8 [n][k] + bf16 group-128 scales [n][k/128]) into the same W8 layout
void tile_w8(const int8_t* src, const bf16* ssrc, int n, int k, uint4* dst_q, bf16* dst_s, cudaStream_t st);
// INT4 (W4 layout) -> W8 layout, same codes and scales (exact; the result's s = w.s): prefill row GEMMs
W8 w4_to_w8(const W4& w, uint4* dst_q, cudaStream_t st);
inline size_t w8_qbytes(int n, int k) { return (size_t)n * k; }

// y[m][n] = sum_k x[m][k] * W[n][k]   (fp32 out, row stride ldy; x bf16 with row stride ldx)
// For a GLU matrix y is a bf16 activation buffer [m][ldy] (ldy >= n / 2).
// per-device scratch for the wide (> 8 token) INT4 GEMV; call once per device before use
void gemv_workspace_init();
// m <= 8 INT8 GEMVs with tiles in [tmin, tmax]: the K split of gemv_w8_kernel on pw physical warps per tile with d
// weight groups in flight (bit-identical); pw 0 = off (default). Call before the first gemv_w8 (read once).
void gemv_w8v_set(int pw, int d, int tmin, int tmax);
// decode (m <= 8) DeltaNet in-projection + causal conv in one launch: gemv_w8's result (bit-identical, the
// gemv_w8v split) and, for the first ch output channels, k_dn_conv_d's deferred-commit conv (hist [3][ch], pend [m][ch]
// raw inputs, *pn rows of the previous forward committed first, silu output out [m][ch])
struct W8ConvArgs { const bf16* cw = nullptr; float* hist = nullptr; float* pend = nullptr; const int* pn = nullptr; float* out = nullptr; int ch = 0; };
void gemv_w8_conv(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, const W8ConvArgs& cv);
void gemv_set_carveout(int pct, int which);  // smem carveout of the decode GEMV kernels (gemv.cu)
void gemv_w4(const W4& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st);
// fp16-accumulate variant (FC_GEMV_H16=1; see gemv_h16.cuh): x in the XH layout (row stride ldx halves,
// 128-byte aligned rows); for a GLU matrix the activation is also written in XH form to yh (stride
// ldyh) when given. Same results for every m (bit-exact batch == alone).
bool gemv_h16_on();
void gemv_w4h(const W4& w, const __half* xh, int ldx, float* y, int ldy, int m, cudaStream_t st,
              __half* yh = nullptr, int ldyh = 0);
// XH packing of a bf16 [m][K] matrix (row stride ldx) into xh (row stride ldxh): fallback for inputs
// whose producer does not write the XH layout itself.
void xh_pack(const bf16* x, int ldx, int K, int m, __half* xh, int ldxh, cudaStream_t st);
// Skinny INT4 GEMM for 9..64 rows (bit-identical to gemv_w4; see skinny.cu). Returns false when the
// shape is not supported (caller falls back to gemv_w4). ldx must be a multiple of 8.
bool skinny_w4(const W4& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st);

// fp16-accumulate skinny GEMM on XH activations (bit-identical to gemv_w4h for every m)
bool skinny_w4h(const W4& w, const __half* xh, int ldx, float* y, int ldy, int m, cudaStream_t st,
                __half* yh = nullptr, int ldyh = 0);
void skinny_init();            // once per device, before any stream capture
// Wide H16 GEMV for 9..64 rows (gemv_x.cu): x staged in smem per K slice, slices reduced across blocks;
// bit-identical to gemv_w4h for every m. false: not supported (no workspace / shape).
bool gemv_w4hx(const W4& w, const __half* xh, int ldx, float* y, int ldy, int m, cudaStream_t st,
               __half* yh = nullptr, int ldyh = 0);
void gemv_x_init();            // once per device (workspace), before any stream capture
// K slices (warps) per 16-row tile of the GEMV, shared with skinny; w4: INT4 decode matrices (the
// FC_GEMV_NW_SMALL rule applies only to them, not to the split-K W16 projections)
int pick_warps(int tiles, int units, bool w4 = false, bool int8 = false);  // int8: INT8 / Q8 matrices (no rule)
bool skinny_use(int n, int m); // engine policy (FC_SKINNY, FC_SKINNY_MIN_M, FC_SKINNY_MIN_TILES)
// ksplit > 1 splits K across blocks (for tiny N); partial sums go to y + s * ystride and the
// consumer adds the ksplit slices.
void gemv_w16(const W16& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st,
              int ksplit = 1, size_t ystride = 0);

// Tensor-core GEMM for t > kMaxGemvTokens tokens (prefill), same weight layouts and output
// convention as the GEMV. W4 weights are dequantized to bf16 (scale applied, rounded) first.
void gemm_w4(const W4& w, const bf16* x, int ldx, float* c, int ldc, int t, cudaStream_t st);
// lazily grown GEMM workspaces (gemm.cu tl_alloc): on an out-of-memory growth fn(ctx) is called once (it frees device
// memory, returns a count for the log) and the allocation retried; reserve grows them at load time
void gemm_set_oom_hook(int (*fn)(void*), void* ctx);
void gemm_reserve_ws(int t_max, int k_max, size_t skws_bytes);
void gemm_reserve_multi(bool on);  // keep several reservations per (card, buffer): one per serving thread (PP hybrid)
// the same for other lazily grown device workspaces (named blocks per device): fc_ws_reserve at load, fc_ws_alloc
// for a growth (takes the reserved block of that name if it is big enough; else cudaMalloc, out of memory: the oom
// hook + one retry). Returns the bytes of the block (>= bytes)
size_t fc_ws_alloc(void** p, size_t bytes, const char* what);
void fc_ws_reserve(const char* what, size_t bytes);
// while on (this thread): an out-of-memory fc_ws_reserve / gemm_reserve_ws throws std::bad_alloc instead of
// the fatal check (a D3 C worker's load falls back to plain TP2)
void fc_ws_oom_throw(bool on);
// the side-by-side reservations of device dev (gemm_reserve_multi: a failed D3 C worker's) freed; each
// (card, buffer) keeps its first block (the TP rank's; a growth past it allocates as usual). Returns the bytes freed.
// Load time only
size_t fc_ws_release_more(int dev);
// (review L5) every reservation of the card (load time, a failed small-VRAM load: nothing has taken one yet)
size_t fc_ws_release_dev(int dev);
// the autotuner when FC_GEMM_TUNE is unset (default on); call before the first GEMM
void gemm_tune_default(bool on);

// Pull the first `bytes` of a weight matrix into L2 (evict_last) - run on a side stream while an
// all-reduce leaves DRAM idle, so the next GEMV starts from L2.
void prefetch_l2(const void* p, size_t bytes, cudaStream_t st);

// Repack a row-major compressed-tensors INT4 matrix (int32 [N][K/8], nibbles LSB-first,
// stored value u = w+8) plus bf16 scales [N][K/128] into the W4 layout.
void repack_w4(const int32_t* src_q, const bf16* src_s, int n, int k, uint4* dst_q, bf16* dst_s,
               cudaStream_t st);
// Round-to-nearest symmetric INT4 (group 128) quantization of a row-major bf16 matrix into the
// compressed-tensors layout consumed by repack_w4 (used for draft-only weights).
void quantize_w4_rtn(const bf16* src, int n, int k, int32_t* dst_q, bf16* dst_s, cudaStream_t st);
// Reorder rows [gate 0..I) [up 0..I) of a compressed-tensors int4 matrix (+ scales) into the
// GLU tile order (8 gate rows, 8 up rows, ...), in place via the scratch copies.
// bits: 4 (int32 [N][K/8]) or 8 (int32 [N][K/4])
void glu_interleave_rows(const int32_t* src_q, const bf16* src_s, int n, int k, int32_t* dst_q,
                         bf16* dst_s, cudaStream_t st, int bits = 4);
// Repack a row-major bf16 matrix [N][K] into the W16 layout.
void repack_w16(const bf16* src, int n, int k, uint4* dst, cudaStream_t st);

inline size_t w4_qbytes(int n, int k) { return (size_t)n * k / 2; }
inline size_t w4_sbytes(int n, int k) { return (size_t)n * (k / 128) * sizeof(bf16); }
inline size_t w16_bytes(int n, int k) { return (size_t)n * k * sizeof(bf16); }
inline size_t wq_bytes(const W4& w) { return w.bits == 8 ? (size_t)w.n * w.k : w4_qbytes(w.n, w.k); }
inline void prefetch_l2(const W4& w, size_t cap, cudaStream_t st) {
    prefetch_l2(w.q, std::min(cap, wq_bytes(w)), st);
}

