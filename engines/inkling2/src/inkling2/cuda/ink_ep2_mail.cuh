// engine/src/inkling2/cuda/ink_ep2_mail.cuh - two-card expert parallel (cuda-ep2): lean visit + graph-safe mailbox between the cards
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// The mailbox protocol (one sequence word per visit slot written by the sending card after its data, a bounded spin on the receiving card,
// an error word instead of a hang) follows the design of Project Maya's two-card hand-off (ik2_main.cu two_send_win / two_send_win_mail):
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors, MIT License (see notices/PROJECT-MAYA-MIT.txt). Own code, no text copied.
//
// What it does, per MoE visit whose layer has experts on the second card (EP2, P2P on):
//   eager EP2 today : 3 peer copies in (x, top-8 ids, top-8 weights), peer dispatch, peer masked reduce, 1 peer copy back, primary masked reduce,
//                     k_ink_add_f32, ShortConv  (+ 2 events, 2 cudaSetDevice)
//   lean   (STRATA_INK_EP2_LEAN=1): 1 kernel pushes x + route into the peer's buffers (P2P stores), the peer's masked reduce writes its sum
//                     straight into the primary's receive buffer (P2P stores), one primary kernel = masked local sum + peer sum (+ ShortConv
//                     for the one-slot decode/prefill path with M <= 16). Events stay (eager).
//   mailbox (STRATA_INK_EP2_GRAPH=1): the same kernels, but the two hand-offs are flagged with a per-visit sequence word instead of events,
//                     so each card replays its own captured CUDA graph per step (no host call between the cards inside a step).
// Exactness: every sum is formed in the eager order: local = masked sum over the 8 slots in slot order (k_ink_moe_reduce8_tier0), peer the
// same on the second card, total = local + peer (k_ink_add_f32), ShortConv through ink_sconv_step (k_ink_sconv4_seq). Bit-identical by construction.
// Hang safety: every spin is bounded (STRATA_INK_EP2_MAIL_TIMEOUT_MS, default 5000 ms); a timeout writes an error word on the card and in a
// mapped host word; the host checks it before every graph pair launch and ends the engine with a FATAL line (state would be corrupt).
#pragma once
#include "ink_kernels.cuh"
#include "ink_moe_cuda.cuh"
#include <cstdint>
#include <cstdlib>

namespace strata::ink {

constexpr int kInkEp2LeanMaxM = 64;   // lean / mailbox visit for M <= 64 (decode, verify window, batched decode); prefill keeps the copy engines
constexpr int kInkEp2HeadSlots = 4;   // head calls per captured step that may use the vocab split (more -> local head)

inline bool ink_ep2_env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] == '1';
}
inline bool ink_ep2_lean_env()  { static const bool v = ink_ep2_env_on("STRATA_INK_EP2_LEAN");  return v; }
inline bool ink_ep2_graph_env() { static const bool v = ink_ep2_env_on("STRATA_INK_EP2_GRAPH"); return v; }
inline unsigned long long ink_ep2_timeout_ns() {
    static const unsigned long long v = [] {
        const char* e = std::getenv("STRATA_INK_EP2_MAIL_TIMEOUT_MS");
        long long ms = e ? std::atoll(e) : 5000;
        if (ms < 50) ms = 50;
        return (unsigned long long)ms * 1000000ull;
    }();
    return v;
}

// One per card, in that card's memory. Primary copy: flag[v] = sequence of the peer sum of visit v (written by the peer).
// Peer copy: flag[v] = sequence of x + route of visit v (written by the primary). epoch = replays of a captured EP2 graph on this card.
struct InkEp2Mail {
    unsigned epoch;
    int err;                       // this card's own error word (local, cheap to read inside a spin)
    unsigned ticket[kInkVisits];   // last-block counter of the multi-block sender on this card
    unsigned flag[kInkVisits];
    unsigned hticket[kInkEp2HeadSlots];   // STRATA_INK_EP2_HEAD_SPLIT: last-block counters of the head senders on this card
    unsigned hflag[kInkEp2HeadSlots];     // head hand-offs: peer copy = normed x of head call s arrived, primary copy = peer logits half arrived
};

__device__ __forceinline__ unsigned long long ink_ep2_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Spin until the sequence word reaches `want`. false = timeout or an earlier timeout on this card (error words set).
__device__ __forceinline__ bool ink_ep2_wait(InkEp2Mail* mb, int v, int* host_err, int code, unsigned long long timeout_ns) {
    volatile unsigned* f = &mb->flag[v];
    const unsigned want = mb->epoch;
    if ((int)(*f - want) >= 0) return true;
    volatile int* lerr = &mb->err;
    if (*lerr != 0) return false;
    const unsigned long long t0 = ink_ep2_now_ns();
    while ((int)(*f - want) < 0) {
        if (ink_ep2_now_ns() - t0 > timeout_ns) {
            *lerr = code;
            if (host_err) *(volatile int*)host_err = code;
            __threadfence_system();
            return false;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
    }
    return true;
}

// Last block of a multi-block sender publishes `seq` into the other card's flag word (all blocks' P2P stores fenced before).
__device__ __forceinline__ void ink_ep2_publish_last(InkEp2Mail* lmb, int v, unsigned* remote_flag, unsigned nblocks) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned t = atomicAdd(&lmb->ticket[v], 1u);
        if (t == nblocks - 1) {
            lmb->ticket[v] = 0;
            __threadfence_system();
            *(volatile unsigned*)remote_flag = lmb->epoch;
        }
    }
}

// Same arithmetic as k_ink_moe_reduce8_tier0: sum of the slots whose expert is placed on this card, in slot order, from 0.
__device__ __forceinline__ float ink_ep2_tier_sum(const InkExpertDev* __restrict__ experts, const int32_t* __restrict__ tidx,
                                                  const float* __restrict__ base) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) {
        if (experts[tidx[k]].tier <= 1) s += base[(size_t)k * kInkHidden];
    }
    return s;
}

__global__ void k_ink_ep2_tick(InkEp2Mail* mb) {
    if (threadIdx.x == 0 && blockIdx.x == 0) mb->epoch += 1u;
}

// Primary: x [M, H] + top-8 ids/weights [M, 8] -> the peer's buffers (P2P stores). Mailbox: last block raises the peer's flag[v].
__global__ void __launch_bounds__(256) k_ink_ep2_send(
    const float* __restrict__ x, const int32_t* __restrict__ idx, const float* __restrict__ w, int M,
    float* __restrict__ px, int32_t* __restrict__ pidx, float* __restrict__ pw,
    InkEp2Mail* lmb, unsigned* remote_flag, int v) {
    const int n4 = M * (kInkHidden / 4);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* p4 = reinterpret_cast<float4*>(px);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) p4[i] = x4[i];
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < M * kInkTopK; i += 256) { pidx[i] = idx[i]; pw[i] = w[i]; }
    }
    if (lmb != nullptr) ink_ep2_publish_last(lmb, v, remote_flag, gridDim.x);
}

// Peer: wait for x + route of visit v (mailbox only).
__global__ void k_ink_ep2_recv(InkEp2Mail* mb, int v, int* host_err, unsigned long long timeout_ns) {
    if (threadIdx.x == 0) (void)ink_ep2_wait(mb, v, host_err, 0x100 + v, timeout_ns);
    __threadfence();
}

// Peer: masked sum of its own slots -> the primary's receive buffer y_rx [M, H] (P2P stores). Mailbox: last block raises the primary's flag[v].
__global__ void __launch_bounds__(256) k_ink_ep2_publish(
    const InkExpertDev* __restrict__ experts, const int32_t* __restrict__ topk_idx, const float* __restrict__ y_pair,
    float* __restrict__ y_rx, int M, InkEp2Mail* lmb, unsigned* remote_flag, int v) {
    const int tok = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (tok < M && d < kInkHidden) {
        y_rx[(size_t)tok * kInkHidden + d] =
            ink_ep2_tier_sum(experts, topk_idx + (size_t)tok * kInkTopK, y_pair + (size_t)tok * kInkTopK * kInkHidden + d);
    }
    if (lmb != nullptr) ink_ep2_publish_last(lmb, v, remote_flag, gridDim.x * gridDim.y);
}

// Primary: wait for the peer sum (mailbox only), then out = local masked sum + peer sum (the eager reduce + k_ink_add_f32).
__global__ void __launch_bounds__(256) k_ink_ep2_take(
    const InkExpertDev* __restrict__ experts, const int32_t* __restrict__ topk_idx, const float* __restrict__ y_pair,
    const float* y_rx, float* __restrict__ out, int M, InkEp2Mail* mb, int v, int* host_err, unsigned long long timeout_ns) {
    if (mb != nullptr) {
        if (threadIdx.x == 0) (void)ink_ep2_wait(mb, v, host_err, 0x200 + v, timeout_ns);
        __syncthreads();
        __threadfence();
    }
    const int tok = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (tok >= M || d >= kInkHidden) return;
    const size_t o = (size_t)tok * kInkHidden + d;
    const float s = ink_ep2_tier_sum(experts, topk_idx + (size_t)tok * kInkTopK, y_pair + (size_t)tok * kInkTopK * kInkHidden + d);
    out[o] = s + __ldcg(y_rx + o);
}

// Primary, one slot, M <= 16 (mode 0): k_ink_ep2_take + the ShortConv of k_ink_sconv4_seq (static taps, history update, add to cur) in one kernel.
__global__ void __launch_bounds__(256) k_ink_ep2_take_sconv_seq(
    const InkExpertDev* __restrict__ experts, const int32_t* __restrict__ topk_idx, const float* __restrict__ y_pair,
    const float* y_rx, const float* __restrict__ static_w, float* __restrict__ history, float* __restrict__ cur_io, int M,
    InkEp2Mail* mb, int v, int* host_err, unsigned long long timeout_ns) {
    if (mb != nullptr) {
        if (threadIdx.x == 0) (void)ink_ep2_wait(mb, v, host_err, 0x300 + v, timeout_ns);
        __syncthreads();
        __threadfence();
    }
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kInkHidden) return;
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const float scale = 0.44721359549995793f;   // 1/sqrt(5), the static-tap scale of k_ink_sconv4_seq
    const float4 dt = make_float4(0.f, 0.f, 0.f, 0.f);
    float h0 = history[0 * kInkHidden + c];
    float h1 = history[1 * kInkHidden + c];
    float h2 = history[2 * kInkHidden + c];
    for (int m = 0; m < M; ++m) {
        const size_t o = (size_t)m * kInkHidden + c;
        const float s = ink_ep2_tier_sum(experts, topk_idx + (size_t)m * kInkTopK, y_pair + (size_t)m * kInkTopK * kInkHidden + c);
        const float cur = s + __ldcg(y_rx + o);
        cur_io[o] = ink_sconv_step(h0, h1, h2, cur, sw, false, dt, scale, cur_io[o], true);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    history[0 * kInkHidden + c] = h0;
    history[1 * kInkHidden + c] = h1;
    history[2 * kInkHidden + c] = h2;
}

// ---- STRATA_INK_EP2_HEAD_SPLIT=1: vocab-split LM head across the two cards (mailbox graph pair only) ----
// The primary computes rows [0, split) of the BF16 head, the second card rows [split, N) from its own copy of those rows, with the same
// cuBLAS tile shapes, leading dimension and offsets as the one-card loop; the second card's logits land in the primary's logits buffer.
__device__ __forceinline__ bool ink_ep2_hwait_dev(InkEp2Mail* mb, int s, int* host_err, int code, unsigned long long timeout_ns) {
    volatile unsigned* f = &mb->hflag[s];
    const unsigned want = mb->epoch;
    if ((int)(*f - want) >= 0) return true;
    volatile int* lerr = &mb->err;
    if (*lerr != 0) return false;
    const unsigned long long t0 = ink_ep2_now_ns();
    while ((int)(*f - want) < 0) {
        if (ink_ep2_now_ns() - t0 > timeout_ns) {
            *lerr = code;
            if (host_err) *(volatile int*)host_err = code;
            __threadfence_system();
            return false;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
    }
    return true;
}
__device__ __forceinline__ void ink_ep2_hpublish_last(InkEp2Mail* lmb, int s, unsigned* remote_flag, unsigned nblocks) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned t = atomicAdd(&lmb->hticket[s], 1u);
        if (t == nblocks - 1) {
            lmb->hticket[s] = 0;
            __threadfence_system();
            *(volatile unsigned*)remote_flag = lmb->epoch;
        }
    }
}
// Primary: bf16 x [n16 x 16 bytes] -> the second card's buffer (P2P stores), then raise its hflag[s].
__global__ void __launch_bounds__(256) k_ink_ep2_hx_send(const uint4* __restrict__ x, int n16, uint4* __restrict__ px,
                                                         InkEp2Mail* lmb, unsigned* remote_flag, int s) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n16; i += gridDim.x * 256) px[i] = x[i];
    if (lmb != nullptr) ink_ep2_hpublish_last(lmb, s, remote_flag, gridDim.x);   // nullptr = eager form (events order the cards)
}
// Either card: wait for hflag[s] (second card: x arrived; primary: logits half arrived).
__global__ void k_ink_ep2_hwait(InkEp2Mail* mb, int s, int* host_err, int code, unsigned long long timeout_ns) {
    if (threadIdx.x == 0) (void)ink_ep2_hwait_dev(mb, s, host_err, code, timeout_ns);
    __threadfence();
}
// Second card: logits rows m < M, columns [c0, c0 + nc) of a [M, ld] buffer -> the same place in the primary's buffer, then raise its hflag[s].
__global__ void __launch_bounds__(256) k_ink_ep2_hpush(const float* __restrict__ src, float* __restrict__ dst, int M, int ld, int c0, int nc,
                                                       InkEp2Mail* lmb, unsigned* remote_flag, int s) {
    // float4 only when every row start (r * ld + c0) and both bases are 16-byte aligned: the head has N = 200058 (N % 4 == 2), so with
    // M > 1 (drafter verify rows) odd rows start 8 bytes off a float4 boundary (I74 Xid 13 misaligned address). Else float2, else scalar.
    const uintptr_t pa = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
    const bool v4 = ((ld | c0) & 3) == 0 && (pa & 15) == 0;
    const bool v2 = !v4 && ((ld | c0) & 1) == 0 && (pa & 7) == 0;
    const int vw = v4 ? 4 : (v2 ? 2 : 1);
    const int ncv = nc / vw;
    const long long tot = (long long)M * ncv;
    for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < tot; i += (long long)gridDim.x * 256) {
        const int r = (int)(i / ncv), c = (int)(i % ncv) * vw;
        const size_t o = (size_t)r * ld + c0 + c;
        if (v4)      *reinterpret_cast<float4*>(dst + o) = *reinterpret_cast<const float4*>(src + o);
        else if (v2) *reinterpret_cast<float2*>(dst + o) = *reinterpret_cast<const float2*>(src + o);
        else         dst[o] = src[o];
    }
    const int t = nc - ncv * vw;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < M * t; i += gridDim.x * 256) {
        const int r = i / t, c = ncv * vw + i % t;
        const size_t o = (size_t)r * ld + c0 + c;
        dst[o] = src[o];
    }
    if (lmb != nullptr) ink_ep2_hpublish_last(lmb, s, remote_flag, gridDim.x);
}

}  // namespace strata::ink
