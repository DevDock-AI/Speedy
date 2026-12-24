// src/fastcore/head_capture.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// Log-probabilities for the host. A conversation that steps alone gets its rows' logits as they are (lp_copy, lp_read); in
// a batched step the cards reduce every row to what the host needs: its best tokens, and maximum and sum of the exponentials
// of LP_PARTS parts (lp_reduce, lp_done, lp_top).
void CardCore::set_constrained(int slot, bool on) {
    con_slot_.at(slot) = on;
    if (slot == cur_slot_) con_ = on;
    if (!on) set_lp(slot, false);
}

void CardCore::set_lp(int slot, bool on) {
    on = on && p_.last();
    if (on && !lp_host_.at(slot)) {
        CUDA_CHECK(cudaSetDevice(dev_));
        CUDA_CHECK(cudaMallocHost((void**)&lp_host_[slot], (size_t)MASK_ROWS * vslice() * 4));
        if (!lp_fix_) CUDA_CHECK(cudaMallocHost((void**)&lp_fix_, (size_t)MASK_ROWS * kH4MaxR * 8));
        if (lp_map_.empty()) {
            lp_map_.resize(vslice());
            copy_lmap(lp_map_.data());
        }
    }
    lp_slot_.at(slot) = on;
    lpst_n_.at(slot) = 0;
    if (slot == cur_slot_) lp_h_ = lp_of(slot);
}
// still captured, but it steps in batches from now on
void CardCore::set_lp_batched(int slot) {
    con_slot_.at(slot) = 0;
    lpst_n_.at(slot) = 0;
    if (slot == cur_slot_) con_ = false;
}

// this card's part of a row, by token. Whoever calls has waited for the step already
void CardCore::lp_read(int slot, int row, float* out) {
    if (!p_.last() || !lp_host_.at(slot)) return;
    const int width = vslice();
    const auto put = [&](int local, float value) {
        if (local < 0 || local >= width) return;
        if (const int t = lp_map_[local]; t >= 0 && t < VOCAB) out[t] = value;
    };
    const float* const logits = lp_host_[slot] + (size_t)row * width;
    for (int i = 0; i < width; i++) put(i, logits[i]);
    if (row >= lp_fix_m_ || lp_fix_slot_ != slot) return;
    // the INT4 head's candidates: the exact values, which decided
    const int* const which = (const int*)lp_fix_ + row * lp_fix_r_;
    const float* const exact = lp_fix_ + MASK_ROWS * kH4MaxR + row * lp_fix_r_;
    for (int j = 0; j < lp_fix_r_; j++) put(which[j], exact[j]);
}
// those candidates to the host, before bias and penalties change them
void CardCore::lp_exact(int m, int R) {
    lp_fix_m_ = 0;
    if (!lp_of(cur_slot_) || !lp_fix_) return;
    lp_fix_m_ = std::min(m, (int)MASK_ROWS);
    lp_fix_r_ = R;
    lp_fix_slot_ = cur_slot_;
    const size_t bytes = (size_t)lp_fix_m_ * R * 4;
    CUDA_CHECK(cudaMemcpyAsync(lp_fix_, h4ws_.cand, bytes, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(lp_fix_ + MASK_ROWS * kH4MaxR, h4ws_.ex, bytes, cudaMemcpyDeviceToHost, st_));
}

int CardCore::lp_top(int slot, int row, float* cand, double* part, float* exact) const {
    if (!p_.last() || row < 0 || row >= lpst_n_.at(slot)) return 0;
    const auto take = [row](const auto& rows, size_t width, auto* to) { std::copy_n(rows.data() + row * width, width, to); };
    take(lpst_c_[slot], LP_K * 2, cand);
    take(lpst_x_[slot], LP_K, exact);
    take(lpst_s_[slot], LP_PARTS * 2, part);
    return 1;
}
static_assert(CardCore::LP_K == kTopK, "the sampler's list is reported");

// grid (LP_PARTS, m): part p of row r of this card's raw logits slice -> {max, sum exp(x - max)} (non-finite values count
// as unreachable, as the server's log-softmax); exp in fp32, the sum in fp64
__global__ void __launch_bounds__(256) k_lp_lse(const float* __restrict__ logits, int n, double* __restrict__ out) {
    __shared__ float smx[8];
    __shared__ double ssum[8];
    const int r = blockIdx.y, np = gridDim.x, per = (n + np - 1) / np;
    const int i0 = blockIdx.x * per, i1 = min(n, i0 + per);
    const float* row = logits + (size_t)r * n;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float mx = -INFINITY;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float x = row[i];
        if (isfinite(x)) mx = fmaxf(mx, x);
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smx[wid] = mx;
    __syncthreads();
    mx = smx[0];
    for (int w = 1; w < 8; w++) mx = fmaxf(mx, smx[w]);
    double s = 0.0;
    if (isfinite(mx))
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const float x = row[i];
            if (isfinite(x)) s += (double)expf(x - mx);
        }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) ssum[wid] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < 8; w++) t += ssum[w];
        out[((size_t)r * np + blockIdx.x) * 2] = (double)mx;
        out[((size_t)r * np + blockIdx.x) * 2 + 1] = t;
    }
}
// (review L1) per list entry of row r (local ids, before the remap): the exact BF16 value when the INT4-screen head rescored
// that token for the row (cand / ex: the head's candidates), else NaN (no screen: cand null)
__global__ void k_lp_exact(const float* __restrict__ lpc, const int* __restrict__ cand, const float* __restrict__ ex, int R,
                           float* __restrict__ lpx) {
    const int r = blockIdx.x, e = threadIdx.x;
    const int id = __float_as_int(lpc[((size_t)r * kTopK + e) * 2 + 1]);
    float v = __int_as_float(0x7fc00000);
    if (cand)
        for (int j = 0; j < R; j++)
            if (cand[r * R + j] == id) { v = ex[r * R + j]; break; }
    lpx[(size_t)r * kTopK + e] = v;
}
// right after the head's product, before any limit: the raw logits
void CardCore::lp_reduce(int m, int n) {
    topk_local(logits_, n, m, 0, lpc_d_, st_);
    k_lp_lse<<<dim3(LP_PARTS, m), 256, 0, st_>>>(logits_, n, lps_d_);
    if (lpdbg_d_) CUDA_CHECK(cudaMemcpyAsync(lpdbg_d_, logits_, (size_t)m * n * 4, cudaMemcpyDeviceToDevice, st_));
}
// with the exact values where the INT4 head computed them (ws), and tokens instead of rows
void CardCore::lp_done(int m, int n, const int* map, const H4Ws* ws, int R) {
    const H4Ws found = ws ? *ws : H4Ws{};
    k_lp_exact<<<m, kTopK, 0, st_>>>(lpc_d_, found.cand, found.ex, R, lpx_d_);
    if (ws && lpdbg_d_) h4_scatter(*ws, m, R, lpdbg_d_, n, st_);
    const int entries = m * kTopK;
    k_remap_cand<<<(entries + 255) / 256, 256, 0, st_>>>(lpc_d_, entries, map);
}
