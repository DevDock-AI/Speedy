// src/fastcore/step_rows.cuh - part of core.cu
// Which kernel multiplies a matrix with the rows of a step. The numbers are the same for every choice, only the time differs.
#pragma once

namespace speedy::fastcore { inline namespace FC_MODEL {

// Verifying several conversations at once: the attention kernel that keeps keys in shared memory pays from here on
// (16 rows: 0.5 % slower with it, 32 rows at 16,000 positions: 1.6 % faster)
static bool kv1_dec(int rows) { return rows > 16; }

// Least key tiles per part of an attention launch. Matters where a launch does not fit on the card at once: there the parts of a
// short text are pure overhead; with all of them running side by side they cost nothing. Negative: the parts' borders stay
// those of a small launch, so a row gives the same bits in every batch (2.6 % slower with 8 conversations, off by default)
static int qd_mint(int rows, int splits) {
    constexpr int kTiles = 16;
    static const int processors = [] {
        int dev, n;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
        return n;
    }();
    if (NKV * rows * splits <= 2 * processors) return 0;
    return options().same_bits_in_batches ? -kTiles : kTiles;
}

// More rows than a step has come from prompts and the parts after them: kernels that share each weight tile between many rows
constexpr int kManyRows = MAXM + 1;

template <class Few>
static void in_row_groups(int m, const Few& few) {
    for (int first = 0; first < m; first += kMaxBatchRows) few(first, std::min(kMaxBatchRows, m - first));
}

static void gemv_w16_rows(const W16& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st) {
    if (m < kManyRows) return in_row_groups(m, [&](int r, int n) { gemv_w16(w, x + (size_t)r * ldx, ldx, y + (size_t)r * ldy, ldy, n, st, 1, 0); });
    const int tiles = w.n / 16, groups = (m + 31) / 32;
    if (w.n % 64 == 0 && w.k % 128 == 0 && ldx % 8 == 0)
        k_rows_gemm<false><<<dim3(w.n / 64, groups), 128, 0, st>>>(w.w, nullptr, w.k, w.n, x, ldx, y, ldy, m);
    else if (tiles >= 8)
        k_rows_gemv<false><<<dim3(tiles, groups), 128, 0, st>>>(w.w, nullptr, w.k, x, ldx, y, ldy, m);
    else  // few tiles: more blocks by smaller groups of rows
        k_rows_gemv<false, 1, 8><<<dim3(tiles, (m + 7) / 8), 256, 0, st>>>(w.w, nullptr, w.k, x, ldx, y, ldy, m);
}

static void gemv_w8_rows(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st) {
    if (m < kManyRows) return in_row_groups(m, [&](int r, int n) { gemv_w8(w, x + (size_t)r * ldx, ldx, y + (size_t)r * ldy, ldy, n, st); });
    const int wide = (w.n + 63) / 64;
    if (w.n % 16 != 0 || w.n < 256 || w.k % 128 != 0 || ldx % 8 != 0)
        k_rows_gemv<true><<<dim3(w.n / 16, (m + 31) / 32), 128, 0, st>>>(w.q, w.s, w.k, x, ldx, y, ldy, m);
    else if (w.n >= 4096)  // a wide matrix is read half as often with 64 rows a block
        k_rows_gemm<true, 64><<<dim3(wide, (m + 63) / 64), 128, 0, st>>>(w.q, w.s, w.k, w.n, x, ldx, y, ldy, m);
    else
        k_rows_gemm<true><<<dim3(wide, (m + 31) / 32), 128, 0, st>>>(w.q, w.s, w.k, w.n, x, ldx, y, ldy, m);
}

// ---- a prompt's rows with INT8 rows on both sides

// INT4 weights as INT8 in the scratch for that, or none
W8 CardCore::pf8(const W4& w) {
    const bool can = w48_ && w.q && !w.glu && w.bits == 4;
    return can ? w4_to_w8(w, w48_, st_) : W8{};
}

void CardCore::qsa_proj(const W8& w8, const W4& w4, const bf16* x, const __half* xh, int ldx, float* y, int ldy, int m) {
    if (!w4.q) return rows8(w8, x, ldx, y, ldy, m, st_);
    if (!pf_ && xh) return gemv_w4h(w4, xh, ldx, y, ldy, m, st_);
    const W8 wide = pf_ ? pf8(w4) : W8{};
    if (wide.q) rows8(wide, x, ldx, y, ldy, m, st_);
    else gemm_w4(w4, x, ldx, y, ldy, m, st_);
}

static size_t rows8_bytes(const W8& w, int m) { return (size_t)m * w.k + (size_t)m * (w.k / 128) * sizeof(float2); }

// Where the rows go as INT8: the experts' activation buffer, idle outside the experts. Null: this product runs on the rows as
// they are
int8_t* CardCore::rows8_ws(const W8& w, int ldx, int m, cudaStream_t st) {
    const bool fits_kernel = pf_ && m >= 64 && st == st_ && w.k % 128 == 0 && w.k <= RQ_KMAX && ldx % 8 == 0;
    const size_t room = qsa_split_ ? std::min(pfact_bytes_, (size_t)4 << 20) : pfact_bytes_;
    return fits_kernel && rows8_bytes(w, m) <= room ? reinterpret_cast<int8_t*>(pfact_) : nullptr;
}

// Weight tiles (of 32 rows) per block: 4, 3 or 2. A round of blocks over the card takes about t + 0.75 (5504 x 2560 with 512
// rows: 42.9, 35.5, 25.0 us for 4, 3, 2), so fewer tiles win where they leave no mostly empty last round, e.g. 528 outputs at
// 512 rows: 41.1 -> 24.2 us. Fewer only from 5 % expected gain, and not for short prompts (slower at every size below 128 rows)
static int rows8_tiles(int blocks_down, int outputs, int rows, int processors) {
    const auto cost = [&](int t) {
        const int64_t blocks = (int64_t)blocks_down * ((outputs + 32 * t - 1) / (32 * t));
        return (blocks + processors - 1) / processors * (4 * t + 3);
    };
    int best = 4;
    if (rows < 128) return best;
    for (const int t : {3, 2})
        if (cost(t) * 100 <= cost(4) * 95 && cost(t) < cost(best)) best = t;
    return best;
}

// ready: the caller has written the INT8 rows
void CardCore::rows8(const W8& w, const bf16* x, int ldx, float* y, int ldy, int m, cudaStream_t st, bool ready) {
    int8_t* const rows = rows8_ws(w, ldx, m, st);
    if (!rows) {
        CHECK(!ready, "rows8: INT8 rows without their buffer");
        return gemv_w8_rows(w, x, ldx, y, ldy, m, st);
    }
    const auto room = [](auto kernel, size_t bytes) { return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); };
    if (!rq_attr_) {
        CUDA_CHECK(room(k_rows_qt<4>, rq_room<4>()));
        CUDA_CHECK(room(k_rows_qt<3>, rq_room<3>()));
        CUDA_CHECK(room(k_rows_qt<2>, rq_room<2>()));
        if (const cudaError_t e = room(k_rows_qm<0, 2>, RM_SMEM); e != cudaSuccess) {  // more shared memory than usual: k_rows_qt<4> does the same
            cudaGetLastError();
            rm_off_ = true;
            fprintf(stderr, "[fastcore] %zu B of shared memory per block refused (%s): prompts' row products take the smaller kernel\n", RM_SMEM,
                    cudaGetErrorString(e));
        }
        CUDA_CHECK(cudaDeviceGetAttribute(&rq_sms_, cudaDevAttrMultiProcessorCount, dev_));
        rq_attr_ = true;
    }
    float2* const scales = reinterpret_cast<float2*>(rows + (size_t)m * w.k);
    if (!ready) {
        lend_use(rows, rows8_bytes(w, m), "row GEMM workspace (pfact_)");
        k_x_to_r8<<<m, w.k / 16, 0, st>>>(x, ldx, w.k, rows, scales);
    }
    const int down = (m + RQ_TB - 1) / RQ_TB, tiles = rows8_tiles(down, w.n, m, rq_sms_);
    const auto launch = [&](auto kernel, size_t shared) {
        kernel<<<dim3(down, (w.n + 32 * tiles - 1) / (32 * tiles)), 256, shared, st>>>(w.q, w.s, w.k, w.n, rows, scales, y, ldy, m);
    };
    if (tiles == 2) launch(k_rows_qt<2>, rq_room<2>());
    else if (tiles == 3) launch(k_rows_qt<3>, rq_room<3>());
    else if (rm_off_) launch(k_rows_qt<4>, rq_room<4>());
    else launch(k_rows_qm<0, 2>, RM_SMEM);
}

}}  // namespace speedy::fastcore::FC_MODEL
