// src/fastcore/step_hc.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// Hyper-connections: every block reads its input x_ / xh_ as a gated mix of the HC residual streams and adds its output to all of
// them, each with its own factor. A read is down (a product with the concatenated streams), mid (norms, the hidden values, the
// factors for the write) and up (the gates and the mix). The write waits in y_ for the next read, which applies it on the way.

// f.operator()<N>() for the number N of 8-row tiles that the m <= 32 rows of a step need
template <class F>
static void with_step_tiles(int m, F f) {
    switch ((m + 7) / 8) {
        case 1: f.template operator()<1>(); break;
        case 2: f.template operator()<2>(); break;
        case 3: f.template operator()<3>(); break;
        default: f.template operator()<4>(); break;
    }
}

// Load a piece of memory into the level 2 cache beside the current work: begin before that work, end after it
void CardCore::fetch_beside_begin(const void* p, size_t bytes) {
    CUDA_CHECK(cudaEventRecord(pfe0_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
    prefetch_l2(p, bytes, pfs_);
    CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
}
void CardCore::fetch_beside_end() { CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0)); }

// The weights of the product after the next kernel: that kernel's blocks fetch them when they are done (tpf_p_, tpf_b_; used up by
// the launch). Single-sequence steps only, and not when two workers share the card's cache. 3 MB is what the product's first
// blocks read (three cards: 7.95 ms a step, the whole matrix 7.99, nothing 8.17)
void CardCore::tail_pf(const W8& w, int m) {
    if (tpf_on_ < 0) {
        int workers = 0;
        for (int g = 0; g < p_.ngpu; g++) workers += comm_.dev[g] == dev_;
        tpf_on_ = workers == 1;
    }
    const bool on = tpf_on_ && !pf_ && m <= 8 && w.q;
    tpf_p_ = on ? reinterpret_cast<const char*>(w.q) : nullptr;
    tpf_b_ = on ? std::min(w8_qbytes(w.n, w.k), (size_t)3 << 20) : 0;
}

// down for prompt rows: adds into u and the sums of squares ss, both zeroed before. The inputs are cut in two, so an output gets
// exactly two additions and their order does not matter. With fu / fs: exact fixed-point sums, four cuts
static void hcd_pf2(const HcW& w, const float* R, float* u, int m, float* ss, unsigned long long* fu, unsigned long long* fs, cudaStream_t s) {
    const int groups = (m + 31) / 32;
    if (fu) k_hcd_pf2<1><<<dim3(3, HC * 4, groups), 224, 0, s>>>(w.fd.q, w.fd.s, R, u, m, ss, fu, fs);
    else k_hcd_pf2<2><<<dim3(3, HC * 2, groups), 224, 0, s>>>(w.fd.q, w.fd.s, R, u, m, ss, fu, fs);
}

// up for prompt rows, from the hidden values and the norms
static void hcu_rows(const HcW& w, const __half* hidden, const float* norms, const float* R, bf16* x, __half* xh, int m, cudaStream_t s) {
    if (m > MAXM) {
        constexpr int shared = hcu3_smem<2, 2>();
        static_assert(shared <= 48 * 1024, "k_hcu_pf3: a launch without the larger shared memory");
        k_hcu_pf3<2, 2, 2, true><<<dim3(HCU_TILES / 8, std::clamp((m + 15) / 16, 1, 2)), 256, shared, s>>>(w.uq, w.us, hidden, norms, R, w.norm, x, xh, m);
    } else {
        k_hcu_pf2<<<dim3((HCU_TILES + 7) / 8, 1), 256, 0, s>>>(w.uq, w.us, hidden, norms, R, w.norm, x, xh, m);
    }
}

void CardCore::hc_read(const HcW& w, int m, bool inject) {
    if (m > MAXM) { hc_read_batch(w, m, inject); return; }
    const float* const y = ypend_ ? y_ : nullptr;  // the write that is still to be done
    ypend_ = false;
    const int warps = HC * HCD_GPS / HCD_GPW;  // of one row tile: each takes HCD_GPW groups of 128 inputs
    if (m <= 8) {
        k_hcd_s<<<dim3(HCD_ROWS / 16, warps / 4), 128, 0, st_>>>(w.fd.q, w.fd.s, R_, hcp_, m, y, inj_);
    } else {  // more rows: a block shares its converted inputs between HCDX_TW row tiles
        with_step_tiles(m, [&]<int N>() {
            k_hcd_x<N><<<dim3(warps, (HCD_ROWS / 16 + HCDX_TW - 1) / HCDX_TW), 32 * HCDX_TW, 0, st_>>>(w.fd.q, w.fd.s, R_, hcp_, m, y, inj_);
        });
    }
    const bool fetch = m <= 8 && !pf_;  // mid mostly waits: the weights of up come meanwhile
    if (fetch) fetch_beside_begin(w.uq, (size_t)HCU_TILES * (HCU_KS / 2) * 32 * 16);
    k_hc_mid_dec<<<m, 512, 0, st_>>>(hcp_, R_, hh_pf_, rinv_pf_, inject ? inj_ : nullptr, y, inj_);
    if (fetch) fetch_beside_end();
    with_step_tiles(m, [&]<int N>() {  // zeroes y for the next sum over the cards
        k_hcu<N><<<(HCU_TILES + 7) / 8, 256, 0, st_>>>(w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m, const_cast<float*>(y), tpf_p_, tpf_b_);
    });
    tpf_p_ = nullptr; tpf_b_ = 0;
}

void CardCore::hc_read_batch(const HcW& w, int m, bool inject) {
    flush_y(m);
    const size_t sums = (size_t)m * HC * HCD_ROWS, norms = (size_t)m * HC;
    if (detpart_) {
        hcd_pf2(w, R_, hu_, m, hss_, detpart_, detpart_ + sums, st_);
        k_fx_to_f<<<256, 256, 0, st_>>>(detpart_, hu_, sums);  // zeroes the fixed-point buffer again
        k_fx_to_f<<<64, 256, 0, st_>>>(detpart_ + sums, hss_, norms);
    } else {
        CUDA_CHECK(cudaMemsetAsync(hu_, 0, sums * 4, st_));
        CUDA_CHECK(cudaMemsetAsync(hss_, 0, norms * 4, st_));
        hcd_pf2(w, R_, hu_, m, hss_, nullptr, nullptr, st_);
    }
    k_hc_mid_pf<<<m, 352, 0, st_>>>(hu_, hss_, hh_pf_, rinv_pf_, inject ? inj_ : nullptr);
    hcu_rows(w, hh_pf_, rinv_pf_, R_, x_, xh_, m, st_);
}

// The block's output part_ of every card is summed into y_; the next read (or flush_y) adds it to the streams
void CardCore::hc_write(int m) {
    static const bool low_latency = env_int("SPEEDY_FC_LL", 1);
    // the sum over the cards mostly waits: in steps of several sequences the next read's weights come meanwhile
    const bool fetch = in_batch_ && m > 8 && m <= MAXM && !pf_ && next_hc_;
    if (fetch) fetch_beside_begin(next_hc_->fd.q, (size_t)next_hc_->fd.n * next_hc_->fd.k);
    // one card: the part is the sum. The buffers change places, and back again with the layer's second write
    if (p_.ngpu == 1) std::swap(y_, part_);
    else allreduce_add(y_, part_, m, H, comm_, p_.rank, ctr_, st_, nullptr, 0.f, nullptr, low_latency && m <= kMaxBatchRows ? ll_idx_++ : -1);
    if (fetch) fetch_beside_end();
    next_hc_ = nullptr;
    ypend_ = true;
}

void CardCore::flush_y(int m) {
    if (!ypend_) return;
    k_hc_write<<<m, 512, 0, st_>>>(R_, inj_, y_);
    ypend_ = false;
}
