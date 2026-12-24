// src/fastcore/step_gdn.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// The recurrent mixer (gated delta rule): in-projection x_ -> proj_ (queries, keys, values of the card's heads, then the output
// gate), causal convolution, the recurrence -> gates_, gated norm and out-projection -> part_.

// The rows of a prompt batch through the recurrence 64 at a time. The fast form convolves and normalizes by itself, but reads decay
// and rate only from unpadded rows; otherwise (4 cards) it takes the convolved rows, and the normalized queries and keys are
// prepared here. Both give the same bits.
void CardCore::recur_in_chunks(Layer& L, const float* conv_out, int m) {
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, conv = 2 * kl * DK + vl * DV;
    ::DeltaShape heads{};
    heads.nk = kl;
    heads.nv = vl;
    for (int v = p_.v0; v < p_.v1; v++) heads.v2k[v - p_.v0] = v / (LNV / LNK) - p_.k0;
    heads.ab_pad = vl;
    heads.ab_splits = 1;
    heads.ab_rows = m;
    if (conv_out) {
        k_dn_qk<<<dim3(m, kl + 1), 128, 0, st_>>>(conv_out, conv, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, dnqk_, dngb_);
        ::dn_core_chunked(conv_out, conv, heads, dnqk_, dngb_, L.S, 0, zero_d_, m, gates_, st_, 0);
        return;
    }
    ::DnConvIn rows{};
    rows.proj = proj_;
    rows.ld = conv + vl * DV;
    rows.w = L.conv_w;
    rows.hist32 = L.conv_hist;
    rows.pend = L.conv_pend;
    rows.pn = posd_ + 1;
    rows.ab = proj2_;
    rows.A = L.A;
    rows.dt_bias = L.dtb;
    rows.prep2 = 3;         // two blocks on a processor
    rows.scan_auto = true;  // wide slices when the narrow ones would need a second round
    ::dn_core_chunked(nullptr, conv, heads, nullptr, nullptr, L.S, 0, zero_d_, m, gates_, st_, 0, false, &rows);
}

// A prompt batch: its rows enter the state at once
void CardCore::gdn_batch(Layer& L, int m) {
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, conv = 2 * kl * DK + vl * DV, width = conv + vl * DV;
    const float* const gate = proj_ + conv;
    auto project = [&](const W8& w8, const W4& w4, const bf16* x, int x_stride, float* y, int y_stride) {
        if (w8.q) rows8(w8, x, x_stride, y, y_stride, m, st_);
        else if (const W8 wide = pf8(w4); wide.q) rows8(wide, x, x_stride, y, y_stride, m, st_);
        else gemm_w4(w4, x, x_stride, y, y_stride, m, st_);
    };
    // the recurrence row by row over rows n; n = 0 only brings the state up to date with the previous step's accepted rows
    auto row_by_row = [&](int n) {
        k_dn_rec_d<<<dim3(vl, 16), 128, 0, st_>>>(qbuf_, conv, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend, posd_ + 1, stepc_,
                                                  gates_, n, true);
    };
    auto new_history = [&] {
        k_dn_conv_hist<<<(conv + 255) / 256, 256, 0, st_>>>(proj_, width, conv, L.conv_hist, L.conv_pend, posd_ + 1, m);
    };
    project(L.dn_in8, L.dn_in, x_, H, proj_, width);
    gemv_w16_rows(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, st_);
    const bool chunks = m >= 64, fused = chunks && dn_ab_ld(vl) == 2 * vl;
    if (!fused) {
        if (m >= 16) {
            k_dn_conv_par<<<dim3((conv + 255) / 256, (m + 15) / 16), 256, 0, st_>>>(proj_, width, conv, L.conv_w, L.conv_hist, L.conv_pend,
                                                                                  posd_ + 1, qbuf_, m);
            new_history();
        } else {
            k_dn_conv_d<<<(conv + 255) / 256, 256, 0, st_>>>(proj_, width, conv, L.conv_w, L.conv_hist, L.conv_pend, posd_ + 1, qbuf_, m, true);
        }
        row_by_row(chunks ? 0 : m);
        if (chunks) recur_in_chunks(L, qbuf_, m);
        k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(gates_, gate, width, L.dn_norm, vl, nullptr, vl * DV, ab_);
        project(L.dn_out8, L.dn_out, ab_, vl * DV, part_, H);
        return;
    }
    row_by_row(0);
    recur_in_chunks(L, nullptr, m);
    new_history();
    // with 8-bit weights the norm writes the out-projection's quantized input itself
    const W8 out = L.dn_out8.q ? L.dn_out8 : pf8(L.dn_out);
    if (int8_t* const q = out.q ? rows8_ws(out, vl * DV, m, st_) : nullptr) {
        const size_t bytes = (size_t)m * vl * DV;
        lend_use(q, bytes + (size_t)m * vl * 8, "row GEMM workspace (pfact_)");
        k_dn_out_r8w<<<(m * vl + 7) / 8, 256, 0, st_>>>(gates_, gate, width, L.dn_norm, vl, m, q, reinterpret_cast<float2*>(q + bytes));
        rows8(out, ab_, vl * DV, part_, H, m, st_, true);
        return;
    }
    k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(gates_, gate, width, L.dn_norm, vl, nullptr, vl * DV, ab_);
    if (out.q) rows8(out, ab_, vl * DV, part_, H, m, st_);
    else gemm_w4(L.dn_out, ab_, vl * DV, part_, H, m, st_);
}

// A step: its rows wait beside the state until the next step knows how many of them were accepted
void CardCore::gdn(Layer& L, int, int, int m) {
    if (pf_) { gdn_batch(L, m); return; }
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, conv = 2 * kl * DK + vl * DV, width = conv + vl * DV;
    const float* const gate = proj_ + conv;
    const bool small = m <= 8;  // (32 rows, 8 sequences: the side stream cost 795 -> 642 tok/s)
    if (small) {  // the two-block product for decay and rate runs beside the in-projection
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        gemv_w16(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, pfs_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    }
    const bool conv_inside = small && L.dn_in8.q && m < kManyRows && conv % 16 == 0;
    if (conv_inside) {
        W8ConvArgs c;
        c.cw = L.conv_w; c.hist = L.conv_hist; c.pend = L.conv_pend; c.pn = posd_ + 1; c.out = qbuf_; c.ch = conv;
        gemv_w8_conv(L.dn_in8, x_, H, proj_, width, m, st_, c);
    } else if (L.dn_in8.q) gemv_w8_rows(L.dn_in8, x_, H, proj_, width, m, st_);
    else gemv_w4h(L.dn_in, xh_, H, proj_, width, m, st_);
    if (!small) gemv_w16(L.dn_ab, x_, H, proj2_, dn_ab_ld(vl), m, st_);
    if (!conv_inside)
        k_dn_conv_d<<<(conv + 255) / 256, 256, 0, st_>>>(proj_, width, conv, L.conv_w, L.conv_hist, L.conv_pend, posd_ + 1, qbuf_, m);
    if (small) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
    const dim3 grid(vl, 16);
    if (!L.dn_out8.q) {
        k_dn_rec_d<<<grid, 128, 0, st_>>>(qbuf_, conv, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend, posd_ + 1, stepc_, gates_, m);
        k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(gates_, gate, width, L.dn_norm, vl, ah_, vl * DV);
        gemv_w4h(L.dn_out, ah_, vl * DV, part_, H, m, st_);
        return;
    }
    tail_pf(L.dn_out8, m);  // the blocks that finish first fetch the out-projection's weights
    if (dnctr_) {  // each head's last block applies the gated norm
        k_dn_rec_d<true><<<grid, 128, 0, st_>>>(qbuf_, conv, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend, posd_ + 1, stepc_, gates_,
                                               m, false, gate, width, L.dn_norm, ab_, vl * DV, dnctr_, tpf_p_, tpf_b_);
    } else {
        k_dn_rec_d<<<grid, 128, 0, st_>>>(qbuf_, conv, kl, vl, p_.k0, p_.v0, proj2_, L.A, L.dtb, L.S, L.rec_pend, posd_ + 1, stepc_, gates_, m);
        k_dn_out<<<dim3(vl, m), 128, 0, st_>>>(gates_, gate, width, L.dn_norm, vl, nullptr, vl * DV, ab_, tpf_p_, tpf_b_);
    }
    tpf_p_ = nullptr; tpf_b_ = 0;
    gemv_w8_rows(L.dn_out8, ab_, vl * DV, part_, H, m, st_);
}

// The attention layout with two blocks on a processor, for prompt rows and steps of more than 16 rows. Its blocks wait for the
// other cards' queries while they hold all registers, so it is out of the question when two workers share this card. Decided by
// the worker's first attention launch.
void CardCore::qd_kv1_decide() {
    if (qd_kv1_ >= 0) return;
    int workers = 0;
    for (int g = 0; g < p_.ngpu; g++) workers += comm_.dev[g] == dev_;
    qd_kv1_ = workers == 1;
    if (p_.rank != 0 && workers == 1) return;
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_qsa_dec<true>, 128, QD_SMEM1));
    fprintf(stderr, "[fastcore] rank %d attention layout: %s (%d blocks per processor)\n", p_.rank,
            qd_kv1_ ? "two blocks per processor for prompt rows and steps of more than 16 rows" : "the steps' layout everywhere, two workers share this card",
            blocks);
}
