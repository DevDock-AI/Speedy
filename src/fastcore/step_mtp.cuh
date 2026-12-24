// src/fastcore/step_mtp.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// the draft layer alone, its inputs from pinned memory
void CardCore::body_mtp(int m, bool chain) {
    CUDA_CHECK(cudaMemcpyAsync(toks_, tok_h_, m * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(mposd_, pos_h_, 4, cudaMemcpyHostToDevice, st_));
    comm_begin_unit(ctr_, st_);
    ll_idx_ = 0;
    mtp_core(m, chain, toks_, motok_, nullptr);
    CUDA_CHECK(cudaMemcpyAsync(out_h_, motok_, m * 4, cudaMemcpyDeviceToHost, st_));
}

// streams of the draft layer from a token's embedding and the hidden streams of the row before it
void CardCore::mtp_streams(int m, const int* toks, const float* hidden) {
    k_mtp_prep<<<dim3(m, HC + 1), 256, 0, st_>>>(embed_, toks, hidden, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
    gemv_w8_rows(mtp_fce_, mtp_en_, H, mtp_fe_, H, m, st_);
    const int rows = m * HC;  // each stream is a row here
    for (int at = 0; at < rows; at += kMaxBatchRows) {
        const size_t skip = (size_t)at * H;
        gemv_w8(mtp_fch_, mtp_hn_ + skip, H, mtp_fh_ + skip, H, std::min(kMaxBatchRows, rows - at), st_);
    }
    k_mtp_comb<<<m, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rm_);
}

// The draft layer over m rows at positions mposd_[0] on: a draft per row to `out`. chain: its hidden streams come from its
// own last row (Rmin_), else from the main layers (Rsave_). Row *last_row (nullptr: the last) starts the chain.
void CardCore::mtp_core(int m, bool chain, const int* toks, int* out, const int* last_row) {
    curpos_ = mposd_;
    const float* const hidden = chain ? Rmin_ : Rsave_;
    mtp_streams(m, toks, hidden);
    const std::pair<float*, float*> own{R_, R2_};
    R_ = Rm_;
    R2_ = Rm2_;
    hc_read(mtp_.hca, m, true);
    qsa(mtp_, m);
    hc_write(m);
    hc_read(mtp_.hcm, m, true);
    moe(mtp_, m);
    hc_write(m);
    flush_y(m);
    // the chain goes on from this row's own streams, or (mtp_chain_main_) every draft from the row the first one read
    if (!mtp_chain_main_ || !chain)
        k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, mtp_chain_main_ ? hidden : R_, last_row, m - 1);
    const int rows = pf_ ? 1 : m;  // a prompt needs the last row's draft only
    R_ += (size_t)(m - rows) * RW;
    hc_read(mtp_mixer_, rows, false);
    std::tie(R_, R2_) = own;
    head(rows, out, true);
    curpos_ = posd_;
}
