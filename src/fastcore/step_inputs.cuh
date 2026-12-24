// src/fastcore/step_inputs.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// ---- multimodal prompts (core_kernels.cuh: g_img, g_mm)
void CardCore::mm_init(int ns) {
    CUDA_CHECK(cudaSetDevice(dev_));
    mmcur_ = (int*)dalloc(2 * 4);
    mmdel_ = (int*)dalloc((size_t)ns * 4);
    mmtab_rows_ = pfbn_ + 8;  // a prefill chunk (<= pf_batch() rows) + the 3 rows before it (pooled indexer keys)
    mmtab_ = (int*)dalloc((size_t)(3 + 3 * mmtab_rows_) * 4);
    CUDA_CHECK(cudaMemset(mmcur_, 0, 2 * 4));
    CUDA_CHECK(cudaMemset(mmdel_, 0, (size_t)ns * 4));
    const int hdr[3] = {0, 0, -1};
    CUDA_CHECK(cudaMemcpy(mmtab_, hdr, sizeof hdr, cudaMemcpyHostToDevice));
    mmdel_h_.assign(ns, 0);
    mmtab_slot_ = -1;
    MmPos m;
    m.cur = mmcur_;
    m.del = mmdel_;
    m.tab = mmtab_;
    CUDA_CHECK(cudaMemcpyToSymbol(g_mm, &m, sizeof m));
}
void CardCore::set_image_table(const bf16* t) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaMemcpyToSymbol(g_img, &t, sizeof t));
}
void CardCore::set_rope_slot(int s, int delta) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (mmdel_h_.at(s) == delta) return;
    mmdel_h_[s] = delta;
    CUDA_CHECK(cudaMemcpyAsync(mmdel_ + s, &mmdel_h_[s], 4, cudaMemcpyHostToDevice, st_));
    if (s == cur_slot_) {
        const int c[2] = {s, delta};
        CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
void CardCore::set_rope_chunk(int s, int i0, int m, const int* r3) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!r3) {
        if (mmtab_slot_ != s) return;
        const int hdr[3] = {0, 0, -1};
        CUDA_CHECK(cudaMemcpyAsync(mmtab_, hdr, sizeof hdr, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        mmtab_slot_ = -1;
        return;
    }
    const int a = std::max(0, i0 - 3), rows = i0 + m - a;
    CHECK(rows <= mmtab_rows_, "fastcore: multimodal chunk of %d rows (table %d)", rows, mmtab_rows_);
    std::vector<int> v(3 + 3 * (size_t)rows);
    v[0] = rows;
    v[1] = a;
    v[2] = s;
    std::copy(r3 + 3 * (size_t)a, r3 + 3 * (size_t)(i0 + m), v.begin() + 3);
    CUDA_CHECK(cudaMemcpyAsync(mmtab_, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    mmtab_slot_ = s;
}

void CardCore::set_history(const int* ids, int n, int kfull) {
    if (p_.pp()) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!lk_on_) return;
    CHECK(lk_kfull_ < 0 || lk_kfull_ == kfull, "flash lookup: MTP k changed (%d -> %d)", lk_kfull_, kfull);
    lk_kfull_ = kfull;
    std::vector<int> hv;
    if (std::any_of(ids, ids + n, [](int t) { return t >= kImgToken; })) {  // image rows: <|image_pad|> (never drafted)
        hv.assign(ids, ids + n);
        for (int& t : hv) t = dev_tok(t);
        ids = hv.data();
    }
    CUDA_CHECK(cudaMemcpy(hd_, ids, (size_t)n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(hn_d_, &n, 4, cudaMemcpyHostToDevice));
    {
        int rg[2] = {0, 0};
        for (int i = 0; i < n; i++) lk_region_tok(ids[i], rg);
        CUDA_CHECK(cudaMemcpy(lkrg_, rg, 8, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemsetAsync(lkbest_, 0, 8, st_));
    if (lkbestc_) CUDA_CHECK(cudaMemsetAsync(lkbestc_, 0, 8, st_));
    lk_scan_emit();
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// rank 0's lookup result (count + drafts) into lk_ on every rank; counts the calls where a rank's own result differed
__global__ void k_lk_agree(const float* __restrict__ all, int n, int ngpu, int* __restrict__ lk, unsigned* __restrict__ diff) {
    const int i = threadIdx.x;
    bool d = false;
    if (i < n) {
        const unsigned v0 = __float_as_uint(all[i]);
        for (int g = 1; g < ngpu; g++) d |= __float_as_uint(all[(size_t)g * n + i]) != v0;
        lk[i] = (int)v0;
    }
    if (__any_sync(0xffffffffu, d) && i == 0) atomicAdd(diff, 1u);
}
void CardCore::lk_scan_emit() {
    k_lk_scan<<<(max_ctx_ + 255) / 256, 256, 0, st_>>>(hd_, hn_d_, lkbest_);
    // SPEEDY_FC_CORPUS_MIN: shortest corpus match used (default 12)
    static const int cmin = env_int("SPEEDY_FC_CORPUS_MIN", 12);
    if (cd_) k_lk_scan_c<<<std::min(1024, (ccap_ + 255) / 256), 256, 0, st_>>>(cd_, cn_d_, hd_, hn_d_, lkbestc_);
    k_lk_emit<<<1, 32, 0, st_>>>(hd_, hn_d_, lkbest_, lk_mmin_, lk_llo_, lk_hi_, lk_lmax_, lk_, em_ + MAXM + 2, lkrg_, lkrp_,
                                 cd_, lkbestc_, cmin);
    // one lookup result on every rank (decode hang seen in testing): the step graph branches on lk_[0] on each device (k_lk_cond:
    // the MTP draft chain, whose collectives every rank must enter) and k_vtok_lk builds the next verify rows from
    // lk_[1..]; a rank whose lookup differed (e.g. a corpus update landing between ranks) skipped the chain while the
    // others spun on its exchanges. All ranks take rank 0's lk_. The em_ copy only rank 0's host reads.
    if (p_.ngpu > 1) {
        if (!lkall_) {
            lkall_ = (float*)dalloc((size_t)p_.ngpu * kLkWords * 4);
            CUDA_CHECK(cudaHostAlloc((void**)&lkdiff_, 4, cudaHostAllocMapped));
            *lkdiff_ = 0;
        }
        allgather_small(reinterpret_cast<const float*>(lk_), kLkWords, lkall_, comm_, p_.rank, ctr_, st_);
        k_lk_agree<<<1, 32, 0, st_>>>(lkall_, kLkWords, p_.ngpu, lk_, lkdiff_);
    }
}

// ring of answers: an answer that does not fit the rest of the buffer starts again at 0 (the oldest are overwritten;
// the separator after it keeps a match from running into what is left of them)
void CardCore::corpus_add(const int* ids, int n) {
    if (!cd_ || n <= 0) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (n > ccap_ - 1) ids += n - (ccap_ - 1), n = ccap_ - 1;
    lkb::Ring rg{ccap_, cpos_, cfill_, cwrapped_};
    const int wpos = rg.begin(n);
    // on the work stream (decode hang seen in testing): a plain cudaMemcpy ran unordered with a step graph in flight (the
    // lookahead keeps one queued), which reads the corpus in k_lk_scan_c; the ranks saw the answer at different moments
    // and took different branches of the device-side lookup conditional. Pageable sources: the async copy returns once
    // they are staged; the step after it sees the corpus on every rank.
    std::vector<int> v(ids, ids + n);
    v.push_back(-1);
    CUDA_CHECK(cudaMemcpyAsync(cd_ + wpos, v.data(), v.size() * 4, cudaMemcpyHostToDevice, st_));
    rg.end(n);
    cpos_ = rg.pos, cfill_ = rg.fill, cwrapped_ = rg.wrapped;
    const int cw[2] = {rg.head(), rg.size_word()};
    CUDA_CHECK(cudaMemcpyAsync(cn_d_, cw, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (the size words' host source is a local)
}

