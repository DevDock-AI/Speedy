// src/fastcore/step_head.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// From the last hidden rows (x_) to tokens. Every card holds a slice of the vocabulary: it finds its best tokens, the cards
// exchange them and all pick the same one. The slice's logits come from the INT8 head, or from an INT4 head that only
// picks candidates, whose exact values are then computed from the BF16 rows.
// guard: count non-finite values of the lm_head input (m rows of h values) into a host-mapped counter (blocks that saw
// one) and flag the rows (host-mapped, row index clamped to rows - 1): which sequence of a batch to fail
__global__ void k_nonfinite(const bf16* __restrict__ x, int m, int h, unsigned* __restrict__ cnt, unsigned* __restrict__ rows,
                            int nrows) {
    int bad = 0;
    const int n = m * h;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (!isfinite(__bfloat162float(x[i]))) {
            bad = 1;
            if (rows) rows[min(i / h, nrows - 1)] = 1u;
        }
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicAdd(cnt, 1u);
}
// row r of a head (slot rows[r], or *cur for a single-sequence head): its banned local rows -> -inf
__global__ void k_ban_rows(float* __restrict__ logits, int n, int m, const int* __restrict__ rows, const int* __restrict__ cur,
                           const int* __restrict__ tab, int ns) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    const int s = rows ? rows[r] : *cur;
    if (s < 0 || s >= ns) return;
    const int* l = tab + (size_t)s * CardCore::BAN_W;
    const int c = min(l[0], CardCore::BAN_W - 1);
    for (int i = 0; i < c; i++)
        if (l[1 + i] >= 0 && l[1 + i] < n) logits[(size_t)r * n + l[1 + i]] = -INFINITY;
}

__global__ void k_ban_bind(int* __restrict__ cur, int s) { *cur = s; }
void CardCore::ban_bind(int s) { k_ban_bind<<<1, 1, 0, st_>>>(bcur_d_, s); }

// Tokens a conversation may not use (n = 0: all allowed again). Heads get the ban's kernel with the first ban of the
// process, so every graph recorded without it goes then.
void CardCore::set_ban(int slot, const int* ids, int n) {
    CHECK(slot >= 0 && slot < (int)slots_.size(), "flash set_ban slot %d", slot);
    if (n <= 0 && !ban_any_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!ban_any_) {
        drop_all_graphs(nullptr);
        ban_inv_.assign(VOCAB, -1);
        if (lmap_) {
            std::vector<int> token_of(vslice());
            copy_lmap(token_of.data());
            for (size_t row = 0; row < token_of.size(); row++)
                if (const int t = token_of[row]; t >= 0 && t < VOCAB) ban_inv_[t] = (int)row;
        }
        ban_bind(cur_slot_);
        ban_any_ = true;
    }
    int banned[BAN_W] = {0};  // count, then rows of this card's slice
    for (const int* id = ids; id < ids + n && banned[0] < BAN_W - 1; id++)
        if (*id >= 0 && *id < VOCAB && ban_inv_[*id] >= 0) banned[++banned[0]] = ban_inv_[*id];
    CUDA_CHECK(cudaMemcpyAsync(ban_d_ + (size_t)slot * BAN_W, banned, sizeof banned, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// a grammar's mask and the bans on the slice's logits; slots: each row's conversation (nullptr: the bound one's)
void CardCore::head_limits(int rows, int width, const int* map, const int* slots) {
    const dim3 grid(32, rows);
    if (con_) k_mask_perm<<<grid, 256, 0, st_>>>(logits_, width, map, mask_d_, MASK_WORDS);
    if (mrows_) k_mask_rows<<<grid, 256, 0, st_>>>(logits_, width, map, mpool_d_, MASK_WORDS, mrows_);
    if (ban_any_) k_ban_rows<<<(rows + 63) / 64, 64, 0, st_>>>(logits_, width, rows, slots, bcur_d_, ban_d_, (int)slots_.size());
}

// INT8 head: the slice's logits with everything that is not allowed at -inf
void CardCore::head_whole(int rows, const int* slots) {
    gemv_w8(lm_, x_, H, logits_, lm_.n, rows, st_);
    if (lpb_) {
        lp_reduce(rows, lm_.n);
        lp_done(rows, lm_.n, lmap_, nullptr, 0);
    }
    if (con_) lp_copy(rows);
    head_limits(rows, lm_.n, lmap_, slots);
}

// INT4 head: the best `keep` allowed tokens of every row and their exact values, in h4ws_ (plain: how many a row without
// rules has in a step where other rows have some)
void CardCore::head_screen(int rows, int keep, int plain, const int* slots) {
    const int width = vslice();
    gemv_w4(lm4_, x_, H, logits_, width, rows, st_);
    if (lpb_) lp_reduce(rows, width);
    if (con_) lp_copy(rows);
    head_limits(rows, width, lmap_, slots);
    const bool ruled = head_rules(slots);
    if (ruled) rules_screen(rows, width, slots);
    h4_select(logits_, width, rows, keep, h4ws_, st_);
    if (ruled && slots && plain < keep) k_rule_trim<<<rows, kH4MaxR, 0, st_>>>(h4ws_.cand, keep, plain, rule_d_, rule_rows(slots));
    h4_rescore_bf16(h4host_, x_, H, rows, keep, h4ws_, st_);
    if (lpb_) lp_done(rows, width, lmap_, &h4ws_, keep);
    if (con_) lp_exact(rows, keep);
    if (ruled) rules_exact(rows, keep, slots);
}

// May sampled rows use the INT4 head? The sampler gets 64 candidates either way; with a top_k up to HEAD4R_TOPK its tokens
// are safely among the INT4 head's. Without an INT8 head there is no choice.
bool CardCore::h4_sample_ok() const {
    const Options& o = options();
    if (h4r_ <= 0) return false;
    if (!lm_.q) return true;
    if (!o.sample_int4_head || con_ || ban_any_ || mrows_) return false;
    for (size_t s = 0; s < sson_.size(); s++)
        if (sson_[s] && (s >= stopk_.size() || stopk_[s] > o.sample_int4_top_k)) return false;
    return true;
}

// the 64 best tokens of every row over all cards -> cand_all_
void CardCore::head_candidates(int rows, const int* slots) {
    if (nf_d_) k_nonfinite<<<8, 256, 0, st_>>>(x_, rows, H, nf_d_, nfr_d_, MAXM);
    if (rows <= kH4MaxRows && h4_sample_ok()) {
        head_screen(rows, kH4MaxR, kH4MaxR, slots);
        h4_topk(h4ws_, rows, kH4MaxR, ~0ull, kH4MaxR, 0, cand_, st_);
    } else {
        head_whole(rows, slots);
        topk_local(logits_, vslice(), rows, 0, cand_, st_);
    }
    const int entries = rows * kTopK;
    k_remap_cand<<<(entries + 255) / 256, 256, 0, st_>>>(cand_, entries, lmap_);
    allgather_small(cand_, entries * 2, cand_all_, comm_, p_.rank, ctr_, st_);
}

// a sampled token per row of the bound conversation; all cards draw the same numbers
void CardCore::head_sample(int m, int* dst) {
    head_candidates(m, nullptr);
    sample_rows(cand_all_, p_.ngpu, m, sp_, dst, st_, vchain_ && m > 1, vchain_ ? vtok_ + 1 : nullptr);
}

// the same for rows of several conversations (rs: whose), each with its own parameters; those that do not sample take the
// best token
void CardCore::head_sample_b(int m, int* dst, const int* rs, const int* ext) {
    if (!rs) rs = rslot_;
    head_candidates(m, rs);
    sample_rows_slots(cand_all_, p_.ngpu, m, spslot_, rs, sson_d_, dst, st_, ext);
}

// pairs_ (value, token) of this card's slice -> the best token over all cards
void CardCore::head_best(int rows, int* dst) {
    const float* all = pairs_;
    if (p_.ngpu > 1) {
        allgather_small(pairs_, 2 * rows, pairs_all_, comm_, p_.rank, ctr_, st_);
        all = pairs_all_;
    }
    argmax_final(all, p_.ngpu, rows, dst, st_);
}

// the best token per row
void CardCore::head(int m, int* dst, bool draft) {
    if (draft) return head_draft(m, dst);
    if (nf_d_) k_nonfinite<<<8, 256, 0, st_>>>(x_, m, H, nf_d_, nfr_d_, MAXM);
    const bool limited = con_ || mrows_ || ban_any_;
    if (h4r_ > 0 && m <= kH4MaxRows && (!lm_.q || !limited)) {
        const int width = vslice(), plain = limited ? kH4MaxR : h4r_, keep = head_rules(ban_rows_) ? kH4MaxR : plain;
        head_screen(m, keep, plain, ban_rows_);
        h4_scatter(h4ws_, m, keep, logits_, width, st_);  // tools that read logits_ see the exact values
        h4_pick(h4ws_, m, keep, keep, 0, pairs_, st_);
        k_pairs_map<<<1, 64, 0, st_>>>(pairs_, lmap_, m);
    } else {
        head_whole(m, ban_rows_);
        argmax_local(logits_, lm_.n, m, 0, pairs_, st_, lmap_);
    }
    head_best(m, dst);
}

// The draft layer's tokens. It may have a head of its own (dlm_), else it uses the first rows of the main one, where the
// frequent tokens are. conf_head_: also the probability of every token, into dconf_
void CardCore::head_draft(int m, int* dst) {
    const bool own = dlm_.q != nullptr;
    W8 w = own ? dlm_ : lm_;
    if (!own) w.n = ndraft_;
    const int* const map = own ? dmap_ : lmap_;
    gemv_w8(w, x_, H, logits_, w.n, m, st_);
    if (!conf_head_) {
        argmax_local(logits_, w.n, m, 0, pairs_, st_, map);
        return head_best(m, dst);
    }
    k_argmax_conf_local<<<m, 1024, 0, st_>>>(logits_, w.n, cpairs_, map, own ? dlm_real_ : w.n);
    allgather_small(cpairs_, 4 * m, cpairs_all_, comm_, p_.rank, ctr_, st_);
    k_argmax_conf_final<<<1, 32, 0, st_>>>(cpairs_all_, p_.ngpu, m, dst, dconf_);
}

// ---- how the bound conversation picks its tokens

void CardCore::set_sampling(float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    sampling_ = temperature > 0.f;
    SampleParams h{};
    h.temperature = sampling_ ? temperature : 1.f;
    h.top_p = top_p > 0.f && top_p <= 1.f ? top_p : 1.f;
    h.top_k = top_k >= 1 && top_k <= kTopK ? top_k : kTopK;
    h.min_p = min_p;
    h.seed = seed;
    h.counter = 0;
    h.pen = pen_of(cur_slot_);  // without effect until set_penalty
    if ((int)stopk_.size() <= cur_slot_) stopk_.resize(cur_slot_ + 1, kTopK);
    stopk_[cur_slot_] = h.top_k;
    const auto put = [](void* to, const void* from, size_t bytes) { CUDA_CHECK(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice)); };
    put(sp_, &h, sizeof h);
    if (!spslot_) return;
    const int on = sampling_;  // batched steps read these
    put(spslot_ + cur_slot_, &h, sizeof h);
    put(sson_d_ + cur_slot_, &on, sizeof on);
    sson_[cur_slot_] = sampling_;
}

// penalties on tokens the text has (after set_sampling, which clears them); seed: the different ones it has so far
void CardCore::set_penalty(float presence, float frequency, const int* seed, int n) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (presence != 0.f || frequency != 0.f) {
        n = std::clamp(n, 0, kPenSeedMax);
        if (n > 0) CUDA_CHECK(cudaMemcpy(pseed_d_, seed, (size_t)n * 4, cudaMemcpyHostToDevice));
        pen_reset(pen_of(cur_slot_), VOCAB, pseed_d_, n, st_);
    }
    static_assert(offsetof(SampleParams, frequency) == offsetof(SampleParams, presence) + sizeof(float));
    const float both[2] = {presence, frequency};
    for (SampleParams* p : {sp_, spslot_ ? spslot_ + cur_slot_ : nullptr})
        if (p) CUDA_CHECK(cudaMemcpyAsync(&p->presence, both, sizeof both, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
// tokens the host picked, at positions pos on, for the penalties
void CardCore::pen_host(const int* toks, int n, int pos) {
    constexpr int kAtOnce = 16;
    CUDA_CHECK(cudaSetDevice(dev_));
    for (int at = 0; at < n; at += kAtOnce) pen_commit_host(sp_, toks + at, std::min(kAtOnce, n - at), pos + at, st_);
}

void CardCore::set_no_lookup(int slot, bool off) {
    CUDA_CHECK(cudaSetDevice(dev_));
    const int flag = off;
    CUDA_CHECK(cudaMemcpyAsync(nolk_d_ + slot, &flag, sizeof flag, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void CardCore::upload_mask(const unsigned* host, int rows) {
    CUDA_CHECK(cudaSetDevice(dev_));
    const size_t words = (size_t)std::clamp<int>(rows, 1, MASK_ROWS) * MASK_WORDS;
    CUDA_CHECK(cudaMemcpyAsync(mask_d_, host, words * 4, cudaMemcpyHostToDevice, st_));
}
// returns when nothing reads the caller's buffers any more, an earlier upload_mask's included
void CardCore::upload_drafts(const int* d, int n) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (n > 0) CUDA_CHECK(cudaMemcpyAsync(vtok_ + 1, d, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
