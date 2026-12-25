// src/fastcore/step_trunk.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// a plain step: its inputs from pinned memory, the layers, the tokens back
void CardCore::body(int m) {
    const auto in = [&](void* to, const void* from, size_t bytes) { CUDA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, st_)); };
    in(toks_, tok_h_, m * 4);
    in(posd_, pos_h_, 8);
    if (layer_here(PLE_LAYER)) in(pler_, ple_h_, (size_t)m * H * 2);
    comm_begin_unit(ctr_, st_);
    trunk(m, toks_);
    CUDA_CHECK(cudaMemcpyAsync(out_h_, otok_, m * 4, cudaMemcpyDeviceToHost, st_));
}

// One half of a layer: read the streams into x_, do the work, add its output to the streams. `first` are the weights the
// work starts with, fetched while the read ends; `after` is the next read, whose weights are fetched during the sum over
// the cards.
template <class Work>
void CardCore::half_layer(const HcW& read, const W8& first, const HcW* after, int m, const Work& work) {
    tail_pf(first, m);
    hc_read(read, m, true);
    tpf_p_ = nullptr;
    tpf_b_ = 0;
    work();
    next_hc_ = after;
    hc_write(m);
}

// The layers over m rows: tokens on the card, positions from posd_[0], posd_[1] rows of the step before to commit, n-gram
// rows in pler_. A token per row goes to otok_, the streams to Rsave_ for the draft layer.
void CardCore::trunk(int m, const int* toks) {
    const auto streams = [&](float* to, const float* from) {
        CUDA_CHECK(cudaMemcpyAsync(to, from, (size_t)m * RW * 4, cudaMemcpyDeviceToDevice, st_));
    };
    ll_idx_ = 0;
    curpos_ = posd_;
    k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    // a pipeline stage takes the streams of the stage before; a prompt batch has them in R_ already
    if (p_.first()) k_embed<<<m, 256, 0, st_>>>(embed_, toks, R_);
    else if (!pf_) streams(R_, pp_din_);
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        if (li == PLE_LAYER) ple(L, m);
        half_layer(L.hca, L.full ? L.qkv : L.dn_in8, &L.hcm, m, [&] {
            if (dfl_) dfl_tap(li, m, 0, m);
            if (L.full) qsa(L, m);
            else gdn(L, li, 0, m);
        });
        const HcW* const after = li + 1 < p_.l1 ? &L_[li + 1].hca : p_.last() ? &mixer_ : nullptr;
        half_layer(L.hcm, L.router8, after, m, [&] { moe(L, m); });
    }
    flush_y(m);
    if (!p_.last()) {
        if (!pf_) streams(pp_dout_, R_);
        return;
    }
    if (Rsave_) streams(Rsave_, R_);
    if (!pf_) host_mark(1);
    trunk_tokens(m);
}

// a token per row from the streams; of a prompt only the last row needs one
void CardCore::trunk_tokens(int m) {
    float* const all = R_;
    const int rows = pf_ ? 1 : m;
    R_ += (size_t)(m - rows) * RW;
    hc_read(mixer_, rows, false);
    R_ = all;
    if (sampling_) head_sample(rows, otok_);
    else head(rows, otok_);
}

__global__ void k_remap_cand(float* __restrict__ pairs, int n, const int* __restrict__ map) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pairs[2 * i + 1] = __int_as_float(map[__float_as_int(pairs[2 * i + 1])]);
}

// grammar mask on a permuted vocabulary slice: logits row r (r < m), local row i = token map[i]; bit clear -> -inf
__global__ void k_mask_perm(float* __restrict__ logits, int n, const int* __restrict__ map, const unsigned* __restrict__ bits,
                            int words) {
    const unsigned* b = bits + (size_t)blockIdx.y * words;
    float* row = logits + (size_t)blockIdx.y * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = map[i];
        if (!((b[t >> 5] >> (t & 31)) & 1u)) row[i] = -INFINITY;
    }
}

// rows of a batched head with a mask flag: tokens outside row r of the mask pool -> -inf
__global__ void k_mask_rows(float* __restrict__ logits, int n, const int* __restrict__ map, const unsigned* __restrict__ bits,
                            int words, const int* __restrict__ flags) {
    if (!flags[blockIdx.y]) return;
    const unsigned* b = bits + (size_t)blockIdx.y * words;
    float* row = logits + (size_t)blockIdx.y * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = map[i];
        if (!((b[t >> 5] >> (t & 31)) & 1u)) row[i] = -INFINITY;
    }
}
