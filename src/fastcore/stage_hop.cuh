// src/fastcore/stage_hop.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
void CardCore::pp_io(const void* in, void* out, int par) { pp_io(in, &out, out ? 1 : 0, par); }
void CardCore::pp_io(const void* in, void* const* outs, int nout, int par) {
    CHECK(nout >= 0 && nout <= 4, "fastcore: pipeline stage %d: %d hop outputs (at most 4)", p_.stage, nout);
    pp_hin_ = static_cast<const char*>(in);
    pp_hout_ = nout > 0 ? static_cast<char*>(outs[0]) : nullptr;
    pp_nxo_ = std::max(0, nout - 1);
    pp_skip_out_ = nout == 0 && !p_.last() && p_.ngpu > 1;
    for (int o = 1; o < nout; o++) pp_hxo_[o - 1] = static_cast<char*>(outs[o]);
    pp_par_ = par & 1;
    // local: device memory of this card (P2P receive buffers, the driver's per-group decode buffers): the producer's peer
    // copy was the one link leg
    pp_in_local_ = false;
    cudaPointerAttributes a;
    if (in && cudaPointerGetAttributes(&a, in) == cudaSuccess) pp_in_local_ = a.type == cudaMemoryTypeDevice && a.device == dev_;
    (void)cudaGetLastError();
}
// wire rows (pinned host, or this card's receive buffer when the producer copied them peer-to-peer) -> fp32 rows; the
// link leg is emulated unless the rows are local already (the P2P producer emulated the one leg)
void CardCore::hop_in(float* dst, const char* src, int rows, cudaStream_t s) {
    const size_t rb = pp_rowb(), bytes = (size_t)rows * rb;
    if (!pp_in_local_) pp_link_emul(bytes, s);
    if (pp_hop16()) {
        const bf16* w = reinterpret_cast<const bf16*>(src);
        if (!pp_in_local_) {  // into the card first (the unpack reads device memory)
            const size_t off = (size_t)(dst - (pp_hov_ ? pfb_.R : dst)) / RW;  // (the chunk's row within the batch)
            bf16* d = pp_wire_in_ + off * RW;
            CUDA_CHECK(cudaMemcpyAsync(d, src, bytes, cudaMemcpyDefault, s));
            w = d;
        }
        k_pp_unpack16<<<std::min<size_t>(1024, ((size_t)rows * RW + 255) / 256), 256, 0, s>>>(w, dst, (size_t)rows * RW);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s));
    }
}
// fp32 rows -> wire rows (pinned host, or the next stage's receive buffer on its card: one peer copy) at row off of
// every output (PP x TP: one per receiving rank of the next stage that reads this rank's rows)
void CardCore::hop_out(const float* src, size_t off, int rows, cudaStream_t s) {
    if (!pp_hout_) return;  // (PP x TP: no receiver of this rank's rows)
    const size_t rb = pp_rowb(), bytes = (size_t)rows * rb;
    const void* from = src;
    if (pp_hop16()) {
        const size_t wo = (size_t)(src - (pp_hov_ ? pfb_.R : src)) / RW;
        bf16* w = pp_wire_out_ + wo * RW;
        k_pp_pack16<<<std::min<size_t>(1024, ((size_t)rows * RW + 255) / 256), 256, 0, s>>>(src, w, (size_t)rows * RW);
        from = w;
    }
    for (int o = 0; o <= pp_nxo_; o++) {
        char* dst = (o ? pp_hxo_[o - 1] : pp_hout_) + off * rb;
        CUDA_CHECK(cudaMemcpyAsync(dst, from, bytes, cudaMemcpyDefault, s));
        pp_link_emul(bytes, s);
    }
}
void CardCore::pp_in_rows(float* dst, int m) {
    if (p_.first() || !p_.pp()) return;
    CHECK(pp_hin_, "fastcore: pipeline stage %d: no input rows (pp_io) for this call", p_.stage);
    hop_in(dst, pp_hin_, m, st_);
}
void CardCore::pp_out_rows(const float* src, int m) {
    if (p_.last() || !p_.pp() || pp_skip_out_) return;
    CHECK(pp_hout_, "fastcore: pipeline stage %d: no output rows (pp_io) for this call", p_.stage);
    hop_out(src, 0, m, st_);
}

