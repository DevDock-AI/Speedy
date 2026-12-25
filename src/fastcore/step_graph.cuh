// src/fastcore/step_graph.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// The commands of one speculative step. Everything is decided on the cards; the host only reads em_ ([count, tokens...])
// at the end.

// n-gram rows of the verify rows
void CardCore::step_ngram(int rows) {
    const auto gather = [&](const NgramDev& table) { k_ngram<<<rows, 256, 0, st_>>>(vtok_, hist2_, table, pler_); };
    if (!ngp_.flags) return gather(ngp_);  // the table is mapped: the card reads it
    NgramDev part = ngp_;  // else a host thread serves it: ask, wait, take
    part.phase = 1;
    gather(part);
    k_ngram_handoff<<<1, 32, 0, st_>>>(part, rows * PLE_HEADS);
    part.phase = 2;
    gather(part);
}

// draft j + 1 of the next step, from draft j
void CardCore::step_chain(int j) {
    k_setpos<<<1, 1, 0, st_>>>(mposd_, posd_, j - 1);
    mtp_core(1, true, dr_ + j - 1, dr_ + j, nullptr);
}

// drafts of the MTP layer for the next step, and its verify rows
void CardCore::step_drafts(const StepShape& s) {
    const int rows = s.verify + 1;
    conf_head_ = s.confidence;
    mtp_core(rows, false, otok_, motok_, acc_);  // over all verify rows: the first draft is the last accepted row's
    k_draft0<<<1, 32, 0, st_>>>(motok_, acc_, dr_);
    if (s.confidence) {
        // go on while the product of the drafts' probabilities stays above the limit; the count goes to em_[MAXM + 1]
        k_conf0<<<1, 32, 0, st_>>>(dconf_, acc_, cprod_, cgo_, em_, conf_tau_, conf_first_, conf_kmin_, conf_kmax_);
        for (int j = 1; j < conf_kmax_; j++)
            when(
                [&](cudaGraphConditionalHandle h) { k_conf_cond<<<1, 32, 0, st_>>>(h, cgo_); },
                [&] {
                    int go = 0;
                    CUDA_CHECK(cudaMemcpyAsync(&go, cgo_, 4, cudaMemcpyDeviceToHost, st_));
                    CUDA_CHECK(cudaStreamSynchronize(st_));
                    return go != 0;
                },
                [&] {
                    step_chain(j);
                    k_conf_upd<<<1, 32, 0, st_>>>(dconf_, cprod_, cgo_, em_, conf_tau_, j, conf_kmin_, conf_kmax_);
                });
        conf_head_ = false;
        k_next_conf<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, em_);
        return;
    }
    // after a lookup step one draft is enough: the chain follows only if the lookup finds nothing (step_lookup)
    const int n = s.lookup ? 1 : s.drafts >= 0 ? s.drafts : s.verify;
    for (int j = 1; j < n; j++) step_chain(j);
    k_next<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, n, em_);
}

// the text lookup for the next step, over the history with this step's tokens
void CardCore::step_lookup(bool was_lookup) {
    k_hist_add<<<1, 32, 0, st_>>>(hd_, hn_d_, em_, lkrg_);
    lk_scan_emit();
    if (!was_lookup || lk_kfull_ <= 1) return;
    when([&](cudaGraphConditionalHandle h) { k_lk_cond<<<1, 32, 0, st_>>>(h, lk_); },
         [&] {
             int found = 0;  // the cards' common result: em_h_ holds each card's own, and all must take the same way
             CUDA_CHECK(cudaMemcpyAsync(&found, lk_, 4, cudaMemcpyDeviceToHost, st_));
             CUDA_CHECK(cudaStreamSynchronize(st_));
             return found == 0;
         },
         [&] {
             for (int j = 1; j < lk_kfull_; j++) step_chain(j);
             k_next<<<1, 32, 0, st_>>>(vtok_, otok_, acc_, dr_, lk_kfull_, em_);
         });
}

void CardCore::step_commands(const StepShape& s) {
    const int rows = s.verify + 1;
    if (ahead_) {  // the step before may still be unread: on a side stream, wait for the host to have its tokens
        CUDA_CHECK(cudaEventRecord(acke_[0], st_));
        CUDA_CHECK(cudaStreamWaitEvent(ackst_, acke_[0], 0));
        k_ack_wait<<<1, 32, 0, ackst_>>>(aseq_, ackd_);
        CUDA_CHECK(cudaEventRecord(acke_[1], ackst_));
    }
    comm_begin_unit(ctr_, st_);
    host_mark(0);
    if (s.lookup) k_vtok_lk<<<1, 32, 0, st_>>>(vtok_, lk_, s.verify);
    step_ngram(rows);
    vchain_ = true;
    trunk(rows, vtok_);
    vchain_ = false;
    if (ahead_) CUDA_CHECK(cudaStreamWaitEvent(st_, acke_[1], 0));  // from here on em_ is written
    k_accept<<<1, 32, 0, st_>>>(vtok_, otok_, s.verify, posd_, mposd_, acc_, hist2_, em_);
    if (sampling_) pen_commit(sp_, em_, posd_, st_);
    host_mark(2);
    if (s.drafter == StepShape::kBlock) {  // the MTP layer only keeps its keys and values up to date
        dfl_mtpkv(rows);
        dfl_next(s.verify, s.drafts);
        if (lk_on_) step_lookup(false);
        return;
    }
    step_drafts(s);
    host_mark(3);
    // (not in a step under a grammar: the host picks its drafts)
    if (lk_on_ && (s.drafts < 0 || s.drafter == StepShape::kLayerBesideBlock)) step_lookup(s.lookup);
}

#if CUDART_VERSION < 13000  // CUDA 12 has these functions with edge data under a name of their own
#undef cudaStreamGetCaptureInfo
#define cudaStreamGetCaptureInfo cudaStreamGetCaptureInfo_v3
#undef cudaGraphAddNode
#define cudaGraphAddNode cudaGraphAddNode_v2
#undef cudaStreamUpdateCaptureDependencies
#define cudaStreamUpdateCaptureDependencies cudaStreamUpdateCaptureDependencies_v2
#endif

// Commands that run only if the cards say so. While a graph is recorded they become the body of a conditional node, whose
// switch `decide` sets; without a graph the host `ask`s. All cards see the same values, so either all of them run the
// commands, exchanges included, or none.
void CardCore::when(const std::function<void(cudaGraphConditionalHandle)>& decide, const std::function<bool()>& ask,
                    const std::function<void()>& commands) {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &status));
    if (status != cudaStreamCaptureStatusActive) {
        if (ask()) commands();
        return;
    }
    cudaGraph_t outer;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &status, nullptr, &outer, nullptr, nullptr, nullptr));
    cudaGraphNodeParams node = {};
    node.type = cudaGraphNodeTypeConditional;
    node.conditional.type = cudaGraphCondTypeIf;
    node.conditional.size = 1;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&node.conditional.handle, outer, 0, 0));
    decide(node.conditional.handle);
    const cudaGraphNode_t* after;
    size_t n_after;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st_, &status, nullptr, &outer, &after, nullptr, &n_after));
    cudaGraphNode_t added;
    CUDA_CHECK(cudaGraphAddNode(&added, outer, after, nullptr, n_after, &node));
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(st_, &added, nullptr, 1, cudaStreamSetCaptureDependencies));
    // the body is recorded on streams of its own: the outer recording still holds st_ and the prefetch stream
    if (!pfs2_) mkstream(&pfs2_, cudaStreamNonBlocking, 0);
    const std::pair<cudaStream_t, cudaStream_t> streams{st_, pfs_};
    st_ = lkst_;
    pfs_ = pfs2_;
    cudaGraph_t inner = node.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st_, inner, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    commands();
    CUDA_CHECK(cudaStreamEndCapture(st_, &inner));
    std::tie(st_, pfs_) = streams;
    // counting the outer graph's nodes does not see these: added to the size estimate by hand
    if (size_t n = 0; cudaGraphGetNodes(inner, nullptr, &n) == cudaSuccess) gextra_nodes_ += n;
    else (void)cudaGetLastError();
}
