// src/fastcore/step_launch.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// Starting and finishing decode steps of the bound sequence.

// Records the commands of a step if its graph is missing and may be recorded. Without memory for it the graph stays empty
// and replay() issues the commands one by one.
template <class Commands>
void CardCore::record(cudaGraphExec_t& graph, const char* what, const Commands& commands) {
    if (graph || graph_skip() || graph_refused(&graph)) return;
    cudaGraph_t recorded;
    CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
    commands();
    CUDA_CHECK(cudaStreamEndCapture(st_, &recorded));
    inst_graph(&graph, recorded, what);
    CUDA_CHECK(cudaGraphDestroy(recorded));
}
template <class Commands>
void CardCore::replay(cudaGraphExec_t& graph, const Commands& commands) {
    if (!graph || !launch_graph(graph)) commands();
}

// what every entry of the single-sequence path does first
void CardCore::step_enter() {
    tp_stamp();
    dpath_use(0);
    CUDA_CHECK(cudaSetDevice(dev_));
}
// the step's rows end before position `end`: room for its keys, and whether the attention has to pick blocks
void CardCore::step_reach(long long end) {
    ec_hold_ = ec_order_ == 2;  // until ec_copies_go
    ec_tick((int)end, 0, ec_order_ != 1);
    host_lap(2);
    sel_on_ = needs_selection(end);
}

// The events before and after a step, for its time. Steps launched ahead take turns on a ring, since the one before is not
// finished yet; the others use one pair.
void CardCore::step_events(bool ring) {
    if (ring) {
        ev0_ = evr_[evw_][0];
        ev1_ = evr_[evw_][1];
        evw_ = (evw_ + 1) % kEvRing;
        evr_n_++;
    } else if (!ev0_ || ahead_) {
        for (cudaEvent_t& e : step_ev_)
            if (!e) CUDA_CHECK(cudaEventCreate(&e));
        ev0_ = step_ev_[0];
        ev1_ = step_ev_[1];
    }
}

void CardCore::step_start(StepShape s, const char* what, bool ring) {
    s.sampled = sampling_;
    s.rules = rules_on_;
    s.select = sel_on_;
    s.confidence = conf_last_;
    s.host = host_step_;
    const auto commands = [&] { step_commands(s); };
    if (!options().step_graphs || lp_on()) {
        commands();
        return ec_copies_go();
    }  // capturing log-probabilities also notes on the host which rows they are, a replay would not
    cudaGraphExec_t& graph = step_graphs_[s.key()];
    if (!graph) ec_copies_go();  // recording may need memory and take slots from the cache
    record(graph, what, commands);
    step_events(ring);
    CUDA_CHECK(cudaEventRecord(ev0_, st_));
    replay(graph, commands);
    CUDA_CHECK(cudaEventRecord(ev1_, st_));
    host_lap(3);
    // which groups come to the card is looked at while the step runs; their copies start after it
    if (ec_order_ == 1) ec_admit_late(ec_maxcopy_);
    ec_copies_go();
}

// The first step of a reply: its verify rows (the last token, then the drafts), where they go, how many rows of the step
// before it count, and the two tokens before the last one for the n-grams
void CardCore::spec_init(int last_tok, const int* drafts, int k, int pos, int commit, int h1, int h0) {
    CUDA_CHECK(cudaSetDevice(dev_));
    dfl_kv_ = k;
    dfl_prev_mode_ = -1;  // nobody knows who made these drafts: the step does not count for a drafter's rate
    dfl_launch_.clear();
    std::vector<int> rows{last_tok};
    rows.insert(rows.end(), drafts, drafts + k);
    const int where[2] = {pos, commit}, before[2] = {dev_tok(h0), dev_tok(h1)};
    // in the order of the work stream: copies that sv_load queued there write the same places
    const auto put = [&](int* to, const int* from, size_t n) { CUDA_CHECK(cudaMemcpyAsync(to, from, n * 4, cudaMemcpyHostToDevice, st_)); };
    put(vtok_, rows.data(), rows.size());
    put(posd_, where, 2);
    put(hist2_, before, 2);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    spos_ = pos;
}

// May the next step with k drafts be launched while this one runs? Only if nothing about it depends on how many drafts this
// one accepts: the drafts' number is fixed and the attention picks blocks for the shortest outcome and the longest alike
bool CardCore::spec_ahead_ok(int k) const {
    if (!ahead_ || !options().step_graphs || evr_n_ >= kEvRing - 1) return false;
    if (conf_on_ || lk_on_ || sampling_ || dfl_) return false;
    const int shortest = spos_ + 1 + 2 * k + 2;
    return needs_selection(shortest) == needs_selection(shortest + k);
}

// A launched step that nobody wants (the reply ended before it): wait for it, keep nothing. It has committed the rows of the
// step before, and its own never will be, so nothing is left to commit.
void CardCore::spec_discard() {
    CUDA_CHECK(cudaSetDevice(dev_));
    dfl_launch_.clear();
    if (ahead_ && evr_n_ > 0) {
        step_read();  // it waits for this
        evr_n_ = 0;
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    nf_check("dropped step", spos_);  // its flags must not be taken for the next step's
    prev_m_ = 0;
}

// the host has the tokens of one more step: the next may overwrite them
void CardCore::step_read() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile unsigned*)ackh_ = ++acks_;
}

// A step whose drafts came from the block drafter or beside it; dfl_pick says who drafts now
void CardCore::launch_with_block(int k) {
    const int mode = dfl_pick();
    const bool block = mode == 1;
    StepShape s;
    s.drafter = block ? StepShape::kBlock : StepShape::kLayerBesideBlock;
    s.verify = std::clamp(k, 0, std::max(0, dfl_kv_));  // k may cut the drafts (end of the reply or the context)
    s.drafts = mode ? dfl_b_ - 1 : dfl_mtpk_;
    dfl_tr_step(s.verify + 1);
    if (block) {  // the drafter's ring must hold this conversation, the rows of steps without the drafter included
        if (cur_slot_ != dfl_slot_) dfl_bind(cur_slot_, spos_);
        dfl_catchup();
        dfl_dirty();
    }
    step_reach(spos_ + s.verify + s.drafts + 2);
    step_start(s, "spec-dfl", false);
    dfl_launch_.push_back({mode, dfl_prev_mode_});
    dfl_prev_mode_ = mode;
    dfl_lkv_ = s.verify;
    dfl_kv_ = s.drafts;  // dfl_account puts the block's own number here
}

void CardCore::spec_launch(int k, bool lookup) {
    step_enter();
    host_lap(1);
    conf_last_ = false;
    if (dfl_ && !lookup) return launch_with_block(k);
    if (dfl_) {  // a lookup step beside the block drafter: the draft layer's chain drafts for the step after it
        dfl_lookup_rows(k + 1);
        dfl_kv_ = lk_kfull_;
        dfl_prev_mode_ = 0;
    }
    CHECK(!p_.pp(), "fastcore: pipeline stages run batched steps (batch_launch) only, not %s", "the single-sequence device loop");
    conf_last_ = conf_on_ && !lookup && k >= conf_kmin_;
    const int longest = conf_last_ ? std::max(k, conf_kmax_) : k;
    const int start = spos_ + (ahead_ && evr_n_ > 0 ? k + 1 : 0);  // the step before is still running: it may take every draft
    step_reach(start + k + longest + 2);
    StepShape s;
    s.verify = k;
    s.lookup = lookup;
    step_start(s, "spec", ahead_ != 0);
}

// A step under a grammar: the host has checked `verify` drafts and wants `drafts` new ones
void CardCore::spec_launch_con(int verify, int drafts) {
    step_enter();
    conf_last_ = false;
    step_reach(spos_ + 2 * std::max(verify, drafts) + 2);
    StepShape s;
    s.verify = verify;
    s.drafts = drafts;
    step_start(s, "spec-con", ahead_ != 0);
}

int CardCore::spec_finish(int* emitted) {
    CUDA_CHECK(cudaSetDevice(dev_));
    const bool ring = ahead_ && evr_n_ > 0;
    const cudaEvent_t latest[2] = {ev0_, ev1_};
    const cudaEvent_t* time = latest;
    if (ring) {  // the oldest one; another may already wait behind it
        time = evr_[(evw_ + kEvRing - evr_n_--) % kEvRing];
        CUDA_CHECK(cudaEventSynchronize(time[1]));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(st_));
    }
    host_lap(0);
    CUDA_CHECK(cudaGetLastError());
    if (time[0]) {
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms_last_, time[0], time[1]));
        if (keep_gpu_ms_) gpu_ms_.push_back(gpu_ms_last_);
    }
    const int n = em_h_[0];
    std::copy_n(em_h_ + 1, n, emitted);
    if (ahead_) step_read();
    nf_check("spec step", spos_);
    spos_ += n;
    if (dfl_ && !dfl_launch_.empty()) dfl_account(n);
    return n;
}

// m rows the host gives, the argmax (or the sampled token) of each back; commit: rows of the step before that count
void CardCore::forward(const int* tokens, int pos, int m, const bf16* ple_rows, int* out, float* logits_host, int commit) {
    step_enter();
    fc_wd_crumb(wdid_, dev_, "forward (pos, rows)", pos, m);
    CHECK(m >= 1 && m <= MAXP, "flash forward m=%d (prompts: prefill())", m);
    CHECK(pos + m <= max_ctx_, "fastcore: context %d > %d", pos + m, max_ctx_);
    CHECK(ple_rows || !layer_here(PLE_LAYER), "fastcore: n-gram rows missing for the PLE layer");
    step_reach(pos + m);
    if (rules_on_) rules_host(tokens, pos, m);
    std::copy_n(tokens, m, tok_h_);
    pos_h_[0] = pos;
    pos_h_[1] = commit < 0 ? prev_m_ : commit;
    prev_m_ = m;
    if (ple_rows) std::copy_n(ple_rows, (size_t)m * H, ple_h_);
    pp_in_rows(pp_din_, m);
    const auto commands = [&] { body(m); };
    if (!options().step_graphs || con_ || rules_on_) {  // a mask or rules change the head: such a step has no graph
        commands();
    } else {
        StepShape s;
        s.kind = StepShape::kPlain;
        s.verify = m;
        s.sampled = sampling_;
        s.select = sel_on_;
        s.host = host_step_;
        cudaGraphExec_t& graph = step_graphs_[s.key()];
        if (!graph) ec_copies_go();
        record(graph, "decode", commands);
        replay(graph, commands);
    }
    ec_copies_go();
    pp_out_rows(pp_dout_, m);
    pp_hin_ = pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    if (const size_t words = p_.voc1 - p_.voc0; logits_host && p_.last())
        CUDA_CHECK(cudaMemcpyAsync(logits_host, logits_ + (m - 1) * words, words * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    std::copy_n(out_h_, m, out);
}

// the draft layer alone over m rows; chain: from its own last row instead of the main layers'
void CardCore::forward_mtp(const int* tokens, int pos, int m, bool chain, int* out) {
    step_enter();
    fc_wd_crumb(wdid_, dev_, "mtp (pos, rows)", pos, m);
    CHECK(has_mtp_ && m >= 1 && m <= MAXM && (!chain || m == 1), "flash mtp m=%d", m);
    sel_on_ = needs_selection(pos + m);
    ec_tick(pos + m, 1);
    std::copy_n(tokens, m, tok_h_);
    pos_h_[0] = pos;
    pos_h_[1] = 0;
    const auto commands = [&] { body_mtp(m, chain); };
    if (!options().step_graphs) {
        commands();
    } else {
        StepShape s;
        s.kind = StepShape::kDraft;
        s.verify = m;
        s.chained = chain;
        s.select = sel_on_;
        cudaGraphExec_t& graph = step_graphs_[s.key()];
        record(graph, "mtp", commands);
        replay(graph, commands);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    std::copy_n(out_h_, m, out);
}
