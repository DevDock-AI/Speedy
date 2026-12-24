// src/fastcore/prompt.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
void CardCore::prefill_body(int m, bool mtp_fill, int) {
    CUDA_CHECK(cudaMemcpyAsync(posd_, pfh_pos_, 8, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(mposd_, pfh_pos_, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
    if (layer_here(PLE_LAYER)) CUDA_CHECK(cudaMemcpyAsync(pler_, pfh_ple_, (size_t)m * H * 2, cudaMemcpyHostToDevice, st_));
    if (mtp_fill) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
    comm_begin_unit(ctr_, st_);
    trunk(m, toks_);
    if (mtp_fill) {
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        mtp_core(m, false, mtok_, motok_, nullptr);
    }
    CUDA_CHECK(cudaMemcpyAsync(pfh_out_, otok_, 4, cudaMemcpyDeviceToHost, st_));
    if (mtp_fill) CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
}

// runs fn eagerly the first time a key is seen (lazy library allocations), captured into a graph afterwards
template <class F>
void CardCore::run_cached(std::map<long long, cudaGraphExec_t>& cache, long long key, F fn) {
    const bool graphs = options().step_graphs;
    auto it = cache.find(key);
    const std::pair<const void*, long long> xk{&cache, key};
    // staging skip: this batch's copy list (pfs_plan) is its own, so it runs eagerly. (Tried: a graph with pfs_k_ copy
    // nodes per layer set before each replay, cudaGraphExecMemcpyNodeSetParams1D: ~110 us per node, 1,536 per pass =
    // +170 ms of launch, 4096-row pass 535-545 -> 577-583 ms)
    if (pfs_skip_) { fn(); return; }
    if (cph_ && cp_peer_ && g_cp_pace.load(std::memory_order_relaxed)) { fn(); return; }  // (host-paced layers)
    if (part_on_) { fn(); return; }  // (C worker in its green partition: no graphs there)
    if (lp_on()) { fn(); return; }  // logprobs: the prompt of such a slot runs eagerly (its buffer is per slot)
    // a key whose graph is larger than the whole graph budget (inst_graph, review F2) is not captured again
    if (graphs && !gbig_keys_.empty() && gbig_keys_.count(xk)) { fn(); return; }
    // prefill-side caches (prompt-shaped keys): every call is counted and stamps its key; a key is captured only when
    // its previous use lies within the last SPEEDY_FC_PFGRAPH_WINDOW prefill-side calls, and a key refused for room waits a
    // window before the next capture try. One-off prompt lengths run eagerly and never evict decode graphs.
    const int pfw = pf_window();
    const bool pfc = graphs && pfw > 0 && (&cache == &pgraphs_ || &cache == &pbgraphs_ || &cache == &pmgraphs_);
    unsigned long long pf_now = 0, pf_last = 0;
    if (pfc) {
        auto& seen = pf_seen_[&cache];
        pf_now = ++pf_calls_;
        if (auto sk = seen.find(key); sk != seen.end()) pf_last = sk->second;
        seen[key] = pf_now;
        if (seen.size() > 4096)  // bounded: entries older than the window cannot admit anything
            for (auto sk = seen.begin(); sk != seen.end();) sk = pf_now - sk->second > (unsigned long long)pfw ? seen.erase(sk) : std::next(sk);
    }
    // the thread-local GEMM / DeltaNet workspaces grow at a key's first (eager) run on a thread; a
    // capture on another thread would grow them inside the capture, where an out-of-memory cannot be degraded: a key
    // is captured only on the thread that ran it eagerly before (else it runs eagerly once more, here)
    const std::thread::id me = std::this_thread::get_id();
    if (!graphs || it == cache.end()) {
        if (graphs) {  // seen once
            cache[key] = nullptr;
            if (eager_tid_.size() > 8192) eager_tid_.clear();  // (bounded: a cleared key runs eagerly once more)
            eager_tid_[xk] = me;
        }
        fn();
       
        return;
    }
    if (pfc && !it->second) {
        auto ck = pf_cool_.find(xk);
        const bool cool = ck != pf_cool_.end() && pf_now - ck->second <= (unsigned long long)pfw;
        if (!pf_last || pf_now - pf_last > (unsigned long long)pfw || cool) {
            if (!cool) pf_eager_++;
            else pf_noroom_++;
            eager_tid_[xk] = me;
            fn();
           
            return;
        }
    }
    // LRU bound (SPEEDY_FC_PFGRAPH_CAP, default 4 per cache): every prompt length is its own key, so a server that sees
    // many lengths would otherwise keep instantiating graphs (device memory) until it runs out
    // (pipeline stages key their prefill batch graphs by the hop buffer parity too: twice the shapes, twice the cap)
    const int cap0 = std::max(1, options().prompt_graphs.or_(4));
    const int cap = p_.pp() && !options().prompt_graphs.set ? 2 * cap0 : cap0;
    auto& use = graph_use_[&cache];
    if (!it->second) {
        if (graph_skip()) { fn(); return; }  // after a failed retry (out of memory): no capture for a while
        if (auto et = eager_tid_.find(xk); et == eager_tid_.end() || et->second != me) {  // ()
            eager_tid_[xk] = me;
            fn();
           
            return;
        }
        cudaGraph_t g;
        CUDA_CHECK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        fn();
       
        CUDA_CHECK(cudaStreamEndCapture(st_, &g));
        // the cap's LRU victim goes only for a graph the budget can hold (a too-big one is refused by inst_graph and
        // runs eagerly: before, a live graph was destroyed for it first; graph_headroom_review2 N2)
        int live = 0;
        for (auto& kv : cache) live += kv.second != nullptr;
        if (live >= cap && !graph_too_big(g)) {  // evict the least recently used graph (nothing of this worker is in flight: callers sync)
            CUDA_CHECK(cudaStreamSynchronize(st_));
            long long victim = 0;
            unsigned long long best = ~0ull;
            for (auto& kv : cache)
                if (kv.second && use[kv.first] < best) { best = use[kv.first]; victim = kv.first; }
            graph_forget(cache[victim]);  // (a recycled handle value must not inherit the old tick)
            CUDA_CHECK(cudaGraphExecDestroy(cache[victim]));
            cache[victim] = nullptr;
            graphs_evicted_++;
        }
        // little free memory: every cached graph of the card is dropped and the instantiate retried (state_slots.cu)
        const char* kind = &cache == &pgraphs_ ? "prefill" : &cache == &pbgraphs_ ? "pf-batch" : &cache == &pmgraphs_ ? "pf-multi" : "cached";
        const bool ok = inst_graph(&it->second, g, kind);
        CUDA_CHECK(cudaGraphDestroy(g));
        if (!ok) {  // still no room: this key runs eagerly (the captured work never ran)
            if (gbig_last_) gbig_keys_.insert(xk);
            if (pfc && pf_noroom_last_) pf_cool_[xk] = pf_now;  // no new capture try for a window
            fn();
            return;
        }
    }
    use[key] = ++graph_tick_;
    if (!launch_graph(it->second)) fn();  // out of memory at the launch: graphs dropped, this key eagerly
}


void CardCore::prefill(const int* tokens, int pos, int m, const bf16* ple_rows, int* out, const int* mtp_toks, int* draft) {
    tp_stamp();  // (a TP prefill batch counts as TP work)
    fc_wd_crumb(wdid_, dev_, "prefill chunk (pos, rows)", pos, m);
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(m >= 1 && m <= PFM, "flash prefill m=%d", m);
    CHECK(pos + m <= max_ctx_, "fastcore: context %d > %d", pos + m, max_ctx_);
    bt_want_ = lend_take(m);  // chunk rows past lend_rows_ live in lent memory
    ec_tick(pos + m, 1);
    bt_want_ = false;
    const bool mf = mtp_toks && has_mtp_;
    use(pfb_);
    pf_ = true;
    xs_now_ = false;  // (chunk prefill: no exact staging)
    sel_on_ = needs_selection(pos + m);
    pfh_pos_[0] = pos;
    pfh_pos_[1] = prev_m_;
    memcpy(pfh_tok_, tokens, (size_t)m * 4);
    CHECK(ple_rows || !layer_here(PLE_LAYER), "fastcore: n-gram rows missing for the PLE layer");
    if (ple_rows) memcpy(pfh_ple_, ple_rows, (size_t)m * H * 2);
    if (mf) memcpy(pfh_mt_, mtp_toks, (size_t)m * 4);
    const long long key = ((long long)m << 4) | (mf << 2) | (sel_on_ << 1) | (prev_m_ > 0 ? 1 : 0) | ((long long)sampling_ << 3) |
                          ((long long)con_ << 50) | ((long long)rules_on_ << 51);
    pp_in_rows(pfb_.R, m);  // pipeline stage: the previous stage's rows straight into the chunk's R (no embedding)
    run_cached(pgraphs_, key, [&] { prefill_body(m, mf, 0); });
    CHECK(!p_.pp() || R_ == pfb_.R, "fastcore: pipeline stage %d: the prefill rows did not end in the batch R (SPEEDY_FC_HCW?)", p_.stage);
    pp_out_rows(pfb_.R, m);
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    if (dfl_ && !p_.pp()) dfl_prefill_end(pos, m);  // 
    *out = pfh_out_[0];
    if (draft) *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
    prev_m_ = 0;  // prefill rows are committed already
}

// ---------------------------------------------------------------- batched prefill
unsigned CardCore::batch_sel(int pos, int n) {
    unsigned sel = 0;
    const int nch = (n + PFM - 1) / PFM;
    for (int c = 0; c < nch; c++) {
        const int pc = pos + c * PFM, mc = std::min(PFM, n - c * PFM);
        if (needs_selection(pc + mc)) sel |= 1u << c;
        cposh_[2 * c] = pc;
        cposh_[2 * c + 1] = c == 0 ? prev_m_ : 0;
    }
    return sel;
}

// layer by layer over n rows (positions cposd_): per layer the mixer half chunk by chunk (its buffers hold PFM rows;
// the chunk's residual rows are a view into R), then the MoE half over all n rows; R holds the n residual rows
void CardCore::set_dpath(int single, int batched, int xh) {
    CUDA_CHECK(cudaSetDevice(dev_));
    drop_graphs(nullptr, 1.0);
    dpath_[0] = single, dpath_[1] = batched;
    comm_.dxfer = single;
    dhx_ = dhs_ && (xh < 0 ? single == kXferHost && batched == kXferHost : xh != 0);  // (one QSA flag set per run)
}
// Precondition: every rank idle (callers drain first: fc_reset / the path switch after e->drain()). cudaFree synchronizes
// the whole device, so a side-stream kernel spinning on a peer's flag would stall it (decode_host_path review L5).
// No CardCore frees device memory at fc_destroy (released at process exit), so these slots are not freed on a host pick
// either (review L4: one engine per process)
void CardCore::free_dhost() {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (void* q : {(void*)xrecvH_, (void*)xqrecvH_, (void*)xirecvH_, (void*)xflagsH_, (void*)xqflagsH_, (void*)xiflagsH_})
        comm_host_free(q);
    xrecvH_ = xqrecvH_ = xirecvH_ = nullptr;
    xflagsH_ = xqflagsH_ = xiflagsH_ = nullptr;
    for (void* q : {(void*)xrecvdH_, (void*)xqrecvdH_, (void*)xflagdH_, (void*)xqflagdH_, (void*)xiflagdH_, (void*)xpcntH_})
        if (q) CUDA_CHECK(cudaFree(q));
    xrecvdH_ = xqrecvdH_ = nullptr;
    xflagdH_ = xqflagdH_ = xiflagdH_ = xpcntH_ = nullptr;
    dhs_ = dhx_ = false;
    dpath_[0] = dpath_[1] = kXferP2P;
    comm_.dxfer = kXferP2P;
    comm_.dhost = false;
    drop_graphs(nullptr, 1.0);  // (every rank drops its graphs before the scrub goes: a graph holds the scrub barrier)
    comm_unbind_ll_scrub(ctr_);
}

void CardCore::set_agpeer(int g, const CardCore* w) {
    agdst_[0][g] = (char*)w->pfb_.x;
    agdst_[1][g] = (char*)w->pfb_.xh;
    agdst_[2][g] = (char*)w->pfb_.R;
    agpf_[g] = w->agflags_;
    hag_p_[g] = w->hag_h_;  // staged transfers (host staging: null otherwise)
    hagf_p_[g] = w->hagf_;
    hx_p_[g] = w->hx_;
    hxf_p_[g] = w->hxf_;
    xprH_[g] = w->xrecvH_, xpfH_[g] = w->xflagsH_;  // decode exchanges through host memory (null otherwise)
    xqprH_[g] = w->xqrecvH_, xqpfH_[g] = w->xqflagsH_;
    xiprH_[g] = w->xirecvH_, xipfH_[g] = w->xiflagsH_;
}

// Staged prefill transfers (comm_select_path picked the copy engine or host staging): the device outboxes of the QSA
// exchanges (q and partials separately: a receiver may still be copying the q rows when the partials are written), the
// dummy flags and the host-mapped flag words the peers write (both paths); for host staging the pinned staging rows
// (this card's NUMA node: its own D2H copies stay local)
void CardCore::alloc_staging() {
    if (comm_.xfer == kXferP2P || p_.ngpu < 2) return;
    if (p_.rank == 0) {
        const char* ml = env_str("CUDA_MODULE_LOADING");
        fprintf(stderr, "[fastcore] staged transfers: CUDA module loading %s%s\n", ml ? ml : "(driver default)",
                ml && strcmp(ml, "EAGER") ? " (not EAGER: the first-launch deadlock guard is off)" : "");
    }
    xout_ = (float*)dalloc((size_t)p_.ngpu * XROWS * xper(p_) * 4);
    xoutc_ = (float*)dalloc((size_t)2 * p_.ngpu * XROWS * xper(p_) * 4);  // [parity]: pipelined partials (CE side copies)
    xdummy_ = (unsigned*)dalloc(4 * 4);
    if (comm_.xfer == kXferCE) {  // the sequence-number words the copy engine copies into the peers' flags
        xouti_ = (float*)dalloc((size_t)p_.ngpu * XROWS * xper(p_) * 4);
        agw_ = (unsigned*)dalloc(4 * 4);
    }
    // the pipelined partials (CE, and host staging unless SPEEDY_FC_QSA_PIPE_HOST=0): the side stream of their copies and
    // their precomputed flag values
    if (comm_.xfer == kXferCE || options().attention_pipe_host) {
        xsw_ = (unsigned*)dalloc(8 * 4);  // [e 0..2], [4 + parity]: precomputed flags of the pipelined partials
        mkstream(&xcs_, cudaStreamNonBlocking, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&xcf_, cudaEventDisableTiming));
        for (auto& e : xce_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    auto mapped = [&](size_t b) {
        unsigned* h = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&h, b, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h, 0, b);
        unsigned* d = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d, h, 0));
        return d;  // == h (UVA)
    };
    hagf_ = mapped(2 * 2 * 4 * 4);
    hxf_ = mapped(3 * 4 * 4);  // (3 kinds: the indexer exchange's words are hxf_ + 8)
    if (comm_.xfer != kXferHost) return;
    // SPEEDY_FC_XZC bits 2 / 4: the row all-gather's / QSA exchanges' staging rows identity-mapped (cudaHostAlloc
    // mapped + portable: the host pointer is the device pointer on every card), moved by SM loads / stores
    xzc_ag_ = !comm_.p2p && (xzc_bits() & 2);
    xzc_qx_ = !comm_.p2p ? (xzc_bits() >> 2) & 7 : 0;
    auto mapped_rows = [&](size_t b) {
        void* q = nullptr;
        CUDA_CHECK(cudaHostAlloc(&q, b, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(q, 0, b);
        // (ws3_review #5) the peers dereference these rows too: identity-mapped on every card of the group
        for (int g = 0; g < p_.ngpu; g++) {
            CUDA_CHECK(cudaSetDevice(comm_.dev[g]));
            void* d = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d, q, 0));
            CHECK(d == q, "fastcore: SPEEDY_FC_XZC: host-mapped staging rows are not identity-mapped on device %d (%p -> %p); set "
                          "SPEEDY_FC_XZC=0", comm_.dev[g], q, d);
        }
        CUDA_CHECK(cudaSetDevice(dev_));
        return (char*)q;
    };
    if (p_.rank == 0 && (xzc_ag_ || xzc_qx_ || (!comm_.p2p && comm_.hzc)))
        fprintf(stderr, "[fastcore] prefill exchanges without the copy engine (SPEEDY_FC_XZC=%d): HC all-reduce %s, row all-gather %s, "
                        "QSA exchanges (q, partials, indexer keys) %s%s%s (SM loads / stores of host-mapped rows, %d blocks)\n", xzc_bits(),
                comm_.hzc ? "SM" : "copies", xzc_ag_ ? "SM" : "copies",
                xzc_qx_ & 1 ? "SM" : "copies", xzc_qx_ & 2 ? " / SM" : " / copies", xzc_qx_ & 4 ? " / SM" : " / copies", xzc_blocks());
    auto pinned = [&](size_t b) {
        constexpr size_t PG = (size_t)2 << 20;
        const size_t cap = (b + PG - 1) / PG * PG;
        void* q = nullptr;
        CHECK((q = fc_os::mem_aligned(PG, cap)) != nullptr, "staging: out of host memory");
        numa_place(q, cap, {gpu_numa_node(dev_)});
        memset(q, 0, cap);
        CUDA_CHECK(cudaHostRegister(q, cap, cudaHostRegisterPortable));
        return (char*)q;
    };
    const size_t agb = (size_t)2 * AG_CAP * (H * 2 + H * 2 + RW * 4);  // [2 channels]
    const size_t hxb = (size_t)3 * XSLOT * p_.ngpu * XROWS * xper(p_) * 4;
    hag_h_ = xzc_ag_ ? mapped_rows(agb) : pinned(agb);
    hx_ = (float*)(xzc_qx_ ? mapped_rows(hxb) : pinned(hxb));
    hstage_b_ = agb + hxb;
}

// The send kernel's view of a staged exchange: receive buffer g -> outbox region g (the kernel adds the slot offset of
// (parity, rank), subtracted here), flags -> dummy words
Xchg CardCore::xchg_outbox(int e, const Xchg& x, int par, size_t per) const {
    Xchg o = x;
    const ptrdiff_t slot = (ptrdiff_t)((size_t)par * p_.ngpu + p_.rank) * XROWS * per;
    float* const ob = e == 0 ? xout_ : e == 1 ? xoutc_ + (size_t)par * p_.ngpu * XROWS * xper(p_) : xouti_;
    for (int g = 0; g < 4; g++) {
        o.recv[g] = (float*)((uintptr_t)(ob + (size_t)g * XROWS * xper(p_)) - (uintptr_t)(slot * 4));
        o.flags[g] = xdummy_;
    }
    return o;
}

// after the send kernel of a staged exchange e (0: q, 1: partials): every card PULLS its rows (rowb bytes each) from
// the peers' copies into its own receive slot (parity par), after their flags, then raises its own flag words for the
// consumer. CE: straight from the peers' device outboxes (peer copies issued by the receiver). Host: the sender first
// copies its outbox into its pinned rows (D2H), the receiver copies them in (H2D).
// The receiver copies: a push (the sender's copy into the peer's slot, then its flag by an SM store) has no ordering
// between the copy engine's writes landing in the peer's memory and the flag store; the receiver's own copy is
// complete on its stream before the consumer kernel starts.
void CardCore::xchg_send(int e, Xchg& x, int par, int mr, size_t rowb, size_t per, cudaStream_t sx, const unsigned* flagw) {
    const int R = p_.rank, ng = p_.ngpu;
    cudaStream_t const st = sx ? sx : st_;
    const size_t bytes = (size_t)mr * rowb;
    float* const ob = e == 0 ? xout_ : e == 1 ? xoutc_ + (size_t)par * ng * XROWS * xper(p_) : xouti_;
    if (comm_.xfer == kXferCE) {
        // copy engine: push the outbox regions into the peers' receive slots, then the exchange's sequence number into
        // their flag words by copies of the same stream (the flag lands after the rows: an SM flag store after a pushed
        // copy had no ordering with it)
        for (int g = 0; g < ng; g++)
            if (g != R)
                CUDA_CHECK(cudaMemcpyAsync(x.recv[g] + ((size_t)par * ng + R) * XROWS * per, ob + (size_t)g * XROWS * xper(p_), bytes,
                                           cudaMemcpyDeviceToDevice, st));
        comm_link_emul(comm_, R, bytes * (ng - 1), st, 2 + e);
        if (!flagw) k_seq_word<<<1, 1, 0, st>>>(xsw_ + e, x.seq);
        const unsigned* const fw = flagw ? flagw : xsw_ + e;
        for (int g = 0; g < ng; g++)
            if (g != R) CUDA_CHECK(cudaMemcpyAsync(x.flags[g] + R, fw, 4, cudaMemcpyDeviceToDevice, st));
        return;
    }
    // host staging: D2H of the outbox into this card's pinned rows, flags (host words), wait for the peers', H2D of the
    // peers' rows for this card (the receiver pulls), then the local flag words the consumer waits for
    // (per kind and slot: before, q had one region and the partials and the indexer keys shared one, so a sender could
    // rewrite rows a slow peer was still copying: the indexer keys of chunk c by the partials of chunk c, 3 cards
    // without P2P, the 32K token flips of v6 / v7)
    const size_t hreg = ((size_t)e * XSLOT + par) * ng * XROWS * xper(p_);
    float* const hb = hx_ + hreg;
    // SPEEDY_FC_XZC bit 4: the rows by SM stores / loads of the host-mapped staging rows (the copies otherwise wait in
    // the card's one WDDM copy queue, and a copy behind this stream's spin below held every later copy of the card)
    const bool zc = (xzc_qx_ >> e) & 1;
    if (zc) {
        ZcBatch zb(st);
        for (int g = 0; g < ng; g++)
            if (g != R) zb.add(hb + (size_t)g * XROWS * xper(p_), ob + (size_t)g * XROWS * xper(p_), bytes);
        zb.go();
    } else
    for (int g = 0; g < ng; g++)
        if (g != R)
            CUDA_CHECK(cudaMemcpyAsync(hb + (size_t)g * XROWS * xper(p_), ob + (size_t)g * XROWS * xper(p_), bytes, cudaMemcpyDeviceToHost, st));
    FlagP fp;
    for (int g = 0; g < 4; g++) fp.f[g] = hxf_p_[g] ? hxf_p_[g] + e * 4 : nullptr;
    // (flagw: the pipelined partials on the side stream; the counter may move meanwhile (the pending chunk's combine),
    // so the value was computed on the compute stream before the copies were forked)
    const unsigned* const sv = flagw ? flagw : x.seq;
    const int sa = flagw ? 0 : 1;
    k_xs_flag<<<1, 32, 0, st>>>(fp, sv, R, ng, sa);
    k_xs_wait<<<1, 32, 0, st>>>(hxf_ + e * 4, sv, R, ng, sa);
    if (!comm_.p2p) {  // never host -> host: such copy nodes in the prefill graphs ended in launch failures (v5, 3 cards
                       // without P2P, 32K / 90K): the staged slots must be device memory
        cudaPointerAttributes pa{};
        const bool dev = cudaPointerGetAttributes(&pa, x.recv[R]) == cudaSuccess && pa.type == cudaMemoryTypeDevice;
        (void)cudaGetLastError();
        CHECK(dev, "fastcore: staged exchange %d without peer access into host memory (receive slot %p): device slots required", e, (void*)x.recv[R]);
    }
    if (zc) {
        ZcBatch zb(st);
        for (int g = 0; g < ng; g++)
            if (g != R) zb.add(x.recv[R] + ((size_t)par * ng + g) * XROWS * per, hx_p_[g] + hreg + (size_t)R * XROWS * xper(p_), bytes);
        zb.go();
    } else
    for (int g = 0; g < ng; g++)
        if (g != R) {
            const float* src = hx_p_[g] + hreg + (size_t)R * XROWS * xper(p_);
            // (cudaMemcpyDefault: without peer access the receive slots are host-mapped memory the peers' direct sends
            // reach, so this copy may land in host memory)
            CUDA_CHECK(cudaMemcpyAsync(x.recv[R] + ((size_t)par * ng + g) * XROWS * per, src, bytes, comm_.p2p ? cudaMemcpyHostToDevice : cudaMemcpyDefault, st));
        }
    k_xs_local<<<1, 32, 0, st>>>(x.flags[R], sv, R, ng, sa);
}

// HC read (down, mid, up) of m rows at explicit pointers on stream s (the prefill v2 kernels, own scratch)
void CardCore::hc_rows(const HcW& w, float* R, float* inj, bf16* x, __half* xh, int m, cudaStream_t s) {
    if (m <= 0) return;
    const int set = s == st_ ? 1 : 0;  // scratch set of the stream (the comm stream's and st_'s run concurrently)
    float* const sp_hu = sp_hu_ + (size_t)set * AG_CAP * HC * HCD_ROWS;
    float* const sp_hss = sp_hss_ + (size_t)set * AG_CAP * HC;
    __half* const sp_hh = sp_hh_ + (size_t)set * AG_CAP * LOWRANK;
    float* const sp_rinv = sp_rinv_ + (size_t)set * AG_CAP * HC;
    unsigned long long* const sp_det = sp_det_ ? sp_det_ + (size_t)set * AG_CAP * (HC * HCD_ROWS + HC) : nullptr;
    if (sp_det) {
        unsigned long long* fu = sp_det;
        unsigned long long* fs = sp_det + (size_t)m * HC * HCD_ROWS;
        hcd_pf2(w, R, sp_hu, m, sp_hss, fu, fs, s);
        k_fx_to_f<<<256, 256, 0, s>>>(fu, sp_hu, (size_t)m * HC * HCD_ROWS);
        k_fx_to_f<<<64, 256, 0, s>>>(fs, sp_hss, (size_t)m * HC);
    } else {
        CUDA_CHECK(cudaMemsetAsync(sp_hu, 0, (size_t)m * HC * HCD_ROWS * 4, s));
        CUDA_CHECK(cudaMemsetAsync(sp_hss, 0, (size_t)m * HC * 4, s));
        hcd_pf2(w, R, sp_hu, m, sp_hss, nullptr, nullptr, s);
    }
    k_hc_mid_pf<<<m, 352, 0, s>>>(sp_hu, sp_hss, sp_hh, sp_rinv, inj);
    hcu_rows(w, sp_hh, sp_rinv, R, x, xh, m, s);
}

// own rows [r0, r1) of x (bit 0), xh (bit 1), R (bit 2) to every card, then wait for the peers' rows (channel ch)
void CardCore::row_ag(unsigned amask, int r0, int r1, cudaStream_t s, int ch, const int* rr, int rowb0) {
    RowAg a;
    for (int k = 0; k < 3; k++)
        for (int g = 0; g < 4; g++) a.dst[k][g] = agdst_[k][g];
    a.rowb[0] = rowb0 ? rowb0 : H * 2;  // (rowb0: the x arrays as compact rows of that size, agq_on_)
    a.rowb[1] = H * 2;
    a.rowb[2] = RW * 4;
    for (int g = 0; g < 4; g++) a.flags[g] = agpf_[g] ? agpf_[g] + ch * 4 : nullptr;
    for (int g = 0; g < 4; g++) a.acks[g] = agpf_[g] ? agpf_[g] + 8 + ch * 4 : nullptr;
    a.seq = agseq_ + ch;
    a.scnt = agscnt_ + ch * 8;
    a.pm = 0;
    for (int g = 0; g < 8; g++) a.rr[g] = rr ? rr[g] : 0;
    const bool ce = comm_.xfer == kXferCE;
    if (comm_.xfer == kXferHost && hag_h_ && hagf_ && rr) {
        // host staging: each card PULLS the peers' rows into its own arrays after their flags, then acknowledges, so the
        // sender keeps its pinned rows until every peer has copied them: own rows -> this card's pinned rows (D2H), flag,
        // wait, the peers' rows -> the local arrays (H2D), ack
        size_t koff[3], o = (size_t)ch * AG_CAP * (H * 2 + H * 2 + RW * 4);  // per channel (the streams run concurrently)
        for (int k = 0; k < 3; k++) koff[k] = o, o += (size_t)AG_CAP * a.rowb[k];
        RowAg ah = a;
        AckP ack;
        for (int g = 0; g < 4; g++) {
            ah.flags[g] = hagf_p_[g] ? hagf_p_[g] + ch * 8 : nullptr;
            ack.w[g] = hagf_p_[g] ? hagf_p_[g] + ch * 8 + 4 : nullptr;
        }
        k_rag_ackwait<<<1, 32, 0, s>>>(hagf_ + ch * 8 + 4, a.seq, p_.rank, p_.ngpu);
        // SPEEDY_FC_XZC bit 2: own rows into the host-mapped staging rows and the peers' rows out of theirs by SM
        // stores / loads (k_zc_copy), no copy-engine copies; same bytes, same flags and acks
        if (xzc_ag_) {
            ZcBatch put(s);
            for (int k = 0; k < 3; k++)
                if (((amask >> k) & 1) && r1 > r0) {
                    CHECK(r1 - r0 <= AG_CAP, "row_ag: %d rows", r1 - r0);
                    put.add(hag_h_ + koff[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k], (size_t)(r1 - r0) * a.rowb[k]);
                }
            put.go();
            k_row_ag_flag<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
            k_row_ag_wait<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
            ZcBatch get(s);
            for (int g = 0; g < p_.ngpu; g++) {
                const int g0 = rr[2 * g], g1 = rr[2 * g + 1];
                if (g == p_.rank || g1 <= g0) continue;
                for (int k = 0; k < 3; k++)
                    if ((amask >> k) & 1)
                        get.add(a.dst[k][p_.rank] + (size_t)g0 * a.rowb[k], hag_p_[g] + koff[k], (size_t)(g1 - g0) * a.rowb[k]);
            }
            get.go();
            k_rag_ack<<<1, 32, 0, s>>>(ack, a.seq, p_.rank, p_.ngpu);
            return;
        }
        for (int k = 0; k < 3; k++)
            if (((amask >> k) & 1) && r1 > r0) {
                CHECK(r1 - r0 <= AG_CAP, "row_ag: %d rows", r1 - r0);
                CUDA_CHECK(cudaMemcpyAsync(hag_h_ + koff[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k], (size_t)(r1 - r0) * a.rowb[k],
                                           cudaMemcpyDeviceToHost, s));
            }
        k_row_ag_flag<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
        k_row_ag_wait<<<1, 32, 0, s>>>(ah, p_.rank, p_.ngpu);
        for (int g = 0; g < p_.ngpu; g++) {
            const int g0 = rr[2 * g], g1 = rr[2 * g + 1];
            if (g == p_.rank || g1 <= g0) continue;
            for (int k = 0; k < 3; k++)
                if ((amask >> k) & 1)
                    CUDA_CHECK(cudaMemcpyAsync(a.dst[k][p_.rank] + (size_t)g0 * a.rowb[k], hag_p_[g] + koff[k],
                                               (size_t)(g1 - g0) * a.rowb[k], cudaMemcpyHostToDevice, s));
        }
        k_rag_ack<<<1, 32, 0, s>>>(ack, a.seq, p_.rank, p_.ngpu);
        return;
    }
    if (ce) {
        // copy engine: own rows pushed into every peer's arrays, then the sequence number into their flag words by copies
        // of the same stream (ordered after the rows)
        for (int k = 0; k < 3; k++) {
            if (!((amask >> k) & 1) || r1 <= r0) continue;
            for (int g = 0; g < p_.ngpu; g++)
                if (g != p_.rank)
                    CUDA_CHECK(cudaMemcpyAsync(a.dst[k][g] + (size_t)r0 * a.rowb[k], a.dst[k][p_.rank] + (size_t)r0 * a.rowb[k],
                                               (size_t)(r1 - r0) * a.rowb[k], cudaMemcpyDeviceToDevice, s));
        }
        size_t eb = 0;
        for (int k = 0; k < 3; k++)
            if (((amask >> k) & 1) && r1 > r0) eb += (size_t)(r1 - r0) * a.rowb[k] * (p_.ngpu - 1);
        comm_link_emul(comm_, p_.rank, eb, s, 1);
        if (agw_) {
            k_seq_word<<<1, 1, 0, s>>>(agw_ + ch, a.seq);
            for (int g = 0; g < p_.ngpu; g++)
                if (g != p_.rank) CUDA_CHECK(cudaMemcpyAsync(a.flags[g] + p_.rank, agw_ + ch, 4, cudaMemcpyDeviceToDevice, s));
        } else {
            k_row_ag_flag<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);  // (SPEEDY_FC_AG_CE=1 without staging: the old SM flag)
        }
    } else if (rr && comm_.pullm) {  // P2P loads instead of stores on the pulled pairs (prefill-r4)
        a.pm = comm_.pullm;
        k_row_ag_mix<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, r0, r1, p_.rank, p_.ngpu, amask);
        k_row_ag_pull<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, p_.rank, p_.ngpu, amask);
        k_row_ag_fin<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);
        return;
    } else {
        k_row_ag<<<dim3(p_.ngpu - 1, 16), 256, 0, s>>>(a, r0, r1, p_.rank, p_.ngpu, amask);
    }
    k_row_ag_wait<<<1, 32, 0, s>>>(a, p_.rank, p_.ngpu);
}

// SPEEDY_FC_PF_SP_MIN: a prompt batch alone takes the sequence-parallel trunk (the one every multi-prompt batch takes) from
// this many rows. Default kPfSpMin (80) with P2P exchanges (3 cards: 96 tokens 39.8 vs 40.9 ms, 200 56.9 vs 64.3; 2 cards
// 200 177.2 vs 182.7), PFM + 1 (the old choice) without (FC_P2P=0: 96 tokens 45.8 vs 40.2 ms) ()
// SPEEDY_FC_PF_TAIL_MERGE (, 0 = off), one reading for hcsp_ok, pf_units and pf_units_multi (qfn_tail review L5)
static bool pf_tail_merge() {
    const bool m = options().merge_short_tail;
    return m;
}
int CardCore::pf_sp_min() const {
    const int e = options().split_rows_from.set ? options().split_rows_from.or_(kPfSpMin) : -1;
    return e >= 0 ? e : comm_.p2p ? kPfSpMin : PFM + 1;
}
bool CardCore::hcsp_ok(int n) const {
    const bool ov = options().overlap_exchange;
    const bool fused = options().exchange_updates_residual;
    if (!ov || !fused || p_.ngpu < 2 || !agpf_[0] || n < pf_sp_min()) return false;
    for (int g = 0; g < p_.ngpu; g++) if (!agpf_[g] || !agdst_[0][g]) return false;
    const bool merge = pf_tail_merge();  // (the collectives run per unit: units are checked below)
    if (!merge)
        for (int off = 0; off < n; off += PFM)
            if (!allreduce_hc_ok(comm_, std::min(PFM, n - off), H)) return false;
    int ub[64], cb[64];
    const int nu = pf_units(n, ub, cb);
    for (int u = 0; u < nu; u++)
        if (!allreduce_hc_ok(comm_, ub[u + 1] - ub[u], H) || ub[u + 1] - ub[u] > AG_CAP * p_.ngpu) return false;
    for (const Layer& L : L_) if (!L.hca.uq || !L.hcm.uq) return false;
    if (mtpb_ && (!mtp_.hca.uq || !mtp_.hcm.uq)) return false;
    return true;
}

// Prefill collective units (prefill-r2): a unit is SPEEDY_FC_ARU rows of whole mixer chunks (default 2 chunks = 1024 rows;
// 1 chunk when the batch has only 2). One all-reduce (+ HC on own rows + row all-gather) per unit instead of per
// chunk, and the MoE half runs unit by unit, so every collective has a compute item after it that does not need it:
//   mixer u0 | AR(u0) under mixer u1 | AR(u1) under MoE u0 | AR(MoE u0) under MoE u1 | AR(MoE u1) under the next
//   layer's mixer u0 (the 27B's two micro-batches, with the MoE weights read once per unit).
// ub: nu + 1 row bounds, cb: nu + 1 chunk bounds; returns nu
int CardCore::pf_units(int n, int* ub, int* cb) const {
    const int aru = options().exchange_rows.or_(ARU_MAX);
    const int nch = (n + PFM - 1) / PFM;
    int cpu = std::max(1, std::min(ARU_MAX, aru) / PFM);
    if (nch <= 2) cpu = 1;
    int nu = 0;
    for (int c = 0; c < nch; c += cpu, nu++) {
        cb[nu] = c;
        ub[nu] = c * PFM;
    }
    cb[nu] = nch;
    ub[nu] = n;
    // a last unit too small for the fused all-reduce + HC (allreduce_hc_ok: > kMaxGemvW4Tokens and
    // >= 3 rows per card) takes the last chunk of the unit before it (units stay <= ARU_MAX rows), or joins it when
    // that unit has one chunk: one tiny tail chunk (4097 rows: 1) sent the whole batch to the non sequence-parallel
    // trunk (4096 rows 440 ms, 4097 707 ms). A join can pass a user-set SPEEDY_FC_ARU (e.g. 512: one 544-row unit), never
    // ARU_MAX: a unit has at most 2 chunks. SPEEDY_FC_PF_TAIL_MERGE=0: off
    const bool merge = pf_tail_merge();
    if (merge && nu >= 2 && (n - ub[nu - 1] <= kMaxGemvW4Tokens || n - ub[nu - 1] < 3 * p_.ngpu)) {
        if (cb[nu - 1] - cb[nu - 2] >= 2) {
            cb[nu - 1]--;
            ub[nu - 1] = cb[nu - 1] * PFM;
        } else {
            nu--;
            cb[nu] = nch;
            ub[nu] = n;
        }
    }
    return nu;
}

// eager batch with staged transfers (SPEEDY_FC_COMM=ce / host; the first use of a graph key runs eagerly): keep the work
// enqueued ahead of the device to one mixer chunk / MoE part. Every exchange issues peer copies from the host; with the
// device queue full a cudaMemcpyAsync blocks the issuing thread while the device spins on a peer's flags whose host is
// blocked the same way (a cross-card deadlock: gdb showed a worker thread inside cudaMemcpyAsync in row_ag; qfn_prefill_r4).
// The sync waits only for work whose peer half every card has already issued (all cards enqueue the same sequence).
// Captured graphs (every later batch of the key) are unaffected.
void CardCore::eager_stage_sync() {
    const bool on = options().wait_between_staged_batches;  // opt-in until validated
    if (!on || !xstage_) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(st_, &cs));
    if (cs == cudaStreamCaptureStatusNone) { CUDA_CHECK(cudaStreamSynchronize(st_)); CUDA_CHECK(cudaStreamSynchronize(cst_)); }
}

// several prompts in one batch: the step counter of every segment's slot (as k_step_bump of the bound one)
__global__ void k_pf_bump(unsigned* __restrict__ stepcs, const int* __restrict__ segs, int nseg) {
    if ((int)threadIdx.x < nseg) stepcs[segs[threadIdx.x]] += 1u;
}

void CardCore::trunk_batch_sp(int n, unsigned selmask) {
    // all-reduce blocks of a unit (every collective is overlapped now)
    const int ovb = options().exchange_blocks_batch;
    ll_idx_ = 0;
    pfs_use_ = false;
    // the step counter (parity of the pending-row buffers): the bound slot's, or every segment's in its storage
    if (pfm_) k_pf_bump<<<1, 32, 0, st_>>>(stepcs_, segslot_d_, pfm_nseg_);
    else k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    int* const rbc0 = rbcur_;
    float* const Rb = R_;
    bf16* const plerb = pler_;
    int* const posd0 = posd_;
    float* const partb = part_;
    float* const injb = inj_;
    bf16* const xb = x_;
    __half* const xhb = xh_;
    k_embed<<<n, 256, 0, st_>>>(embed_, toks_, Rb);
    int ub[64], cb[64];
    const int nu = pfm_ ? pf_units_multi(pf_co_, ub, cb) : pf_units(n, ub, cb);
    CHECK(nu <= (int)evd_.size(), "prefill units %d", nu);
    // MoE parts: whole units of SPEEDY_FC_MOE_U rows at most (default: one unit; a larger part reads the expert weights
    // once for more rows, its collectives still go unit by unit), at least 2 parts when there are 2 units
    // (big batches, n > pfbn_base_: 2048-row parts, prefill-r3)
    const int moeu_e = options().expert_rows_per_part;
    const int moeu = moeu_e >= 0 ? moeu_e : (n > pfbn_base_ ? 2048 : 0);
    int mb[65], nmp = 0;
    for (int u = 0; u < nu;) {
        mb[nmp++] = u;
        int v = u + 1;
        while (v < nu && moeu > 0 && ub[v + 1] - ub[u] <= moeu && (nmp > 1 || v + 1 < nu)) v++;
        u = v;
    }
    mb[nmp] = nu;
    // a layer whose MoE reads many host-backed groups zero-copy (not staged: a batch below SPEEDY_FC_PF_STAGE_MIN, or past
    // the ring's capacity, e.g. 2 cards with ~15 GB host-backed) runs its MoE over the whole batch: every part would
    // read them over PCIe again (2 cards 26K: 9.8 -> 10.5 s with 2 parts)
    const double zc_mb = options().whole_batch_from_host_mb;
    const int mb1[2] = {0, nu};
    auto parts_of = [&](const Layer& L, const int*& pb) {
        const int zc = pfs_use_ && &L != &mtp_ ? std::max(0, L.ncold - pfs_capn()) : L.ncold;  // (MTP: never staged)
        // only when the whole batch's slots fit the ordered slot path (: 3 cards 1,900 rows, whole batch
        // over slot windows 0.252 s / float atomics 0.244 s vs per-unit parts 0.237 s, same tokens)
        const bool fits = (size_t)ub[nu] * (TOPK + 1) <= (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2_ : 0);
        if (nmp > 1 && fits && (double)zc * GRP_BYTES > zc_mb * 1048576.0) { pb = mb1; return 1; }
        pb = mb;
        return nmp;
    };
    auto rows_of = [&](int u, int g) { return ub[u] + (int)((int64_t)(ub[u + 1] - ub[u]) * g / p_.ngpu); };
    CUDA_CHECK(cudaEventRecord(evm_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(cst_, evm_, 0));  // fork
    pfs_use_ = pfs_now_ && pf_;
    if (pfs_use_) {
        CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
        CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));
        pfs_copy(0);
        pfs_copy(1);
    }
    // the collective of unit u on cst_ after event `after`: sp = sequence-parallel (R updated on own rows, then the
    // next HC read on them and the all-gather of xh), else every row updated on every card
    // ml: the layer whose MoE input `next` is (agq_on_: quantized + routed here on the owner rows)
    auto ar_unit = [&](int u, cudaEvent_t after, bool sp, const HcW* next, const Layer* ml = nullptr) {
        const int off = ub[u], mc = ub[u + 1] - off;
        CUDA_CHECK(cudaStreamWaitEvent(cst_, after, 0));
        CHECK(allreduce_add_hc(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H, mc, H, comm_, p_.rank,
                               ctr_, cst_, ovb, sp), "prefill unit: all-reduce");
        const int o0 = rows_of(u, p_.rank), o1 = rows_of(u, p_.rank + 1);
        const bool agq = sp && next && ml && agq_on_ && ml->router8.q;
        // CE: HC read + gather on the second comm stream (cst2_), the next reduce-scatter starts meanwhile
        const bool split = sp && next && cst2_ && xstage_ && comm_.xfer == kXferCE;
        cudaStream_t const ps = split ? cst2_ : cst_;
        if (split) {
            CUDA_CHECK(cudaEventRecord(evs_, cst_));
            CUDA_CHECK(cudaStreamWaitEvent(cst2_, evs_, 0));
        }
        if (sp && next && agq) {
            // MoE input (agq_on_): HC read, router (W8A8 row GEMM + top-10 from bf16(xh), as moe() does) and the
            // INT8 g64 quantization on the owner rows, compact rows (k_agq_pack) through the x arrays, unpacked into
            // XQ + scales in the XH rows and the batch routing rows (gsel_ / gw_ / gsh_ at absolute rows)
            int rr[8];
            for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_of(u, g), rr[2 * g + 1] = rows_of(u, g + 1);
            const int nr = o1 - o0;
            __half* const xho = xhb + (size_t)o0 * H;
            if (nr > 0) {
                hc_rows(*next, Rb + (size_t)o0 * RW, injb + (size_t)o0 * HC, agq_x_, xho, nr, ps);
                k_xh_to_x<<<64, 256, 0, ps>>>(xho, agq_x_, (size_t)nr * H / 2);
                k_x_to_r8<<<nr, H / 16, 0, ps>>>(agq_x_, H, H, agq_r8_, agq_r8s_);
                k_rows_q<<<dim3((nr + RQ_TB - 1) / RQ_TB, (ml->router8.n + RQ_NB - 1) / RQ_NB), 256, RQ_SMEM, ps>>>(
                    ml->router8.q, ml->router8.s, H, ml->router8.n, agq_r8_, agq_r8s_, agq_rlog_, RROWS, nr);
                k_topk_rows<<<nr, NE, 0, ps>>>(agq_rlog_, 1, gsel_ + (size_t)o0 * TOPK, gw_ + (size_t)o0 * TOPK, gsh_ + o0, nullptr, nr FC_RP_NONE);
                int8_t* const xq = reinterpret_cast<int8_t*>(xho);
                k_xh_to_q<64><<<nr, H / 16, 0, ps>>>(xho, xq, reinterpret_cast<float2*>(xq + H));
                k_agq_pack<<<nr, H / 16, 0, ps>>>(xho, gsel_ + (size_t)o0 * TOPK, gw_ + (size_t)o0 * TOPK, gsh_ + o0,
                                                 reinterpret_cast<char*>(xb) + (size_t)o0 * AGQ_ROWB);
            }
            row_ag(1, o0, o1, ps, 0, rr, AGQ_ROWB);
            k_agq_unpack<<<mc, H / 16, 0, ps>>>(reinterpret_cast<const char*>(xb) + (size_t)off * AGQ_ROWB, xhb + (size_t)off * H,
                                               gsel_ + (size_t)off * TOPK, gw_ + (size_t)off * TOPK, gsh_ + off, o0 - off, o1 - off);
        } else if (sp && next) {
            int rr[8];
            for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_of(u, g), rr[2 * g + 1] = rows_of(u, g + 1);
            hc_rows(*next, Rb + (size_t)o0 * RW, injb + (size_t)o0 * HC, xb + (size_t)o0 * H, xhb + (size_t)o0 * H, o1 - o0, ps);
            row_ag(2, o0, o1, ps, 0, rr);
            k_xh_to_x<<<64, 256, 0, ps>>>(xhb + (size_t)off * H, xb + (size_t)off * H, (size_t)mc * H / 2);
        }
        CUDA_CHECK(cudaEventRecord(evd_[u], ps));
    };
    auto at_rows = [&](int off) {  // batch row views at row off
        R_ = Rb + (size_t)off * RW;
        pler_ = plerb + (size_t)off * H;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
        x_ = xb + (size_t)off * H;
        xh_ = xhb + (size_t)off * H;
    };
    // several prompts (pfm_): the chunk's KV region rows and attention variant; its segment's recurrent state of the
    // layer comes into the workspace before its first chunk and goes back to the slot after its last one
    auto mixer_chunk = [&](Layer& L, int li, int c, bool spx) {
        const int off = chunk_off(c, n), mc = chunk_off(c + 1, n) - off;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        const int sg = pfm_ ? pf_cseg_[c] : -1;
        if (pfm_) {
            rbcur_ = rbch_d_ + (size_t)c * PFM;
            pfdec_ = (pf_decmask_ >> c) & 1;
            if (c == pf_sfirst_[sg]) pf_swap(li < 0 ? LAYERS : li, sg, true);
        }
        at_rows(off);
        ypend_ = false;
        if (!spx) {
            if (li == PLE_LAYER) ple(L, mc);
            hc_read(L.hca, mc, true);
        }
        if ((dfl_ || cpt_cap_) && li >= 0) dfl_tap(li, mc, off, n);  // (x_ = the chunk's rows here; multi-prompt batches too)
        if (L.full) qsa(L, mc);
        else gdn(L, li, 0, mc);
        if (pfm_) {
            if (c == pf_slast_[sg]) pf_swap(li < 0 ? LAYERS : li, sg, false);
            rbcur_ = rbc0;
        }
        eager_stage_sync();
    };
    auto last_row_R = [&](cudaStream_t s, int ch) {  // the last row's residual (owned by one rank of the last unit)
        const int u = nu - 1;
        int rr[8];
        for (int g = 0; g < p_.ngpu; g++) {
            const bool has = n - 1 >= rows_of(u, g) && n - 1 < rows_of(u, g + 1);
            rr[2 * g] = has ? n - 1 : 0;
            rr[2 * g + 1] = has ? n : 0;
        }
        row_ag(4, rr[2 * p_.rank], rr[2 * p_.rank + 1], s, ch, rr);
    };
    // several prompts: the residual of every prompt-end row gathered from its owner, copied into mhR_ row j
    auto ends_R = [&](cudaStream_t s, int ch) {
        for (int j = 0; j < (int)pf_end_.size(); j++) {
            const int row = pf_end_[j] - 1;
            int u = 0;
            while (ub[u + 1] <= row) u++;
            int rr[8];
            for (int g = 0; g < p_.ngpu; g++) {
                const bool has = row >= rows_of(u, g) && row < rows_of(u, g + 1);
                rr[2 * g] = has ? row : 0;
                rr[2 * g + 1] = has ? row + 1 : 0;
            }
            row_ag(4, rr[2 * p_.rank], rr[2 * p_.rank + 1], s, ch, rr);
            k_copy_row<<<RW / 512, 512, 0, s>>>(mhR_ + (size_t)j * RW, Rb, nullptr, row);
        }
    };
    auto reset_rows = [&]() { at_rows(0); posd_ = posd0; curpos_ = posd_; };
    for (int li = 0; li < LAYERS; li++) {
        Layer& L = L_[li];
        const bool spm = li >= 1;  // this layer's mixer all-reduce is sequence-parallel (the MoE input HC on own rows)
        const bool spx = li >= 2;  // this layer's mixer input was gathered by the previous layer's MoE all-reduce
        // QSA layers, staged copies (SPEEDY_FC_QSA_PIPE_CE, default 1): chunk c's partial combine + o_proj after chunk
        // c + 1's front half, the partial copies on a side stream. A peer writes
        // chunk c + 2's partials into chunk c's receive slot only after this card's combine of chunk c: with the q
        // exchange its q of c + 2 orders it, with SPEEDY_FC_QX_LOCAL (no q exchange) the indexer exchange of c + 2 (batches
        // whose chunks all have block selection), else the pipeline is off. (The 1.3.1 non-finite spec steps with
        // QX_LOCAL were not this ordering but attnB_ overlapping expert-cache slots, fixed in alloc_state.)
        const bool qpipe_ce = options().attention_pipe;
        // host staging (no peer access): the same pipeline, the side stream does D2H -> flags -> wait -> H2D -> local
        // flags; a receiver pulls into its own slot on its own side stream after its combine of the slot's previous
        // chunk (stream order), and a sender rewrites its pinned rows of a slot only after the peers' flags of the next
        // exchange, which follow their copies of the previous one on their side streams
        // (the selmask condition is the CE push's slot ordering; a host-staged receiver writes its own slot itself)
        const bool pipe_ce = qpipe_ce && xstage_ && (comm_.xfer == kXferCE || comm_.xfer == kXferHost) && xcs_ &&
                             (!qx_on_ || comm_.xfer == kXferHost || selmask == (cb[nu] >= 32 ? ~0u : (1u << cb[nu]) - 1));
        if (L.full && projB_ && cb[nu] > 1 && pipe_ce) {
            // a chunk that qsa() cannot defer (<= 8 rows: a prompt's tail or a 1-row resume segment of a batch) sends
            // with the immediate exchange number (seq + 1): drain the pending chunk first, else both use the same
            // number and receive slot and combine each other's partials (club-3090#1879: wrong first token / EOS).
            // ahead = 1 only when the pending chunk really deferred its combine. SPEEDY_FC_QSA_PIPE_FLUSH=0: the old loop.
            const bool pflush = options().attention_pipe_flush;
            int pend = -1, pend_u = -1;
            bool pend_def = false;
            auto back = [&](int c, int uu) {
                at_rows(chunk_off(c, n));
                qsa_back(c & 1);
                if (c == cb[uu + 1] - 1) {  // the unit's last chunk: its collective
                    CUDA_CHECK(cudaEventRecord(evp_[uu], st_));
                    ar_unit(uu, evp_[uu], spm, spm ? &L.hcm : nullptr, &L);
                }
            };
            for (int u = 0; u < nu; u++) {
                if (li > 0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // the previous layer's MoE unit u
                for (int c = cb[u]; c < cb[u + 1]; c++) {
                    const bool dfr = qsa_defers(chunk_off(c + 1, n) - chunk_off(c, n));
                    if (pflush && !dfr && pend >= 0 && pend_def) {  // drain: the immediate exchange follows
                        back(pend, pend_u);
                        pend = -1;
                    }
                    qsa_split_ = 1;
                    qsa_buf_ = c & 1;
                    qsa_ahead_ = pend >= 0 && (pend_def || !pflush) ? 1 : 0;
                    qsa_deferred_ = false;
                    mixer_chunk(L, li, c, spx);
                    qsa_split_ = 0;
                    CHECK(!pflush || qsa_deferred_ == dfr, "fastcore: QSA pipeline chunk %d (%d rows): deferred %d, predicted %d",
                          c, chunk_off(c + 1, n) - chunk_off(c, n), (int)qsa_deferred_, (int)dfr);
                    if (pend >= 0) back(pend, pend_u);
                    pend = c;
                    pend_u = u;
                    pend_def = qsa_deferred_;
                }
            }
            back(pend, pend_u);
            qsa_ahead_ = 0;
            for (int q = 0; q < 2; q++)  // join the side copies (CE pipeline)
                if (xce_rec_[q]) CUDA_CHECK(cudaStreamWaitEvent(st_, xce_[q], 0));
        } else
        for (int u = 0; u < nu; u++) {
            if (li > 0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // the previous layer's MoE unit u
            for (int c = cb[u]; c < cb[u + 1]; c++) mixer_chunk(L, li, c, spx);
            CUDA_CHECK(cudaEventRecord(evp_[u], st_));
            ar_unit(u, evp_[u], spm, spm ? &L.hcm : nullptr, &L);
        }
        const int* pb = mb;
        const int np = parts_of(L, pb);
        for (int p = 0; p < np; p++) {  // MoE parts: units [pb[p], pb[p + 1])
            const int u0 = pb[p], u1 = pb[p + 1], off = ub[u0], mc = ub[u1] - off;
            for (int u = u0; u < u1; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
            reset_rows();
            at_rows(off);
            if (!spm) hc_read(L.hcm, mc, true);
            if (p == 0 && pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
            // MoE input quantized + routed by the mixer collectives (agq_on_): the routing rows of this part
            const bool pre = spm && agq_on_ && L.router8.q;
            int* const gs0 = gsel_; float* const gw0 = gw_; float* const gh0 = gsh_;
            if (pre) { gsel_ = gs0 + (size_t)off * TOPK; gw_ = gw0 + (size_t)off * TOPK; gsh_ = gh0 + off; moe_pre_ = true; }
            moe_last_part_ = p == np - 1;  // (review L7: dt_pfpred posts after the last part)
            moe_first_part_ = p == 0;      // (review L4: the exact staging copies a layer's groups once, not per part)
            moe(L, mc);
            moe_last_part_ = true;
            moe_first_part_ = true;
            if (pre) { gsel_ = gs0; gw_ = gw0; gsh_ = gh0; moe_pre_ = false; }
            CUDA_CHECK(cudaEventRecord(evp_[u0], st_));
            for (int u = u0; u < u1; u++) {
                if (li == 0) ar_unit(u, evp_[u0], false, nullptr);  // layer 1's mixer input (PLE) needs every row's residual
                else ar_unit(u, evp_[u0], true, li + 1 < LAYERS ? &L_[li + 1].hca : nullptr);
            }
            eager_stage_sync();
        }
        reset_rows();
        if (pfs_use_ && li + 2 < LAYERS) {
            CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
            pfs_copy(li + 2);
        }
        // eager batch with staged transfers (SPEEDY_FC_COMM=ce / host; the first use of a graph key runs eagerly): bound the
        // work enqueued ahead of the device to one layer. Every exchange issues peer copies from the host; with the device
        // queue full a cudaMemcpyAsync blocks the issuing thread while the device spins on a peer's flags whose host is
        // blocked the same way (cross-card deadlock, gdb: a worker thread inside cudaMemcpyAsync in row_ag; qfn_prefill_r4).
        // The sync waits only for work whose peer half every card has already issued. Graph replays are unaffected.
        eager_stage_sync();
    }
    for (int u = 0; u < nu; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // join
    ypend_ = false;
    const int nend = (int)pf_end_.size();
    if (pfm_) {  // several prompts: the heads of the prompt ends (their residual rows gathered in mhR_)
        if (nend > 0) {
            ends_R(st_, 1);
            R_ = mhR_;
            hc_read(mixer_, nend, false);
            R_ = Rb;
            bool samp = false;
            for (int j = 0; j < nend; j++) samp = samp || sson_.at(hsl_h_[j]);
            if (samp) head_sample_b(nend, otok_, hsl_d_);
            else {
                ban_rows_ = hsl_d_;  // (each prompt end its slot's ban)
                head(nend, otok_);
                ban_rows_ = nullptr;
            }
        }
    } else {
    last_row_R(st_, 1);
    x_ = xb + (size_t)(n - 1) * H;
    xh_ = xhb + (size_t)(n - 1) * H;
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mixer_, 1, false);
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
    }
    x_ = xb;
    xh_ = xhb;
    if (!mtpb_) return;
    // MTP block as a 49th layer: residual rows from the trunk's own rows (in place), hca on own rows + gather on st_
    // (channel 1), its collectives on cst_ (channel 0), unit by unit as the trunk
    if (pfm_)
        for (int j = 0; j < nend; j++) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, pf_end_[j], otok_ + j);
    else if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
    // a batch whose MTP block feeds no draft (not the prompt's last batch; several prompts: no prompt end
    // in it) writes only the MTP layer's K/V + indexer keys (SPEEDY_FC_MTPB_KV=0: the whole layer as before)
    const bool kvo_on = options().mtp_fill_kv_only;
    // step 2: the prompt's last batch: K/V + indexer keys for every row but the last, then the whole layer
    // for the last row alone (mtp_core, 1 row; SPEEDY_FC_MTP_1ROW=0: the whole layer for every row as before)
    const bool one_on = options().mtp_fill_last_row;
    const bool one = kvo_on && one_on && !pfm_ && mtpb_last_ && !p_.pp();  // (mtpb_: n > PFM)
    const bool kvo = (kvo_on && (pfm_ ? nend == 0 : !mtpb_last_)) || one;
    const int nk = one ? n - 1 : n;  // rows whose K/V this loop writes (the last row's: mtp_core below)
    auto rows_k = [&](int u, int g) { return std::min(rows_of(u, g), nk); };
    for (int u = 0; u < nu; u++) {
        const int off = ub[u], mc = ub[u + 1] - off;
        const int o0 = rows_k(u, p_.rank), o1 = rows_k(u, p_.rank + 1), nr = o1 - o0;
        if (nr > 0) {
            float* const Ro = Rb + (size_t)o0 * RW;
            k_mtp_prep<<<dim3(nr, HC + 1), 256, 0, st_>>>(embed_, mtok_ + o0, Ro, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
            rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, nr, st_);
            rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, nr * HC, st_);
            k_mtp_comb<<<nr, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Ro);
            hc_rows(mtp_.hca, Ro, injb + (size_t)o0 * HC, xb + (size_t)o0 * H, xhb + (size_t)o0 * H, nr, st_);
        }
        int rr[8];
        for (int g = 0; g < p_.ngpu; g++) rr[2 * g] = rows_k(u, g), rr[2 * g + 1] = rows_k(u, g + 1);
        row_ag(2, o0, o1, st_, 1, rr);
        k_xh_to_x<<<64, 256, 0, st_>>>(xhb + (size_t)off * H, xb + (size_t)off * H, (size_t)mc * H / 2);
        for (int c = cb[u]; c < cb[u + 1]; c++) {
            const int coff = chunk_off(c, n), cm = std::min(chunk_off(c + 1, n), nk) - coff;
            if (cm <= 0) continue;  // (one: a last chunk of only the last row)
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            const int sg = pfm_ ? pf_cseg_[c] : -1;
            if (pfm_) {
                rbcur_ = rbch_d_ + (size_t)c * PFM;
                pfdec_ = (pf_decmask_ >> c) & 1;
                if (c == pf_sfirst_[sg]) pf_swap(LAYERS, sg, true);
            }
            at_rows(coff);
            ypend_ = false;
            if (kvo) qsa_kv(mtp_, cm);
            else qsa(mtp_, cm);
            if (pfm_) {
                if (c == pf_slast_[sg]) pf_swap(LAYERS, sg, false);
                rbcur_ = rbc0;
            }
        }
        if (kvo) continue;
        CUDA_CHECK(cudaEventRecord(evp_[u], st_));
        ar_unit(u, evp_[u], true, &mtp_.hcm);
    }
    if (one) {  // the last row: the whole MTP layer for it alone (its trunk residual on every card: last_row_R above)
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        const int cl = cb[nu] - 1, coff = chunk_off(cl, n);
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        k_setpos<<<1, 1, 0, st_>>>(mpos0, cposd_ + 2 * cl, n - 1 - coff);
        posd_ = cposd_ + 2 * cl;
        sel_on_ = (selmask >> cl) & 1;
        Rsave_ = Rb + (size_t)(n - 1) * RW;
        // (no comm_begin_unit: its collectives continue the batch unit's LL indices, the same sequence on every rank)
        mtp_core(1, false, mtok_ + n - 1, motok_, nullptr);  // (draft -> motok_, the chain input -> Rmin_)
        mposd_ = mpos0;
        Rsave_ = rs0;
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        return;
    }
    if (kvo) {
        CUDA_CHECK(cudaMemsetAsync(motok_, 0xff, sizeof(int), st_));  // no draft from this batch (-1, not a stale one)
        reset_rows();
        ypend_ = false;
        x_ = xb;
        xh_ = xhb;
        return;
    }
    {
        const int* pb = mb;
        const int np = parts_of(mtp_, pb);
        for (int p = 0; p < np; p++) {
            const int u0 = pb[p], u1 = pb[p + 1], off = ub[u0], mc = ub[u1] - off;
            for (int u = u0; u < u1; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));
            reset_rows();
            at_rows(off);
            moe(mtp_, mc);
            CUDA_CHECK(cudaEventRecord(evp_[u0], st_));
            for (int u = u0; u < u1; u++) ar_unit(u, evp_[u0], true, nullptr);
        }
    }
    reset_rows();
    for (int u = 0; u < nu; u++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[u], 0));  // join
    ypend_ = false;
    if (pfm_) {  // several prompts: the MTP drafts of the prompt ends; their chain rows stay in mhR_ (prefill_multi)
        if (nend > 0) {
            ends_R(st_, 1);
            R_ = mhR_;
            hc_read(mtp_mixer_, nend, false);
            R_ = Rb;
            head(nend, motok_, true);
        }
        x_ = xb;
        xh_ = xhb;
        return;
    }
    last_row_R(st_, 1);
    k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);  // the draft chain continues from the last row
    x_ = xb + (size_t)(n - 1) * H;
    xh_ = xhb + (size_t)(n - 1) * H;
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mtp_mixer_, 1, false);
    R_ = Rb;
    head(1, motok_, true);
    x_ = xb;
    xh_ = xhb;
}

void CardCore::trunk_batch(int n, unsigned selmask) {
    lend_audit();
    // staged prefill transfers: the QSA exchanges of this batch address their receive slots on the host (the counters
    // start even, so exchange k of the batch uses slot k & 1, also in a replayed graph)
    struct Stage {
        CardCore* w;
        explicit Stage(CardCore* x) : w(x) {
            if (!w->xout_) return;
            k_xpar_align<<<1, 1, 0, w->st_>>>(w->xseq_, w->xqseq_);
            if (w->xouti_) k_xpar_align<<<1, 1, 0, w->st_>>>(w->xiseq_, w->xiseq_);
            w->xstage_ = true;
            w->xq_k_ = w->xc_k_ = w->xi_k_ = 0;
            w->xce_rec_[0] = w->xce_rec_[1] = false;
        }
        ~Stage() { w->xstage_ = false; }
    } stage(this);
    if (pfm_ || hcsp_ok(n)) {  // (several prompts: always this path, pf_multi_ok checked its conditions)
        static bool said = false;
        if (!said && p_.rank == 0) { said = true; fprintf(stderr, "[fastcore] prefill: sequence-parallel HC\n"); }
        trunk_batch_sp(n, selmask);
        return;
    }
    const bool ll = options().low_latency_exchange;
    const bool ov = options().overlap_exchange;  // SPEEDY_FC_AROV=0: same stream
    ll_idx_ = 0;
    pfs_use_ = false;  // staged cold groups only in the overlapped multi-chunk path below (it issues the copies)
    k_step_bump<<<1, 1, 0, st_>>>(stepc_);
    float* const Rb = R_;
    bf16* const plerb = pler_;
    int* const posd0 = posd_;
    const int nch = (n + PFM - 1) / PFM;
    if (p_.first()) {  // (later pipeline stages: the previous stage's rows, pp_in_rows before the graph or chunks below)
        k_embed<<<n, 256, 0, st_>>>(embed_, toks_, Rb);
    } else if (pp_hov_) {
        // overlapped hop: chunk c's rows land on the copy stream while earlier chunks of the first layer compute
        CUDA_CHECK(cudaEventRecord(hev_fork_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(hopst_, hev_fork_, 0));
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            hop_in(Rb + (size_t)off * RW, pp_hin_ + (size_t)off * pp_rowb(), mc, hopst_);
            CUDA_CHECK(cudaEventRecord(hev_in_[c], hopst_));
        }
    }
    if (pf1r_ok(n)) {  // one card, one stage: no collectives to overlap
        trunk_batch_1r(n, selmask);
        return;
    }
    if (ov && nch > 1) {
        // all-reduces + residual updates (R_c += inj_c * y_c) on cst_, chunk by chunk: the mixer of chunk c + 1 does not
        // need chunk c's sum (KV / DeltaNet state are written before the AR), the MoE half waits for all chunks, the
        // next layer's chunk c only for MoE piece c. Rows of part_ / y_ / inj_ are per chunk (batch-sized buffers).
        float* const partb = part_;
        float* const yb = y_;
        float* const injb = inj_;
        CUDA_CHECK(cudaEventRecord(evm_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(cst_, evm_, 0));  // fork (graph capture: cst_ joins here)
        // fast = the all-reduce is on the critical path (the last mixer chunk before the MoE half, the first MoE piece
        // before the next layer): 64 blocks instead of the few overlapped ones
        const int fastn = options().urgent_exchanges;
        auto ar_chunk = [&](int c, cudaEvent_t after, bool fast = false) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            CUDA_CHECK(cudaStreamWaitEvent(cst_, after, 0));
            const bool fused = options().exchange_updates_residual;  // residual update in the AR tail
            const int ovb = options().exchange_blocks_chunk;  // fused tail: 8 (sweep 4 / 8 / 12 / 16)
            if (p_.ngpu == 1) {  // 1-rank pipeline stage: the update straight from the partial (k_hc_write clears it)
                k_hc_write<<<mc, 512, 0, cst_>>>(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H);
            } else if (!(fused && allreduce_add_hc(Rb + (size_t)off * RW, injb + (size_t)off * HC, partb + (size_t)off * H, mc, H, comm_,
                                            p_.rank, ctr_, cst_, fast ? 64 : ovb))) {
                allreduce_add(yb + (size_t)off * H, partb + (size_t)off * H, mc, H, comm_, p_.rank, ctr_, cst_, nullptr, 0.f,
                              nullptr, -1, !fast);
                k_hc_write<<<mc, 512, 0, cst_>>>(Rb + (size_t)off * RW, injb + (size_t)off * HC, yb + (size_t)off * H);
            }
            CUDA_CHECK(cudaEventRecord(evd_[c], cst_));
        };
        // cold expert groups of layer li + 2 by copy engine while layers li + 1 / li + 2 compute (prefill staging ring)
        pfs_use_ = pfs_now_ && pf_;  // decided per batch in prefill_batch (graph key)
        if (pfs_use_) {
            CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));  // fork (graph capture: joined by the MoE waits)
            pfs_copy(p_.l0);
            if (p_.l0 + 1 < p_.l1) pfs_copy(p_.l0 + 1);
        }
        for (int li = p_.l0; li < p_.l1; li++) {
            Layer& L = L_[li];
            for (int c = 0; c < nch; c++) {
                const int off = c * PFM, mc = std::min(PFM, n - off);
                if (li > p_.l0) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // MoE piece c of the previous layer
                else if (pp_hov_ && !p_.first()) CUDA_CHECK(cudaStreamWaitEvent(st_, hev_in_[c], 0));  // its input rows
                posd_ = cposd_ + 2 * c;
                curpos_ = posd_;
                sel_on_ = (selmask >> c) & 1;
                R_ = Rb + (size_t)off * RW;
                pler_ = plerb + (size_t)off * H;
                inj_ = injb + (size_t)off * HC;
                part_ = partb + (size_t)off * H;
                ypend_ = false;
                if (li == PLE_LAYER) ple(L, mc);
                hc_read(L.hca, mc, true);
                if (dfl_ || cpt_cap_) dfl_tap(li, mc, off, n);  // 
                if (L.full) qsa(L, mc);
                else gdn(L, li, 0, mc);
                CUDA_CHECK(cudaEventRecord(evp_[c], st_));
                ar_chunk(c, evp_[c], fastn > 0 && c == nch - 1);
            }
            R_ = Rb;
            pler_ = plerb;
            inj_ = injb;
            part_ = partb;
            posd_ = posd0;
            curpos_ = posd_;
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
            hc_read(L.hcm, n, true);
            if (pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
            moe(L, n);
            if (pfs_use_ && li + 2 < p_.l1) {  // ring half li & 1 is free again: layer li + 2 goes there
                CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
                CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
                pfs_copy(li + 2);
            }
            CUDA_CHECK(cudaEventRecord(evm_, st_));
            for (int c = 0; c < nch; c++) ar_chunk(c, evm_, c < fastn);
        }
        if (!p_.last()) {  // pipeline stage before the last: Rb holds the rows for the next stage
            if (pp_hov_) {  // overlapped hop: chunk c leaves once its last all-reduce + update is done
                for (int c = 0; c < nch; c++) {
                    const int off = c * PFM, mc = std::min(PFM, n - off);
                    CUDA_CHECK(cudaStreamWaitEvent(hopst_, evd_[c], 0));
                    hop_out(Rb + (size_t)off * RW, (size_t)off, mc, hopst_);
                }
                CUDA_CHECK(cudaEventRecord(hev_join_, hopst_));
                CUDA_CHECK(cudaStreamWaitEvent(st_, hev_join_, 0));
            }
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
            ypend_ = false;
            return;
        }
        if (!mtpb_) {
            for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
            ypend_ = false;
            R_ = Rb + (size_t)(n - 1) * RW;
            hc_read(mixer_, 1, false);
            R_ = Rb;
            if (sampling_) head_sample(1, otok_);
            else head(1, otok_);
            return;
        }
        // trunk head of the last row first (its token is the last row's MTP input when this is the prompt's last batch),
        // then the MTP block as a 49th layer in the same pipeline, its residual in place of the trunk rows it consumed
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
        ypend_ = false;
        R_ = Rb + (size_t)(n - 1) * RW;
        hc_read(mixer_, 1, false);
        R_ = Rb;
        if (sampling_) head_sample(1, otok_);
        else head(1, otok_);
        if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            float* const Rc = Rb + (size_t)off * RW;
            k_mtp_prep<<<dim3(mc, HC + 1), 256, 0, st_>>>(embed_, mtok_ + off, Rc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
            rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, mc, st_);
            rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, mc * HC, st_);
            k_mtp_comb<<<mc, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rc);  // MTP residual rows in place
            R_ = Rc;
            inj_ = injb + (size_t)off * HC;
            part_ = partb + (size_t)off * H;
            ypend_ = false;
            hc_read(mtp_.hca, mc, true);
            qsa(mtp_, mc);
            CUDA_CHECK(cudaEventRecord(evp_[c], st_));
            ar_chunk(c, evp_[c], fastn > 0 && c == nch - 1);
        }
        R_ = Rb;
        inj_ = injb;
        part_ = partb;
        posd_ = posd0;
        curpos_ = posd_;
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));
        hc_read(mtp_.hcm, n, true);
        moe(mtp_, n);
        CUDA_CHECK(cudaEventRecord(evm_, st_));
        for (int c = 0; c < nch; c++) ar_chunk(c, evm_, false);
        for (int c = 0; c < nch; c++) CUDA_CHECK(cudaStreamWaitEvent(st_, evd_[c], 0));  // join
        ypend_ = false;
        k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);  // the draft chain continues from the last row
        R_ = Rb + (size_t)(n - 1) * RW;
        hc_read(mtp_mixer_, 1, false);
        R_ = Rb;
        head(1, motok_, true);
        return;
    }
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            posd_ = cposd_ + 2 * c;
            curpos_ = posd_;
            sel_on_ = (selmask >> c) & 1;
            R_ = Rb + (size_t)off * RW;
            pler_ = plerb + (size_t)off * H;
            if (li == PLE_LAYER) ple(L, mc);
            hc_read(L.hca, mc, true);
            if (dfl_ || cpt_cap_) dfl_tap(li, mc, off, n);  // 
            if (L.full) qsa(L, mc);
            else gdn(L, li, 0, mc);
            hc_write(mc);
            flush_y(mc);
        }
        R_ = Rb;
        pler_ = plerb;
        posd_ = posd0;
        curpos_ = posd_;
        hc_read(L.hcm, n, true);
        moe(L, n);
        if (p_.ngpu == 1) {  // 1-rank pipeline stage: no all-reduce, the update reads the partial (roles swapped back below)
            std::swap(y_, part_);
        } else {
            for (int off = 0; off < n; off += PFM) {
                const int mc = std::min(PFM, n - off);
                allreduce_add(y_ + (size_t)off * H, part_ + (size_t)off * H, mc, H, comm_, p_.rank, ctr_, st_, nullptr, 0.f, nullptr,
                              ll && mc <= kMaxBatchRows ? ll_idx_++ : -1);
            }
        }
        ypend_ = true;
        flush_y(n);
        if (p_.ngpu == 1) std::swap(y_, part_);
    }
    if (!p_.last()) return;  // pipeline stage before the last: Rb holds the rows for the next stage
    R_ = Rb + (size_t)(n - 1) * RW;  // only the last row needs the head
    hc_read(mixer_, 1, false);
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
}

// one-rank, single-stage prefill trunk (one card holding every layer). The overlapped path above exists to
// hide all-reduces under compute; with one rank it costs a k_hc_write per chunk and sum (656 launches per 4096-row
// batch, ~63 ms of a 514 ms pass on Qwen4-35B), 2 memsets per HC read and HC reads of 512 rows (hcd 91 us vs 328 us
// for 8x the rows). Here: each layer's mixer-side HC read once over the batch (its x / xh rows feed the mixer chunks
// at their offsets), the pending update (R_i += inj_i * y of the mixer or the MoE) applied inside the next HC down
// (k_hcd_pf1<true>), hu / ss cleared by k_hc_mid_pf1. Same per-row arithmetic in the same order: bit-identical to
// the overlapped path. Default on in the Qwen4-35B build (QFN: SPEEDY_FC_PF1R=1 to opt in; its pipeline stages run the
// old path). SPEEDY_FC_PF1R=0: off
const char* CardCore::pf1r_env_off() {
    if (options().one_card_batch == 0) return "SPEEDY_FC_PF1R=0";
    if (options().deterministic) return "SPEEDY_FC_DETERMINISTIC";  // (detpart_)
    return nullptr;
}

bool CardCore::pf1r_ok(int n) const {
    const bool on = options().one_card_batch != 0;
    // 1-rank pipeline stages too (SPEEDY_FC_PP_1R=0: their old overlapped path); their hop runs outside the graph
    const bool stage_on = options().one_card_batch_in_stages != 0;
    if (p_.pp() ? !stage_on : (!p_.first() || !p_.last())) return false;
    if (!on || p_.ngpu != 1 || pfm_ || detpart_ || n <= MAXM)
        return false;
    for (const Layer& L : L_) if (L.here && (!L.hca.uq || !L.hcm.uq)) return false;
    return true;
}

void CardCore::hc_read_pf1(const HcW& w, int m, bool upd) {
    if (upd) k_hcd_pf1<true><<<dim3(HC * 2, (m + 31) / 32), 32 * (HCD_ROWS / 16), 0, st_>>>(w.fd.q, w.fd.s, R_, part_, inj_, hu_, m, hss_);
    else k_hcd_pf1<false><<<dim3(HC * 2, (m + 31) / 32), 32 * (HCD_ROWS / 16), 0, st_>>>(w.fd.q, w.fd.s, R_, part_, inj_, hu_, m, hss_);
    k_hc_mid_pf1<<<m, 352, 0, st_>>>(hu_, hss_, hh_pf_, rinv_pf_, inj_);
    constexpr int sm3 = hcu3_smem<2, 2>();
    static_assert(sm3 <= 48 * 1024, "k_hcu_pf3: static launch without the dynamic shared-memory opt-in");
    k_hcu_pf3<2, 2, 2, true><<<dim3(HCU_TILES / 8, std::max(1, std::min(2, (m + 15) / 16))), 256, sm3, st_>>>(
        w.uq, w.us, hh_pf_, rinv_pf_, R_, w.norm, x_, xh_, m);
}

void CardCore::trunk_batch_1r(int n, unsigned selmask) {
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "[fastcore] prefill: one-rank trunk (fused residual updates, whole-batch HC reads)\n"); }
    float* const Rb = R_;
    bf16* const plerb = pler_;
    float* const injb = inj_;
    float* const partb = part_;
    bf16* const xb = x_;
    __half* const xhb = xh_;
    int* const posd0 = posd_;
    const int nch = (n + PFM - 1) / PFM;
    ypend_ = false;
    // hu / ss start at zero (k_hc_mid_pf1 keeps them zero afterwards; other paths use them in between)
    CUDA_CHECK(cudaMemsetAsync(hu_, 0, (size_t)n * HC * HCD_ROWS * 4, st_));
    CUDA_CHECK(cudaMemsetAsync(hss_, 0, (size_t)n * HC * 4, st_));
    auto chunk = [&](int c) {  // per-chunk state of the mixer (positions, selection mask, row offsets)
        const int off = c * PFM;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        R_ = Rb + (size_t)off * RW;
        pler_ = plerb + (size_t)off * H;
        x_ = xb + (size_t)off * H;
        xh_ = xhb + (size_t)off * H;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
    };
    auto whole = [&]() {
        R_ = Rb; pler_ = plerb; x_ = xb; xh_ = xhb; inj_ = injb; part_ = partb; posd_ = posd0; curpos_ = posd_;
    };
    // host-backed (cold) expert groups of layer li + 2 staged by the copy engine while li + 1 / li + 2 compute (as the
    // overlapped path)
    pfs_use_ = pfs_now_ && pf_;
    if (pfs_use_) {
        CUDA_CHECK(cudaEventRecord(pfs_used_[0], st_));
        CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[0], 0));
        pfs_copy(p_.l0);
        if (p_.l0 + 1 < p_.l1) pfs_copy(p_.l0 + 1);
    }
    bool pend = false;  // part / inj hold an update not yet in R (the previous MoE)
    for (int li = p_.l0; li < p_.l1; li++) {
        Layer& L = L_[li];
        cp_wait(li);  // [q4cp] the previous batch's state / K / V of this layer (the other card)
        if (li == PLE_LAYER) {  // the PLE gate reads and writes R: the update first
            if (pend) k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
            pend = false;
            for (int c = 0; c < nch; c++) {
                chunk(c);
                ple(L, std::min(PFM, n - c * PFM));
            }
            whole();
        }
        hc_read_pf1(L.hca, n, pend);
        if (dfl_ || cpt_cap_) dfl_tap(li, n, 0, n);  // (x_ = the whole batch here)
        for (int c = 0; c < nch; c++) {
            chunk(c);
            const int mc = std::min(PFM, n - c * PFM);
            if (L.full) qsa(L, mc);
            else gdn(L, li, 0, mc);
        }
        whole();
        cp_snap(li);  // this layer's state at the batch end (checkpoint batches only), before the push
        cp_push(li);  // [q4cp] this layer's state / K / V -> the other card
        hc_read_pf1(L.hcm, n, true);  // + the mixer's update
        if (pfs_use_) CUDA_CHECK(cudaStreamWaitEvent(st_, pfs_cp_[li & 1], 0));
        moe(L, n);
        if (pfs_use_ && li + 2 < p_.l1) {  // ring half li & 1 is free again: layer li + 2 goes there
            CUDA_CHECK(cudaEventRecord(pfs_used_[li & 1], st_));
            CUDA_CHECK(cudaStreamWaitEvent(dst_, pfs_used_[li & 1], 0));
            pfs_copy(li + 2);
        }
        pend = true;
    }
    if (pend) k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
    ypend_ = false;
    if (!mtpb_) cp_snap(LAYERS);  // no MTP block in this batch: its key tail as it is
    if (!p_.last()) return;  // pipeline stage before the last: Rb holds the rows for the next stage (pp_out_rows)
    R_ = Rb + (size_t)(n - 1) * RW;  // trunk head of the last row (as the overlapped path)
    hc_read(mixer_, 1, false);
    R_ = Rb;
    if (sampling_) head_sample(1, otok_);
    else head(1, otok_);
    if (!mtpb_) return;
    // the MTP block as a 41st layer, as in the overlapped path (serial updates instead of the comm stream).
    // as the sequence-parallel path (): a batch that feeds no draft writes only the MTP K/V
    // + indexer keys (SPEEDY_FC_MTPB_KV=0: the whole layer); the prompt's last batch does that for every row but the last
    // and runs the whole layer for the last row alone (mtp_core; SPEEDY_FC_MTP_1ROW=0: the whole layer for every row)
    if (mtpb_last_) k_set_last_tok<<<1, 1, 0, st_>>>(mtok_, n, otok_);
    const bool kvo_on = options().mtp_fill_kv_only;
    const bool one_on = options().mtp_fill_last_row;
    const bool one = kvo_on && one_on && mtpb_last_;
    const bool kvo = kvo_on && (!mtpb_last_ || one);
    const int nk = one ? n - 1 : n;
    cp_wait(LAYERS);  // [q4cp] the MTP layer's K / V of the previous batch
    for (int c = 0; c < nch; c++) {
        const int off = c * PFM, mc = std::min(PFM, nk - off);
        if (mc <= 0) continue;
        posd_ = cposd_ + 2 * c;
        curpos_ = posd_;
        sel_on_ = (selmask >> c) & 1;
        float* const Rc = Rb + (size_t)off * RW;
        k_mtp_prep<<<dim3(mc, HC + 1), 256, 0, st_>>>(embed_, mtok_ + off, Rc, mtp_pre_e_, mtp_pre_h_, mtp_en_, mtp_hn_);
        rows8(mtp_fce_, mtp_en_, H, mtp_fe_, H, mc, st_);
        rows8(mtp_fch_, mtp_hn_, H, mtp_fh_, H, mc * HC, st_);
        k_mtp_comb<<<mc, 512, 0, st_>>>(mtp_fe_, mtp_fh_, Rc);
        R_ = Rc;
        inj_ = injb + (size_t)off * HC;
        part_ = partb + (size_t)off * H;
        ypend_ = false;
        hc_read(mtp_.hca, mc, true);
        if (kvo) { qsa_kv(mtp_, mc); continue; }
        qsa(mtp_, mc);
        k_hc_write<<<mc, 512, 0, st_>>>(Rc, inj_, part_);
    }
    whole();
    if (!one) cp_snap(LAYERS);  // (before the push: the peer's next one overwrites the key tail)
    cp_push(LAYERS);  // [q4cp]
    if (one) {  // the last row: the whole MTP layer for it alone (its trunk residual row is untouched above)
        ypend_ = false;
        const int cl = (n - 1) / PFM, coff = cl * PFM;
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        k_setpos<<<1, 1, 0, st_>>>(mpos0, cposd_ + 2 * cl, n - 1 - coff);
        posd_ = cposd_ + 2 * cl;
        sel_on_ = (selmask >> cl) & 1;
        Rsave_ = Rb + (size_t)(n - 1) * RW;
        mtp_core(1, false, mtok_ + n - 1, motok_, nullptr);
        mposd_ = mpos0;
        Rsave_ = rs0;
        whole();
        ypend_ = false;
        cp_snap(LAYERS);  // the prompt's last batch: nobody pushes into it afterwards
        return;
    }
    if (kvo) {
        CUDA_CHECK(cudaMemsetAsync(motok_, 0xff, sizeof(int), st_));  // no draft from this batch
        ypend_ = false;
        return;
    }
    hc_read(mtp_.hcm, n, true);
    moe(mtp_, n);
    k_hc_write<<<n, 512, 0, st_>>>(Rb, injb, partb);
    ypend_ = false;
    k_copy_row<<<RW / 512, 512, 0, st_>>>(Rmin_, Rb, nullptr, n - 1);
    R_ = Rb + (size_t)(n - 1) * RW;
    hc_read(mtp_mixer_, 1, false);
    R_ = Rb;
    head(1, motok_, true);
}

// ---- [q4cp] context-parallel prefill: two one-card workers, batches alternating between the cards
struct CpEnt {
    const char* src;
    char* dst;
    long long unit;  // kind 0: bytes of the whole buffer; 1: bytes per position row; 2: bytes per complete IDX_R block
    int kind;
    long long cap;   // bytes of the source and the destination buffer (the push never goes past it)
};
// the layer's state after this batch -> the peer's same buffers (P2P stores), then the peer's flag = mine (dv[1])
__global__ void __launch_bounds__(512) k_cp_push(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                 const int* __restrict__ rb, unsigned* __restrict__ ctr, unsigned* peer_flag,
                                                 unsigned* __restrict__ clip) {
    const int mine = dv[1];
    if (mine <= 0) return;  // (the prompt's last batch: nobody waits)
    const long long p0 = (long long)dv[2] + rb[0], n = dv[3];
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) {  // (a layout that does not hold these rows: counted, the host refuses the batch)
            if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(clip, 1u);  // (review H2: its own counter)
            len = off < e[k].cap ? e[k].cap - off : 0;
        }
        const char* sp = e[k].src + off;
        char* dp = e[k].dst + off;
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcg(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcg(s1 + i);
        }
    }
    __threadfence_system();  // (every thread's stores ordered before the block's arrival; review L)
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            __threadfence_system();
            fc_st_release_sys(peer_flag, (unsigned)mine);
        }
    }
}
// the layer's committed state -> this worker's state copy, when the batch asked for it (dv[5])
__global__ void __launch_bounds__(512) k_cp_snap(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv) {
    if (!dv[5]) return;
    for (int k = 0; k < ne; k++) {
        const uint4* s4 = reinterpret_cast<const uint4*>(e[k].src);
        uint4* d4 = reinterpret_cast<uint4*>(e[k].dst);
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < e[k].unit / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = s4[i];
    }
}
__global__ void k_cp_wait(const unsigned* flag, const int* __restrict__ dv) {
    if (threadIdx.x != 0) return;
    const unsigned want = (unsigned)dv[0];
    if (!want) return;
    // (review M4: the watchdog traps a card whose peer never pushes, instead of a silent hang)
    for (unsigned ws_ = 0; (int)(fc_ld_acquire_sys(flag) - want) < 0;) { __nanosleep(100); FC_WD_POLL(ws_, kWdCpX, -1, want, fc_ld_acquire_sys(flag)); }
    __threadfence_system();
}

// the push without peer access: the same rows as k_cp_push, into this worker's host slots (slot start = the
// first pushed byte), their (first row, rows) into hdr, then this worker's host flag = mine (the peer waits on it)
__global__ void __launch_bounds__(512) k_cp_push_host(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                      const int* __restrict__ rb, unsigned* __restrict__ ctr, unsigned* flag,
                                                      unsigned* __restrict__ clip, long long* hdr) {
    const int mine = dv[1];
    if (mine <= 0) return;
    const long long p0 = (long long)dv[2] + rb[0], n = dv[3];
    if (blockIdx.x == 0 && threadIdx.x == 0) { hdr[0] = p0; hdr[1] = n; }
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) {
            if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(clip, 1u);
            len = off < e[k].cap ? e[k].cap - off : 0;
        }
        const char* sp = e[k].src + off;
        char* dp = e[k].dst;  // (the slot)
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcg(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcg(s1 + i);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(ctr, 1u) == gridDim.x - 1) {
            *ctr = 0;
            __threadfence_system();
            fc_st_release_sys(flag, (unsigned)mine);
        }
    }
}
// after k_cp_wait (same stream): the peer's slots of this layer -> this worker's buffers, at the rows the
// peer's header names (the peer pushed its batch's rows, not this worker's)
__global__ void __launch_bounds__(512) k_cp_pull(const CpEnt* __restrict__ e, int ne, const int* __restrict__ dv,
                                                 const long long* hdr) {
    if (!dv[0]) return;  // (no wait: nothing pushed for this batch)
    const long long p0 = ((volatile const long long*)hdr)[0], n = ((volatile const long long*)hdr)[1];  // (after k_cp_wait's acquire)
    for (int k = 0; k < ne; k++) {
        long long off = 0, len = e[k].unit;
        if (e[k].kind == 1) { off = p0 * e[k].unit; len = n * e[k].unit; }
        else if (e[k].kind == 2) { const long long b0 = p0 / IDX_R, b1 = (p0 + n) / IDX_R; off = b0 * e[k].unit; len = (b1 - b0) * e[k].unit; }
        if (off + len > e[k].cap) len = off < e[k].cap ? e[k].cap - off : 0;
        const char* sp = e[k].src;  // (the slot)
        char* dp = e[k].dst + off;
        if (((off | len | (long long)(uintptr_t)sp | (long long)(uintptr_t)dp) & 15) == 0) {
            const uint4* s4 = reinterpret_cast<const uint4*>(sp);
            uint4* d4 = reinterpret_cast<uint4*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 16; i += (long long)gridDim.x * blockDim.x) d4[i] = __ldcv(s4 + i);
        } else {
            const unsigned* s1 = reinterpret_cast<const unsigned*>(sp);
            unsigned* d1 = reinterpret_cast<unsigned*>(dp);
            for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < len / 4; i += (long long)gridDim.x * blockDim.x) d1[i] = __ldcv(s1 + i);
        }
    }
}

void CardCore::cp_link(CardCore* peer) {
    CHECK(p_.ngpu == 1 && p_.first() && p_.last() && !kvs_ && peer, "fastcore: context-parallel prefill needs one-card workers without KV streaming");
    CUDA_CHECK(cudaSetDevice(dev_));
    if (peer->dev_ != dev_ && options().prompt_workers_through_host.or_(1)) {  // no peer access: staged through host memory
        int a = 0, b = 0;
        if (cudaDeviceCanAccessPeer(&a, dev_, peer->dev_) != cudaSuccess || cudaDeviceCanAccessPeer(&b, peer->dev_, dev_) != cudaSuccess) {
            (void)cudaGetLastError();
            a = b = 0;
        }
        cph_ = !(a && b) || !options().peer_access;
    }
    if (peer->dev_ != dev_ && !cph_) {
        const cudaError_t e = cudaDeviceEnablePeerAccess(peer->dev_, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        else CUDA_CHECK(e);
    }
    cp_peer_ = peer;
    if (!cpflag_) {
        cpflag_ = (unsigned*)dalloc((LAYERS + 1) * 4);
        cpctr_ = (unsigned*)dalloc((LAYERS + 2) * 4);  // [LAYERS + 1]: pushes clipped at a buffer end
        CUDA_CHECK(cudaMemset(cpflag_, 0, (LAYERS + 1) * 4));
        CUDA_CHECK(cudaMemset(cpctr_, 0, (LAYERS + 2) * 4));
        cpdv_ = (int*)dalloc(8 * 4);
        CUDA_CHECK(cudaMemset(cpdv_, 0, 8 * 4));
        CUDA_CHECK(cudaHostAlloc((void**)&cpdh_, 8 * 4, cudaHostAllocDefault));
        memset(cpdh_, 0, 8 * 4);
        mkstream(&cpst_, cudaStreamNonBlocking, 0);
        fc_wd_stream(wdid_, dev_, (void*)cpst_);  // (stream states in a crash / stall report)
        CUDA_CHECK(cudaEventCreateWithFlags(&cpev_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&cpjn_, cudaEventDisableTiming));
    }
    if (cph_ && !cph_stage_) cp_host_stage();  // 
}

void CardCore::cp_begin(long long ctx_end) {
    CHECK(cp_peer_, "fastcore: cp_begin without cp_link");
    CUDA_CHECK(cudaSetDevice(dev_));
    std::vector<CpEnt> t;
    cp_table(t, cpoff_);
    if (cph_) {  // push into this worker's host slots; the pull table reads the peer's slots into own buffers
        CHECK(cph_slot_.size() == t.size() + 1 && cp_peer_->cph_slot_.size() == t.size() + 1 && cp_peer_->cph_stage_,
              "fastcore: context-parallel host staging does not match the table");
        std::vector<CpEnt> pull(t.size());
        for (size_t k = 0; k < t.size(); k++) {
            pull[k] = t[k];
            pull[k].src = cp_peer_->cph_stage_ + cp_peer_->cph_slot_[k];
            pull[k].dst = const_cast<char*>(t[k].src);
            t[k].dst = cph_stage_ + cph_slot_[k];
        }
        if (!cptab_pull_) CUDA_CHECK(cudaMalloc(&cptab_pull_, pull.size() * sizeof(CpEnt)));
        CUDA_CHECK(cudaStreamSynchronize(cpst_));
        CUDA_CHECK(cudaMemcpyAsync(cptab_pull_, pull.data(), pull.size() * sizeof(CpEnt), cudaMemcpyHostToDevice, st_));
        memset(cph_flag_, 0, (LAYERS + 1) * 4);
        CUDA_CHECK(cudaStreamSynchronize(st_));
    }
    for (const CpEnt& x : t) CHECK(x.src && x.dst, "fastcore: context-parallel table: a null buffer");
    // (review H1: one allocation for the worker's life: captured graphs hold its address; a later table must have the
    // same size, i.e. the same layers / buffers)
    if (!cptab_) { CUDA_CHECK(cudaMalloc(&cptab_, t.size() * sizeof(CpEnt))); cptab_n_ = t.size(); }
    CHECK(t.size() == cptab_n_, "fastcore: context-parallel table changed size (%zu vs %zu)", t.size(), cptab_n_);
    // (pf2c review L5: on this worker's streams, not the legacy stream / a device-wide sync: a TP rank's decode step queued
    // on the same card is not waited for)
    CUDA_CHECK(cudaStreamSynchronize(cpst_));
    if (ckst_) CUDA_CHECK(cudaStreamSynchronize(ckst_));
    CUDA_CHECK(cudaMemcpyAsync(cptab_, t.data(), t.size() * sizeof(CpEnt), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemsetAsync(cpflag_, 0, (LAYERS + 1) * 4, st_));
    CUDA_CHECK(cudaMemsetAsync(cpctr_, 0, (LAYERS + 2) * 4, st_));
    // the KV rows of the whole prompt belong to the KV from now on (the peer writes rows this card has not reached)
    set_kv_top((int)((ctx_end + p_.period - 1) / p_.period));
    ec_tick((int)ctx_end, 1);
    CUDA_CHECK(cudaStreamSynchronize(st_));  // (t is host memory of this call: the copy has landed before it goes)
}

// the push table: this worker's buffers -> the peer's (same slot binding on both: slot 0 of a fastcore); off: the entry
// range of each layer ([LAYERS]: the MTP layer)
void CardCore::cp_table(std::vector<CpEnt>& t, std::vector<int>& cpoff_) const {
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    t.clear();
    cpoff_.assign(LAYERS + 2, 0);
    auto full = [&](const Layer& a, const Layer& b) {
        const long long rk = (long long)(NKV * kv_hb()), rs = (long long)(NKV * 4 * kv_sf()), rows = std::min(rows_, cp_peer_->rows_);
        t.push_back({(const char*)a.kc, (char*)b.kc, rk, 1, rows * rk});
        t.push_back({(const char*)a.vc, (char*)b.vc, rk, 1, rows * rk});
        t.push_back({(const char*)a.ks, (char*)b.ks, rs, 1, rows * rs});
        t.push_back({(const char*)a.vs, (char*)b.vs, rs, 1, rows * rs});
        t.push_back({(const char*)a.ikb, (char*)b.ikb, (long long)IDX_HD * 2, 2, rows / IDX_R * IDX_HD * 2});
        t.push_back({(const char*)a.ik_tail, (char*)b.ik_tail, (long long)IDX_TAIL * IDX_HD * 4, 0, (long long)IDX_TAIL * IDX_HD * 4});
    };
    for (int li = 0; li < LAYERS; li++) {
        cpoff_[li] = (int)t.size();
        const Layer& a = L_[li];
        const Layer& b = cp_peer_->L_[li];
        if (a.full) full(a, b);
        else {
            t.push_back({(const char*)a.S, (char*)b.S, (long long)vl * DK * DV * 4, 0, (long long)vl * DK * DV * 4});
            t.push_back({(const char*)a.conv_hist, (char*)b.conv_hist, (long long)3 * ch * 4, 0, (long long)3 * ch * 4});
            t.push_back({(const char*)a.conv_pend, (char*)b.conv_pend, (long long)MAXP * ch * 4, 0, (long long)MAXP * ch * 4});
            t.push_back({(const char*)a.rec_pend, (char*)b.rec_pend, (long long)2 * MAXP * vl * DREC * 4, 0, (long long)2 * MAXP * vl * DREC * 4});
        }
        if (a.ple_hist) {
            t.push_back({(const char*)a.ple_hist, (char*)b.ple_hist, (long long)9 * RW * 4, 0, (long long)9 * RW * 4});
            t.push_back({(const char*)a.ple_pend, (char*)b.ple_pend, (long long)MAXP * RW * 4, 0, (long long)MAXP * RW * 4});
        }
    }
    cpoff_[LAYERS] = (int)t.size();
    if (has_mtp_ && mtp_.kc) full(mtp_, cp_peer_->mtp_);
    cpoff_[LAYERS + 1] = (int)t.size();
}

// the staging of this worker's pushes: one slot per table entry, as large as the entry's push of the biggest
// batch (whole buffer: kind 0; rows: kind 1; index blocks: kind 2), 256-byte aligned; pinned and mapped for both cards
void CardCore::cp_host_stage() {
    std::vector<CpEnt> t;
    std::vector<int> off;
    cp_table(t, off);
    cph_rows_ = std::max(pfbn_, pfbn_base_) + PFM;
    cph_slot_.assign(t.size() + 1, 0);
    long long o = 0;
    for (size_t k = 0; k < t.size(); k++) {
        cph_slot_[k] = o;
        long long n = t[k].unit;
        if (t[k].kind == 1) n = (long long)cph_rows_ * t[k].unit;
        else if (t[k].kind == 2) n = ((long long)cph_rows_ / IDX_R + 2) * t[k].unit;
        n = std::min(n, t[k].cap);
        o += (n + 255) / 256 * 256;
    }
    cph_slot_[t.size()] = o;
    cph_bytes_ = (size_t)std::max<long long>(o, 256);
    const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
    CUDA_CHECK(cudaHostAlloc((void**)&cph_stage_, cph_bytes_, fl));
    CUDA_CHECK(cudaHostAlloc((void**)&cph_flag_, (LAYERS + 1) * 4, fl));
    CUDA_CHECK(cudaHostAlloc((void**)&cph_hdr_, (size_t)(LAYERS + 1) * 2 * sizeof(long long), fl));
    memset(cph_flag_, 0, (LAYERS + 1) * 4);
    memset(cph_hdr_, 0, (size_t)(LAYERS + 1) * 2 * sizeof(long long));
    if (p_.rank == 0)
        fprintf(stderr, "[fastcore] GPU%d D3 without peer access: pushes through %.1f MB of pinned host staging (%zu buffers, "
                "batches up to %d rows)\n", dev_, cph_bytes_ / 1e6, t.size(), cph_rows_);
}

void CardCore::cp_gather(const std::vector<CardCore*>& tp, int n, int base) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(p_.ngpu == 1 && !kvs_, "fastcore: cp_gather on a one-card worker");
    int sdev = dev_;  // the source card of the current TP rank (peer copies without peer access)
    auto cp2 = [&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h) {
        if (!(w && h)) return;
        if (cph_ && sdev != dev_) {
            cudaMemcpy3DPeerParms q = {};
            q.srcPtr = make_cudaPitchedPtr(const_cast<void*>(s), sp, w, h);
            q.srcDevice = sdev;
            q.dstPtr = make_cudaPitchedPtr(d, dp, w, h);
            q.dstDevice = dev_;
            q.extent = make_cudaExtent(w, h, 1);
            CUDA_CHECK(cudaMemcpy3DPeerAsync(&q, st_));
        } else CUDA_CHECK(cudaMemcpy2DAsync(d, dp, s, sp, w, h, cudaMemcpyDefault, st_));
    };
    auto cp1 = [&](void* d, const void* s, size_t n) {
        if (cph_ && sdev != dev_) CUDA_CHECK(cudaMemcpyPeerAsync(d, dev_, s, sdev, n, st_));
        else CUDA_CHECK(cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, st_));
    };
    const int chc = 2 * LNK * DK + LNV * DV;
    for (const CardCore* t : tp) {
        sdev = t->dev_;
        const Plan& q = t->p_;
        const int per = q.period, own = q.own, own0 = q.own0, nper = (n + per - 1) / per;
        CHECK(!t->kvs_ && per % IDX_R == 0 && own0 % IDX_R == 0 && own % IDX_R == 0,  // (pf2c review L3: the ikb row math)
              "fastcore: cp_gather: TP layout not on index-block bounds / KV in RAM (period %d own0 %d own %d)", per, own0, own);
        const size_t rbase = (size_t)base * own;
        auto kv = [&](Layer& C, const Layer& T) {
            const size_t rk = (size_t)NKV * kv_hb(), rs = (size_t)NKV * 4 * kv_sf(), rb = (size_t)IDX_HD * 2;
            cp2(C.kc + own0 * rk, per * rk, T.kc + rbase * rk, own * rk, own * rk, nper);
            cp2(C.vc + own0 * rk, per * rk, T.vc + rbase * rk, own * rk, own * rk, nper);
            cp2((char*)C.ks + own0 * rs, per * rs, (const char*)T.ks + rbase * rs, own * rs, own * rs, nper);
            cp2((char*)C.vs + own0 * rs, per * rs, (const char*)T.vs + rbase * rs, own * rs, own * rs, nper);
            cp2((char*)C.ikb + own0 / IDX_R * rb, per / IDX_R * rb, (const char*)T.ikb + rbase / IDX_R * rb, own / IDX_R * rb, own / IDX_R * rb, nper);
            if (q.rank == 0) cp1(C.ik_tail, T.ik_tail, IDX_TAIL * IDX_HD * 4);
        };
        const int vl = q.v1 - q.v0, kl = q.k1 - q.k0, ch = 2 * kl * DK + vl * DV;
        for (int li = 0; li < LAYERS; li++) {
            Layer& C = L_[li];
            const Layer& T = t->L_[li];
            if (C.full) kv(C, T);
            else {
                cp1(C.S + (size_t)q.v0 * DK * DV, T.S, (size_t)vl * DK * DV * 4);
                cp2(C.conv_hist + q.k0 * DK, chc * 4, T.conv_hist, ch * 4, (size_t)kl * DK * 4, 3);
                cp2(C.conv_hist + LNK * DK + q.k0 * DK, chc * 4, T.conv_hist + kl * DK, ch * 4, (size_t)kl * DK * 4, 3);
                cp2(C.conv_hist + 2 * LNK * DK + q.v0 * DV, chc * 4, T.conv_hist + 2 * kl * DK, ch * 4, (size_t)vl * DV * 4, 3);
            }
            if (q.rank == 0 && C.ple_hist && T.ple_hist) cp1(C.ple_hist, T.ple_hist, (size_t)9 * RW * 4);
        }
        if (has_mtp_ && mtp_.kc && t->mtp_.kc) kv(mtp_, t->mtp_);
        if (q.rank == 0) cp1(stepc_, t->stepc_, 4);
    }
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// (diagnostics, SPEEDY_FC_CP_STALL_MS) host mode: the per-layer push flags this worker wrote (host memory, read
// without a device call) and the current batch's (want, mine, pos, rows)
void CardCore::cp_stall_dump(const char* tag) {
    if (!cph_flag_ || !cpdh_) { fprintf(stderr, "[cp-stall] %s GPU%d: no host flags (peer mode)\n", tag, dev_); return; }
    std::string s;
    unsigned prev = 0xFFFFFFFFu;
    int from = 0;
    for (int l = 0; l <= LAYERS; l++) {  // runs of equal values: "layers a-b = v"
        const unsigned v = ((volatile unsigned*)cph_flag_)[l];
        if (l > 0 && v != prev) { s += " " + std::to_string(from) + "-" + std::to_string(l - 1) + "=" + std::to_string(prev); from = l; }
        prev = v;
    }
    s += " " + std::to_string(from) + "-" + std::to_string(LAYERS) + "=" + std::to_string(prev);
    fprintf(stderr, "[cp-stall] %s GPU%d: batch want %d mine %d rows [%d, +%d); host enqueued up to wait L%d / push L%d; pushed flags per layer:%s\n", tag, dev_,
            ((volatile int*)cpdh_)[0], ((volatile int*)cpdh_)[1], ((volatile int*)cpdh_)[2], ((volatile int*)cpdh_)[3], cp_hw_.load(), cp_hp_.load(), s.c_str());
}

unsigned CardCore::cp_clipped() {
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned v = 0;
    CUDA_CHECK(cudaMemcpy(&v, cpctr_ + LAYERS + 1, 4, cudaMemcpyDeviceToHost));
    return v;
}

unsigned CardCore::cp_step() {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    unsigned v = 0;
    CUDA_CHECK(cudaMemcpy(&v, stepc_, 4, cudaMemcpyDeviceToHost));
    return v;
}

void CardCore::cp_handover(const CardCore* c, int np, int base, int from) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(c && c->p_.ngpu == 1 && !kvs_ && !c->kvs_, "fastcore: hand-over from a context-parallel worker");
    const int per = p_.period, own = p_.own, own0 = p_.own0;
    CHECK(per % IDX_R == 0 && own0 % IDX_R == 0 && own % IDX_R == 0,  // (pf2c review L3: the ikb row math)
          "fastcore: cp_handover: TP layout not on index-block bounds (period %d own0 %d own %d)", per, own0, own);
    // periods [p0, p1) cover the rows [from, np) (whole periods: the rows past np are rewritten later anyway)
    const int p0 = from / per, nper = (np + per - 1) / per - p0;
    const size_t rbase = (size_t)base * own + (size_t)p0 * own;  // the slot region's first row + the skipped periods
    // across cards without peer access a default copy fails under WDDM (invalid argument): peer copies,
    // which the driver stages through host memory
    const int sdev = c->dev_;
    const bool xdev = sdev != dev_ && (cph_ || c->cph_);
    auto cp2 = [&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h) {
        if (!(w && h)) return;
        if (xdev) {
            cudaMemcpy3DPeerParms q = {};
            q.srcPtr = make_cudaPitchedPtr(const_cast<void*>(s), sp, w, h);
            q.srcDevice = sdev;
            q.dstPtr = make_cudaPitchedPtr(d, dp, w, h);
            q.dstDevice = dev_;
            q.extent = make_cudaExtent(w, h, 1);
            CUDA_CHECK(cudaMemcpy3DPeerAsync(&q, st_));
        } else CUDA_CHECK(cudaMemcpy2DAsync(d, dp, s, sp, w, h, cudaMemcpyDefault, st_));
    };
    auto cp1 = [&](void* d, const void* s, size_t n) {
        if (xdev) CUDA_CHECK(cudaMemcpyPeerAsync(d, dev_, s, sdev, n, st_));
        else CUDA_CHECK(cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, st_));
    };
    auto kv = [&](Layer& T, const Layer& S) {
        const size_t rk = (size_t)NKV * kv_hb(), rs = (size_t)NKV * 4 * kv_sf();
        const size_t c0 = (size_t)p0 * per + own0;  // first source row
        cp2(T.kc + rbase * rk, own * rk, S.kc + c0 * rk, per * rk, own * rk, nper);
        cp2(T.vc + rbase * rk, own * rk, S.vc + c0 * rk, per * rk, own * rk, nper);
        cp2((char*)T.ks + rbase * rs, own * rs, (const char*)S.ks + c0 * rs, per * rs, own * rs, nper);
        cp2((char*)T.vs + rbase * rs, own * rs, (const char*)S.vs + c0 * rs, per * rs, own * rs, nper);
        const size_t rb = (size_t)IDX_HD * 2;
        cp2((char*)T.ikb + rbase / IDX_R * rb, own / IDX_R * rb, (const char*)S.ikb + c0 / IDX_R * rb, per / IDX_R * rb, own / IDX_R * rb, nper);
        cp1(T.ik_tail, S.ik_tail, IDX_TAIL * IDX_HD * 4);
    };
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV, chc = 2 * LNK * DK + LNV * DV;
    for (int li = 0; li < LAYERS; li++) {
        Layer& T = L_[li];
        const Layer& S = c->L_[li];
        if (!T.here) continue;
        if (T.full) kv(T, S);
        else {
            cp1(T.S, S.S + (size_t)p_.v0 * DK * DV, (size_t)vl * DK * DV * 4);
            cp2(T.conv_hist, ch * 4, S.conv_hist + p_.k0 * DK, chc * 4, (size_t)kl * DK * 4, 3);
            cp2(T.conv_hist + kl * DK, ch * 4, S.conv_hist + LNK * DK + p_.k0 * DK, chc * 4, (size_t)kl * DK * 4, 3);
            cp2(T.conv_hist + 2 * kl * DK, ch * 4, S.conv_hist + 2 * LNK * DK + p_.v0 * DV, chc * 4, (size_t)vl * DV * 4, 3);
        }
        if (T.ple_hist && S.ple_hist) cp1(T.ple_hist, S.ple_hist, (size_t)9 * RW * 4);
    }
    if (has_mtp_ && mtp_.kc && c->mtp_.kc) kv(mtp_, c->mtp_);
    cp1(stepc_, c->stepc_, 4);
    if (Rmin_ && c->Rmin_) cp1(Rmin_, c->Rmin_, (size_t)RW * 4);
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

bool CardCore::cp_snap_init() {
    if (snap_) return true;
    CHECK(cp_peer_ && p_.ngpu == 1, "fastcore: cp_snap_init on a worker without cp_link");
    CUDA_CHECK(cudaSetDevice(dev_));
    const int chc = 2 * LNK * DK + LNV * DV;
    so_s_.assign(LAYERS + 1, -1); so_c_.assign(LAYERS + 1, -1); so_p_.assign(LAYERS + 1, -1); so_i_.assign(LAYERS + 1, -1);
    struct Ent { long long off, n; const void* src; };
    std::vector<Ent> ents;
    std::vector<int> off(LAYERS + 2, 0);
    long long tot = 0;
    auto add = [&](std::vector<long long>& so, int li, const void* src, long long n) { so[li] = tot; ents.push_back({tot, n, src}); tot += (n + 255) / 256 * 256; };
    for (int li = 0; li <= LAYERS; li++) {  // (ws_state / pieces_of order and conditions)
        off[li] = (int)ents.size();
        if (li == LAYERS && !has_mtp_) continue;
        const Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (L.S) {
            add(so_s_, li, L.S, (long long)LNV * DK * DV * 4);
            add(so_c_, li, L.conv_hist, (long long)3 * chc * 4);
        }
        if (L.ple_hist) add(so_p_, li, L.ple_hist, (long long)9 * RW * 4);
        if (L.ik_tail) add(so_i_, li, L.ik_tail, (long long)IDX_TAIL * IDX_HD * 4);
    }
    off[LAYERS + 1] = (int)ents.size();
    // (review L6: through dalloc_try, so the copy counts in the worker's memory / allocation tracking)
    void* buf = dalloc_try((size_t)tot);
    if (!buf) return false;
    std::vector<CpEnt> t;
    for (const Ent& x : ents) {
        CHECK(x.src && x.n % 16 == 0, "fastcore: state copy entry");
        t.push_back({(const char*)x.src, (char*)buf + x.off, x.n, 0, x.n});
    }
    const size_t tabn = std::max<size_t>(1, t.size()) * sizeof(CpEnt);
    void* tab = dalloc_try(tabn);
    snap_ = (char*)buf;
    snap_n_ = (size_t)tot;
    if (!tab) { cp_snap_free(); return false; }
    CUDA_CHECK(cudaMemcpy(tab, t.data(), t.size() * sizeof(CpEnt), cudaMemcpyHostToDevice));
    if (!ckst_) CUDA_CHECK(cudaStreamCreateWithFlags(&ckst_, cudaStreamNonBlocking));
    snapoff_ = off;
    snaptab_ = tab;
    snaptab_n_ = tabn;
    return true;
}

void CardCore::cp_snap_free() {
    if (!snap_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    cp_ck_sync();
    auto fr = [&](void* p, size_t n) {  // (a dalloc_try buffer: out of the tracking too)
        if (!p) return;
        CUDA_CHECK(cudaFree(p));
        for (size_t i = 0; i < allocs_.size(); i++)
            if (allocs_[i].first == p) { allocs_.erase(allocs_.begin() + i); wbytes_ -= n; break; }
    };
    fr(snap_, snap_n_);
    fr(snaptab_, snaptab_n_);
    snap_ = nullptr;
    snaptab_ = nullptr;
    snap_n_ = snaptab_n_ = 0;
    if (ckst_) { CUDA_CHECK(cudaStreamDestroy(ckst_)); ckst_ = nullptr; }  // (review N3)
}

// one early-exit node per layer in every C batch graph (also in batches without a checkpoint: the copy has to come before
// each layer's push, so one kernel per batch cannot do it; review N1)
void CardCore::cp_snap(int li) {
    if (!snap_ || !cp_peer_) return;
    const int e0 = snapoff_[li], e1 = snapoff_[li + 1];
    if (e1 <= e0) return;
    k_cp_snap<<<48, 512, 0, st_>>>(reinterpret_cast<const CpEnt*>(snaptab_) + e0, e1 - e0, cpdv_);
}

size_t CardCore::cp_ck_out(const CardCore* t, char* dst, size_t cap) {
    CHECK(snap_, "fastcore: cp_ck_out without a state copy");
    CUDA_CHECK(cudaSetDevice(dev_));
    const Plan& q = t->p_;
    const int vl = q.v1 - q.v0, kl = q.k1 - q.k0, ch = 2 * kl * DK + vl * DV, chc = 2 * LNK * DK + LNV * DV;
    size_t o = 0;
    auto cp = [&](const char* src, size_t n) {
        CHECK(o + n <= cap, "fastcore: D3 checkpoint past its blob (%zu + %zu > %zu)", o, n, cap);
        CUDA_CHECK(cudaMemcpyAsync(dst + o, src, n, cudaMemcpyDeviceToHost, ckst_));
        o += n;
    };
    for (int li = 0; li <= LAYERS; li++) {  // (TP rank t's pieces_of order, pend = false)
        if (li == LAYERS && !t->has_mtp_) break;
        const Layer& T = li < LAYERS ? t->L_[li] : t->mtp_;
        if (T.S) {
            CHECK(so_s_[li] >= 0, "fastcore: D3 checkpoint: layer %d has no DeltaNet state copy", li);
            cp(snap_ + so_s_[li] + (size_t)q.v0 * DK * DV * 4, (size_t)vl * DK * DV * 4);
            CHECK(o + (size_t)3 * ch * 4 <= cap, "fastcore: D3 checkpoint past its blob");
            const char* c = snap_ + so_c_[li];
            auto c2 = [&](size_t doff, size_t soff, size_t w) {
                CUDA_CHECK(cudaMemcpy2DAsync(dst + o + doff, (size_t)ch * 4, c + soff, (size_t)chc * 4, w, 3, cudaMemcpyDeviceToHost, ckst_));
            };
            c2(0, (size_t)q.k0 * DK * 4, (size_t)kl * DK * 4);
            c2((size_t)kl * DK * 4, (size_t)(LNK * DK + q.k0 * DK) * 4, (size_t)kl * DK * 4);
            c2((size_t)2 * kl * DK * 4, (size_t)(2 * LNK * DK + q.v0 * DV) * 4, (size_t)vl * DV * 4);
            o += (size_t)3 * ch * 4;
        }
        if (T.ple_hist) {
            CHECK(so_p_[li] >= 0, "fastcore: D3 checkpoint: layer %d has no PLE history copy", li);
            cp(snap_ + so_p_[li], (size_t)9 * RW * 4);
        }
        if (T.ik_tail) {
            CHECK(so_i_[li] >= 0, "fastcore: D3 checkpoint: layer %d has no key tail copy", li);
            cp(snap_ + so_i_[li], (size_t)IDX_TAIL * IDX_HD * 4);
        }
    }
    return o;
}

void CardCore::cp_ck_sync() {
    if (!ckst_) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(ckst_));
}

void CardCore::cp_next(int want, int mine, int pos, int n, unsigned step, bool snap) {
    CHECK(cp_peer_ && (long long)pos + n <= std::min(rows_, cp_peer_->rows_),
          "fastcore: context-parallel batch [%d, %d) past the KV rows (%d / %d)", pos, pos + n, rows_, cp_peer_ ? cp_peer_->rows_ : 0);
    CHECK(!cph_ || n <= cph_rows_, "fastcore: context-parallel batch of %d rows past the host staging (%d)", n, cph_rows_);  // 
    cpdh_[0] = want; cpdh_[1] = mine; cpdh_[2] = pos; cpdh_[3] = n;
    cpdh_[4] = (int)step;
    if (snap) {
        CHECK(snap_, "fastcore: a context-parallel checkpoint batch without a state copy");
        cp_ck_sync();  // (the previous checkpoint's copies out of the state copy first)
    }
    cpdh_[5] = snap ? 1 : 0;
    cp_set_ = true;
}

// (see cp_wait) WDDM: work enqueued by this thread may still sit in the user-mode command buffer: submit it
// first (cudaStreamQuery flushes), else the peer waits for a push that was never sent. Bounded by the collective budget
void CardCore::cp_pace_wait(int li, unsigned want) {
    volatile const unsigned* f = cp_peer_->cph_flag_ + li;
    if ((int)(*f - want) >= 0) return;
    (void)cudaStreamQuery(cpst_);
    (void)cudaStreamQuery(st_);
    if (dst_) (void)cudaStreamQuery(dst_);
    const auto t0 = std::chrono::steady_clock::now();
    const int budget = std::max(1000, fc_wd_budget_ms() > 0 ? fc_wd_budget_ms() : 20000);
    for (int i = 0; (int)(*f - want) < 0; i++) {
        std::this_thread::yield();
        if ((i & 1023) == 1023 && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > budget)
            CHECK(false, "fastcore: D3 host-paced wait: the peer's push of layer %d (want %u, seen %u) did not arrive in %d ms", li, want, *f, budget);
    }
}

void CardCore::cp_wait(int li) {
    if (!cp_peer_) return;
    cp_hw_.store(li, std::memory_order_relaxed);
    if (cph_) {  // the peer's host flag, then its slots of this layer into own buffers
        // host-paced: nothing of this layer is enqueued before the peer's push of it has landed (the host
        // reads the flag), so no queue of this card ever holds a wait on the other card (k_cp_wait stays as the check)
        const int want = cpdh_[0];
        if (want > 0 && g_cp_pace.load(std::memory_order_relaxed)) cp_pace_wait(li, (unsigned)want);
        k_cp_wait<<<1, 32, 0, st_>>>(cp_peer_->cph_flag_ + li, cpdv_);
        const int e0 = cpoff_[li], e1 = cpoff_[li + 1];
        if (e1 <= e0) return;
        const int nb = options().prompt_worker_blocks;
        k_cp_pull<<<nb, 512, 0, st_>>>(reinterpret_cast<const CpEnt*>(cptab_pull_) + e0, e1 - e0, cpdv_, cp_peer_->cph_hdr_ + 2 * li);
        return;
    }
    k_cp_wait<<<1, 32, 0, st_>>>(cpflag_ + li, cpdv_);
}

void CardCore::cp_push(int li) {
    if (!cp_peer_) return;
    cp_hp_.store(li, std::memory_order_relaxed);
    const int e0 = cpoff_[li], e1 = cpoff_[li + 1];
    if (e1 <= e0) return;
    const int nb = options().prompt_worker_blocks;
    CUDA_CHECK(cudaEventRecord(cpev_, st_));
    CUDA_CHECK(cudaStreamWaitEvent(cpst_, cpev_, 0));
    if (cph_)  // into own host slots, own host flag
        k_cp_push_host<<<nb, 512, 0, cpst_>>>(reinterpret_cast<const CpEnt*>(cptab_) + e0, e1 - e0, cpdv_, rbcur_, cpctr_ + li, cph_flag_ + li, cpctr_ + LAYERS + 1, cph_hdr_ + 2 * li);
    else
        k_cp_push<<<nb, 512, 0, cpst_>>>(reinterpret_cast<const CpEnt*>(cptab_) + e0, e1 - e0, cpdv_, rbcur_, cpctr_ + li, cp_peer_->cpflag_ + li, cpctr_ + LAYERS + 1);
}

// y (the all-reduced mixer / MoE sums before the residual update) is an accumulator: allreduce_add adds into it and its
// consumer (k_hc_write, the fused HC read) clears the rows it used, so it must be zero wherever a collective adds into
// it. Rows past pfbn_base_ are expert cache slots between big batches (bt_regs_), i.e. arbitrary bytes when a big batch
// takes them: those rows of y are cleared at the start of every big batch (inside its graph). Without this, a chunk whose
// all-reduce takes the generic path (allreduce_add into y + k_hc_write: a last chunk of < 3 x ngpu rows, or SPEEDY_FC_AROV=0)
// added the sums to expert weights: NaN / garbage residual rows from that layer on (a server garble seen in testing: batches end at
// the checkpoints, e.g. [20986, 24576) = 3590 rows, last chunk 6 rows; fastcore never cut there).
// SPEEDY_FC_LEND_CHECK=1 (debug, once per card at the first prefill batch): every expert-cache slot (memory lent by the
// big-batch buffers' tails, the staging-ring extension, the K / V and indexer-key arrays' tails) against every buffer
// that is written while that memory is lent: all device allocations (those with lent parts reduced to their own
// part) and the sub-buffers carved out of them. Any overlap is logged with both owners. lend_use() then checks the
// run-time writes of the shared scratch (row GEMM workspace, MoE activations, pipeline slot 1) against the slots that
// hold a group at that moment.
void CardCore::lend_audit() {
    if (!options().check_lent_memory || lend_done_) return;
    lend_done_ = true;
    struct Reg { uintptr_t a; size_t n; std::string what; };
    std::vector<Reg> regs;
    for (size_t i = 0; i < allocs_.size(); i++) {
        const uintptr_t a = (uintptr_t)allocs_[i].first;
        size_t n = allocs_[i].second;
        bool lend = false;
        for (auto& [la, own] : lend_own_) if (la == a) { n = std::min(n, own); lend = true; }
        if (n) regs.push_back({a, n, std::string(lend ? "own part of lending allocation #" : "allocation #") + std::to_string(i) +
                                         " (" + std::to_string(allocs_[i].second) + " B)"});
    }
    for (auto& [a, n, w] : lend_sub_) regs.push_back({a, n, w});
    lend_slots_.clear();
    long long nbt = 0, nkv = 0, nik = 0, nfx = 0, bad = 0;
    for (size_t i = 0; i < ec_slots_.size(); i++) {
        const EcSlot& sl = ec_slots_[i];
        if (sl.fx && !sl.live) continue;  // (its piece given back: no memory)
        (sl.bt ? nbt : sl.fx ? nfx : sl.ik ? nik : nkv)++;
        lend_slots_.push_back({(uintptr_t)sl.addr, (int)i});
        const uintptr_t a = (uintptr_t)sl.addr, b = a + GRP_BYTES;
        for (const Reg& r : regs)
            if (a < r.a + r.n && b > r.a && bad++ < 12)
                fprintf(stderr, "[lendcheck] rank %d OVERLAP: %s slot %zu [%p, +%zu) with %s [%p, +%zu)\n", p_.rank,
                        sl.bt ? "bt" : sl.ss >= 0 ? "slot-state" : sl.fx ? "freed-VRAM" : sl.ik ? "indexer-key" : "KV-tail", i, (void*)a, (size_t)GRP_BYTES, r.what.c_str(), (void*)r.a, r.n);
    }
    // the bt regions themselves must not overlap own regions (slots are 256-aligned inside them)
    for (auto& [base, len] : bt_regs_)
        for (const Reg& r : regs)
            if ((uintptr_t)base < r.a + r.n && (uintptr_t)base + len > r.a && bad++ < 24)
                fprintf(stderr, "[lendcheck] rank %d OVERLAP: bt region [%p, +%zu) with %s [%p, +%zu)\n", p_.rank, (void*)base, len,
                        r.what.c_str(), (void*)r.a, r.n);
    std::sort(lend_slots_.begin(), lend_slots_.end());
    fprintf(stderr, "[lendcheck] rank %d: %zu slots (bt %lld, KV tail %lld, indexer keys %lld, freed VRAM %lld), %zu own regions, %zu sub-buffers: %lld overlaps\n",
            p_.rank, ec_slots_.size(), nbt, nkv, nik, nfx, regs.size(), lend_sub_.size(), bad);
}

void CardCore::lend_use(const void* p, size_t bytes, const char* what) {
    if (!options().check_lent_memory || lend_slots_.empty() || !bytes) return;
    static thread_local int nrep = 0;
    const uintptr_t a = (uintptr_t)p, b = a + bytes;
    auto it = std::lower_bound(lend_slots_.begin(), lend_slots_.end(), std::make_pair(a >= GRP_BYTES ? a - GRP_BYTES + 1 : 0, -1));
    for (; it != lend_slots_.end() && it->first < b; ++it) {
        const EcSlot& sl = ec_slots_[it->second];
        if (sl.ci < 0 || (sl.bt && bt_taken_)) continue;  // empty, or taken back for this big batch
        if (it->first + GRP_BYTES > a && nrep++ < 12)
            fprintf(stderr, "[lendcheck] rank %d WRITE into a lent slot: %s [%p, +%zu) hits %s slot %d (group %d) at %p\n", p_.rank, what,
                    p, bytes, sl.bt ? "bt" : sl.ss >= 0 ? "slot-state" : sl.fx ? "freed-VRAM" : sl.ik ? "indexer-key" : "KV-tail", it->second, sl.ci, (void*)it->first);
    }
}

void CardCore::bt_clear_y(int n) {
    if (n > bt_own_) CUDA_CHECK(cudaMemsetAsync(y_ + (size_t)bt_own_ * H, 0, (size_t)(n - bt_own_) * H * 4, st_));
}

// prefill passes run with the context preference "prefer shared" (restored to the driver default when
// the call returns), so the pass's compute and comm kernels share one SM configuration while decode never sees it
// (device-wide it cost c=8 +1.7 %: the grouped decode MoE kernels live on L1). Eager prefill launches (the staging skip
// runs batches eagerly) take it at launch; prefill graphs also carry it per kernel node (graph_carve). SPEEDY_FC_PF_CACHEPREF=0: off.
// (Not on prefill() / prefill_mtp / prefill_batch_mtp eager runs; their graphs do get the node carveout: review L3.)
struct PfCachePref {
    // review M1 / L1 / L2: counted per device (overlapping users on a card do not undo each other), restores the value it
    // replaced, skipped where another engine decodes on the same card meanwhile (pipeline stage workers of
    // SPEEDY_FC_PAR=pp_prefill, several workers per card); clears only the error of its own failed call
    static std::atomic<int>* cnt() { static std::atomic<int> c[64]; return c; }
    static cudaFuncCache* prev() { static cudaFuncCache p[64]; return p; }
    static std::mutex& mu() { static std::mutex m; return m; }
    int dev = -1;
    PfCachePref(int d, bool shared_card) {
        const bool e = options().shared_memory_first != 0;
        if (!e || shared_card || d < 0 || d >= 64) return;
        std::lock_guard<std::mutex> lk(mu());
        if (cnt()[d].load() == 0) {
            cudaFuncCache was = cudaFuncCachePreferNone;
            if (cudaDeviceGetCacheConfig(&was) != cudaSuccess || cudaDeviceSetCacheConfig(cudaFuncCachePreferShared) != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
            prev()[d] = was;
        }
        cnt()[d]++;
        dev = d;
    }
    ~PfCachePref() {
        if (dev < 0) return;
        std::lock_guard<std::mutex> lk(mu());
        if (--cnt()[dev] == 0 && cudaDeviceSetCacheConfig(prev()[dev]) != cudaSuccess) (void)cudaGetLastError();
    }
};

// The position from which prompt rows with a block list attend in pairs or one by one instead of 8 at a time (k_qsa_pfsel). 0: always
// (Qwen4, 10,000 tokens: 1.205 -> 1.156 s). SPEEDY_FC_PFSEL_MAX overrides.
long long CardCore::pfsel_max() {
    constexpr long long d = 0;
    const long long v = options().block_select_until.set ? (long long)options().block_select_until.or_((double)d) : d;
    return v;
}

void CardCore::prefill_batch(const int* tokens, int pos, int n, const bf16* ple_rows, int* out, const int* mtp_toks, bool last,
                           int* draft, bool ple_pinned) {
    tp_stamp();  // (a TP prefill batch counts as TP work)
    fc_wd_crumb(wdid_, dev_, "prefill batch (pos, rows)", pos, n);
    CUDA_CHECK(cudaSetDevice(dev_));
    PfCachePref pcp(dev_, p_.pp() || card_workers_ > 1);
    CHECK(n >= 1 && n <= pfbn_, "flash prefill_batch n=%d", n);
    CHECK(pos + n <= max_ctx_, "fastcore: context %d > %d", pos + n, max_ctx_);
    bt_want_ = n > pfbn_base_ || lend_take(n);
    al_want_ = n > pfbn_mid_;
    CHECK(!bt_want_ || ec_on_ || !ec_n_, "fastcore: big batch without the expert cache");
    CHECK(!al_want_ || al_room(pos + ctx_off_ + n), "fastcore: batch of %d rows on the KV tails at context %lld (pf_batch())", n, (long long)(pos + ctx_off_ + n));
    const bool pft_host = options().log_prompt_host_times;  // debug: host phases
    const double th0 = pft_host ? now_s() : 0.0;
    ec_tick(pos + n, 1);
    const double th1 = pft_host ? now_s() : 0.0;
    bt_want_ = al_want_ = false;  // (the next tick gives the tails back to the cache unless it is another big batch)
    // cold groups staged by the copy engine for batches of >= SPEEDY_FC_PF_STAGE_MIN rows (default kPfStageMin; short ones
    // read only the groups they touch, zero-copy)
    pfs_now_ = pfs_ring_ && n >= pfs_min_rows() && (n + PFM - 1) / PFM > 1 && (!dt_ || dt_stage_on());
    pfs_kv_snap();
    // the ring extension: always (own memory) or while the cache has given its slots back (a big batch; the graph key
    // has n, so a replay always sees the same choice)
    pfs_full_ = pfs_ext_ ? (!pfs_ext_lent_ || bt_taken_) : true;
    if (!pfs_plan() && dt_) pfs_now_ = false;  // (disk mode stages only by the plan)
    xs_now_ = dt_xstage_now(n);  // (after pfs_now_ and pfs_full_: the ring is free for it this batch)
    // a staged batch whose host-backed groups all have live cache copies copies nothing: run it as a
    // normal batch (the cache table points every group to its slot: the same weights) instead of eagerly (the staged
    // batches launch eagerly; 1 card at 10K: ~350 ms of host launches per 4096-row batch, the GPU starved at batch
    // starts). Same batch split (pf_batch_rows does not look at this): bit-identical. SPEEDY_FC_PFS_GRAPH=0 off
    {
        const bool pg = options().unstaged_batches_recorded != 0;
        bool none = pfs_skip_;
        for (int li = 0; li < LAYERS && none; li++) none = pfs_plan_[li].empty();
        if (pg && none) { pfs_skip_ = false; pfs_now_ = false; }
    }
    use(pfb_);
    pf_ = true;
    const unsigned sel = batch_sel(pos, n);
    memcpy(pfh_tok_, tokens, (size_t)n * 4);
    CHECK(ple_rows || !layer_here(PLE_LAYER), "fastcore: n-gram rows missing for the PLE layer");
    if (ple_rows && !ple_pinned) memcpy(pfh_ple_, ple_rows, (size_t)n * H * 2);
    const bf16* ple_src = ple_rows && ple_pinned ? ple_rows : pfh_ple_;
    const bool mtp_in = options().mtp_fill_in_batch;  // MTP fill inside the batch pipeline
    mtpb_ = mtp_toks && has_mtp_ && mtp_in && (n + PFM - 1) / PFM > 1;
    mtpb_last_ = last;
    if (mtpb_) memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const int nch = (n + PFM - 1) / PFM;
    // long contexts: QSA prefill attention per row (k_qsa_dec) instead of the row-group kernel (k_qsa_pfsel): the union
    // of 8 rows' selected blocks grows with the context (x1.35 of one row at 2K, ~x3.2 at 60-90K), so pfsel's per-tile
    // work for 96 q rows is mostly masked there (2 GPUs 90K: 17.45 -> 16.91 s; 16K: 3.093 vs 3.114 s, pfsel kept below
    // kPfselMax positions (90K: 32768 17.09 s, 16384 17.02, 8192 16.93, 0 16.91); KL at 90K 8.7e-3 vs run-to-run noise 3.8e-2)
    // SPEEDY_FC_PFSEL_MAX: the position from which prefill rows attend one by one (default kPfselMax; )
    pfdec_ = (long long)pos >= pfsel_max();
    // pipeline hop overlapped chunk by chunk inside the graph (SPEEDY_FC_PP_HOP_OV, default on; multi-chunk batches on the
    // overlapped all-reduce path): the graph holds the buffer addresses, so the key has the buffer parity
    const bool hov = options().stage_hop_overlap && options().overlap_exchange;
    pp_hov_ = p_.pp() && hov && nch > 1 && !pf1r_ok(n);  // (the one-rank trunk reads the whole batch at once: hop outside)
    CHECK(!pp_hov_ || ((p_.first() || pp_hin_) && (p_.last() || pp_hout_ || pp_skip_out_)), "fastcore: pipeline stage %d: no hop buffers (pp_io)", p_.stage);
    const long long key = ((long long)sel << 24) | ((long long)n << 3) | ((long long)sampling_ << 1) | (prev_m_ > 0 ? 1 : 0) |
                          ((long long)pp_hov_ << 57) | ((long long)(pp_hov_ ? pp_par_ : 0) << 60) |
                          ((long long)pfdec_ << 59) |
                          ((long long)con_ << 50) | ((long long)rules_on_ << 51) |
                          ((long long)mtpb_ << 61) | ((long long)(mtpb_ && last) << 62) | ((long long)pfs_now_ << 58) |
                          ((long long)(pfs_now_ && pfs_full_) << 2) |  // (the ring extension: as prefill_multi's key, qfn_p1_stage review L3)
                          // (review L1) the exact staging (k_dt_xplan runs) and its ring extent (the extension while this
                          // batch holds it); bits 20 / 21 are free: n <= 32 x PFM = 65,536 rows ends at bit 19
                          ((long long)xs_now_ << 20) | ((long long)(xs_now_ && pfs_full_ && pfs_ext_) << 21);
    const double th2 = pft_host ? now_s() : 0.0;
    // pipeline stage: the previous stage's rows into the batch R (after ec_tick gave the big-batch tails back), this
    // stage's rows out of it after the launch; both on the stream, outside the graph
    if (!pp_hov_) pp_in_rows(pfb_.R, n);
    gprio_rows_ = n;  // (graph node priorities for big batches only, inst_graph)
    // the PLE rows outside the graph (): from the caller's pinned rows or this worker's staging buffer
    if (layer_here(PLE_LAYER)) CUDA_CHECK(cudaMemcpyAsync(pler_, ple_src, (size_t)n * H * 2, cudaMemcpyHostToDevice, st_));
    if (cp_peer_) {  // [q4cp] this batch's wait / push numbers and the one-card step count (outside the graph)
        CHECK(cp_set_ && pf1r_ok(n), "fastcore: context-parallel batch without cp_next / not on the one-rank trunk (n %d)", n);
        if (cpt_cap_) {  // where this batch's rows land in the TP ranks' D3 tap buffers
            const int rel = pos - cpt_lo_;
            CUDA_CHECK(cudaMemcpyAsync(cpt_rel_d_, &rel, 4, cudaMemcpyHostToDevice, st_));
        }
        CUDA_CHECK(cudaMemcpyAsync(cpdv_, cpdh_, 6 * 4, cudaMemcpyHostToDevice, st_));  // ([5]: the state copy, q35-d3-ckpt)
        CUDA_CHECK(cudaMemcpyAsync(stepc_, cpdh_ + 4, 4, cudaMemcpyHostToDevice, st_));
        cp_set_ = false;
    }
    run_cached(pbgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        trunk_batch(n, sel);
        if (cp_peer_) {  // join the pushes
            CUDA_CHECK(cudaEventRecord(cpjn_, cpst_));
            CUDA_CHECK(cudaStreamWaitEvent(st_, cpjn_, 0));
        }
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_, otok_, 4, cudaMemcpyDeviceToHost, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    if (!pp_hov_) pp_out_rows(pfb_.R, n);
    pp_hov_ = false;
    pp_hin_ = nullptr;
    pp_hout_ = nullptr;
    pp_nxo_ = 0;
    pp_skip_out_ = false;
    const double th3 = pft_host ? now_s() : 0.0;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    if (pft_host) {
        const double te = now_s();
        fprintf(stderr, "[pft] rank %d pos %d n %d: tick %.2f ms, prep %.2f, launch %.2f, sync %.2f | at %.3f end %.3f\n", p_.rank, pos, n, (th1 - th0) * 1e3,
                (th2 - th1) * 1e3, (th3 - th2) * 1e3, (te - th3) * 1e3, th0 * 1e3, te * 1e3);
    }
    const bool ecv = options().check_expert_cache;
    if (ecv) { char w[48]; snprintf(w, sizeof(w), "after prefill batch pos %d", pos); ec_verify(w); }
    if (dfl_ && !p_.pp()) dfl_prefill_end(pos, n);  // the batch's last rows into the drafter's ring
    *out = pfh_out_[0];
    if (draft) *draft = mtpb_ ? pfh_out_[1] : -1;
    const bool done_mtp = mtpb_;
    mtpb_ = false;
    if (draft && !done_mtp) *draft = -2;  // not handled here: the caller runs prefill_batch_mtp
    pfs_now_ = false;
    xs_now_ = false;  // (review N1)
    pfs_log();
    pfs_skip_ = false;
    pfdec_ = false;
    pf_ = false;
    use(dec_);
    prev_m_ = 0;  // prefill rows are committed already
}

// ---------------------------------------------------------------- several prompts in one batch (batched-prefill)
// A batch of rows of several prompts: each prompt's rows are a segment cut into PFM-row chunks from its first row, the
// mixer runs chunk by chunk with the chunk's own positions (cposd_), KV region rows (rbch_d_) and the segment's recurrent
// state (moved between its slot storage and the workspace around the segment's chunks, k_pf_swap), the HC / collective
// units and the MoE half over all rows of all prompts (each expert group read once per batch for every prompt).
struct PfSwapArg {
    float* ws[TB_N];
    int n[TB_N];        // floats of each piece (0: the layer has none)
    float** tab;        // [TB_N][LAYERS + 1][slots] slot storage
    int ns, li;
    const int* slot;    // the segment's slot (device: one graph serves any slot assignment)
    const int* commit;  // its pending rows (cposd_ of its first chunk): the pending pieces only when > 0
    unsigned* wstep;    // the workspace step counter
    const unsigned* sstep;  // per-slot step counters
    int load;
};
__global__ void k_pf_swap(PfSwapArg a) {
    const int s = *a.slot;
    const bool pend = a.load && a.commit && *a.commit > 0;
    if (a.load && blockIdx.x == 0 && threadIdx.x == 0) *a.wstep = a.sstep[s];
    for (int k = 0; k < TB_N; k++) {
        if (!a.n[k] || !a.ws[k]) continue;
        if ((k == TB_CP || k == TB_RP || k == TB_PP) && !pend) continue;  // pending rows: read by the commit only
        float* st = a.tab[((size_t)k * (LAYERS + 1) + a.li) * a.ns + s];
        if (!st) continue;
        float* dst = a.load ? a.ws[k] : st;
        const float* src = a.load ? st : a.ws[k];
        const int n4 = a.n[k] / 4;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
            reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
        for (int i = n4 * 4 + blockIdx.x * blockDim.x + threadIdx.x; i < a.n[k]; i += gridDim.x * blockDim.x) dst[i] = src[i];
    }
}

void CardCore::pf_swap(int li, int seg, bool load) {
    const Layer& L = li < LAYERS ? L_[li] : mtp_;
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0;
    const int ch = 2 * kl * DK + vl * DV;
    PfSwapArg a{};
    float* const ws[TB_N] = {L.S, L.conv_hist, L.conv_pend, L.rec_pend, L.ple_hist, L.ple_pend, L.ik_tail};
    const long long nf[TB_N] = {(long long)vl * DK * DV, 3LL * ch, (long long)MAXP * ch, 2LL * MAXP * vl * (2 * 128 + 2),
                                9LL * RW, (long long)MAXP * RW, (long long)IDX_TAIL * IDX_HD};
    bool any = false;
    for (int k = 0; k < TB_N; k++) {
        a.ws[k] = ws[k];
        a.n[k] = ws[k] ? (int)nf[k] : 0;
        any = any || (ws[k] && !(k == TB_CP || k == TB_RP || k == TB_PP));
    }
    if (!any) return;  // nothing per sequence in this layer's mixer (KV rows are addressed per chunk)
    a.tab = tab_;
    a.ns = (int)slots_.size();
    a.li = li;
    a.slot = segslot_d_ + seg;
    a.commit = cposd_ + 2 * pf_sfirst_[seg] + 1;
    a.wstep = stepc_;
    a.sstep = stepcs_;
    a.load = load ? 1 : 0;
    k_pf_swap<<<64, 256, 0, st_>>>(a);
}

int CardCore::pf_layout(const int* segn, int nseg, std::vector<int>& co, std::vector<int>& cseg) const {
    co.clear();
    cseg.clear();
    int r = 0;
    for (int j = 0; j < nseg; j++) {
        for (int o = 0; o < segn[j]; o += PFM) {
            co.push_back(r + o);
            cseg.push_back(j);
        }
        r += segn[j];
    }
    co.push_back(r);
    return (int)co.size() - 1;
}

// collective units of a multi-prompt batch: consecutive chunks (any prompts) of at most ARU_MAX rows together
int CardCore::pf_units_multi(const std::vector<int>& co, int* ub, int* cb) const {
    const int aru = options().exchange_rows.or_(ARU_MAX);
    const int cap = std::max(PFM, std::min(ARU_MAX, aru));
    const int nch = (int)co.size() - 1;
    int nu = 0;
    for (int c = 0; c < nch;) {
        cb[nu] = c;
        ub[nu] = co[c];
        int e = c + 1;
        while (e < nch && co[e + 1] - co[c] <= cap) e++;
        c = e;
        nu++;
    }
    cb[nu] = nch;
    ub[nu] = co[nch];
    // the single-prompt tail rule (pf_units): greedy packing leaves only the last unit tiny; it takes
    // the last chunk of the unit before it (2+ chunks) or joins it (1 chunk), else the whole layout failed
    // pf_multi_ok (e.g. 1024 + 5 rows) and the prompts ran in batches of their own. pf_multi_ok checks the result.
    // Repeated while the last unit stays tiny (its chunks can be tiny prompt ends: 1000 + 10 + 15 rows); a steal that
    // would leave the unit before tiny (a small SPEEDY_FC_ARU) joins the two instead (review L1 / L2).
    const bool merge = pf_tail_merge();
    auto tiny = [&](int rows) { return rows <= kMaxGemvW4Tokens || rows < 3 * p_.ngpu; };
    while (merge && nu >= 2 && tiny(co[nch] - ub[nu - 1])) {
        if (cb[nu - 1] - cb[nu - 2] >= 2 && !tiny(co[cb[nu - 1] - 1] - ub[nu - 2])) {
            cb[nu - 1]--;
            ub[nu - 1] = co[cb[nu - 1]];
        } else {
            nu--;
            cb[nu] = nch;
            ub[nu] = co[nch];
            break;  // (a join: the last unit now holds the one before, at least as large)
        }
    }
    return nu;
}

bool CardCore::pf_multi_ok(const int* segn, int nseg) const {
    const bool on = options().overlap_exchange &&
                           options().exchange_updates_residual;
    if (!on || p_.ngpu < 2 || nseg < 1 || nseg > PFSEG_MAX || !agpf_[0] || (has_mtp_ && !Rmins_)) return false;
    for (int g = 0; g < p_.ngpu; g++) if (!agpf_[g] || !agdst_[0][g]) return false;
    for (const Layer& L : L_) if (!L.hca.uq || !L.hcm.uq) return false;
    if (has_mtp_ && (!mtp_.hca.uq || !mtp_.hcm.uq)) return false;
    int n = 0;
    for (int j = 0; j < nseg; j++) {
        if (segn[j] < 1) return false;
        n += segn[j];
    }
    if (n > pfbn_) return false;
    std::vector<int> co, cseg;
    const int nch = pf_layout(segn, nseg, co, cseg);
    if (nch > 32 || nch > (int)evd_.size()) return false;  // selection / attention masks are 32 bits
    int ub[64], cb[64];
    const int nu = pf_units_multi(co, ub, cb);
    if (nu > 63) return false;
    for (int u = 0; u < nu; u++)
        if (!allreduce_hc_ok(comm_, ub[u + 1] - ub[u], H) || ub[u + 1] - ub[u] > AG_CAP * p_.ngpu) {
            const bool lg = options().log_shared_batches != 0;
            if (lg) fprintf(stderr, "[fastcore] prefill batch: unit %d of %d has %d rows (collective limit %d rows)\n", u, nu,
                            ub[u + 1] - ub[u], comm_.rs_rows);
            return false;
        }
    return true;
}

void CardCore::rmin_save(int slot) {  // the MTP chain row of the prompt end just prefilled -> slot's storage
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!Rmins_ || !Rmin_) return;
    CUDA_CHECK(cudaMemcpyAsync(Rmins_ + (size_t)slot * RW, Rmin_, (size_t)RW * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
void CardCore::rmin_load(int slot) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!Rmins_ || !Rmin_) return;
    CUDA_CHECK(cudaMemcpyAsync(Rmin_, Rmins_ + (size_t)slot * RW, (size_t)RW * 4, cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

void CardCore::prefill_multi(const PfSeg* sg, int nseg, const int* tokens, const bf16* ple_rows, const int* mtp_toks, int* out,
                           int* draft) {
    tp_stamp();  // (a TP prefill batch counts as TP work)
    CHECK(!p_.pp(), "fastcore: pipeline stages (SPEEDY_FC_PAR=pp / pp_prefill) do not support %s yet", "several prompts in one prefill batch");
    CUDA_CHECK(cudaSetDevice(dev_));
    PfCachePref pcp(dev_, p_.pp() || card_workers_ > 1);
    std::vector<int> segn(nseg);
    int n = 0;
    long long ctx_abs = 0;
    for (int j = 0; j < nseg; j++) {
        segn[j] = sg[j].n;
        n += sg[j].n;
        CHECK(sg[j].pos + sg[j].n <= max_ctx_, "fastcore: context %d > %d", sg[j].pos + sg[j].n, max_ctx_);
        ctx_abs = std::max(ctx_abs, (long long)sg[j].base * p_.period + sg[j].pos + sg[j].n);
    }
    CHECK(pf_multi_ok(segn.data(), nseg), "flash prefill_multi: layout of %d prompts, %d rows", nseg, n);
    for (int j = 0; j < nseg; j++) ss_claim(sg[j].slot);  // 
    // the bound slot's state and sampling parameters to its storage: every segment's state is read from its slot
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ws_save();
    if (spslot_) CUDA_CHECK(cudaMemcpyAsync(spslot_ + cur_slot_, sp_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
    {  // multimodal RoPE: no segment has image rows or a shift (prefill_multi callers): plain positions for every chunk
        const int c[2] = {-2, 0};
        if (mmcur_) CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    pf_nch_ = pf_layout(segn.data(), nseg, pf_co_, pf_cseg_);
    pfm_nseg_ = nseg;
    pf_sfirst_.assign(nseg, -1);
    pf_slast_.assign(nseg, -1);
    pf_end_.clear();
    std::vector<int> segstart(nseg, 0);
    for (int j = 1; j < nseg; j++) segstart[j] = segstart[j - 1] + segn[j - 1];
    unsigned sel = 0;
    pf_decmask_ = 0;
    for (int c = 0; c < pf_nch_; c++) {
        const int j = pf_cseg_[c];
        if (pf_sfirst_[j] < 0) pf_sfirst_[j] = c;
        pf_slast_[j] = c;
        const int pc = sg[j].pos + (pf_co_[c] - segstart[j]), mc = pf_co_[c + 1] - pf_co_[c];
        cposh_[2 * c] = pc;
        cposh_[2 * c + 1] = c == pf_sfirst_[j] ? sg[j].commit : 0;
        if (needs_selection(pc + mc)) sel |= 1u << c;
        if ((long long)pc >= pfsel_max()) pf_decmask_ |= 1u << c;
        for (int r = 0; r < PFM; r++) rbch_h_[(size_t)c * PFM + r] = sg[j].base * p_.own;
    }
    bool samp = false;
    for (int j = 0; j < nseg; j++) {
        segslot_h_[j] = sg[j].slot;
        for (int r = 0; r < sg[j].n; r++) rsl_h_[segstart[j] + r] = sg[j].slot;
        if (sg[j].end) {
            hsl_h_[pf_end_.size()] = sg[j].slot;
            pf_end_.push_back(segstart[j] + sg[j].n);
            samp = samp || sson_.at(sg[j].slot);
            brule_ = brule_ || rule_on_.at(sg[j].slot);
        }
    }
    const int nend = (int)pf_end_.size();
    bt_want_ = n > pfbn_base_ || lend_take(n);
    al_want_ = n > pfbn_mid_;
    CHECK(!bt_want_ || ec_on_ || !ec_n_, "fastcore: big batch without the expert cache");
    CHECK(!al_want_ || al_room(ctx_abs), "fastcore: multi batch of %d rows on the KV tails at context %lld (pf_batch())", n, (long long)ctx_abs);
    ec_tick((int)(ctx_abs - ctx_off_), 1);  // KV in RAM: host rows up to the furthest segment end pinned
    bt_want_ = al_want_ = false;
    pfs_now_ = pfs_ring_ && n >= pfs_min_rows() && pf_nch_ > 1 && (!dt_ || dt_stage_on());
    pfs_kv_snap();
    pfs_full_ = pfs_ext_ ? (!pfs_ext_lent_ || bt_taken_) : true;
    if (!pfs_plan() && dt_) pfs_now_ = false;  // (disk mode stages only by the plan)
    xs_now_ = dt_xstage_now(n);  // (after pfs_now_ and pfs_full_: the ring is free for it this batch)
    use(pfb_);
    pf_ = true;
    memcpy(pfh_tok_, tokens, (size_t)n * 4);
    memcpy(pfh_ple_, ple_rows, (size_t)n * H * 2);
    const bool mtp_in = options().mtp_fill_in_batch;
    mtpb_ = mtp_toks && has_mtp_ && mtp_in;
    mtpb_last_ = false;
    if (mtpb_) memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const bool con0 = con_;
    con_ = false;  // constrained requests never join (callers); the bound slot's mask does not apply here
    pfm_ = true;
    // graph key: the layout (chunk rows, segments, prompt ends) and what the capture branches on
    // (review L1: the exact staging and its ring extent too)
    std::vector<int> desc = {n, pf_nch_, nseg, (int)sel, (int)pf_decmask_, mtpb_, samp, pfs_now_, pfs_full_, xs_now_, xs_now_ && pfs_full_ && pfs_ext_, brule_};
    for (int c = 0; c <= pf_nch_; c++) desc.push_back(pf_co_[c]);
    for (int c = 0; c < pf_nch_; c++) desc.push_back(pf_cseg_[c]);
    for (int e : pf_end_) desc.push_back(e);
    auto [it, fresh] = pm_ids_.emplace(desc, (long long)pm_ids_.size() + 1);
    (void)fresh;
    const long long key = it->second;
    const int nch = pf_nch_;
    if (dfl_) dfl_multi_plan(sg, nseg, n);  // which rows of which prompt the tap hook keeps (outside the graph)
    run_cached(pmgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(toks_, pfh_tok_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(pler_, pfh_ple_, (size_t)n * H * 2, cudaMemcpyHostToDevice, st_));
        if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(rbch_d_, rbch_h_, (size_t)nch * PFM * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(segslot_d_, segslot_h_, PFSEG_MAX * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(rsl_d_, rsl_h_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(hsl_d_, hsl_h_, PFSEG_MAX * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        trunk_batch(n, sel);
        if (nend > 0) {
            CUDA_CHECK(cudaMemcpyAsync(pfmo_h_, otok_, (size_t)nend * 4, cudaMemcpyDeviceToHost, st_));
            if (mtpb_) CUDA_CHECK(cudaMemcpyAsync(pfmo_h_ + PFSEG_MAX, motok_, (size_t)nend * 4, cudaMemcpyDeviceToHost, st_));
        }
    });
    // the MTP chain rows of the prompt ends to their slots (fc_start_finish_slot: rmin_load before the first drafts)
    if (mtpb_)
        for (int j = 0; j < nend; j++)
            CUDA_CHECK(cudaMemcpyAsync(Rmins_ + (size_t)hsl_h_[j] * RW, mhR_ + (size_t)j * RW, (size_t)RW * 4,
                                       cudaMemcpyDeviceToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    for (int j = 0; j < nend; j++) {
        out[j] = pfmo_h_[j];
        draft[j] = mtpb_ ? pfmo_h_[PFSEG_MAX + j] : -1;
    }
    if (dfl_) dfl_multi_end(sg, nseg);  // each prompt's kept rows into its ring
    // back to the bound slot: its parameters (sampling counter), RoPE shift, state in the workspace; nothing pending
    pfm_ = false;
    con_ = con0;
    brule_ = false;
    mtpb_ = false;
    pfs_now_ = false;
    xs_now_ = false;  // (review N1)
    pfs_log();
    pfs_skip_ = false;
    pfdec_ = false;
    pf_ = false;
    pf_end_.clear();
    use(dec_);
    if (spslot_) CUDA_CHECK(cudaMemcpyAsync(sp_, spslot_ + cur_slot_, sizeof(SampleParams), cudaMemcpyDeviceToDevice, st_));
    if (mmcur_) {
        const int c[2] = {cur_slot_, mmdel_h_.empty() ? 0 : mmdel_h_.at(cur_slot_)};
        CUDA_CHECK(cudaMemcpyAsync(mmcur_, c, 8, cudaMemcpyHostToDevice, st_));
    }
    for (int j = 0; j < nseg; j++) set_slot_prev_m(sg[j].slot, 0);  // prefill rows are committed already
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ws_ensure();
}

// MTP block over the rows of the last prefill_batch (its trunk residual rows are still in the batch R), chunk by chunk
void CardCore::prefill_batch_mtp(const int* mtp_toks, int pos, int n, int* draft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(has_mtp_ && n >= 1 && n <= pfbn_, "flash prefill_batch_mtp n=%d", n);
    bt_want_ = n > pfbn_base_ || lend_take(n);
    al_want_ = n > pfbn_mid_;
    CHECK(!al_want_ || al_room(pos + ctx_off_ + n), "fastcore: MTP batch of %d rows on the KV tails at context %lld", n, (long long)(pos + ctx_off_ + n));
    ec_tick(pos + n, 1);
    bt_want_ = al_want_ = false;
    use(pfb_);
    pf_ = true;
    const unsigned sel = batch_sel(pos, n);
    memcpy(pfh_mt_, mtp_toks, (size_t)n * 4);
    const int nch = (n + PFM - 1) / PFM;
    const long long key = ((long long)sel << 24) | ((long long)n << 3) | (1LL << 60);
    gprio_rows_ = 0;  // (MTP batch: no node priorities)
    run_cached(pbgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(cposd_, cposh_, (size_t)2 * nch * 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
        bt_clear_y(n);
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        int* const mpos0 = mposd_;
        float* const rs0 = Rsave_;
        for (int c = 0; c < nch; c++) {
            const int off = c * PFM, mc = std::min(PFM, n - off);
            mposd_ = cposd_ + 2 * c;
            Rsave_ = R_ + (size_t)off * RW;
            sel_on_ = (sel >> c) & 1;
            mtp_core(mc, false, mtok_ + off, motok_, nullptr);
        }
        mposd_ = mpos0;
        Rsave_ = rs0;
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
}

void CardCore::prefill_mtp(const int* mtp_toks, int pos, int m, int* draft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(has_mtp_ && m >= 1 && m <= PFM, "flash prefill_mtp m=%d", m);
    bt_want_ = lend_take(m);  // review M5: mtp_core writes m rows into the mixer block (its lent tails stay taken)
    ec_tick(pos + m, 1);
    bt_want_ = false;
    use(pfb_);
    pf_ = true;
    sel_on_ = needs_selection(pos + m);
    pfh_pos_[0] = pos;
    memcpy(pfh_mt_, mtp_toks, (size_t)m * 4);
    const long long key = ((long long)m << 4) | (sel_on_ << 1) | (1LL << 40);
    run_cached(pgraphs_, key, [&] {
        CUDA_CHECK(cudaMemcpyAsync(mposd_, pfh_pos_, 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(mtok_, pfh_mt_, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
        comm_begin_unit(ctr_, st_);
        ll_idx_ = 0;
        mtp_core(m, false, mtok_, motok_, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(pfh_out_ + 1, motok_, 4, cudaMemcpyDeviceToHost, st_));
    });
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaGetLastError());
    *draft = pfh_out_[1];
    pf_ = false;
    use(dec_);
}

