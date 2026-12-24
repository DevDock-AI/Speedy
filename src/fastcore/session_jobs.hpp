// Work for the cards: jobs, steps started ahead, the watch for stuck cards, replies that failed. A part of the session:
// included once, by session_tmp.cpp.

// the archive's and the pinned beginnings' budgets in GB: the user's value or the default while the plan keeps them,
// else the plan's bytes
inline double FE::archive_gb_plan() const {
    const bool u = host_plan_in.arch_user >= 0;
    if (hb.archive == (u ? host_plan_in.arch_user : host_plan_in.arch_def)) return u ? options().archive_gb.or_(48.0) : host_plan_in.arch_def / 1e9;
    return hb.archive / 1e9;
}

inline double FE::pinned_gb_plan() const {
    const bool u = host_plan_in.pref_user >= 0;
    if (hb.prefix == (u ? host_plan_in.pref_user : host_plan_in.pref_def) || hb.archive == 0)
        return u ? options().prefix_gb.or_(8.0) : host_plan_in.pref_def / 1e9;
    return hb.prefix / 1e9;
}

// fn on every worker: directly (TP: nothing runs in the background) or as a run() job (PP: the stage threads)
inline void FE::each(const std::function<void(CardCore*)>& fn, const char* tag) {
    speedy::fastcore::tl_serving = true;
    if (!pipeline_engine) { for (int r = 0; r < ng; r++) fn(W[r]); return; }
    job = [&](int r) { fn(W[r]); };
    run(tag);
}

// a prompt of slot s in the stage queues: wait until it is done (before its region moves / it is released)
inline void FE::pipeline_rest(int s, bool cancel) {
    if (!pipeline_engine) return;
    for (auto& x : pfs)
        if (x.slot == s && x.job && !x.job->done.load()) {
            if (cancel) x.job->cancel.store(true);
            const double t0 = now_ms();
            pipeline_engine->srv_wait(x.job.get(), 1e12);
            if (log || now_ms() - t0 > 50)
                fprintf(stderr, "[fastcore] PP: waited %.0f ms for slot %d's prompt in the pipeline (%s)\n", now_ms() - t0, s,
                        cancel ? "cancelled" : "region move");
        }
}

// the pipelined prompt's driver done and its overlapped KV copies landed (before a region move, a release, a reset)
inline void FE::workers_rest() {
    if (!prompt_stages || prompt_stages->st == 0) return;
    if (prompt_stages->drv.joinable()) prompt_stages->drv.join();
    if (prompt_stages->xf) prompt_stages->xf->wait();
}

inline void FE::workers_drop() {  // the pipelined prompt abandoned (its request released / reset)
    if (!prompt_stages || prompt_stages->st == 0) return;
    workers_rest();
    delete prompt_stages->xf;
    prompt_stages->xf = nullptr;
    prompt_stages->st = 0;
    if (prompt_stages->cp) {  // the dropped prompt's checkpoints go too (the driver thread has ended)
        prompt_stages->ck = CpCk{};
        prompt_stages->checkpoint_compare.reset();
        if (Pf* q = prompt_of(prompt_stages->slot)) { q->checkpoint_states.clear(); q->checkpoint_at.clear(); q->ckk.clear(); }
    }
    prompt_stages->slot = -1;
    if (prompt_stages->cp) for (size_t r = 0; r < prompt_stages->S.size() && r < W.size(); r++) prompt_stages->S[r]->cp_release(W[r]);
    CardCore::pp_hold_end();
    periods_limit = 0;  // the bands back to the pool
    update_periods();
}

inline unsigned FE::wake_workers() {
    const unsigned g = go.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (sleeping_workers.load(std::memory_order_seq_cst) > 0) go.notify_all();
    return g;
}

inline unsigned* FE::mh(int s) {
    if ((int)mask_host.size() < (int)sl.size()) mask_host.resize(sl.size(), nullptr);
    if (!mask_host.at(s)) {
        const size_t bytes = (size_t)CardCore::MASK_ROWS * CardCore::MASK_WORDS * 4;
        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMallocHost((void**)&mask_host[s], bytes));
        memset(mask_host[s], 0xff, bytes);
    }
    return mask_host[s];
}

inline int* FE::sio(int s) {
    if ((int)spec_io_h.size() < (int)sl.size()) spec_io_h.resize(sl.size(), nullptr);
    if (!spec_io_h.at(s)) {
        CUDA_CHECK(cudaSetDevice(devs[0]));
        CUDA_CHECK(cudaMallocHost((void**)&spec_io_h[s], 32 * 4));
        memset(spec_io_h[s], 0, 32 * 4);
    }
    return spec_io_h[s];
}

inline void FE::bdrop() {  // the launched-ahead batch is not wanted: dropped, its slots' speculative rows back to the host's view
    bin = false;
    job = [this](int r) { W[r]->batch_discard(); };
    run("drain");
    const unsigned bad = take_nf();
    const bool reuse_dirty = options().reuse_dirty_slots;
    for (size_t j = 0, r0 = 0; j < ahead_slots.size(); r0 += ahead_rows_n[j], j++) {
        const int s = ahead_slots[j];
        Slot& q = sl[s];
        // (only the slots whose rows had non-finite values, as bapply maps them)
        const unsigned rows = (ahead_limits[j] + 1 >= 32 ? ~0u : ((1u << (ahead_limits[j] + 1)) - 1)) << r0;
        if (bad && r0 < 32 && (bad & rows)) fault(s, "dropped batch step", (int)q.hist.size());
        q.undo_at = -1;  // the dropped step committed the rows of the step before it: no undo
        q.dirty = !reuse_dirty;
        q.batch_history = -1;   // the devices appended the dropped step's tokens to the lookup history: sent again
        q.lookup_old = true; q.ck = -1;
        // the rows saved before the launch back (the drafts the dropped step verified), nothing pending to commit
        job = [&](int r) { W[r]->slot_spec_restore(s); };
        run("drain");
    }
}

// Drops a step launched ahead; needed before anything that changes the sequence or reads the cards. Its rows never
// count. The slot's end state is marked as changed; its rows and checkpoints stay usable.
inline void FE::drain() {
    pipeline_settle();
    if (bin) bdrop();
    if (!inflight) return;
    job = [this](int r) { W[r]->spec_discard(); };
    run("drain");
    inflight = false;
    if (take_nf()) fault(cs, "dropped step", (int)S().hist.size());
    Slot& q = S();
    q.undo_at = -1;  // the dropped step committed the rows of the step before it: no undo
    // the end state stays usable: the next turn has the same bits as after a reply without launching ahead.
    // SPEEDY_FC_REUSE_DIRTY=0: it is not used
    const bool reuse_dirty = options().reuse_dirty_slots;
    q.dirty = !reuse_dirty;
    // the dropped step moved the cards' draft state on: it is set back to the host's. Only the rows before it count; the
    // drafts are guesses, so the next token is repeated
    if (k > 0 && q.pending >= 0 && q.hist.size() >= 1) {
        const int hn = q.hist.size();
        std::vector<int> d(k, q.pending);
        for (int r = 0; r < ng; r++) {
            W[r]->spec_init(q.pending, d.data(), k, hn, 0, q.hist[hn - 1], hn >= 2 ? q.hist[hn - 2] : EOS);
            W[r]->sv_set_live();
        }
        q.lookup_old = true; q.ck = -1;
    }
    q.drafts_at = -1;  // (the next step verifies the reset drafts: fc_drafts reads them)
}

inline void FE::pipeline_take(int s, PpEngine::BgTake& t, int* out, int* cnt) {
    Slot& q = sl[s];
    size_t at = 0;
    for (size_t i = 0; i < t.steps.size(); i++) {
        const int m = t.steps[i];
        if (m <= 0) continue;
        q.undo_at = (int)q.hist.size();
        q.undo_rows = m;
        q.hist.push_back(q.pending);
        for (int x = 0; x + 1 < m; x++) q.hist.push_back(t.toks[at + x]);
        q.pending = t.toks[at + m - 1];
        const bool lks = pipeline_drafts > 0 && t.lims[i] > pipeline_drafts;
        q.count_drafts(lks, t.lims[i], m);
        pipeline_lookup_on.steps++;
        pipeline_lookup_on.rows += (unsigned long long)(t.lims[i] + 1);
        if (i < t.blks.size()) {
            const unsigned long long l = (unsigned long long)std::max(0, t.blks[i]);
            pipeline_lookup_on.match += l;
            if (l > pipeline_lookup_on.match_max) pipeline_lookup_on.match_max = l;
        }
        if (lks) {
            pipeline_lookup_on.lookup++;
            pipeline_lookup_on.offered += (unsigned long long)t.lims[i];
            pipeline_lookup_on.accepted += (unsigned long long)std::max(0, std::min(t.lims[i], m - 1));
        }
        if (q.remain >= 0) q.remain = std::max(0, q.remain - m);
        at += m;
    }
    if (!t.steps.empty()) {
        q.synced = false;
        q.lookup_old = true; q.ck = -1;
        q.batch_history = q.batch_history >= 0 ? q.batch_history + (int)t.toks.size() : -1;
        q.blk = t.blks.empty() ? 0 : t.blks.back();
    }
    if (out) {
        for (size_t i = 0; i < t.toks.size(); i++) out[i] = t.toks[i];
        *cnt = (int)t.toks.size();
    } else {
        q.pipeline_out.insert(q.pipeline_out.end(), t.toks.begin(), t.toks.end());
    }
    if (t.bad) fault(s, "batch step (pipeline)", (int)q.hist.size());
}

inline void FE::pipeline_settle() {
    if (!pipeline_engine || pipeline_settling) return;
    pipeline_settling = true;
    {
        WaitMon wm(this, "mode B decode settle (bg_stop)");
        pipeline_engine->bg_stop([&](int s, PpEngine::BgTake& t) { pipeline_take(s, t, nullptr, nullptr); });
    }
    pipeline_settling = false;
}

inline Conv* FE::conv_by_id(int id) {
    for (auto& c : convs)
        if (c.id == id) return &c;
    return nullptr;
}

inline FE::Pf* FE::prompt_of(int slot) {  // the prompt in flight on slot (slot < 0 or one exposed slot: the newest)
    if (pfs.empty()) return nullptr;
    if (slot < 0 || !many_slots) return &pfs.back();
    for (auto& x : pfs)
        if (x.slot == slot) return &x;
    return nullptr;
}

inline void FE::run(const char* tag) {
    speedy::fastcore::tl_serving = true;
    run_tag.store(tag);
    fc_diag::job_tag().store(tag);
    if (pipeline_engine) {  // the stage threads (one per card); the bound slot first (the prefill flow re-binds between micro-batches)
        const unsigned g = wake_workers();
        job_started.store(now_ns());
        const int cslot = cs, cbase = cs < (int)sl.size() ? sl[cs].base : 0;
        const bool rb = !sl.empty();
        pipeline_engine->all([&](int r, CardCore* w) {
            if (rb) w->use_slot(cslot, cbase);
            job(r);
            finished_job[r].store(g);
        });
        job_started.store(0);
        fc_diag::job_tag().store(nullptr);
        return;
    }
    {
        job_started.store(now_ns());  // (before the gate: a registration that never returns must be seen by the watch too)
        fc_drv::Step gate;  // (no host-memory registration while the ranks launch: drv_gate.h)
        done.store(0);
        const unsigned g = wake_workers();
        job(0);
        finished_job[0].store(g);
        while (done.load(std::memory_order_acquire) != ng - 1) std::this_thread::yield();
        job_started.store(0);
    }
    fc_diag::job_tag().store(nullptr);
    // KV in RAM (lazy pinning): a release a launch found due, now that no rank is in a step (the workers are idle)
    for (int r = 0; r < ng; r++)
        if (W[r]->kvh_release_due()) {
            WaitMon mon(this, "kv_host_release");  // (the run() monitor covers the gate wait and the unregister)
            fc_drv::Reg g;
            W[r]->kv_host_release();
        }
}

inline void FE::start_monitor() {
    for (auto& x : finished_job) x.store(0);
    double tmo = options().stuck_card_s.or_(120.0);
    if (!options().stuck_card_s.set && (env_str("CUDA_INJECTION64_PATH") || env_str("NV_COMPUTE_PROFILER_PERFWORKS_DIR"))) {
        fprintf(stderr, "[fastcore] a CUDA profiler / sanitizer is attached: the run() monitor is off (SPEEDY_FC_RUN_TIMEOUT_S "
                "turns it on)\n");
        tmo = 0;
    }
    if (!(tmo > 0) || ng > 16) return;
    mon = std::thread([this, tmo] {
        while (!quit.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            const long long t0 = job_started.load();
            if (!t0 || (now_ns() - t0) / 1e9 < tmo) continue;
            if (traced()) continue;  // a debugger holds the process (breakpoint): no stall
            const unsigned g = go.load();
            std::string late;
            for (int r = 0; r < ng; r++)
                if (finished_job[r].load() != g) late += " " + std::to_string(r) + " (GPU" + std::to_string(devs[r]) + ")";
            if (job_started.load() != t0) continue;  // it finished meanwhile
            char what[512];
            snprintf(what, sizeof what, "engine job '%s' not finished after %.0f s (SPEEDY_FC_RUN_TIMEOUT_S); ranks still in it:%s. "
                     "A rank stuck in a CUDA call means the driver or a GPU stalled: check `dmesg` for Xid lines",
                     run_tag.load(), (now_ns() - t0) / 1e9, late.empty() ? " none (rank 0's own wait)" : late.c_str());
            fflush(stdout);
            fc_wd_host_timeout(what);
        }
    });
}

// the single-sequence path works on slot s from now on
inline void FE::bind(int s) {
    drain();
    const int b = sl[s].base;
    job = [&](int r) { W[r]->use_slot(s, b); };
    run("bind");
    if (s != cs) {  // the lookup history on the devices belonged to the previous slot
        sl[s].lookup_old = true; sl[s].ck = -1;  // (dropping ck keeps the text the server has given so far)
        lookup_next = 0;
        prev_lk = false;
    }
    cs = s;
}

// trunk forward of toks at pos (n-gram rows from hist + toks; toks are appended to hist)
inline int FE::forward(const std::vector<int>& toks, int pos) {
    const int m = toks.size();
    auto& hist = S().hist;
    for (int i = 0; i < m; i++) {
        hist.push_back(toks[i]);
        ngram_row(ht, hist, (int)hist.size() - 1, ple.data() + (size_t)i * H);
    }
    if (pipeline_engine) {  // through the stages in order (the bound slot bound in each stage's task)
        std::vector<int> o(MAXM);
        pipeline_engine->forward(toks.data(), pos, m, ple.data(), o.data(), -1, 0, cs, sl[cs].base);
        outs = o;
        return outs[m - 1];
    }
    job = [&, m, pos](int r) {
        std::vector<int> o(MAXM);
        W[r]->forward(toks.data(), pos, m, ple.data(), o.data(), nullptr, -1);
        if (r == 0) outs = o;
    };
    run("forward");
    return outs[m - 1];
}

inline int FE::mtp(const std::vector<int>& toks, int pos, bool chain) {
    const int m = toks.size();
    if (pipeline_engine) return pipeline_engine->mtp(toks.data(), pos, m, chain, cs, sl[cs].base);
    job = [&, m, pos, chain](int r) {
        std::vector<int> o(MAXM);
        W[r]->forward_mtp(toks.data(), pos, m, chain, o.data());
        if (r == 0) outs = o;
    };
    run("mtp");
    return outs[m - 1];
}

inline unsigned FE::take_nf() {
    unsigned m = 0;
    std::mutex mm;
    each([&](CardCore* w) { const unsigned x = w->take_nf(); std::lock_guard<std::mutex> l(mm); m |= x; }, "take_nf");
    return m;
}

inline void FE::fault(int s, const char* what, int pos) {
    Slot& q = sl[s];
    char b[640];
    snprintf(b, sizeof b, "non-finite values in the forward (%s, slot %d, position %d, %zu tokens, conversation %d)",
             what, s, pos, q.hist.size(), q.conv ? q.conv->id : -1);
    std::string env;
    for (const std::string& v : fc_os::env_all())
        if (v.compare(0, 10, "SPEEDY_FC_") == 0 || v.compare(0, 3, "FC_") == 0) env += " " + v;
    // what was decided at the start is no longer in the environment, so this line names it: without it the fault could
    // not be repeated
    char dec[160];
    snprintf(dec, sizeof dec, " | decided at start: lookup %s, mtp conf %s, pipeline hop %s, host link %.1f GB/s",
             W.empty() || !W[0]->lookup_on() ? "off" : "on", W.empty() || !W[0]->conf_on() ? "off" : "on",
             speedy::fastcore::pp_hop_p2p() ? "p2p" : "host", speedy::fastcore::pp_h2d_gbps(-1.0));
    fprintf(stderr, "[fastcore] FAULT %s: the request fails, its conversation is dropped, the server goes on (env:%s%s)\n", b,
            env.c_str(), dec);
    fflush(stderr);
    const int fmax = options().bad_steps_allowed;
    const size_t nk = std::min(q.hist.size(), (size_t)std::max(0, pos));
    const uint64_t key = guard_key(q.hist.data(), nk, pos, what);
    const GuardVerdict v = guard_note(fault_ev, now_ms(), key, fmax);
    if (v.repeat)
        fprintf(stderr, "[fastcore] GUARD: the same fault again (key %016llx: same %zu tokens, position %d, %s; %d times "
                        "within 5 minutes): counted once toward SPEEDY_FC_GUARD_MAX (%d distinct of %d)\n",
                (unsigned long long)key, nk, pos, what, v.hits, v.distinct, fmax);
    if (v.abort) {
        fprintf(stderr, "[fastcore] FATAL: %d distinct non-finite faults within 5 minutes (SPEEDY_FC_GUARD_MAX %d): shared "
                        "state is likely corrupt; exiting\n", v.distinct, fmax);
        fflush(stderr);
        fflush(stdout);
        fc_log::drain();
        abort();
    }
    // its conversation is forgotten at fc_release, because a caller may still hold pointers to it; until then the slot
    // gives no tokens
    q.pending = -1;
    q.fault = true;
    q.synced = true;
    if ((int)fault_text.size() < (int)sl.size()) fault_text.resize(sl.size());
    fault_text[s] = b;
}
