// Prompt workers: they compute a prompt beside the cards' decoding, split by position or by layers. A part of the
// session: included once, by session_tmp.cpp.

// SPEEDY_FC_PP_CP, two cards: 1 = split by position (each worker has all layers), 0 = split by layers. The first writes
// straight into the other card's memory, so it needs access both ways (FC_P2P=0 turns that off). Decided once in
// fc_create.
static bool g_cp_peer = false;
// without that access the workers exchange through page-locked host memory. By itself only on Windows, where such cards
// have none; elsewhere with SPEEDY_FC_CP_HOST=1. g_cp_ok: splitting by position is possible at all
static bool g_cp_host = false, g_cp_ok = false;
// Through host memory the workers and the decoding cards can block each other on Windows. There, one copy that waits
// (behind a kernel that polls, or an event) holds up all later copies of the process on that card. A worker's copies
// wait for the other worker's rows, the step's copies queue behind them, the other card's exchange polls for that step,
// and the other worker's copies queue behind that: a circle, seen every time with a long prompt beside two
// conversations. After FC_COLL_TIMEOUT_MS the engine gives up; a longer limit of the system does not help. So decoding
// and other prompts pause while the workers run, which take about half the time here, and a step launched ahead finishes
// first. SPEEDY_FC_CP_HOST_EXCL=0: off.
static bool workers_exclusive() {
    const bool on = options().prompt_workers_exclusive != 0;
    return g_cp_host && on && !speedy::fastcore::g_cp_pace.load(std::memory_order_relaxed);  // (no gate beside paced batches)
}
// the workers' driver thread has this slot's prompt (st 1), so asking for its progress needs no bind; h.st is read under
// its lock because that thread writes it
static bool workers_run(FE* e, int slot) {
    if (!e->prompt_stages || e->prompt_stages->slot != slot) return false;
    std::lock_guard<std::mutex> lk(e->prompt_stages->mu);
    return e->prompt_stages->st == 1 && e->prompt_stages->slot == slot;
}
// steps may be launched ahead while a prompt is in progress only when it is the single one and with the workers, not
// through host memory, where the cards rest between batches. Its start and its end clear what is under way.
// SPEEDY_FC_D3_AHEAD=0: off
static bool steps_beside_workers(FE* e, int slot) {
    const bool on = options().prompt_workers_ahead != 0;
    return on && e->prompt_stages && e->prompt_stages->cp && !g_cp_host && workers_run(e, slot);
}
static bool steps_beside_prompt(FE* e) {
    return e->pfs.empty() || (e->pfs.size() == 1 && steps_beside_workers(e, e->pfs.front().slot));
}
// The other way out of that circle: a layer is queued only after the other card's rows for it have arrived, so no queue
// ever waits for the other card. SPEEDY_FC_CP_PACE: 0 off, 1 for prompts that start while another conversation decodes,
// 2 for all.
static bool cp_others_decode(FE* e, int slot) {
    for (int s = 0; s < (int)e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (s != slot && q.active && !q.paused) return true;
    }
    return false;
}
static bool cp_pace_for(FE* e, int slot) {
    const int mode = options().prompt_workers_pace;
    if (!g_cp_host || mode <= 0) return false;
    return mode >= 2 || cp_others_decode(e, slot);
}
// Lets the cards work for another slot (-1: any) while the workers have a prompt, as long as the object lives.
// SPEEDY_FC_CP_YIELD_BATCHES=n: the workers stop after n more batches, so the others wait for about one batch; 0: after
// the prompt. What the cards do here, a step launched ahead too, finishes before the workers go on.
struct CpHostHold {
    FE* e;
    bool held = false;
    static int& depth() { static thread_local int d = 0; return d; }  // (nested entry points: the outer one holds)
    CpHostHold(FE* fe, int slot, const char* what) : e(fe) {
        if (depth() > 0 || !e->prompt_stages || !e->prompt_stages->cp || !workers_exclusive()) return;
        PpHy& h = *e->prompt_stages;
        if (h.st != 1 || h.slot == slot) return;
        const int yb = options().prompt_workers_turn;
        const double t0 = FE::now_ms();
        if (yb > 0) {
            speedy::fastcore::cp_gate_acquire(yb);
            held = true;
            depth()++;
        } else {
            std::unique_lock<std::mutex> lk(h.mu);
            h.cv.wait(lk, [&] { return h.st != 1; });
        }
        static int said = 0;
        if (said < 4 || e->log) {
            said++;
            fprintf(stderr, "[fastcore] D3 over host memory: %s waited %.0f ms for the context-parallel prefill (%s)\n", what,
                    FE::now_ms() - t0, yb > 0 ? "SPEEDY_FC_CP_YIELD_BATCHES" : "SPEEDY_FC_CP_HOST_EXCL");
        }
    }
    ~CpHostHold() {
        if (!held) return;
        depth()--;
        for (int r = 0; r < e->ng; r++) { cudaSetDevice(e->devs[r]); cudaDeviceSynchronize(); }
        speedy::fastcore::cp_gate_release();
    }
};
static bool cp_peer_ok(const std::vector<std::string>& devs) {
    if (devs.size() != 2 || !options().peer_access) return false;
    int a = 0, b = 0;
    const int d0 = std::stoi(devs[0]), d1 = std::stoi(devs[1]);
    if (d0 == d1) return false;
    if (cudaDeviceCanAccessPeer(&a, d0, d1) != cudaSuccess || cudaDeviceCanAccessPeer(&b, d1, d0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return a && b;
}
static bool split_by_position() {
    static const int dflt = 1;
    // (the workers know only the batch that runs each layer over all rows: a switch that turns that off turns them off
    // here, not at the first long prompt)
    static const bool on = options().prompt_workers.or_(dflt) != 0 && [] {
        const char* off = CardCore::pf1r_env_off();
        if (!off) return true;
        fprintf(stderr, "[fastcore] context-parallel prefill (D3) off: %s disables the one-rank prefill trunk the C workers run\n", off);
        return false;
    }();
    return on && g_cp_ok;
}
// The memory each worker needs, the same numbers for every decision and log line: what stays free while the cards load
// (SPEEDY_FC_CP_HOLD_GB), and its band of K / V, rows and ring. The band is lent by the KV pool when that has room, else
// it is the worker's own.
static double worker_kept_bytes() { return options().prompt_workers_hold_gb * 1e9; }
static double worker_band_bytes(long long cp_ctx, int ng) {
    return (double)CardCore::stage_arena_bytes(0, LAYERS, true, true, (int)cp_ctx, ng, options().prompt_workers_batch);
}
// ---------------------------------------------------------------- SPEEDY_FC_PAR=pp_prefill: per-request hybrid (PpHy)
// copy rate into card `dst` from pinned host memory (src < 0) or from card src (peer copy), bytes / s; 0 on failure
static double measured_link(int dst, int src) {
    const size_t n = (size_t)64 << 20;
    void *d = nullptr, *h = nullptr;
    CUDA_CHECK(cudaSetDevice(dst));
    if (cudaMalloc(&d, n) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    bool ok = true;
    if (src < 0) ok = cudaHostAlloc(&h, n, cudaHostAllocPortable) == cudaSuccess;
    else { CUDA_CHECK(cudaSetDevice(src)); ok = cudaMalloc(&h, n) == cudaSuccess; CUDA_CHECK(cudaSetDevice(dst)); }
    double gbs = 0;
    if (ok) {
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyDefault));  // (warm-up)
        CUDA_CHECK(cudaEventRecord(a, 0));
        for (int i = 0; i < 4; i++) CUDA_CHECK(cudaMemcpyAsync(d, h, n, cudaMemcpyDefault, 0));
        CUDA_CHECK(cudaEventRecord(b, 0));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        gbs = ms > 0 ? 4.0 * n / (ms * 1e-3) : 0;
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
    }
    (void)cudaGetLastError();
    if (h) { if (src < 0) cudaFreeHost(h); else { cudaSetDevice(src); cudaFree(h); cudaSetDevice(dst); } }
    cudaFree(d);
    return gbs;
}

// false: the D3 C workers ran out of device memory while loading (); the caller serves plain TP2
static bool pp_hybrid_init(FE* e, const std::string& model, const std::vector<int>& bounds, const std::vector<std::vector<int>>& cold,
                           const std::vector<float>& prior, const std::vector<int>& draft_ids) {
    (void)model;
    PpHy* h = new PpHy;
    h->bounds = bounds;
    if (e->ng == 2 && split_by_position()) {  // two full-layer C workers with views of the TP ranks
        h->cp = true;
        std::vector<const CardCore*> vw(e->W.begin(), e->W.end());
        Plan pl = make_plan(1, std::vector<double>(1, 1.0))[0];
        pl.max_seqs = 1;
        struct CpResGuard { CpResGuard() { CardCore::set_cp_reserve(cp_smres()); } ~CpResGuard() { CardCore::set_cp_reserve(0); } };
        std::optional<CpResGuard> cp_res_guard;  // (reset on any exit)
        cp_res_guard.emplace();
        // when a worker finds no memory while loading (another program took it, or SPEEDY_FC_CP_FIT=0 on small cards),
        // this throws and the process lives: the cards are loaded and serve without workers. These free all they had,
        // and fc_create gives it to the expert caches
        struct OomThrow { OomThrow() { CardCore::set_load_oom_throw(true); } ~OomThrow() { CardCore::set_load_oom_throw(false); } };
        try {
            OomThrow ot;
            for (int r = 0; r < 2; r++) {
                CUDA_CHECK(cudaSetDevice(e->devs[r]));
                Comm c1 = comm_create(1, ARU_MAX * H, H);
                c1.dev[0] = e->devs[r];
                CardCore* c = new CardCore(pl, e->devs[r], c1, (int)e->cp_ctx);
                h->S.push_back(c);
                c->set_cold(cold);
                c->set_expert_prior(prior);
                c->set_draft_vocab(draft_ids);
                c->set_views(vw, r);
                c->set_arena(e->W[r]);
                c->load(e->st, e->ht, &e->mst);
                c->alloc_state();
                c->set_ngram(e->ngd);
                c->use_slot(0, 0);
                c->reset();
            }
        } catch (const std::bad_alloc&) {
            (void)cudaGetLastError();
            const int dv = h->S.empty() ? e->devs[0] : h->S.back()->device();
            size_t freed = 0;
            for (CardCore* c : h->S) freed += c->release_failed_load();  // (the objects stay: no destructor, nothing points at them)
            for (int r = 0; r < 2; r++) freed += fc_ws_release_more(e->devs[r]);  // (their workspace reservations)
            g_cp_part_live.store(false, std::memory_order_relaxed);  // (no C worker holds a partition)
            fprintf(stderr, "[fastcore] D3 off: the context-parallel workers ran out of device memory while loading (GPU%d); their "
                    "%.2f GB freed, every prompt prefills in plain TP2\n", dv, freed / 1e9);
            delete h;
            return false;
        }
        cp_res_guard.reset();
        h->S[0]->cp_link(h->S[1]);
        h->S[1]->cp_link(h->S[0]);
        for (int r = 0; r < 2; r++) h->S[r]->cp_band_init(e->W[r]);
        // the prompt's last block-input rows from the context-parallel workers into both TP ranks' drafters
        CardCore::dfl_cp_setup(e->W.data(), h->S.data());
        // checkpoints inside such a prompt: each worker keeps a copy of its state on the card at the ends of the batches
        // that are checkpoints. SPEEDY_FC_CP_CKPT=0: only the prompt's end is kept
        if (options().prompt_workers_checkpoints) {
            bool ok = true;
            for (int r = 0; r < 2; r++) ok = h->S[r]->cp_snap_init() && ok;
            if (!ok) for (int r = 0; r < 2; r++) h->S[r]->cp_snap_free();
            fprintf(stderr, "[fastcore] CP hybrid: D3 checkpoints %s (SPEEDY_FC_CP_CKPT; state copy %.0f MB per card, in the C worker's memory)\n",
                    ok ? "on" : "off: no room for the state copy", h->S[0]->cp_snap_bytes() / 1048576.0);
        }
        const long long thr = std::max<long long>(options().prompt_workers_from, 2 * PFM + 1);  // (TP2 / D3 5.6K 423-436 / 456, 6.1K 433-516 / 459, 6.7K 471-512 / 465 ms)
        h->thr = thr;
        // While another slot decodes, the workers take shorter prompts too. Without them the prompt's pieces alternate
        // with the others' steps and its first token comes much later (2 decoding: 5K tokens 757 -> 498 ms, 7K 1137 ->
        // 526 ms; the others' gaps grow from 6.7 to 16.5 ms meanwhile). SPEEDY_FC_CP_MIN_TOKENS_BUSY=n: another limit;
        // 0: the same as without load.
        {
            const long long tb = options().prompt_workers_from_busy.or_(2 * PFM + 1);
            h->rows_when_busy = tb > 0 ? std::max<long long>(tb, 2 * PFM + 1) : -1;
        }
        h->cp_ctx = e->cp_ctx;
        fprintf(stderr, "[fastcore] CP hybrid: context-parallel prefill on GPU%d + GPU%d (C workers %.2f / %.2f GB), prompts with >= %lld "
                "uncached tokens (SPEEDY_FC_CP_MIN_TOKENS), >= %lld while another conversation decodes (SPEEDY_FC_CP_MIN_TOKENS_BUSY)\n",
                e->devs[0], e->devs[1], h->S[0]->weight_gb(), h->S[1]->weight_gb(), h->thr, h->rows_when_busy >= 0 ? h->rows_when_busy : h->thr);
        {  // (both thresholds)
            const long long tb = h->rows_when_busy >= 0 ? h->rows_when_busy : h->thr;
            if (h->cp_ctx <= std::min(h->thr, tb))
                fprintf(stderr, "[fastcore] CP hybrid: SPEEDY_FC_CP_MAX_CTX %lld <= the D3 thresholds (%lld idle, %lld busy): no prompt takes D3\n",
                        h->cp_ctx, h->thr, tb);
            else if (h->cp_ctx <= std::max(h->thr, tb))
                fprintf(stderr, "[fastcore] CP hybrid: SPEEDY_FC_CP_MAX_CTX %lld <= SPEEDY_FC_CP_MIN_TOKENS%s %lld: D3 only %s\n", h->cp_ctx,
                        tb > h->thr ? "_BUSY" : "", std::max(h->thr, tb),
                        tb > h->thr ? "on an otherwise idle server" : "while another conversation decodes");
        }
        if (h->cp_ctx < e->ctx)
            fprintf(stderr, "[fastcore] CP hybrid: prompts of up to %lld tokens (SPEEDY_FC_CP_MAX_CTX); longer ones prefill TP2 (context %d)\n",
                    h->cp_ctx, e->ctx);
        e->prompt_stages = h;
        return true;
    }
    // the stages hold one sequence (slot 0); SPEEDY_FC_MAX_SEQS sizes the TP ranks' slots
    std::vector<const CardCore*> views(e->W.begin(), e->W.end());
    h->S = pp_make_stages(e->devs, bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd, views, 1);
    int maxb = 0;
    for (CardCore* w : h->S) maxb = std::max(maxb, w->pf_batch());
    h->pp = new PpEngine(h->S, std::max(maxb, MAXP));
    h->pp->all([](int, CardCore* w) { w->use_slot(0, 0); w->reset(); });
    // link rates for the pick (the startup probe; SPEEDY_FC_TEST_LINK_GBPS emulation: its rate)
    double h2d = 1e30, peer = 1e30;
    for (int r = 0; r < e->ng; r++) {
        h2d = std::min(h2d, measured_link(e->devs[r], -1));
        if (r) peer = std::min(peer, measured_link(e->devs[r], e->devs[r - 1]));
    }
    const double emu = env_double("SPEEDY_FC_TEST_LINK_GBPS", 0.0) * 1e9;
    if (emu > 0 && env_int("SPEEDY_FC_TEST_LINK_HOST", 0)) h2d = std::min(h2d, emu);
    double xlink = e->comm.p2p ? peer : h2d / 2;  // host-staged exchanges: D2H then H2D
    if (emu > 0) xlink = std::min(xlink, emu);
    pp_set_h2d_probe(h2d / 1e9);
    fc_stages::TpModel tm;
    tm.h2d = h2d;
    tm.xlink = xlink;
    tm.host = 0;
    for (CardCore* w : e->W) tm.host = std::max(tm.host, (double)w->cold_bytes());
    tm.B = pf_batch_all(e->W) - PFM;
    tm.u = options().prompt_ms_per_row.or_(e->ng == 2 ? 0.157 : 0.145);  // ms per row and pass (fit: 90K, real link)
    tm.xb = e->ng == 2 ? 555e3 : 555e3 * 2.0 / 3.0;
    const double cx = options().prompt_stages_cost;  // planner -> measured (mode B 3 cards 90K: 9.3 s vs 13.8 s model)
    auto tp_ms = [&](long long p) { return fc_stages::tp_prefill_ms(tm, p); };
    auto pp_ms = [&](long long p) { double w = 0; pp_microbatch(h->S, bounds, p, &w); return cx * w + 30.0; };  // + the state hand-over
    if (options().prompt_stages_from.set) h->thr = options().prompt_stages_from.or_(-1);
    else h->thr = fc_stages::pp_threshold(tp_ms, pp_ms, std::max(8192, e->ctx), options().prompt_stages_margin);
    fprintf(stderr, "[fastcore] PP hybrid: %d prefill stages (layers", e->ng);
    for (int s2 = 0; s2 < e->ng; s2++) fprintf(stderr, " %d-%d", bounds[s2], bounds[s2 + 1] - 1);
    fprintf(stderr, "), shared expert views; links: host -> card %.1f GB/s, card -> card %.1f GB/s, TP exchanges %.1f GB/s%s\n", h2d / 1e9,
            peer / 1e9, xlink / 1e9, emu > 0 ? " (emulated)" : "");
    for (long long p : {8192LL, 32768LL, 90000LL})
        fprintf(stderr, "[fastcore] PP hybrid model: %lldK tokens TP %.1f s (staging floor %.1f s, exchange floor %.1f s), pipelined %.1f s\n",
                p / 1024, tp_ms(p) / 1e3, fc_stages::tp_staging_floor_ms(tm, p) / 1e3, fc_stages::tp_exchange_floor_ms(tm, p) / 1e3, pp_ms(p) / 1e3);
    if (h->thr >= 0)
        fprintf(stderr, "[fastcore] PP hybrid: prompts with >= %lld uncached tokens prefill in the pipeline (SPEEDY_FC_PP_MIN_TOKENS overrides)\n", h->thr);
    else
        fprintf(stderr, "[fastcore] PP hybrid: the model never picks the pipeline on this machine (SPEEDY_FC_PP_MIN_TOKENS=n forces it)\n");
    for (size_t s2 = 0; s2 < h->S.size(); s2++)
        fprintf(stderr, "[fastcore] PP stage %zu GPU%d: %.2f GB, %.2f GiB free\n", s2, e->devs[s2], h->S[s2]->weight_gb(), h->S[s2]->free_bytes() / 1073741824.0);
    e->prompt_stages = h;
    return true;
}

static void take_checkpoint(FE* e, const FE::Pf& pf, int pos);
// 7: the prompt end (), 1: system end, 8: a message start (), 2: prompt end - 1, 3: periodic,
// 5: divergence point
static int checkpoint_kind(const FE* e, const FE::Pf& pf, int pos) {
    if (pos == pf.n) return 7;
    if (pos == pf.hint) return 1;
    if (std::find(pf.marks.begin(), pf.marks.end(), pos) != pf.marks.end()) return 8;
    return pos == pf.n - 1 ? 2 : e->ckpt_every > 0 && pos % e->ckpt_every == 0 ? 3 : 5;  // (0: none at fixed distances)
}
// The checkpoints of a prompt [t0, t1) with the workers; `inner`: those planned in it. The system part's end, the place
// where it left a known text and the message starts cut the batches, unless a side would get too few rows. Those at
// fixed distances move back to the end of the batch before, and only the last ckpt_keep count. The worker that ran the
// batch copies the state into a host blob in the usual layout, so any later prompt can resume there.
// SPEEDY_FC_CP_CK_CHECK=1, a test: also for the last batch, compared byte for byte with the slot's state.
static void cp_ck_plan(FE* e, FE::Pf& pf, const std::vector<int>& inner, int t0, int t1) {
    PpHy& h = *e->prompt_stages;
    h.ck = CpCk{};
    h.checkpoint_compare.reset();
    pf.checkpoint_states.clear();
    pf.checkpoint_at.clear();
    pf.ckk.clear();
    static const bool chk = options().check_worker_checkpoints != 0;
    Conv* conv = e->sl[pf.slot].conv;
    if (!h.S[0]->cp_snap_on() || !h.S[1]->cp_snap_on() || !e->budget || !conv || (inner.empty() && !chk)) return;
    // priority of a kind: the system end, then a message start, then the divergence point, periodic last
    auto pr = [](int k) { return k == 1 ? 0 : k == 8 ? 1 : k == 5 ? 2 : 3; };
    std::vector<int> stops;
    {  // the cuts by priority: a stop keeps > PFM rows to the range ends and to every stop taken before it
        std::vector<std::pair<int, int>> cand;  // (priority, position)
        for (int c : inner) if (checkpoint_kind(e, pf, c) != 3) cand.push_back({pr(checkpoint_kind(e, pf, c)), c});
        std::sort(cand.begin(), cand.end());
        for (auto& [q, c] : cand) {
            bool ok = c - t0 > PFM && t1 - c > PFM;
            for (int a : stops) ok = ok && std::abs(c - a) > PFM;
            if (ok) stops.push_back(c);
        }
        std::sort(stops.begin(), stops.end());
    }
    bool cuts_ok = true;
    std::vector<int> cuts = cp_cuts(h.S[0], h.S[1], t0, t1, h.mtp, (long long)pf.n + 8, stops, &cuts_ok);
    if (!cuts_ok) {  // a range the batch rules cannot cut: no stops (the cuts as without checkpoints), moved states only
        stops.clear();
        cuts = cp_cuts(h.S[0], h.S[1], t0, t1, h.mtp, (long long)pf.n + 8, stops);
    }
    struct Want { int pos, kind; bool moved; };
    std::vector<Want> want;
    int moved_ex = 0;  // system ends / message starts / divergence points not cut exactly (logged)
    for (int c : inner) {
        const int k = checkpoint_kind(e, pf, c);
        if (std::find(cuts.begin(), cuts.end(), c) != cuts.end()) { want.push_back({c, k, false}); continue; }
        moved_ex += k != 3;
        int best = -1;
        for (int x : cuts) if (x <= c && x > t0 && x < t1) best = x;
        // moved: a system end is no longer one (5, not pinned); a message start stays in its own quota (8)
        if (best >= e->ckpt_min) want.push_back({best, k == 1 ? 5 : k, true});
    }
    // one state per position: an exact one before a moved one, then by priority; at most ckpt_keep periodic ones (the last)
    std::sort(want.begin(), want.end(), [&](const Want& a, const Want& b) {
        return a.pos != b.pos ? a.pos < b.pos : a.moved != b.moved ? !a.moved : pr(a.kind) < pr(b.kind);
    });
    {
        std::vector<Want> w2;
        for (auto& x : want)
            if (w2.empty() || w2.back().pos != x.pos) w2.push_back(x);
        int np3 = 0;
        for (auto& x : w2) np3 += x.kind == 3;
        want.clear();
        for (auto& x : w2) {
            if (x.kind == 3 && np3-- > e->ckpt_keep) continue;
            want.push_back(x);
        }
    }
    if (moved_ex) {
        static int said = 0;
        if (said++ < 16)
            fprintf(stderr, "[fastcore] CP: slot %d: %d system-end / message-start / divergence checkpoints moved to a batch end "
                    "(within %d rows of another or of the range end)\n", pf.slot, moved_ex, PFM);
    }
    std::vector<size_t> sizes(e->ng);
    e->job = [&](int r) {
        std::vector<CardCore::Piece> ps;
        e->W[r]->state_sizes_of(pf.slot, false, ps);
        sizes[r] = FE::bytes_of(ps);
    };
    e->run("cp_ck_sizes");
    const int nb = (int)cuts.size() - 1;
    std::vector<int> idx(nb, -1);
    for (auto& x : want) {
        const int j = (int)(std::find(cuts.begin(), cuts.end(), x.pos) - cuts.begin()) - 1;  // the batch that ends there
        if (j < 0 || j >= nb - 1) continue;
        if (auto st = e->take_piece<State>(sizes, conv)) {
            idx[j] = (int)pf.checkpoint_states.size();
            pf.checkpoint_states.push_back(st);
            pf.checkpoint_at.push_back(x.pos);
            pf.ckk.push_back(x.kind);
        }
    }
    // the test blob goes last in `blobs` below, at index pf.checkpoint_states.size()
    if (chk)
        if (auto st = e->take_piece<State>(sizes, nullptr)) { idx[nb - 1] = (int)pf.checkpoint_states.size(); h.checkpoint_compare = st; }
    h.ck.cuts = cuts;
    h.ck.snap.assign(nb, 0);
    for (int j = 0; j < nb; j++) h.ck.snap[j] = idx[j] >= 0;
    std::vector<std::shared_ptr<State>> blobs = pf.checkpoint_states;
    if (h.checkpoint_compare) blobs.push_back(h.checkpoint_compare);
    std::vector<CardCore*> W = e->W;
    h.ck.out = [blobs, idx, W](int j, CardCore* w) {
        State& st = *blobs[idx[j]];
        for (size_t r = 0; r < W.size(); r++) {
            const size_t o = w->cp_ck_out(W[r], st.p[r], st.n[r]);
            CHECK(o == st.n[r], "fastcore: D3 checkpoint of rank %zu: %zu of %zu bytes (layout)", r, o, st.n[r]);
        }
    };
}
// after the hand-over (the slot's hist covers [0, t1)): the D3 checkpoints into the conversation (as pipeline_finish)
static void cp_ck_finish(FE* e, FE::Pf& pf) {
    PpHy& h = *e->prompt_stages;
    {  // (the oldest message starts make way for the new ones once these exist)
        int m = 0;
        for (int k : pf.ckk) m += k == 8;
        if (m && e->sl[pf.slot].conv) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - m);
    }
    for (size_t k = 0; k < pf.checkpoint_at.size(); k++) {
        auto& st = pf.checkpoint_states[k];
        st->pos = pf.checkpoint_at[k];
        st->pend = false;
        st->prev_m = 0;
        st->kind = pf.ckk[k];
        if (archive_checked()) { st->sum = archive_sum(*st); st->sealed = true; e->archive_verify(*st, "async checkpoint", -1); }
        e->add_ck(e->sl[pf.slot].conv, st);
        if (st->kind == 1) e->pin_beginning(pf.slot, st->pos, st);
    }
    if (h.checkpoint_compare) {
        auto tp = e->save_state(pf.slot, false, 2, FE::ROOM_NONE);
        size_t diff = 0, tot = 0;
        if (tp)
            for (int r = 0; r < e->ng; r++) {
                CHECK(tp->n[r] == h.checkpoint_compare->n[r], "fastcore: SPEEDY_FC_CP_CK_CHECK sizes");
                for (size_t b = 0; b < tp->n[r]; b++) diff += tp->p[r][b] != h.checkpoint_compare->p[r][b];
                tot += tp->n[r];
            }
        fprintf(stderr, "[fastcore] D3 checkpoint check at %d: %s (%zu of %zu bytes differ)\n", h.t1, !tp ? "no room" : diff ? "MISMATCH" : "equal", diff, tot);
        h.checkpoint_compare.reset();
    }
    if (e->log && !pf.checkpoint_at.empty()) {
        fprintf(stderr, "[fastcore] CP: slot %d checkpoints at", pf.slot);
        for (size_t k = 0; k < pf.checkpoint_at.size(); k++) fprintf(stderr, " %d (kind %d)", pf.checkpoint_at[k], pf.ckk[k]);
        fprintf(stderr, "\n");
    }
    pf.checkpoint_states.clear();
    pf.checkpoint_at.clear();
    pf.ckk.clear();
    h.ck = CpCk{};
}
// the driver thread: takes the rows [t0, t1) through the workers or stages, each batch's K / V goes to the slot at once.
// The length from which a prompt on `slot` goes there: shorter while another slot decodes. One thread decides for all
// cards
static long long pp_thr(FE* e, int slot) {
    const PpHy& h = *e->prompt_stages;
    if (!h.cp || h.thr < 0 || h.rows_when_busy < 0 || h.rows_when_busy == h.thr) return h.thr;  // (a higher one counts too)
    for (int s = 0; s < (int)e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (s == slot || !q.active || q.paused) continue;
        bool pf = false;
        for (const FE::Pf& x : e->pfs) pf |= x.slot == s;
        if (!pf) return h.rows_when_busy;
    }
    return h.thr;
}

static void pp_start(FE* e, FE::Pf& pf) {
    PpHy& h = *e->prompt_stages;
    CardCore::pp_hold_begin();  // (no expert-group chunk moves while the stages run: they read the TP ranks' groups)
    const int n = pf.n, i = pf.i;
    int t1 = n - 1;
    h.mtp = e->k > 0;
    // a checkpoint too near the prompt's end cannot end a batch: the workers then stop there and the cards compute the
    // rest and save it, which an agent's long system part with a short question needs. Only where the workers save
    // checkpoints, and never below SPEEDY_FC_CP_MIN_TOKENS rows for them
    if (h.cp && h.S[0]->cp_snap_on() && e->budget && e->sl[pf.slot].conv)
        for (int c : pf.cks)
            if (c > i + 2 * PFM && c - i >= h.rows_limit && c < t1 && t1 - c <= PFM && checkpoint_kind(e, pf, c) != 3) { t1 = c; break; }
    // with stages no checkpoints inside the range, because the slot has no state there, only the prompt's end - 1; the
    // workers split by position save theirs (cp_ck_plan)
    std::vector<int> inner;
    while (!pf.cks.empty() && pf.cks.front() < t1) {
        if (pf.cks.front() > i) inner.push_back(pf.cks.front());
        pf.cks.erase(pf.cks.begin());
    }
    if (h.cp) {  // the reused prefix [0, i) from the TP slot into both C workers, then the driver
        const int base = e->sl[pf.slot].base;
        for (CardCore* w : h.S) { w->use_slot(0, 0); w->reset(); w->kv_claim(n); }
        e->job = [&](int r) { e->W[r]->kv_claim(n); };  // the TP slot's rows [0, n) out of the expert cache
        e->run("cp_start");
        for (CardCore* t : e->W) t->sync();  // (the slot's workspace copies landed before the gather reads them)
        if (i > 0) for (CardCore* w : h.S) w->cp_gather(e->W, i, base);
        h.toks = pf.ids;
        cp_ck_plan(e, pf, inner, i, t1);
        h.slot = pf.slot;
        h.t0 = i;
        h.t1 = t1;
        h.mb = 0;
        h.t_start = FE::now_ms();
        h.st = 1;
        e->pp_idle_polls = 0;
        if (h.drv.joinable()) h.drv.join();
        h.drv = std::thread([e, &h] {
            const CpOut co = cp_prefill(h.S[0], h.S[1], h.toks.data(), (int)h.toks.size(), h.t0, h.t1, h.mtp, false,
                                        [e, &h](int t0, int m, bf16* o) { ngram_rows(e->ht, h.toks, t0, m, o); }, (long long)h.toks.size() + 8,
                                        h.ck.cuts.empty() ? nullptr : &h.ck);
            h.res.batches = co.batches;
            h.res.part = co.part_batches;
            {
                std::lock_guard<std::mutex> lk(h.mu);
                h.st = 2;
            }
            h.cv.notify_all();
        });
        if (e->log) fprintf(stderr, "[fastcore] CP: slot %d prompt rows [%d, %d) context-parallel (%d reused), %zu batches, %zu checkpoints\n",
                            pf.slot, i, t1, i, h.ck.cuts.empty() ? (size_t)0 : h.ck.cuts.size() - 1, pf.checkpoint_at.size());
        return;
    }
    h.pp->all([&](int, CardCore* w) { w->use_slot(0, 0); w->reset(); w->kv_claim(n); });
    pp_xfer_prepare(h.S, e->W, n);  // the TP slot's rows [0, n) out of the expert cache, states in the workspaces
    h.xf = new PpXfer(h.S, e->W);
    if (i > 0) {  // the reused prefix [0, i) of the TP slot (KV + state at i) onto the stages first
        h.xf->kv(0, i, h.mtp, 1);
        h.xf->state(h.mtp, 1);
        h.xf->wait();
    }
    h.toks = pf.ids;
    h.slot = pf.slot;
    h.t0 = i;
    h.t1 = t1;
    h.mb = pp_microbatch(h.S, h.bounds, t1 - i);
    h.t_start = FE::now_ms();
    h.st = 1;
    e->pp_idle_polls = 0;
    if (h.drv.joinable()) h.drv.join();
    h.drv = std::thread([e, &h] {
        std::vector<PpEngine::PfJob> jobs(1);
        PpEngine::PfJob& jb = jobs[0];
        jb.slot = 0;
        jb.base = 0;
        jb.prompt = h.toks.data();
        jb.np = h.t1;
        jb.nknown = (int)h.toks.size();
        jb.start = h.t0;
        jb.mtp = h.mtp;
        jb.xf = h.xf;
        jb.ngram = [e, &h](int t0, int m, bf16* o) { ngram_rows(e->ht, h.toks, t0, m, o); };
        h.res = h.pp->prefill_many(jobs, h.mb)[0];
        {
            std::lock_guard<std::mutex> lk(h.mu);
            h.st = 2;
        }
        h.cv.notify_all();
    });
    if (e->log)
        fprintf(stderr, "[fastcore] PP: slot %d prompt rows [%d, %d) in the pipeline (%d reused), micro-batch %d\n", pf.slot, i, t1, i, h.mb);
}
// after the driver: the state at t1 goes to the slot, and the cards run the prompt's last row
static void pp_finish(FE* e, FE::Pf& pf) {
    PpHy& h = *e->prompt_stages;
    e->workers_rest();
    for (CardCore* w : h.S) w->sync();
    for (CardCore* t : e->W) t->sync();
    size_t mv = 0;
    if (h.cp) {  // the slot's rows [t0, t1) + the state at t1 into the TP ranks (S[0] ran the last batch)
        const int base = e->sl[pf.slot].base;
        for (int r = 0; r < e->ng; r++) e->W[r]->cp_handover(h.S[0], h.t1, base, h.t0);
        for (int r = 0; r < e->ng; r++) h.S[r]->cp_release(e->W[r]);
        for (int r = 0; r < e->ng; r++) e->W[r]->dfl_ext_end(h.t0, h.t1, true);  // the drafter's context
    } else {
    h.xf->state(h.mtp, 0);
    h.xf->wait();
    mv = h.xf->moved();
    delete h.xf;
    h.xf = nullptr;
    for (int r = 0; r < e->ng; r++) e->W[r]->dfl_ext_end(h.t0, h.t1, false);  // (no rows: holes, the slot bound)
    }
    for (int r = 0; r < e->ng; r++) e->W[r]->set_slot_prev_m(pf.slot, 0);
    auto& hist = e->sl[pf.slot].hist;
    for (int j = h.t0; j < h.t1; j++) hist.push_back(pf.ids[j]);
    pf.i = h.t1;
    if (h.cp) cp_ck_finish(e, pf);  // the C workers' checkpoints into the conversation
    const double ms = FE::now_ms() - h.t_start;
    if (h.cp)  // (D3 has no micro-batch size / pipeline fill: its batch count and the threshold it was judged by)
        fprintf(stderr, "[fastcore] PP: slot %d %d prompt tokens context-parallel (D3): %.0f ms (%.0f tok/s; %d batches, threshold %lld)%s\n",
                pf.slot, h.t1 - h.t0, ms, (h.t1 - h.t0) / std::max(ms, 1.0) * 1e3, h.res.batches, h.rows_limit,  // (no hand-over size, it is counted on the mode-A path only)
                cp_smres() > 0 && h.res.part >= 0 ? (" (" + std::to_string(h.res.part) + " C batch-halves with SMs kept for decode)").c_str() : "");
    else
    fprintf(stderr, "[fastcore] PP: slot %d %d prompt tokens in the pipeline: %.0f ms (%.0f tok/s; %d batches of <= %d rows, fill %.0f ms), "
            "%.0f MB handed over%s\n", pf.slot, h.t1 - h.t0, ms, (h.t1 - h.t0) / std::max(ms, 1.0) * 1e3, h.res.batches, h.mb, h.res.fill_ms, mv / 1e6,
            h.cp && cp_smres() > 0 && h.res.part >= 0 ? (" (" + std::to_string(h.res.part) + " C batch-halves with SMs kept for decode)").c_str() : "");
    h.res.part = -1;  // (printed only for the D3 run that set it)
    h.st = 0;
    CardCore::pp_hold_end();
    h.slot = -1;
    e->periods_limit = 0;  // the bands back to the pool
    e->update_periods();
    if (!pf.cks.empty() && pf.cks.front() == pf.i) {
        take_checkpoint(e, pf, pf.i);
        pf.cks.erase(pf.cks.begin());
    }
}
// whether pf would go to the workers or stages now, checked without changing anything; *thr: the length it was judged by
static bool workers_may_take(FE* e, const FE::Pf& pf, long long* thr_out) {
    const PpHy& h = *e->prompt_stages;
    if (h.st != 0 || h.thr < 0) return false;
    const int n = pf.n, i = pf.i;
    const long long thr = pp_thr(e, pf.slot);
    if (n - 1 - i < thr || n - 1 - i < PFM) return false;
    if (h.cp && n > h.cp_ctx) return false;  // beyond the C workers' context: TP
    const Slot& q = e->sl[pf.slot];
    if (!pf.dev.empty() || pf.picture_rows || q.con || e->W[0]->rope_shift(pf.slot)) return false;
    if (e->W[0]->slot_prev_m(pf.slot) != 0) return false;  // pending rows of a step: the TP path commits them first
    // a system part's end a short way ahead: the cards go there first. Without checkpoints of their own
    // (SPEEDY_FC_CP_CKPT=0 or no room) the workers cannot save it, so the cards go there however far it is
    const bool ck_lost = h.cp && !h.S[0]->cp_snap_on();
    for (int c : pf.cks)
        if (c == pf.hint && c > i && c < n - 1 && (c - i < thr || ck_lost)) return false;
    *thr_out = thr;
    return true;
}
// fc_prefill_more_slot's pipeline part: 0 (the pipeline has the prompt, not done), or -1 (the TP path runs this call)
static int pp_step(FE* e, FE::Pf& pf) {
    PpHy& h = *e->prompt_stages;
    if (h.st != 0 && h.slot == pf.slot) {
        if (h.st == 1) {
            std::unique_lock<std::mutex> lk(h.mu);
            // nothing decoded since the last poll: wait a little instead of spinning the scheduler
            if (e->pp_idle_polls++ > 0) h.cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return h.st != 1; });
            if (h.st == 1) return 0;
        }
        pp_finish(e, pf);
        return -1;
    }
    long long thr = -1;
    if (!workers_may_take(e, pf, &thr)) return -1;  // (every -1 check before the band take below)
    const int n = pf.n;
    const Slot& q = e->sl[pf.slot];
    {  // the stages' bands: every TP rank's rows in use (all regions, this prompt's included) below them, else TP
        for (int r = 0; r < e->ng; r++)
            if (!(h.cp ? h.S[r]->cp_take(e->W[r], n, (long long)q.base * e->period + n)
                       : h.S[r]->stage_take(e->W[r], (long long)q.base * e->period + n))) {
                if (h.cp) for (int r2 = 0; r2 < r; r2++) h.S[r2]->cp_release(e->W[r2]);
                static int said = 0;
                if (said++ < 8) fprintf(stderr, "[fastcore] PP: slot %d prefills TP-wise: the KV pool's rows in use reach into GPU%d's stage band\n", pf.slot, e->devs[r]);
                return -1;
            }
        long long line = 1LL << 60;
        for (int r = 0; r < e->ng; r++) line = std::min(line, e->W[r]->lend_line_pos());
        if (line < (1LL << 60)) {
            e->periods_limit = (int)(line / e->period);
            e->update_periods();
        }
    }
    h.rows_limit = thr;
    speedy::fastcore::g_cp_pace.store(h.cp && cp_pace_for(e, pf.slot), std::memory_order_relaxed);
    if (h.cp && workers_exclusive())  // a TP step launched ahead finishes before the C workers start
        for (int r = 0; r < e->ng; r++) { CUDA_CHECK(cudaSetDevice(e->devs[r])); CUDA_CHECK(cudaDeviceSynchronize()); }
    pp_start(e, pf);
    return 0;
}
