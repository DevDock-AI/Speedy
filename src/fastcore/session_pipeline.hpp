// Prompts inside the layer pipeline.
// A part of the session: included once, by session_tmp.cpp.

// ---------------------------------------------------------------- SPEEDY_FC_PAR=pp (mode B): prompts in the stage queues
// A prompt's rows go into the stages' queues as batches at its first call, which returns at once. The other slots go on
// decoding: their steps wait for at most the batch each stage is busy with. Batches end at checkpoints, and each stage
// copies its part of the state right after its batch, so the pipeline never has to run empty. Rows per batch: planned,
// or SPEEDY_FC_PPB_MB; at most SPEEDY_FC_PPB_MB_BUSY while others decode.
static void ppb_submit(FE* e, FE::Pf& pf) {
    PpEngine& pp = *e->pipeline_engine;
    auto j = std::make_shared<PpEngine::SrvJob>();
    j->slot = pf.slot;
    j->base = e->sl[pf.slot].base;
    j->ids = pf.ids;
    j->dev = pf.dev;
    j->r3 = pf.r3;
    j->i0 = pf.i;
    j->n = pf.n;
    j->mtp = e->k > 0;
    if (e->sl[pf.slot].con) j->mask0 = e->mh(pf.slot);  // structured output: the first token under mask row 0
    bool busy = false;
    for (int i = 0; i < (int)e->sl.size(); i++)
        if (i != pf.slot && e->sl[i].active && e->sl[i].pending >= 0 && !e->sl[i].paused) busy = true;
    // the plan uses the time per layer measured with exchanges between the cards; a stage on its own needs about 0.65 of
    // it (2 cards, 32K prompt: 6.2 s measured, 8.7 s planned). SPEEDY_FC_PPB_U_X
    const double ux = options().pipeline_cost;
    // and at least 4096 rows if allowed: the plan misses a cost per batch that grows with the context (3 cards, 10K rows
    // after 32K: 1.67 s with 4096, 2.56 s with 2048). SPEEDY_FC_PPB_MB_MIN
    const int mbmin = options().pipeline_batch_min;
    int b = options().pipeline_batch.set ? options().pipeline_batch.or_(4096) : pp_microbatch(e->W, e->layer_bounds, pf.n - pf.i, nullptr, pf.i, ux, mbmin);
    if (busy) b = std::min(b, options().pipeline_batch_busy);
    const int cap = pp.srv_cap(j->base, pf.n);
    b = std::max(PFM, std::min(b, cap - PFM) / PFM * PFM);
    // cuts: the checkpoints, and between two of them as few batches of equal size as b allows. A short batch costs as
    // much as a long one where each batch copies the experts again
    std::vector<int> stops;
    while (!pf.cks.empty() && pf.cks.front() <= pf.i) pf.cks.erase(pf.cks.begin());
    // stages that copy many experts per batch (over 10 GB in host memory; 2 cards: 0.55 s per batch whatever its size):
    // only the system part's end cuts the prompt, the other checkpoints move back to the end of the batch before.
    // SPEEDY_FC_PPB_CK_SNAP=0: each one cuts
    const int snap_env = options().pipeline_checkpoints;
    bool snap = snap_env > 0;
    if (snap_env < 0)
        for (CardCore* w : e->W) snap |= w->cold_bytes() > 10e9;  // (2 cards: 14-16 GB cold per card; 3 cards 3-6 GB keep
                                                               // exact checkpoints: the same prompt again resumes at n -
                                                               // 1). A message start cuts too: moved back it would miss
                                                               // the turn it is made for (on such cards planned only
                                                               // with SPEEDY_FC_CKPT_TAIL_SNAP=1)
    for (int c : pf.cks)
        if (c < pf.n && (!snap || c == pf.hint || std::find(pf.marks.begin(), pf.marks.end(), c) != pf.marks.end())) stops.push_back(c);
    stops.push_back(pf.n);
    int at = pf.i;
    for (int st : stops) {
        const int r = st - at;
        if (r <= 0) continue;
        int nb = r <= b + PFM && r <= cap ? 1 : (r + b - 1) / b;
        const int m = std::min((r + nb - 1) / nb, cap);
        while (at < st) {
            const int x = std::min(m, st - at);
            at += x;
            j->cuts.push_back(at);
        }
    }
    if (snap) {  // the checkpoints at batch ends (the largest end at or before each, before the prompt end)
        std::vector<int> c2;
        for (int c : pf.cks) {
            if (c >= pf.n) continue;
            int best = -1;
            for (int x : j->cuts) if (x <= c && x < pf.n) best = x;
            if (best > pf.i && best >= e->ckpt_min) c2.push_back(best);
        }
        std::sort(c2.begin(), c2.end());
        c2.erase(std::unique(c2.begin(), c2.end()), c2.end());
        pf.cks = c2;
    }
    // checkpoint states: host blobs now (the stages fill their parts as they pass); a full archive: no checkpoint there
    std::vector<size_t> sizes(e->ng);
    {
        std::mutex mm;
        e->each([&](CardCore* w) {
            std::vector<CardCore::Piece> ps;
            w->state_pieces_of(pf.slot, false, ps);
            const size_t b2 = FE::bytes_of(ps);
            std::lock_guard<std::mutex> l(mm);
            for (int r = 0; r < e->ng; r++) if (e->W[r] == w) sizes[r] = b2;
        }, "ppb_sizes");
    }
    pf.checkpoint_states.clear();
    pf.checkpoint_at.clear();
    if (e->budget && e->sl[pf.slot].conv) {  // (the oldest message starts go before the new ones are allocated)
        int m = 0;
        for (int c : pf.cks) m += c < pf.n && checkpoint_kind(e, pf, c) == 8;
        if (m) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - m);  // (room for all m new ones)
    }
    if (e->budget)
        for (int c : pf.cks)
            if (c < pf.n)
                if (auto st = e->take_piece<State>(sizes, e->sl[pf.slot].conv)) {
                    pf.checkpoint_states.push_back(st);
                    pf.checkpoint_at.push_back(c);
                }
    j->ck = pf.checkpoint_at;
    std::vector<std::shared_ptr<State>> cks = pf.checkpoint_states;
    const int slot = pf.slot;
    std::vector<CardCore*> W = e->W;
    j->ck_fn = [cks, slot, W](int k, int s, CardCore* w) {
        std::vector<CardCore::Piece> ps;
        w->state_pieces_of(slot, false, ps);
        State& st = *cks[k];
        size_t off = 0;
        const cudaStream_t str = w->stream();
        for (auto& q : ps) {
            CUDA_CHECK(cudaMemcpyAsync(st.p[s] + off, q.p, q.n, cudaMemcpyDefault, str));
            off += q.n;
        }
        CHECK(off == st.n[s], "flash pipeline checkpoint: %zu vs %zu bytes", off, st.n[s]);
        CUDA_CHECK(cudaStreamSynchronize(str));
    };
    const HostTables* ht = &e->ht;
    std::shared_ptr<std::vector<int>> ids = std::make_shared<std::vector<int>>(pf.ids);
    j->ngram = [ht, ids](int t0, int m, bf16* o) { ngram_rows(*ht, *ids, t0, m, o); };
    pf.job = j;
    pp.srv_submit(j.get());
    if (e->log)
        fprintf(stderr, "[fastcore] PP: slot %d prompt rows [%d, %d) in the stage queues: %zu micro-batches of <= %d rows%s, %zu checkpoints\n",
                pf.slot, pf.i, pf.n, j->cuts.size(), b, busy ? " (others decode)" : "", pf.checkpoint_at.size());
}
// the prompt's job is done: its tokens, first token, MTP draft (chain row saved per slot), checkpoints
static void pipeline_finish(FE* e, FE::Pf& pf) {
    PpEngine::SrvJob& j = *pf.job;
    auto& hist = e->sl[pf.slot].hist;
    for (int t = pf.i; t < pf.n; t++) hist.push_back(pf.ids[t]);
    if (e->log)
        fprintf(stderr, "[fastcore] PP: slot %d %d prompt tokens through the pipeline in %.0f ms\n", pf.slot, pf.n - pf.i, j.t_done - j.t_submit);
    pf.i = pf.n;
    pf.workers_bad = j.nf.load();
    pf.nxt = j.next;
    if (e->k > 0) pf.drafts = {j.draft};
    pf.multi_end = e->k > 0;  // (the MTP chain row was saved per slot: fc_start_finish_slot loads it)
    for (size_t k = 0; k < pf.checkpoint_at.size(); k++) {
        const int pos = pf.checkpoint_at[k];
        auto& st = pf.checkpoint_states[k];
        st->pos = pos;
        st->pend = false;
        st->prev_m = 0;
        st->kind = checkpoint_kind(e, pf, pos);
        if (archive_checked()) { st->sum = archive_sum(*st); st->sealed = true; e->archive_verify(*st, "async checkpoint", -1); }
        e->add_ck(e->sl[pf.slot].conv, st);
        if (st->kind == 1) e->pin_beginning(pf.slot, pos, st);
    }
    pf.cks.clear();
    pf.checkpoint_states.clear();
    pf.checkpoint_at.clear();
    pf.job.reset();
}
// More of a prompt in pipeline mode: all prompts in progress go into the queues in their order; returns 1 when pf is
// done. block: waits for it; else for up to 20 ms when nothing has decoded since the last call, or the scheduler would
// spin.
static int pipeline_more(FE* e, FE::Pf& pf, bool block) {
    for (auto& x : e->pfs)
        if (!x.job && x.i < x.n) ppb_submit(e, x);
    if (!pf.job) return pf.i >= pf.n ? 1 : 0;
    double wait = block ? 1e12 : (e->pp_idle_polls++ > 0 ? 20.0 : 0.0);
    if (!e->pipeline_engine->srv_wait(pf.job.get(), wait)) return 0;
    pipeline_finish(e, pf);
    return 1;
}


static void decode_calibrate(FE* e, const char* model_dir, const std::string& extra);
