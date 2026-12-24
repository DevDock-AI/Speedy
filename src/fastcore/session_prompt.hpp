// The prompt: checkpoints, pieces, shared batches, first token.
// A part of the session: included once, by session_tmp.cpp.

static void take_checkpoint(FE* e, const FE::Pf& pf, int pos) {
    const int kind = checkpoint_kind(e, pf, pos);
    // a conversation keeps one state of a prompt's end: the old one goes before the new one is written, else a full
    // archive would lose another conversation for a state that is dropped right after
    if (kind == 7 && e->sl[pf.slot].conv) kve::drop_kind(*e->sl[pf.slot].conv, 7);
    // for the same reason the oldest message start beyond ckpt_tail - 1 goes first
    if (kind == 8 && e->sl[pf.slot].conv) kve::drop_oldest_kind(*e->sl[pf.slot].conv, 8, e->ckpt_tail - 1);
    auto st = e->save_state(pf.slot, false, kind);
    e->add_ck(e->sl[pf.slot].conv, st);  // (the prompt's slot: fc_prefill_multi)
    if (kind == 1) e->pin_beginning(pf.slot, pos, st);  // the system end of an agent kind: pinned outside the LRU
}

// for measurements: SPEEDY_FC_PF_PASS_LOG=1 prints each prompt pass (rows, prompts, ms); SPEEDY_FC_PROF_PF=a,b: a
// profiler records passes a to b, counted from 1
struct PfPassMark {
    static long long& count() { static long long c = 0; return c; }
    static const std::pair<long long, long long>& range() {  // SPEEDY_FC_PROF_PF=a,b (parsed once)
        static const std::pair<long long, long long> r = [] {
            long long a = -1, b = -1;
            if (const char* v = options().profile_prompts) sscanf(v, "%lld,%lld", &a, &b);
            return std::make_pair(a, b);
        }();
        return r;
    }
    double t0 = 0;
    const FE* e;
    int rows, nprompts;
    PfPassMark(const FE* fe, int r, int np) : e(fe), rows(r), nprompts(np) {
        ++count();
        if (count() == range().first) { sync_all(); cudaProfilerStart(); }
        if (log_on()) t0 = now_s();
    }
    ~PfPassMark() {
        if (log_on()) fprintf(stderr, "[pfpass] %lld: %d rows, %d prompts, %.1f ms\n", count(), rows, nprompts, (now_s() - t0) * 1e3);
        if (count() == range().second) { sync_all(); cudaProfilerStop(); }
    }
    // a pass's work is still queued when its job returns: the recording starts and stops only after all cards have
    // finished, else it would hold just the beginning of the pass
    void sync_all() const {
        int cur = -1;
        cudaGetDevice(&cur);
        for (int d : e->devs) { cudaSetDevice(d); cudaDeviceSynchronize(); }
        if (cur >= 0) cudaSetDevice(cur);
    }
    static bool log_on() { const bool l = options().log_prompt_passes != 0; return l; }
    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
};

// Prompt start, phase 2: prefill up to `budget` more tokens (batches); 1 when the prompt is done
int fc_prefill_more_slot(void* p, int slot, int budget) {
    FE* e = (FE*)p;
    FE::Pf* pp = e->prompt_of(slot);
    if (!pp) return 1;
    auto& pf = *pp;
    if (e->pipeline_engine) return pipeline_more(e, pf, budget >= (1 << 30));
    if (e->prompt_stages) {
        // the prompt is still with the pipeline or the prompt workers: answered without binding its slot, so a step
        // launched ahead stays. If nothing decoded since the last call, wait a little
        if (workers_run(e, pf.slot)) {
            PpHy& h = *e->prompt_stages;
            std::unique_lock<std::mutex> lk(h.mu);
            if (e->pp_idle_polls++ > 0) h.cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return h.st != 1; });
            if (h.st == 1) return 0;
        }
        e->drain();  // the start / hand-over / TP rows below: nothing launched ahead in flight (steps_beside_prompt)
    }
    CpHostHold cp_hold(e, pf.slot, "another prompt's TP prefill");
    if (e->cs != pf.slot) e->bind(pf.slot);
    {
        const unsigned* mh = e->S().con ? e->mh(e->cs) : nullptr;  // constrained: mask 0 serves the prompt's last chunk
        e->job = [&](int r) { e->W[r]->ws_ensure(); if (mh) e->W[r]->upload_mask(mh, 1); };  // after batched steps the slot's state is in its storage
        e->run("fc_prefill_more_slot");
    }
    if (e->prompt_stages) {  // SPEEDY_FC_PAR=pp_prefill: a long prompt prefills in the pipeline
        const int r = pp_step(e, pf);
        if (r >= 0) return r;
    }
    const int n = pf.n;
    const int* ids = pf.ids.data();
    const int* dids = pf.dev.empty() ? ids : pf.dev.data();  // what the devices embed (image rows: table rows)
    const int* r3 = pf.r3.empty() ? nullptr : pf.r3.data();
    const int pslot = pf.slot;
    auto& hist = e->S().hist;
    const bool pfb = !(options().big_prompt_batches.or_(1) == 0);
    // big batches (more than pf_batch_base() rows, with memory borrowed from the expert cache) only when the budget asks
    // for them: the server's pieces of 2048 tokens stay with the small ones
    const bool big = pfb && budget > e->W[0]->pf_batch_base() - PFM;
    if (big && !pf.pack_tried_for) {  // once per prompt: pack the regions down if that frees the KV tails
        pf.pack_tried_for = true;
        if (e->pack_for_batches(pslot) && e->cs != pslot) e->bind(pslot);
    }
    // bounded by the prompt's own end too (prefill_batch's CHECK counts the same position)
    const int B = pfb ? (big ? pf_batch_all(e->W, (long long)e->sl[pslot].base * e->period + n) : e->W[0]->pf_batch_base()) : 0;
    int done_tok = 0;
    while (pf.i < n && done_tok < budget) {
        const int i = pf.i;
        int m;
        if (pfb) m = e->W[0]->pf_batch_rows(n - i, B);  // nominal batch B - PFM; a tail of <= PFM rows joins the last one
        else m = std::min(PFM, n - i);
        while (!pf.cks.empty() && pf.cks.front() <= i) pf.cks.erase(pf.cks.begin());
        if (!pf.cks.empty() && pf.cks.front() < i + m) m = pf.cks.front() - i;  // a batch ends at the next checkpoint
        for (int j = 0; j < m; j++) hist.push_back(ids[i + j]);
        const bool lastb = i + m >= n;
        int o = 0, d = 0;
        if (pfb && flash_ng::RowsAhead::enabled()) make_row_helper(e);
        // the n-gram rows come from the helper, prepared during the batch before if the tokens match, else now; then it
        // prepares the next batch's while this one runs. Page-locked: the cards copy them directly
        const bf16* rws = pfb && e->ra && flash_ng::RowsAhead::enabled() ? (const bf16*)e->ra->take((int)hist.size() - m, m, hist) : nullptr;
        if (rws) {
            const bool pin = e->ra->host_pinned(rws);
            if (!lastb) {  // the next batch as this loop would cut it (same budget; another one is checked by take)
                const int i2 = i + m;
                int m2 = e->W[0]->pf_batch_rows(n - i2, B);
                for (int c : pf.cks) if (c > i2) { if (c < i2 + m2) m2 = c - i2; break; }
                const int h2 = (int)hist.size(), s0 = std::max(0, h2 - 2);  // (window: hist's last 2 + the next batch's prompt tokens)
                std::vector<int> win(hist.begin() + s0, hist.end());
                win.insert(win.end(), ids + i2, ids + i2 + m2);
                e->ra->ahead_win(h2, m2, std::move(win));
            }
            std::vector<int> mt;
            if (e->k > 0)
                for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);  // last: the sampled token (device)
            e->job = [&](int r) {
                int oo, dd = -2;
                if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3);
                e->W[r]->prefill_batch(dids + i, i, m, rws, &oo, e->k > 0 ? mt.data() : nullptr, lastb, &dd, pin);
                if (r == 0) { o = oo; d = dd; }
            };
            {
                PfPassMark pm(e, m, 1);
                e->run("fc_prefill_more_slot");
            }
            if (e->k > 0) {
                if (d == -2) {  // MTP fill not in the batch (one chunk): separate pass
                    if (lastb) mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_batch_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("fc_prefill_more_slot");
                }
                if (lastb) pf.drafts = {d};
            }
            pf.nxt = o;
            pf.i = i + m;
            done_tok += m;
            if (!pf.cks.empty() && pf.cks.front() == pf.i) {
                take_checkpoint(e, pf, pf.i);
                pf.cks.erase(pf.cks.begin());
            }
            continue;
        }
        std::vector<bf16> rows((size_t)m * H);
        ngram_rows(e->ht, hist, (int)hist.size() - m, m, rows.data());
        if (pfb) {  // batched prefill (MoE half over the whole batch), then the MTP fill
            std::vector<int> mt;
            if (e->k > 0)
                for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);  // last: the sampled token (device)
            e->job = [&](int r) {
                int oo, dd = -2;
                if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3);
                e->W[r]->prefill_batch(dids + i, i, m, rows.data(), &oo, e->k > 0 ? mt.data() : nullptr, lastb, &dd);
                if (r == 0) { o = oo; d = dd; }
            };
            {
                PfPassMark pm(e, m, 1);
                e->run("fc_prefill_more_slot");
            }
            if (e->k > 0) {
                if (d == -2) {  // MTP fill not in the batch (one chunk): separate pass
                    if (lastb) mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_batch_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("fc_prefill_more_slot");
                }
                if (lastb) pf.drafts = {d};
            }
        } else {  // prefill chunks (rows committed at once), MTP KV in the same pass
            std::vector<int> ch(dids + i, dids + i + m);
            std::vector<int> mt;
            for (int j = 0; j < m; j++) mt.push_back(i + j + 1 < n ? dids[i + j + 1] : -1);
            if (e->k > 0 && !lastb) {
                e->job = [&](int r) { if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3); int oo, dd; e->W[r]->prefill(ch.data(), i, m, rows.data(), &oo, mt.data(), &dd); if (r == 0) { o = oo; d = dd; } };
                e->run("fc_prefill_more_slot");
            } else {
                e->job = [&](int r) { if (r3) e->W[r]->set_rope_chunk(pslot, i, m, r3); int oo; e->W[r]->prefill(ch.data(), i, m, rows.data(), &oo, nullptr, nullptr); if (r == 0) o = oo; };
                e->run("fc_prefill_more_slot");
                if (e->k > 0) {  // the last row's MTP token is the first generated one
                    mt[m - 1] = o;
                    e->job = [&](int r) { int dd; e->W[r]->prefill_mtp(mt.data(), i, m, &dd); if (r == 0) d = dd; };
                    e->run("fc_prefill_more_slot");
                }
            }
            if (lastb && e->k > 0) pf.drafts = {d};
        }
        pf.nxt = o;
        pf.i = i + m;
        done_tok += m;
        if (!pf.cks.empty() && pf.cks.front() == pf.i) {
            take_checkpoint(e, pf, pf.i);
            pf.cks.erase(pf.cks.begin());
        }
    }
    return pf.i >= n ? 1 : 0;
}

// Several prompts in one batch: rows of the prompts on `slots`, in that order, up to `budget`. Each prompt's rows end at
// its next checkpoint, a long one takes whole chunks of what is left. Attention runs per prompt, the experts once for
// all, so each is read once per batch. Text only: pictures, shifted positions and masks have their own batches. done[i]
// = 1: prompt i is complete. Returns how many prompts got rows; 0: no shared batch, the caller runs them one by one.
// fc_prefill_pass_bound 1: copying the experts from host memory takes longer than computing a normal batch (more than
// about 8 GB per card). The server then prefers big batches whenever nothing decodes (2 cards, 8 prompts of 16K: +45 %;
// 3 cards: -2 %, so not there).
int fc_prefill_pass_bound(void* p) {
    FE* e = (FE*)p;
    if (e->pipeline_engine) return 0;  // (mode B: the pipeline sizes its own micro-batches)
    long long mx = 0;
    for (int r = 0; r < e->ng; r++) mx = std::max(mx, e->W[r]->cold_bytes());
    return mx > (8LL << 30) ? 1 : 0;
}

int fc_prefill_multi_caps(void* p, const int* slots, int nslots, int budget, int* done, const int* caps);
int fc_prefill_multi(void* p, const int* slots, int nslots, int budget, int* done) {
    return fc_prefill_multi_caps(p, slots, nslots, budget, done, nullptr);
}

// caps[i] > 0 limits the rows of prompt i in this batch to whole chunks; the server uses it so that a long prompt at the
// front leaves room for the others
int fc_prefill_multi_caps(void* p, const int* slots, int nslots, int budget, int* done, const int* caps) {
    FE* e = (FE*)p;
    for (int i = 0; i < nslots; i++) done[i] = 0;
    if (e->pipeline_engine) {  // mode B: the prompts flow through the stage queues together (cross-request pipelining)
        int any = 0;
        for (int i = 0; i < nslots; i++) {
            FE::Pf* pf = e->prompt_of(slots[i]);
            if (!pf) continue;
            any++;
            if (pf->job && pf->job->done.load()) { pipeline_finish(e, *pf); done[i] = 1; }
            else if (!pf->job && pf->i >= pf->n) done[i] = 1;
        }
        if (!any) return 0;
        bool fin = false;
        for (int i = 0; i < nslots; i++) fin |= done[i] != 0;
        if (!fin) {  // nothing done yet: submit, wait a little for the first one
            FE::Pf* pf = e->prompt_of(slots[0]);
            if (pf && pipeline_more(e, *pf, false)) done[0] = 1;
            for (int i = 1; i < nslots; i++)
                if (FE::Pf* x = e->prompt_of(slots[i]); x && x->job && x->job->done.load()) { pipeline_finish(e, *x); done[i] = 1; }
        }
        return any;
    }
    const bool on = options().share_prompt_batches != 0;
    const bool pfb = !(options().big_prompt_batches.or_(1) == 0);
    if (!on || !pfb || !e->many_slots || nslots < 2) return 0;
    if (e->prompt_stages)  // a prompt the pipeline has or would take: one by one (fc_prefill_more_slot picks)
        for (int i = 0; i < nslots; i++)  // ("would take" by pp_step's own checks, the band take aside)
            if (FE::Pf* pf = e->prompt_of(slots[i])) {
                long long thr;
                if ((e->prompt_stages->st && e->prompt_stages->slot == pf->slot) || workers_may_take(e, *pf, &thr)) return 0;
            }
    CpHostHold cp_hold(e, -1, "a shared TP prefill pass");
    CardCore& w0 = *e->W[0];
    const int B = budget > w0.pf_batch_base() - PFM ? pf_batch_all(e->W) : w0.pf_batch_base();
    const int T = std::min(budget, B - PFM);  // nominal rows; a prompt that ends within B may take its tail too
    static const bool bound = fc_prefill_pass_bound(p) != 0;
    struct Pick { FE::Pf* pf; int idx, m; };
    std::vector<Pick> pk;
    int used = 0;
    // Pieces of fewer than SPEEDY_FC_PF_MULTI_MIN rows run on their own. A short piece alone is computed another way
    // than inside a shared batch, so its last bits depend on its company. Default 0: all pieces share (8 short prompts:
    // first token after 183 ms, not 310); with SPEEDY_FC_ATTN_CHUNK=1, which asks for equal bits, the limit is
    // SPEEDY_FC_PF_SP_MIN
    static const int mmin = options().share_rows_from.or_(options().same_bits_in_batches ? w0.pf_sp_min() : 0);
    std::vector<char> solo(nslots, 0);
    int nsolo = 0, rows_alone = 0;
    for (int i = 0; i < nslots && mmin > 0 && rows_alone < budget; i++) {  // (within the row budget: decoders wait)
        FE::Pf* pf = e->prompt_of(slots[i]);
        if (!pf || pf->i >= pf->n) continue;
        while (!pf->cks.empty() && pf->cks.front() <= pf->i) pf->cks.erase(pf->cks.begin());
        int want = pf->n - pf->i;
        if (!pf->cks.empty() && pf->cks.front() < pf->i + want) want = pf->cks.front() - pf->i;
        if (want >= mmin) continue;
        done[i] = fc_prefill_more_slot(p, slots[i], want) ? 1 : 0;
        solo[i] = 1;
        nsolo++;
        rows_alone += want;
    }
    for (int i = 0; i < nslots && (int)pk.size() < CardCore::PFSEG_MAX; i++) {
        FE::Pf* pf = e->prompt_of(slots[i]);
        if (solo[i]) continue;
        if (!pf || pf->i >= pf->n || !pf->r3.empty() || pf->picture_rows || w0.rope_shift(pf->slot) || e->sl[pf->slot].con) continue;
        while (!pf->cks.empty() && pf->cks.front() <= pf->i) pf->cks.erase(pf->cks.begin());
        int want = pf->n - pf->i;
        if (!pf->cks.empty() && pf->cks.front() < pf->i + want) want = pf->cks.front() - pf->i;  // ends at the checkpoint
        if (caps && caps[i] > 0) want = std::min(want, std::max(PFM, caps[i] / PFM * PFM));
        const bool ends = pf->i + want >= pf->n;
        int m;
        if (used + want <= T || (ends && used + want <= B && want <= PFM + std::max(0, T - used))) m = want;
        else m = std::min(want, (T - used) / PFM * PFM);  // a part of a long prompt: whole chunks
        // a long prompt that the budget cuts shares a batch only where copying the experts takes the time; elsewhere it
        // runs alone in a recorded shape, because a shared batch with a cut piece has a new shape almost every time (3
        // cards, 8 prompts of 4K: 5 to 9 % slower)
        if (m < want && !pk.empty() && !bound) continue;
        if (m <= 0) continue;
        pk.push_back({pf, i, m});
        used += m;
        if (used >= T) break;
    }
    // the layout must suit the collectives (units of >= 3 x cards rows ...): drop prompts from the end until it does
    while (pk.size() >= 2) {
        std::vector<int> sn;
        for (auto& x : pk) sn.push_back(x.m);
        if (w0.pf_multi_ok(sn.data(), (int)sn.size())) break;
        if (options().log_shared_batches) {
            std::string d;
            for (int x : sn) d += " " + std::to_string(x);
            fprintf(stderr, "[fastcore] prefill batch layout refused:%s\n", d.c_str());
        }
        pk.pop_back();
    }
    const bool lg = options().log_shared_batches != 0;
    if (pk.size() < 2) {
        if (lg) fprintf(stderr, "[fastcore] prefill batch: %zu of %d prompts fit (budget %d, B %d)\n", pk.size(), nslots, budget, B);
        if (nsolo > 0 && pk.size() == 1 && rows_alone < budget) {
            // the short pieces have run: if one prompt is left, it goes on in this same call, else a long prompt could
            // wait for as long as short ones arrive
            done[pk[0].idx] = fc_prefill_more_slot(p, slots[pk[0].idx], budget - rows_alone) ? 1 : 0;
            return nsolo + 1;
        }
        return nsolo;  // (the short pieces run alone above count as progress)
    }
    e->drain();
    e->hold_steps = false;
    const int ns = (int)pk.size();
    int n = 0;
    for (auto& x : pk) n += x.m;
    std::vector<CardCore::PfSeg> sg(ns);
    std::vector<int> toks(n), mt;
    if (e->ra) e->ra->drop();  // (a single prompt's prefetch would hold the row workers: cancelled)
    std::vector<bf16> rows((size_t)n * H);
    if (e->k > 0) mt.resize(n);
    int r0 = 0;
    for (int j = 0; j < ns; j++) {
        FE::Pf& pf = *pk[j].pf;
        const int i = pf.i, m = pk[j].m;
        auto& hist = e->sl[pf.slot].hist;
        for (int t = 0; t < m; t++) hist.push_back(pf.ids[i + t]);
        ngram_rows(e->ht, hist, (int)hist.size() - m, m, rows.data() + (size_t)r0 * H);
        for (int t = 0; t < m; t++) {
            toks[r0 + t] = pf.ids[i + t];
            if (e->k > 0) mt[r0 + t] = i + t + 1 < pf.n ? pf.ids[i + t + 1] : -1;  // last: the sampled token (device)
        }
        sg[j] = {pf.slot, e->sl[pf.slot].base, i, m, e->W[0]->slot_prev_m(pf.slot), i + m >= pf.n};
        r0 += m;
    }
    std::vector<int> outs(ns, -1), drs(ns, -1);
    e->job = [&](int r) {
        std::vector<int> o(ns), d(ns);
        e->W[r]->prefill_multi(sg.data(), ns, toks.data(), rows.data(), e->k > 0 ? mt.data() : nullptr, o.data(), d.data());
        if (r == 0) { outs = o; drs = d; }
    };
    {
        PfPassMark pm(e, n, ns);
        e->run("fc_prefill_multi");
    }
    int k = 0;
    for (int j = 0; j < ns; j++) {
        FE::Pf& pf = *pk[j].pf;
        pf.i += pk[j].m;
        if (sg[j].end) {
            pf.nxt = outs[k];
            if (e->k > 0) pf.drafts = {drs[k]};
            pf.multi_end = true;
            k++;
            done[pk[j].idx] = 1;
        }
        if (!pf.cks.empty() && pf.cks.front() == pf.i) {
            take_checkpoint(e, pf, pf.i);
            pf.cks.erase(pf.cks.begin());
        }
    }
    if (lg) {
        std::string d;
        for (auto& x : pk) d += " " + std::to_string(x.pf->slot) + ":" + std::to_string(x.m);
        fprintf(stderr, "[fastcore] prefill batch of %d prompts, %d rows (slot:rows%s)\n", ns, n, d.c_str());
    }
    return ns + nsolo;
}

// device speculative state of the bound slot from its host state (after a prefill: nothing pending)
static void spec_start(FE* e, int nxt, const std::vector<int>& first_drafts, const int* ids, int n) {
    e->sl[e->cs].ck = -1;  // the prompt end's chain: e->k drafts
    if (e->k > 0) {
        std::vector<int> drafts = first_drafts;
        if (e->pipeline_engine) drafts = e->pipeline_engine->mtp_chain(e->cs, e->sl[e->cs].base, first_drafts.at(0), n, e->k);  // (one task: chain row + chain)
        else
            for (int j = 1; j < e->k; j++) drafts.push_back(e->mtp({drafts.back()}, n + j - 1, true));
        e->each([&](CardCore* w) {  // prefill committed its rows: nothing pending
            w->spec_init(nxt, drafts.data(), e->k, n, 0, ids[n - 1], n >= 2 ? ids[n - 2] : EOS);
            w->sv_set_live();
        }, "spec_start");
        if (e->pipeline_engine) e->pipeline_engine->relay_drop(e->cs);  // every stage holds this state now
        e->lookup_next = 0;
        e->prev_lk = false;
        if (e->W[0]->lookup_on()) {  // history = prompt + the pending token
            std::vector<int> h(ids, ids + n);
            h.push_back(nxt);
            e->job = [&](int r) { e->W[r]->set_history(h.data(), (int)h.size(), e->k); };
            e->run("spec_start");
            e->lookup_next = e->W[0]->lookup_drafts();
        }
    }
}

// Prompt start, phase 3: the first token (and the drafts of the first step)
int fc_start_finish_slot(void* p, int slot) {
    FE* e = (FE*)p;
    FE::Pf* pp = e->prompt_of(slot);
    if (!pp) return -1;
    auto& pf = *pp;
    if (pf.i < pf.n) fc_prefill_more_slot(p, slot, 1 << 30);
    if (e->cs != pf.slot) e->bind(pf.slot);
    const int n = pf.n;
    bool nf;
    if (e->pipeline_engine) {
        nf = pf.workers_bad;  // (the stages' last launches belong to other slots by now)
    } else {
        e->each([&](CardCore* w) { w->nf_check("prefill", n); }, "nf_check");
        nf = e->take_nf() != 0;
    }
    {  // test only, off: SPEEDY_FC_ARCHIVE_FAULT_TEST=n fails the n-th prompt resumed from the archive as if
       // its forward were non-finite (the fault path and the source drop without a real NaN)
        static const int inj = options().test_archive_fault;
        static int seen = 0;
        if (inj > 0 && !strcmp(pf.from_kind, "archive") && ++seen == inj) {
            fprintf(stderr, "[fastcore] SPEEDY_FC_ARCHIVE_FAULT_TEST: prompt %d of the archive-resumed ones fails as non-finite\n", inj);
            nf = true;
        }
    }
    if (nf) {  // the prompt's forward is garbage: this request fails (fc_slot_fault), the slot is freed on release
        fprintf(stderr, "[fastcore] FAULT source: the prompt resumed at %d of %d tokens (%s, conversation %d, state %s pos %d kind %d%s, "
                "%zu segments)\n", pf.reused, n, pf.from_kind, pf.from_conv, pf.from_state ? "at" : "none", pf.from_state ? pf.from_state->pos : -1,
                pf.from_state ? pf.from_state->kind : -1, pf.from_state && pf.from_state->pend ? " pend" : "", pf.from_segments.size());
        if (archive_checked()) {
            if (pf.from_state) e->archive_verify(*pf.from_state, "fault source state", -1);
            for (auto& g : pf.from_segments) e->archive_verify(*g, "fault source segment", g->t0, g->t1);
        }
        e->fault(pf.slot, "prefill", n);
        e->sl[pf.slot].f_st = pf.from_state;
        e->sl[pf.slot].f_segs = pf.from_segments;
        e->last_prompt_slot = pf.slot;
        for (auto it = e->pfs.begin(); it != e->pfs.end(); ++it)
            if (&*it == pp) { e->pfs.erase(it); break; }
        return -2;
    }
    if (pf.multi_end && e->k > 0) {  // the MTP chain continues from its prompt end (kept per slot by the shared batch)
        e->job = [&](int r) { e->W[r]->rmin_load(pf.slot); };
        e->run("fc_start_finish_slot");
    }
    spec_start(e, pf.nxt, pf.drafts, pf.ids.data(), n);
    Slot& q = e->S();
    q.pending = pf.nxt;
    if (q.pen) {  // the first token (sampled at the prompt end) sits at position n
        const int t = pf.nxt;
        e->job = [&](int r) { e->W[r]->pen_host(&t, 1, n); };
        e->run("fc_start_finish_slot");
    }
    q.active = true;
    q.remain = -1;
    if (q.con) {  // the drafts made at the prompt end, for the caller to check
        int* io = e->sio(e->cs);
        io[16] = 0;
        io[0] = std::min<int>(pf.drafts.size(), 15);
        for (int i = 0; i < io[0]; i++) io[1 + i] = pf.drafts[i];
    }
    q.lookup_old = false;
    q.synced = false;
    if (pf.from_archive) {  // (default) one line per conversation restored from the host archive
        char it[24] = "n/a";
        if (pf.idle_s >= 0) snprintf(it, sizeof it, "%.1f s", pf.idle_s);
        fprintf(stderr, "[fastcore] slot %d restored from archive: conversation %d, %d tokens (%d of them reused), idle %s\n", e->cs,
                q.conv ? q.conv->id : -1, n, pf.reused, it);
    }
    static const bool pft = options().log_starts || (options().log_slots);
    if (pft)
        fprintf(stderr, "[fastcore] start: %d tokens (reused %d, %s) in %.1f ms (pool %.1f, restore %.1f), slot %d [%d, %d), conversation %d, %zu known, %.2f GB host\n",
                n, pf.reused, pf.from_archive ? "archive" : pf.copied ? "checkpoint" : pf.reused ? "live" : "none",
                FE::now_ms() - pf.t_begin, pf.ms_pool, pf.ms_restore, e->cs, q.base, q.base + q.cap, q.conv->id, e->convs.size(),
                e->hpool.used() / 1e9);
    const int nxt = pf.nxt;
    e->last_prompt_slot = pf.slot;  // (fc_last_slot after a finish: this prompt's)
    for (auto it = e->pfs.begin(); it != e->pfs.end(); ++it)
        if (&*it == pp) { e->pfs.erase(it); break; }
    // an idle conversation that must leave the card for this reply leaves now: at the first step the move would hold up
    // the reply (20 to 26 ms after a prompt of 90K)
    if (!e->pipeline_engine) e->reclaim_idle();
    return nxt;
}
int fc_prefill_pos(void* p, int slot) { FE* e = (FE*)p; const FE::Pf* x = e->prompt_of(slot); return x ? x->i : -1; }
// 1: the prompt is with the prompt workers, so the cards' decoding is free: steps may be launched ahead beside it, and
// asking for its progress binds nothing
int fc_prefill_piped(void* p, int slot) { return steps_beside_workers((FE*)p, slot) ? 1 : 0; }

int fc_start3(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint) {
    const int y = fc_start_begin(p, ids, n, k, affinity, hint, nullptr, 0, nullptr, 0);
    if (y < 0) return y;  // the refusal code
    return fc_start_finish_slot(p, y);  // the slot this start took (with several slots exposed: not always 0)
}
