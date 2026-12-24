// End of a request; replies set aside and taken up again.
// A part of the session: included once, by session_tmp.cpp.

void fc_release(void* p, int slot) {
    FE* e = (FE*)p;
    e->drain();
    // SPEEDY_FC_EC_VERIFY=2: after each reply every expert in the cache is compared with host memory
    const int ecv2 = options().check_expert_cache;
    if (ecv2 >= 2 && !e->pipeline_engine) e->each([&](CardCore* w) { w->ec_verify("reply end"); }, "ec_verify");
    Slot& q = e->sl.at(e->many_slots ? slot : e->cs);
    const int sid = e->many_slots ? slot : e->cs;
    if (e->prompt_stages && e->prompt_stages->st && e->prompt_stages->slot == sid) e->workers_drop();  // its pipelined prefill (waits for the driver)
    // pipeline mode, a prompt whose client has left is still in the queues: the batches the first stage has begun run
    // through all stages, the rest are skipped by all. The slot then has a valid end, and the same prompt sent again
    // resumes there; stopping each stage by itself would leave them at different rows
    int pipeline_row = -1, ppb_i0 = -1;
    if (e->pipeline_engine)
        for (auto& x : e->pfs)
            if (x.slot == sid && x.job) {
                ppb_i0 = x.i;
                int row = x.n;  // (done by the stages but not taken in yet: all its rows ran)
                if (!x.job->done.load()) {
                    row = e->pipeline_engine->srv_cancel(x.job.get());
                    e->pipeline_rest(sid, false);  // (waits for the taken micro-batches)
                }
                if (row >= x.n && x.job->nf.load()) {  // its last row had non-finite values: no live end
                    pipeline_row = -2;
                } else if (row >= x.n) {
                    pipeline_finish(e, x);  // the whole prompt: rows into hist, its checkpoints registered
                    pipeline_row = x.n;
                } else if ((int)q.hist.size() == x.i && row <= (int)x.ids.size()) {
                    for (int t = x.i; t < row; t++) q.hist.push_back(x.ids[t]);
                    pipeline_row = row;
                } else {
                    pipeline_row = -2;  // (never expected: its history is not at the job's start)
                }
                break;
            }
    e->pipeline_rest(sid, true);  // mode B: its prompt's micro-batches still queued are skipped, the running ones finish
    e->pfs.remove_if([&](const FE::Pf& x) { return x.slot == sid; });  // a prompt abandoned in flight
    if (pipeline_row == -2 && !q.fault) {  // no consistent live end: the slot goes without an archive write (the archive keeps its earlier state)
        q.active = false;
        if (q.con) {
            q.con = false;
            e->job = [&](int r) { e->W[r]->set_constrained(sid, false); };
            e->run("fc_release");
        }
        if (q.ban) {
            q.ban = false;
            e->each([&](CardCore* w) { w->set_ban(sid, nullptr, 0); }, "fc_release");
        }
        e->free_the_slot(sid, false, "its prompt was cancelled in the pipeline");
        e->update_top();
        e->rebind();
        return;
    }
    if (pipeline_row >= 0 && e->log)
        fprintf(stderr, "[fastcore] PP: slot %d prompt cancelled in the pipeline at row %d (from %d)\n", sid, pipeline_row, ppb_i0);
    if (q.fault) {  // failed by the NaN guard: its conversation is gone, the slot and its region are freed
        q.active = false;
        if (q.con) {
            e->job = [&](int r) { e->W[r]->set_constrained(sid, false); };
            e->run("fc_release");
        }
        if (q.conv) e->forget(q.conv);  // never a source again (the next turn recomputes it)
        {
            auto st = std::move(q.f_st);
            auto segs = std::move(q.f_segs);
            e->drop_source(st, segs);  // nor what it resumed from
        }
        e->free_the_slot(sid, true, "fault (NaN guard)");
        e->update_top();
        e->rebind();
        return;
    }
    if (q.conv) {  // last use: the one order is least recently used, not least recently started
        q.used = q.conv->used = ++e->tick;
        q.conv->t_used = FE::now_ms() / 1e3;
    }
    if (q.paused) {  // released while paused (finished / cancelled): its rows are archived already, its end state now;
        // the conversation stays archive-only (a next turn resumes it from there)
        q.paused = false;
        q.active = false;
        e->free_the_slot(sid, true, "released while paused");
        e->update_top();
        e->rebind();
        return;
    }
    q.active = false;
    q.idle_ms = FE::now_ms();
    if (e->W[0]->kv_stream()) e->update_top();  // KV in RAM: its block-cache entries back to the expert cache
    q.remain = -1;
    q.drafts_wanted = false;
    q.pipeline_out.clear();
    q.fz.clear(), q.fi = 0;
    q.cut = -1, q.lp = false;
    q.logprobs_batched = q.logprobs_step = false, q.drafts_at = -1;
    if (q.con) {
        q.con = false;
        const int s = e->many_slots ? slot : e->cs;
        e->job = [&](int r) { e->W[r]->set_constrained(s, false); };
        e->run("fc_release");
    }
    if (q.ban) {
        q.ban = false;
        const int s = e->many_slots ? slot : e->cs;
        e->each([&](CardCore* w) { w->set_ban(s, nullptr, 0); }, "fc_release");
    }
    if (q.conv && q.conv->once) {  // neither continued nor parked
        e->forget(q.conv);
        e->free_the_slot(sid, true, nullptr);
        e->update_top();
        e->rebind();
    }
}
// ---- park / unpark (the 27B's design): a reply beyond the decode seats gets its first token
// and is parked: the host's fields and each card's rows for drafts, sampling and penalties go into a record, and its
// conversation's copy may not leave the archive. The slot is free; the rows stay in it until a start needs it and writes
// them to the archive with the end state. fc_unpark takes the live end or the stored one, skips the prompt and puts the
// rows back, so the next step goes on from the same state, token and drafts. Refused (-1): masks, banned tokens,
// pictures, faults, prompts in progress, pipeline or prompt stages, no archive; the server refuses log-probabilities.
// Else a handle from 1.
int fc_can_admit(void* p, int n);
int fc_park(void* p, int slot) {
    FE* e = (FE*)p;
    if (!e->many_slots || e->pipeline_engine || e->prompt_stages || !e->budget || slot < 0 || slot >= (int)e->sl.size()) return -1;
    Slot& q = e->sl[slot];
    if (!q.active || q.paused || q.con || !q.fz.empty() || q.ban || q.fault || q.pending < 0 || !q.conv || q.hist.empty() ||
        e->prefilling(slot) || q.pending >= VOCAB || (int)q.hist.size() + MAXP + 3 > e->ctx)
        return -1;  // (where the context ends it could never resume)

    for (int t : q.hist)
        if (t >= kImgToken) return -1;
    for (int r = 0; r < e->ng; r++)
        if (e->W[r]->lp_slot_on(slot)) return -1;  // (logprobs capture: per-slot host buffer)
    // parked copies cannot leave, so they may take only kParkFrac of the archive. Counted: what the copy holds now and
    // what its slot still has to write. 64 agents with 48 GB: half of it held about 10 replies of 1 GB (median first
    // token 4.4 s); three quarters hold the 45 needed
    constexpr double kParkFrac = 0.75;
    size_t sb = 0;
    for (int r = 0; r < e->ng; r++) {
        std::vector<CardCore::Piece> ps;
        e->W[r]->state_sizes_of(slot, true, ps);
        for (auto& x : ps) sb += x.n;
    }
    const Conv& cv = *q.conv;
    const bool end_now = q.synced && cv.end && cv.end->pos == (int)q.hist.size();
    const size_t need = e->copy_bytes(cv) + (end_now ? 0 : sb) +
                        (size_t)(std::max(0, (int)q.hist.size() - cv.kv_n) * kv_ram_tok_bytes() * 1.1);
    size_t held = 0;
    for (auto& kv : e->parked) held += kv.second.bytes;
    if (held + need > e->archive_limit() * kParkFrac) {
        if (e->log) fprintf(stderr, "[fastcore] park: slot %d refused, parked copies %.2f + %.2f GB over %.0f %% of the archive\n",
                            slot, held / 1e9, need / 1e9, kParkFrac * 100);
        return -1;
    }
    e->drain();
    FE::ParkRec r;
    r.conv = q.conv->id;
    r.hist = q.hist;
    r.pending = q.pending, r.remain = q.remain, r.ck = q.ck;
    r.pen = q.pen, r.nolk = q.nolk, r.drafts_wanted = q.drafts_wanted, r.stop_risk = q.stop_risk;
    r.affinity = q.conv->affinity;
    r.bytes = need;
    r.dev.resize(e->ng);
    e->job = [&](int rr) { e->W[rr]->park_save(slot, r.pen, r.dev[rr]); };
    e->run("fc_park");
    q.conv->parked++;
    fc_release(p, slot);
    const int h = e->park_next++;
    if (e->log) fprintf(stderr, "[fastcore] park: slot %d at %zu tokens (handle %d)\n", slot, r.hist.size(), h);
    e->parked[h] = std::move(r);
    return h;
}

// Resumes a parked reply. Returns its slot; *extra = -1, or the next token when the stored state could not be used and
// the waiting token was computed again. -1: no slot or room now, nothing changed. -2: unknown handle. -3: computing it
// again failed, the record is gone. -4: it is being computed again in pieces of SPEEDY_FC_UNPARK_CHUNK rows, one per
// call, so that others run in between: call again with the same handle, or drop it with fc_park_drop.
int fc_unpark(void* p, int h, int k, int* extra) {
    FE* e = (FE*)p;
    *extra = -1;
    auto it = e->parked.find(h);
    if (it == e->parked.end()) return -2;
    FE::ParkRec& r = it->second;
    const int L = (int)r.hist.size();
    auto finish = [&](int slot, bool exact) {  // the reply goes on in `slot`
        Slot& q = e->sl[slot];
        q.active = true;
        q.remain = r.remain >= 0 && !exact ? std::max(0, r.remain - 1) : r.remain;
        q.pen = r.pen, q.nolk = r.nolk, q.drafts_wanted = r.drafts_wanted, q.stop_risk = r.stop_risk;
        if (e->log) fprintf(stderr, "[fastcore] unpark: handle %d in slot %d at %d tokens%s\n", h, slot, L, exact ? "" : " (prefilled)");
        e->parked.erase(it);
        return slot;
    };
    auto prefill_rest = [&](int slot) {  // one piece; then the first token (start_finish)
        FE::Pf* pf = e->prompt_of(slot);
        const int chunk = std::max(256, options().unpark_rows);
        if (pf && pf->i < pf->n && !fc_prefill_more_slot(p, slot, chunk)) return -4;
        r.pf_slot = -1;
        *extra = fc_start_finish_slot(p, slot);
        if (*extra < 0) {  // a fault: the slot is freed, the caller fails this reply
            e->parked.erase(it);
            fc_release(p, slot);
            *extra = -1;
            return -3;
        }
        return finish(slot, false);
    };
    if (r.pf_slot >= 0) return prefill_rest(r.pf_slot);  // the next piece of a resume in progress
    if (!fc_can_admit(p, L + 1)) return -1;  // (asked first, so a try that cannot work changes nothing)
    if (options().test_unpark_miss) {  // test: the held copy is lost (idle slot rows and archive copy dropped)
        for (int s2 = 0; s2 < (int)e->sl.size(); s2++) {
            Slot& y = e->sl[s2];
            if (y.active || e->prompt_of(s2) || y.hist.size() < 2 || y.hist.size() > (size_t)L ||
                !std::equal(y.hist.begin(), y.hist.end(), r.hist.begin()))
                continue;
            e->drain();
            e->job = [&](int rr) { e->W[rr]->reset_slot(s2); };
            e->run("test_unpark_miss");
            y = Slot{};
        }
        if (Conv* c = e->conv_by_id(r.conv)) {
            c->parked = 0;
            e->copy_leaves(c, "test: SPEEDY_FC_TEST_UNPARK_MISS");
        }
        e->update_top();
        e->rebind();
    }
    std::vector<int> ids = r.hist;
    ids.push_back(r.pending);
    e->unparking = true;
    const int slot = fc_start_begin(p, ids.data(), L + 1, k, r.affinity, 0, nullptr, 0, nullptr, 0);
    e->unparking = false;
    if (slot < 0) return -1;
    if (Conv* c = e->conv_by_id(r.conv)) c->parked = std::max(0, c->parked - 1);
    FE::Pf* pf = e->prompt_of(slot);
    Slot& q = e->sl[slot];
    if (e->cs != slot) e->bind(slot);
    // the rows that wait in the restored state must be the parked ones. A state at L without them, such as the prompt's
    // end, is not the same point: then the waiting token is computed on it
    std::vector<int> pm_src(e->ng);
    for (int rr = 0; rr < e->ng; rr++) pm_src[rr] = e->W[rr]->slot_prev_m(slot);
    int pm_rec;
    memcpy(&pm_rec, r.dev[0].data() + (size_t)(CardCore::SPEC_ROW - 1) * 4, 4);
    const bool exact = pf && pf->i == L && q.hist.size() == (size_t)L && pm_src[0] == pm_rec;
    // (also before a prefilled resume: its first token samples with the reply's parameters and counter, its penalty counts)
    e->job = [&](int rr) { e->W[rr]->park_restore(slot, r.pen, r.dev[rr]); };
    e->run("fc_unpark");
    if (r.nolk) e->each([&](CardCore* w) { w->set_no_lookup(slot, true); }, "fc_unpark");
    if (exact) {
        for (auto pit = e->pfs.begin(); pit != e->pfs.end(); ++pit)
            if (&*pit == pf) { e->pfs.erase(pit); break; }
        q.pending = r.pending;
        q.ck = r.ck;
        q.lookup_old = true;
        q.batch_history = -1;
        q.synced = false;
        e->lookup_next = 0;
        e->prev_lk = false;
        return finish(slot, true);
    }
    // the stored state was no use (its write failed): the rest is computed piece by piece, the waiting token last; -4
    // until then
    fprintf(stderr, "[fastcore] unpark: slot %d resumed from %d of %d rows: the rest is prefilled\n", slot, pf ? pf->i : -1, L);
    q.pen = r.pen;  // (start_finish adds the first token to the restored counts)
    for (int rr = 0; rr < e->ng; rr++) e->W[rr]->set_slot_prev_m(slot, pm_src[rr]);  // (the restored state's, not the parked)
    r.pf_slot = slot;
    return prefill_rest(slot);
}

void fc_park_drop(void* p, int h) {
    FE* e = (FE*)p;
    auto it = e->parked.find(h);
    if (it == e->parked.end()) return;
    if (it->second.pf_slot >= 0) {  // a resume in progress (fc_unpark -4): its slot goes, the conversation was counted already
        const int s = it->second.pf_slot;
        e->parked.erase(it);
        fc_release(p, s);
        return;
    }
    if (Conv* c = e->conv_by_id(it->second.conv)) c->parked = std::max(0, c->parked - 1);
    e->parked.erase(it);
}
