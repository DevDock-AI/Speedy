// One step of one conversation.
// A part of the session: included once, by session_tmp.cpp.

// the next step's shape: lookup drafts (found on the device by the last step) or an MTP step; false: no room
static bool next_step(FE* e, int& ks, bool& lk, bool ahead = false) {
    lk = e->k > 0 && e->lookup_next > 0 && !e->S().nolk;
    // after a lookup step the chain ran on the device when needed; after an MTP step: the drafts its
    // confidence-limited chain kept
    const CardCore* wd = e->W[0];
    // DFlash2: the drafts the worker holds (block or MTP chain), capped below like the MTP count
    const int kd = wd->dfl_on() ? std::max(1, wd->dfl_kv()) : e->S().ck >= 0 ? e->S().ck : e->k;
    ks = lk ? e->lookup_next : kd;
    const int hn = e->S().hist.size();
    if (lk && hn + ks + 2 > e->ctx) { lk = false; ks = kd; }
    // the reply's limit (fc_set_limit): a step gives at most its drafts + 1 tokens, so it checks at most remain - 1 of
    // them, however many there are. Without this a reply could end past its limit
    if (const int rem = e->S().remain; rem > 0 && ks > rem - 1) { lk = false; ks = std::min(kd, rem - 1); }  // (the kept count)
    // rows a step writes: the draft layer's chain writes its K / V up to hn + ks + kc - 1, with kc = max(ks, kmax) when
    // the number of drafts depends on their confidence, else ks
    const CardCore* w0 = e->W[0];
    auto need = [&](int s) {
        if (lk) return hn + s + 2;
        const bool cf = w0->conf_on() && s >= w0->conf_kmin();
        if (w0->dfl_on()) return hn + s + std::max({2, s, e->k});  // (an MTP-picked step's chain: e->k rows past them)
        return hn + s + std::max(2, cf ? std::max(s, w0->conf_kmax()) : s);
    };
    // near the context's end a step that does not fit checks fewer drafts; the reply need not end some tokens early
    if (!lk) while (ks > 1 && need(ks) > e->ctx) ks--;
    const int nr = need(ks);
    if (nr > e->ctx) return false;
    // the step's rows must lie in the slot's region, which may grow, move or push idle slots out: nothing is under way
    // here. A step launched ahead never pauses another sequence
    return ahead ? e->give_region(e->cs, nr, {e->cs}) : e->room_or_pause(e->cs, nr, {e->cs});
}

static int one_step(void* p, int* out);
int fc_trim(void* p, int slot, int pos);
static bool cut_after_token(FE* e, int slot, const int* out, int& cnt);
void fc_step_batch(void* p, const int* slots, int n, int* out, int* cnt);
static void forced_taken(FE* e, Slot& q, int slot, const int* t, int n);
// Pipeline mode, a slot under masks: one step alone through the stages. The last stage checks the caller's drafts
// (spec_io[16..]) with the masks (fc_mask_buffer); no more than those are accepted, and no further rounds start. The
// model's next drafts go to spec_io[0..].
static int ppb_con_step(FE* e, int slot, int* out) {
    Slot& q = e->sl.at(slot);
    if (q.pending < 0 || q.fault) return 0;
    if (q.paused && !e->resume_one(slot, {slot})) {
        if (!e->never_fits(q)) return 0;
        out[0] = EOS;
        return 1;
    }
    if (e->cs != slot) e->bind(slot);
    int* io = e->sio(slot);
    const unsigned* mhb = e->mh(slot);
    const int W = CardCore::MASK_WORDS;
    if (e->k == 0) {  // plain decoding: the host-driven forward, mask row 0 on the last stage (the bound slot's head)
        const int hn = q.hist.size();
        if (hn + 2 > e->ctx || !e->room_or_pause(slot, hn + 2, {slot})) return 0;
        e->job = [&](int r) { if (e->W[r]->plan().last()) e->W[r]->upload_mask(mhb, 1); };  // (every head rank masks its slice)
        e->run("ppb_con_step");
        const int t = e->forward({q.pending}, hn);  // (pushes the pending token to the history)
        if (e->take_nf()) { e->fault(slot, "constrained step (pipeline)", hn); return 0; }
        if (q.pen) {
            e->job = [&](int r) { e->W[r]->pen_host(&t, 1, hn + 1); };
            e->run("ppb_con_step");
        }
        q.pending = t;
        q.synced = false;
        q.undo_at = -1;
        if (q.remain >= 0) q.remain = std::max(0, q.remain - 1);
        out[0] = t;
        q.count_drafts(false, 0, 1);
        return 1;
    }
    const int kb = std::max(1, std::min({e->k, (int)CardCore::MASK_ROWS - 1, MAXM - 1}));
    const int kv = std::max(0, std::min({io[16], kb, 15}));
    const int hn = q.hist.size();
    if (hn + kb + 2 > e->ctx || !e->room_or_pause(slot, hn + kb + 2, {slot})) return 0;
    // a mask for every row of the step: the caller's kv + 1; the rows past the limit repeat row kv. They are never given
    // out, but a valid token keeps the draft layer's rows in range
    e->conmask.resize((size_t)(kb + 1) * W);
    for (int r = 0; r <= kb; r++) memcpy(e->conmask.data() + (size_t)r * W, mhb + (size_t)std::min(r, kv) * W, (size_t)W * 4);
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    std::vector<int> em;
    auto cont = [&](int, const int* t, int c, int*) { em.assign(t, t + c); return false; };
    PpEngine::SrvCon con;
    con.drafts = io + 17;
    con.nd = kv;
    con.mask = e->conmask.data();
    con.mrows = kb + 1;
    std::vector<char> bad(1, 0);
    e->pipeline_engine->srv_decode({slot}, bases, {kv}, kb, 1, cont, &con, &bad);
    if (bad[0]) { e->fault(slot, "constrained step (pipeline)", hn); return 0; }
    const int cnt = (int)em.size();
    if (cnt == 0) return 0;
    q.lookup_old = true; q.ck = -1;
    q.undo_at = hn;
    q.undo_rows = cnt;
    q.hist.push_back(q.pending);
    for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
    q.pending = em[cnt - 1];
    q.synced = false;
    q.batch_history = -1;
    for (int i = 0; i < cnt; i++) out[i] = em[i];
    if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);
    q.count_drafts(false, kv, cnt);
    std::vector<int> row;  // the model's drafts for the next step (the last stage's row after this step)
    io[0] = 0;
    if (e->pipeline_engine->relay_row(slot, row)) {
        io[0] = std::min(e->k, 15);
        for (int i = 0; i < io[0]; i++) io[1 + i] = row[1 + i];
    }
    return cnt;
}
int fc_spec_step(void* p, int* out) {
    FE* e = (FE*)p;
    CpHostHold cp_hold(e, -1, "a step");
    e->pp_idle_polls = 0;
    if (e->bin) e->drain();  // a batched step launched ahead: dropped before a single step
    if (e->S().fault) return 0;
    // idle conversations leave the card on this path too, not only with batches: else one reply alone ran with 2,158 of
    // 9,022 cache slots and was 21 % slower
    if (!e->pipeline_engine && !e->prefilling(e->cs)) e->reclaim_idle();
    if (!e->pipeline_engine && !e->prefilling(e->cs)) e->pre_archive();
    // the bound slot must have a running reply: not released, no prompt in progress; else this step would continue
    // another conversation and give its tokens to the caller
    if (e->prefilling(e->cs) || !e->S().active) {
        static long long n_bug = 0;
        static double t_bug = 0;
        n_bug++;
        if (FE::now_ms() - t_bug > 1000) {  // at most one line per second, with the count
            t_bug = FE::now_ms();
            fprintf(stderr, "[fastcore] BUG: single step on slot %d (%s): no tokens; the caller must fc_resume its running "
                            "sequence first (%lld refused steps)\n", e->cs, e->prefilling(e->cs) ? "its prompt is being prefilled" : "not active", n_bug);
            fflush(stderr);
        }
        return 0;
    }
    if (e->pipeline_engine) {  // mode B: the bound slot as a batch of one (batched steps through the stages)
        const int s = e->cs;  // (a constrained slot: fc_step_batch steps it alone, after any tokens filed for it)
        int c = 0;
        fc_step_batch(p, &s, 1, out, &c);
        return c;
    }
    Slot& qf = e->S();
    const bool forced = !qf.fz.empty() && !qf.con && e->k > 0;
    if (forced) {
        // forced tokens, alone: a step with masks of one token and the forced tokens as drafts, kv = min(forced left -
        // 1, k, 7, reply limit - 1), as a caller with masks would plan it
        const int s = e->cs, W = CardCore::MASK_WORDS;
        int kv = std::max(0, std::min({(int)qf.fz.size() - qf.fi - 1, e->k, 7}));
        if (qf.remain >= 0) kv = std::max(0, std::min(kv, qf.remain - 1));
        unsigned* M = e->mh(s);
        for (int r = 0; r <= kv; r++) {
            const int t = qf.fz[qf.fi + r];
            memset(M + (size_t)r * W, 0, (size_t)W * 4);
            M[(size_t)r * W + (t >> 5)] = 1u << (t & 31);
        }
        int* io = e->sio(s);
        io[16] = kv;
        for (int i = 0; i < kv; i++) io[17 + i] = qf.fz[qf.fi + i];
        qf.con = true;
        e->job = [&](int r) { e->W[r]->set_constrained(s, true); };
        e->run("fc_spec_step");
    }
    const int n = one_step(p, out);
    if (forced) {
        Slot& q2 = e->sl[e->cs];
        q2.con = false;
        const int s = e->cs;
        e->job = [&](int r) { e->W[r]->set_constrained(s, false); };
        e->run("fc_spec_step");
    }
    if (e->take_nf()) {  // the step's rows (the bound slot's) had non-finite values: no tokens, the request fails
        e->fault(e->cs, "decode step", (int)e->S().hist.size());
        return 0;
    }
    if (forced) {
        Slot& q3 = e->S();
        // a slot paused for good / without room ends with EOS alone: the reply ends, no forced-token mismatch
        if (n == 1 && out[0] == EOS && !q3.fz.empty() && q3.fz[q3.fi] != EOS) q3.fz.clear(), q3.fi = 0;
        else forced_taken(e, q3, e->cs, out, n);
    }
    return n;
}
// SPEEDY_FC_STOP_AHEAD=0: a slot with stop strings is never launched ahead, a launched step is dropped when a stop may
// begin, no drafts are noted when a step finishes, and fc_set_limit drops nothing for such a slot
static bool stop_ahead() {
    const bool on = options().stop_ahead != 0;
    return on;
}
static int one_step(void* p, int* out) {
    FE* e = (FE*)p;
    Slot& q = e->S();
    if (q.pending < 0) return 0;
    q.logprobs_step = false;  // (a single step: its logits, if any, are the per-slot rows of fc_logits_read)
    if (q.paused && !e->resume_one(e->cs, {e->cs})) {  // stepped alone: resumes as soon as its region fits
        if (!e->never_fits(q)) return 0;
        out[0] = EOS;
        return 1;
    }
    q.synced = false;
    if (e->k == 0) {
        if ((int)q.hist.size() + 2 > fc_max_context(p) || !e->room_or_pause(e->cs, (int)q.hist.size() + 2, {e->cs})) return 0;
        // constrained (structured output without MTP): this step's mask row 0, which the caller rewrites every step
        const unsigned* mh0 = q.con ? e->mh(e->cs) : nullptr;
        e->job = [&](int r) { e->W[r]->ws_ensure(); if (mh0) e->W[r]->upload_mask(mh0, 1); };
        e->run("spec_step_impl");
        const int pos = q.hist.size();
        const int t = e->forward({q.pending}, pos);
        if (q.pen) {
            e->job = [&](int r) { e->W[r]->pen_host(&t, 1, pos + 1); };
            e->run("spec_step_impl");
        }
        q.pending = t;
        out[0] = t;
        q.count_drafts(false, 0, 1);
        return 1;
    }
    if (q.con) {  // grammar-constrained: the caller's drafts (spec_io[16..]) verified with its masks, no lookahead / lookup
        e->drain();
        int* io = e->sio(e->cs);
        const unsigned* mhb = e->mh(e->cs);
        const int kv = std::max(0, std::min({io[16], e->k, 15}));
        const int hn = q.hist.size(), kk = std::max(kv, e->k);
        if (hn + kk + 2 > e->ctx || !e->room_or_pause(e->cs, hn + kk + 2, {e->cs})) return 0;
        e->job = [&](int r) {
            e->W[r]->sv_load();
            e->W[r]->upload_mask(mhb, kv + 1);
            e->W[r]->upload_drafts(io + 17, kv);
            e->W[r]->spec_launch_con(kv, e->k);
        };
        e->run("spec_step_impl");
        std::vector<int> em(MAXM + 1);
        int cnt = 0;
        e->job = [&](int r) {
            std::vector<int> v(MAXM + 1);
            const int c = e->W[r]->spec_finish(v.data());
            if (r == 0) { em = v; cnt = c; io[0] = e->W[0]->next_drafts(e->cs, e->k, io + 1); }
        };
        e->run("spec_step_impl");
        e->prev_lk = false;
        e->lookup_next = 0;
        q.lookup_old = true; q.ck = -1;
        q.undo_at = (int)q.hist.size();
        q.undo_rows = cnt;
        q.hist.push_back(q.pending);
        for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
        q.pending = em[cnt - 1];
        for (int r = 0; r < e->ng; r++) e->W[r]->set_prev_m(cnt);
        for (int i = 0; i < cnt; i++) out[i] = em[i];
        if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);
        q.count_drafts(false, kv, cnt);
        return cnt;
    }
    if (!e->inflight) {  // the slot's speculative state may be in its stash (batched steps / a switch)
        e->job = [&](int r) { e->W[r]->sv_load(); };
        e->run("spec_step_impl");
        if (q.lookup_old) {
            q.lookup_old = false;
            e->lookup_next = 0;
            e->prev_lk = false;
            if (e->W[0]->lookup_on()) {
                std::vector<int> h = q.hist;
                h.push_back(q.pending);
                e->job = [&](int r) { e->W[r]->set_history(h.data(), (int)h.size(), e->k); };
                e->run("spec_step_impl");
                e->lookup_next = e->W[0]->lookup_drafts();
            }
        }
    }
    int ks;
    bool lk;
    if (e->inflight) {  // launched ahead by the previous call
        ks = e->ahead_ks;
        lk = e->ahead_lk;
    } else {
        if (!next_step(e, ks, lk)) return 0;
        e->job = [&](int r) { e->W[r]->spec_launch(ks, lk); };
        e->run("spec_step_impl");
    }
    e->inflight = false;
    std::vector<int> em(MAXM + 1);
    int cnt = 0;
    // stop strings: the next step's drafts are read now, while the card is free: fc_drafts then need not wait for the
    // step launched ahead, and returns that step's drafts, not the ones after it
    const bool wd = q.drafts_wanted && stop_ahead();
    const int hw = e->hw();
    std::vector<int> drb(MAXM - 1);  // (vtok_ holds MAXM ints: the pending token + MAXM - 1 drafts)
    e->job = [&](int r) {
        std::vector<int> v(MAXM + 1);
        const int c = e->W[r]->spec_finish(v.data());
        if (r == 0) { em = v; cnt = c; }
        if (wd && r == hw) e->W[r]->next_drafts(e->cs, MAXM - 1, drb.data());
    };
    e->run("spec_step_impl");
    q.ck = e->W[0]->conf_next(-1);  // (-1: not a confidence step)
    e->prev_lk = lk;
    e->lookup_next = e->W[0]->lookup_drafts();
    // processed now: the previous pending token + the accepted drafts (all emitted tokens but the last)
    q.undo_at = (int)q.hist.size();
    q.undo_rows = cnt;
    q.hist.push_back(q.pending);
    for (int i = 0; i + 1 < cnt; i++) q.hist.push_back(em[i]);
    q.pending = em[cnt - 1];
    for (int r = 0; r < e->ng; r++) e->W[r]->set_prev_m(cnt);
    for (int i = 0; i < cnt; i++) out[i] = em[i];
    if (q.remain >= 0) q.remain = std::max(0, q.remain - cnt);  // 0: exhausted (-1: no limit)
    // the slot's cut token (fc_cut_after): the step ends there, and nothing is launched ahead because the caller changes
    // the decoding next
    const int cnt0 = cnt;
    const bool cut = q.cut >= 0 && q.fz.empty() && cut_after_token(e, e->cs, out, cnt);
    // (after the cut; with the block drafter the number checked can be 0 although ks is 1)
    q.count_drafts(lk, e->W[0]->dfl_on() && !lk ? e->W[0]->dfl_lkv() : ks, cnt);
    if (wd && cnt == cnt0) {  // (as many as the next step may verify: lookup, DFlash, MTP chain)
        q.dr = drb, q.drafts_at = (int)q.hist.size(), q.drafts_after = q.pending;
        const CardCore* w0 = e->W[0];
        q.drafts_n = std::min(MAXM - 1, std::max({e->k, e->lookup_next, w0->dfl_on() ? w0->dfl_kv() : 0, q.ck}));
    }
    // starts the next step now, so the cards work while the caller handles these tokens. Not after an end token, past
    // the limit, where a stop string may begin, or while a prompt waits
    bool eos = cut;
    for (int i = 0; i < cnt; i++) eos |= out[i] == EOS || out[i] == EOS + 2;
    const bool la_env = options().launch_ahead;
    if (la_env && e->lookahead && !e->hold_steps && !eos && q.remain != 0 && steps_beside_prompt(e)) {
        int ks2;
        bool lk2;
        if (next_step(e, ks2, lk2, true)) {
            e->job = [&](int r) { e->W[r]->spec_launch(ks2, lk2); };
            e->run("spec_step_impl");
            e->inflight = true;
            e->ahead_ks = ks2;
            e->ahead_lk = lk2;
        }
    }
    return cnt;
}
