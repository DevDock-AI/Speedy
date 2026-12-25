// Start of a request: a slot for it and the longest stored beginning.
// A part of the session: included once, by session_tmp.cpp.

// fc_start_begin refusals (the server requeues NO_ROOM / BUSY while sequences run, fails the others at once)
enum { FC_START_NO_ROOM = -1, FC_START_BAD_INPUT = -2, FC_START_TOO_LONG = -3, FC_START_BUSY = -4, FC_START_DISK = -5 };
// the first id that would read past the embedding table (outside [0, VOCAB); image rows >= kImgToken allowed when
// img), else -1
static int check_ids(const int* ids, int n, bool img = true) {
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || (ids[i] >= VOCAB && (!img || ids[i] < kImgToken))) return i;
    return -1;
}
// a slot for a new sequence of n tokens (free, or the least valuable idle one evicted to the archive), with its region
static int acquire_slot(FE* e, int n, const std::vector<int>& protect) {
    // can the region fit at all beside the running and protected slots? If not, refuse before anything leaves: a start
    // that waits for a running sequence must not push out the idle ones at each try
    e->update_periods();
    if (n > e->np * e->period) return -1;
    {
        long long fixed = 0;
        for (int i = 0; i < (int)e->sl.size(); i++)
            if (e->sl[i].cap && (e->sl[i].active || std::find(protect.begin(), protect.end(), i) != protect.end()))
                fixed += e->sl[i].cap;
        if (fixed + std::min(e->np, e->periods_of(n + e->reserve)) > e->np) return -1;
    }
    int y = -1;
    const bool dyn = options().reuse_idle_slots != 0;
    // the line about another slot: only while serving (not for the start-up timing), and once the region is there
    char gline[320] = "";
    if (!dyn) {  // the first slot without a conversation, else the idle one unused for longest
        y = e->free_slot();
        if (y < 0) {
            y = e->idle_to_leave(-1, protect, true);
            if (y < 0) return -1;
            e->free_the_slot(y, true, "a new conversation needed the slot");
        }
    } else {
        // Which slot (slot_policy.h): a free one whose memory is there; else another one is opened while the expert
        // cache has enough, or while no idle conversation is cold; else the cold one unused for longest is replaced, and
        // the cache keeps its memory. SPEEDY_FC_DYN_WARM_S: how long a conversation that came back or is long counts as
        // warm; by default as long as the reclaim of state blocks waits. SPEEDY_FC_DYN_WARM_TOKENS: long from here.
        const double t_warm = options().warm_s.or_(options().give_back_short_s);
        const long long warm_tok = options().warm_tokens;
        const int M = (int)e->sl.size();
        const double now_s = FE::now_ms() / 1e3;
        const std::vector<slotp::SlotView> sv = e->view_slots(protect, now_s);
        const slotp::Scan c = slotp::scan(sv, t_warm, warm_tok);
        slotp::In in;
        in.claimed = e->claimed_slots();
        in.max = M;
        in.claimed_free = c.cfree >= 0;
        in.lent_free = c.lfree >= 0;
        in.idle_any = c.v_any >= 0;
        in.idle_cold = c.v_cold >= 0;
        in.grow_free = c.lfree >= 0 && in.claimed < M && e->grow_free();
        // below the maximum a cold conversation is replaced only when nothing of it is lost: the archive is on, and its
        // write pushes nothing out. With KV in host memory too (the cache kept 15,040 experts and not 10,650);
        // SPEEDY_FC_DYN_KVRAM=0: not there
        const bool kvram = options().reuse_idle_slots_host_kv != 0;
        in.no_reuse = slotp::no_reuse_for(e->budget != 0, e->W[0]->kv_stream(), kvram, false);
        slotp::Out o = slotp::decide(in);
        double ms_write = -1;  // the reuse's archive write on this request's path (-1: none, the copy was made in idle time)
        if (o.pick == slotp::Pick::REUSE && o.reuse_cold_only) {
            Slot& q = e->sl[c.v_cold];
            auto whole = [&] { return q.synced && q.conv && q.conv->end && q.conv->toks.size() == q.hist.size(); };
            // and its copy must not be the next to leave: there has to be room for one more of its size, or for the new
            // prompt's own checkpoints if those are bigger (with a tiny archive all 14 of 14 copies were lost that way).
            // All this is checked before the write. A write above SPEEDY_FC_DYN_WRITE_MB per card does not happen while
            // a request waits: it gets another slot, and the idle conversation leaves later in pieces
            size_t need = 0, need_card = 0;
            if (!whole()) e->bytes_to_write(c.v_cold, need, need_card);
            const bool fits = slotp::copy_fits(e->aused(), q.conv ? FE::bytes_copied(*q.conv) : 0, need, e->prompt_bytes(n), e->archive_limit());
            const slotp::Why pre = slotp::reuse_precheck(fits, whole() ? 0 : (long long)need_card, e->write_cap());
            if (pre != slotp::Why::NONE) {
                in.no_reuse = pre;
                o = slotp::decide(in);
            } else if (!whole()) {
                const double t0 = FE::now_ms();
                if (c.v_cold == e->cs) e->drain();
                e->sync(c.v_cold, 1 << 30, true, FE::ROOM_NONE);  // (rows written before a refused state stay archived)
                ms_write = FE::now_ms() - t0;
                if (!whole()) {
                    in.no_reuse = slotp::Why::WRITE_REFUSED;
                    o = slotp::decide(in);
                }
            }
        }
        switch (o.pick) {
            case slotp::Pick::TAKE_FREE: y = c.cfree; break;
            case slotp::Pick::GROW: {
                y = c.lfree;
                char wb[96] = "";
                const int v = o.why == slotp::Why::WARM ? c.v_any : o.why == slotp::Why::WRITE_REFUSED || o.why == slotp::Why::ARCHIVE_OFF || o.why == slotp::Why::ARCHIVE_TIGHT ||
                              o.why == slotp::Why::KV_RAM || o.why == slotp::Why::WRITE_ON_PATH ? c.v_cold : -1;
                if (v >= 0) {
                    const Slot& q = e->sl[v];
                    snprintf(wb, sizeof wb, ": conversation %d idle %.1f s, %d turns, %zu tokens", q.conv->id, sv[v].idle_s, q.conv->turns,
                             q.hist.size());
                }
                if (e->serves_now)
                    snprintf(gline, sizeof gline, "[fastcore] slots: grow to %d of %d (slot %d, %d cache groups in its block; %s%s)\n", in.claimed + 1, M, y,
                             c.lres, slotp::why_text(o.why), wb);
                break;
            }
            case slotp::Pick::REUSE: {
                y = o.reuse_cold_only ? c.v_cold : c.v_any;
                char why[160] = "a new conversation needed the slot";
                if (o.reuse_cold_only) {
                    if (ms_write >= 0) snprintf(why, sizeof why, "dynamic slots: a new conversation reuses the slot, the expert cache is short; archive write %.1f ms on its path", ms_write);
                    else snprintf(why, sizeof why, "dynamic slots: a new conversation reuses the slot, the expert cache is short; archived in idle time");
                }
                e->free_the_slot(y, true, why);
                break;
            }
            case slotp::Pick::QUEUE: return -1;
        }
    }
    // The slot's memory is mapped now, on all cards or on none. If there is none, the slot of an idle conversation is
    // taken: first one whose copy is whole, then one whose write is allowed as above, unused for longest first; with the
    // archive off simply the one unused for longest. If there is none either, the request waits
    // (slotp::lazy_fallback_pick). The process never ends for this.
    if (!e->back_slot(y)) {
        std::vector<int> cand;  // (idle_to_leave also returns slots without a conversation: here only idle conversations' backed slots)
        for (int i = 0; i < (int)e->sl.size(); i++) {
            const Slot& q = e->sl[i];
            if (i == y || !q.conv || q.active || q.paused || std::find(protect.begin(), protect.end(), i) != protect.end()) continue;
            bool backed = true;
            for (CardCore* w : e->W) backed = backed && w->ss_backed(i);
            if (backed) cand.push_back(i);
        }
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return kve::goes_first(FE::rank_of(*e->sl[a].conv), FE::rank_of(*e->sl[b].conv)); });
        std::vector<slotp::FbCand> fc;
        for (int i : cand) {
            const Slot& q = e->sl[i];
            slotp::FbCand f;
            f.slot = i;
            f.whole = e->budget != 0 && q.synced && q.conv->end && q.conv->toks.size() == q.hist.size();
            if (e->budget != 0 && !f.whole) {
                size_t need = 0, need_card = 0;
                e->bytes_to_write(i, need, need_card);
                const bool fits = slotp::copy_fits(e->aused(), FE::bytes_copied(*q.conv), need, e->prompt_bytes(n), e->archive_limit());
                f.precheck = slotp::reuse_precheck(fits, (long long)need_card, e->write_cap()) == slotp::Why::NONE;
            }
            fc.push_back(f);
        }
        const int v = slotp::lazy_fallback_pick(fc, e->budget != 0);
        if (v < 0) return -1;
        if (v == e->cs) e->drain();
        e->free_the_slot(v, true, "a lazy slot could not be backed (no VRAM): a new conversation needed the slot");
        y = v;
        gline[0] = 0;
    }
    std::vector<int> pr = protect;
    pr.push_back(y);
    if (!e->give_region(y, n, pr)) return -1;
    if (gline[0]) fputs(gline, stderr);
    return y;
}

// Start of a prompt: picks the best stored beginning (the end of a conversation in a slot, a checkpoint, a state in the
// archive), gets a slot with room, copies what is not in place, and plans the rest. Returns the slot or a FC_START_*
// code; the server tries again only for no room and for prompts in progress. A refusal before drain() changes nothing.
int fc_start_begin(void* p, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img,
                   int img_rows, const int* rope3, int delta) {
    FE* e = (FE*)p;
    if ((int)e->pfs.size() >= e->max_pf) return FC_START_BUSY;  // prompts in flight
    if (n <= 0) return FC_START_BAD_INPUT;
    if (n + 2 > fc_max_context(p)) return FC_START_TOO_LONG;
    if (int b = check_ids(ids, n); b >= 0) {  // would read past the embedding table
        fprintf(stderr, "[fastcore] start: prompt token %d is %d, outside the vocabulary [0, %d)\n", b, ids[b], VOCAB);
        return FC_START_BAD_INPUT;
    }
    int picture_rows_n = 0;
    for (int i = 0; i < n; i++) picture_rows_n += ids[i] >= kImgToken;
    if (picture_rows_n && e->pipeline_engine && e->pipeline_engine->nstage() != e->ng) {
        fprintf(stderr, "[fastcore] start: image prompts are not supported with SPEEDY_FC_PAR=pptp; run with SPEEDY_FC_PAR=tp or pp\n");
        return FC_START_BAD_INPUT;
    }
    if (picture_rows_n != img_rows || (picture_rows_n && (!img || !rope3))) {
        fprintf(stderr, "[fastcore] start: %d image rows in the prompt, %d embeddings%s\n", picture_rows_n, img_rows,
                picture_rows_n && !rope3 ? ", no positions" : "");
        return FC_START_BAD_INPUT;
    }
    const double ts0 = FE::now_ms();  // phases of a slow start (log line below)
    if (e->dk && e->disk_prepare(ids, n)) return FC_START_DISK;  // (a conversation being read back: nothing changed here)
    e->drain();
    const double ts_drain = FE::now_ms();
    e->hold_steps = false;
    e->k = std::max(0, std::min(k, std::min(e->kmax, MAXP - 1)));  // (a step checks at most MAXP rows)
    if (e->k > 0) for (int r = 0; r < e->ng; r++) e->W[r]->dfl_set_mtp_k(e->k);  // (host-side value)
    FE::Pf pf;
    pf.t_begin = FE::now_ms();
    const bool once = !e->start_keep && !e->unparking && e->budget;
    if (once)   // it must not extend a resident conversation in place: that one goes to the archive first
        for (int i = 0; i < (int)e->sl.size(); i++)
            if (e->sl[i].conv && !e->sl[i].active && !e->sl[i].paused) e->free_the_slot(i, true, "a one-shot request needs the slot");
    FE::Src s = e->best(ids, n, false);
    if (!e->budget && s.c && !s.live) s = FE::Src{};  // archive off: only a live sequence is reused
    if (e->disk_from) {  // a file goes further than anything in memory: into the slot itself, without a copy
        const int known = s.maxm;
        s = FE::Src{};
        s.maxm = known;
    }
    struct Unread { FE* e; ~Unread() { e->disk_from.reset(); } } unread{e};
    const double ts_best = FE::now_ms();
    const char* src = "new";  // where the start resumed (slow-start log)
    bool l_ck = false;         // the resume point L is a checkpoint the conversation keeps ()
    double ms_save = 0, ms_pin = 0;
    e->hold = s.c;
    int L = 0, y = -1;
    int copied = 0;              // rows taken over from a stored beginning
    bool from_archive = false;   // ... that lay in the host archive
    auto new_conv = [&](const FE::Src* from) -> Conv* {
        Conv d;
        d.id = e->next_id++;
        if (from) {
            kve::fork_from(d, *from->c, ids, from->L);
            // The count of turns follows a conversation's own line: a branch past the system part that keeps at least
            // half of the text counts on (some clients edit their history each turn). A single question that only shares
            // the system part starts at 0, else many of them would all look warm. The affinity key cannot tell them
            // apart, it is made from the system part.
            const Conv& fc = *from->c;
            const long long src_tok = fc.slot >= 0 ? (long long)e->sl[fc.slot].hist.size() : (long long)fc.toks.size();
            d.turns = slotp::inherit_turns(from->L, hint, src_tok, fc.turns);
        }
        e->convs.push_back(std::move(d));
        return &e->convs.back();
    };
    Conv* target = nullptr;
    if (s.c && s.live) {  // the live end of a resident sequence: in place
        y = s.c->slot;
        L = s.L;
        target = s.c;
        src = "live end";
        {
            const double tp = FE::now_ms();
            if (!e->give_region(y, n, {y})) return e->hold = nullptr, -1;
            pf.ms_pool = FE::now_ms() - tp;
        }
        e->bind(y);
        // The end before this turn stays as a checkpoint, for a later branch of the same text or the turn after such a
        // branch: the state archived while idle, or one saved now (about 70 MB per card). Not when a parked reply
        // resumes.
        if (e->budget && !e->unparking) {
            Slot& q0 = e->sl[y];
            std::shared_ptr<State> st;
            const double tv = FE::now_ms();
            if (q0.synced && s.c->end && s.c->end->pos == (int)q0.hist.size()) st = s.c->end;
            else st = e->save_state(y, true, 4);
            ms_save = FE::now_ms() - tv;
            if (st) {
                st->kind = 4;
                e->add_ck(s.c, st);
                l_ck = true;
            }
        }
    } else if (s.c && s.c->slot >= 0) {  // a checkpoint of a resident sequence: its KV rows copied D2D into a new slot
        const int x = s.c->slot;
        const double t0 = FE::now_ms();
        y = acquire_slot(e, n, {x});
        pf.ms_pool = FE::now_ms() - t0;  // (may evict + archive another slot)
        L = s.L;
        src = y < 0 ? "same slot" : "other slot";
        l_ck = true;  // (s.st: a checkpoint of s.c, forked into the new conversation)
        if (y < 0) {  // no other slot (e.g. SPEEDY_FC_MAX_SEQS=1): in place, the slot's conversation stays archived only
            if (e->sl[x].active) return e->hold = nullptr, -1;
            if (e->budget && !e->sl[x].synced) e->sync(x);
            y = x;
            if (!e->give_region(y, n, {y})) return e->hold = nullptr, -1;
            e->bind(y);
        } else {
            const int fb = e->sl[x].base, tb = e->sl[y].base;
            e->bind(y);
            e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->kv_move(fb, tb, L); e->W[r]->dfl_copy(x, y); };  // (+ the drafter ring)
            e->run("acquire_slot");
        }
        const bool pend = s.st->pend;
        e->xfer(*s.st, [&](int r, std::vector<CardCore::Piece>& ps) { e->W[r]->state_pieces_of(y, pend, ps); }, false);
        e->each([&](CardCore* w) { w->set_slot_prev_m(y, pend ? s.st->prev_m : 0); }, "set_prev_m");
        if (y == x) e->sl[y].hist.resize(L);
        else e->sl[y].hist.assign(e->sl[x].hist.begin(), e->sl[x].hist.begin() + L);
        target = new_conv(&s);
        if (y == x) {  // the old conversation left the slot
            Conv* old = s.c;
            old->slot = -1;
            // (states past its archived rows serve no restore now, as in free_the_slot; KV in RAM after drop_rows: none at all)
            if (!e->sl[x].synced) kve::cut(*old, old->kv_n);
            if (!kve::reachable(*old) || !e->budget) e->forget(old);
            e->sl[y].conv = nullptr;
        }
        copied = L;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
    } else if (s.c) {  // archived: KV segments + state from host memory
        const double t0 = FE::now_ms();
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        pf.ms_pool = FE::now_ms() - t0;
        L = s.L;
        e->bind(y);
        std::vector<Seg*> use;
        for (auto& g : s.c->segs)
            if (g->t0 < L) use.push_back(g.get());
        e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->dfl_forget(y); };  // (no drafter rows from the archive)
        e->run("acquire_slot");
        const int b = e->sl[y].base;
        // only positions below L: a segment can be far longer (a conversation of 138K, resumed at its system part by a
        // prompt of 25K), and the new region has room for this prompt only. The whole segment would run into the next
        // slot or the expert cache
        for (Seg* g : use) e->copy_part(*g, b, g->t0, g->t1, L);
        const bool pend = s.st->pend;
        e->xfer(*s.st, [&](int r, std::vector<CardCore::Piece>& ps) { e->W[r]->state_pieces_of(y, pend, ps); }, false);
        e->each([&](CardCore* w) { w->set_slot_prev_m(y, pend ? s.st->prev_m : 0); }, "set_prev_m");
        e->sl[y].hist.assign(s.c->toks.begin(), s.c->toks.begin() + L);
        if (s.st == s.c->end && !once) {  // the whole conversation continues
            target = s.c;
            // (a refused write leaves states and rows past its last end: they belong to the old branch, this turn may differ)
            kve::cut(*s.c, L);
            // here too the end before this turn stays as a checkpoint: a reply the caller cut short leaves an end that
            // the next turn does not contain, and that turn can then resume here
            if (s.st->kind != 4 && s.st->kind != 6 && !e->unparking) {  // (a parked reply's resume: no turn end)
                s.st->kind = 4;
                e->add_ck(s.c, s.st);
            }
            // (a kind 4 / 6 end read back from disk is not in the checkpoint list: keep the old stops then)
            l_ck = std::find(s.c->ck.begin(), s.c->ck.end(), s.st) != s.c->ck.end();
        } else {
            target = new_conv(&s);
            l_ck = true;
        }
        src = "archive";
        copied = L;
        from_archive = true;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
    } else if (s.pin) {  // a pinned system prefix: its KV rows + state from host memory, a new conversation shares them
        const double t0 = FE::now_ms();
        // getting a slot can write to the archive, which under memory pressure drops pinned beginnings: this one is held
        // until it is copied
        e->pin_in_use = s.pin;
        struct Unhold { FE* e; ~Unhold() { e->pin_in_use = nullptr; } } unhold{e};
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        pf.ms_pool = FE::now_ms() - t0;
        Pin& pn = *s.pin;
        L = s.L;
        src = "pinned prefix";
        l_ck = true;
        e->bind(y);
        e->job = [&](int r) { e->W[r]->kv_claim(L); e->W[r]->dfl_forget(y); };  // ()
        e->run("acquire_slot");
        e->copy_part(*pn.kv, e->sl[y].base, 0, L, L);
        e->xfer(*pn.st, [&](int r, std::vector<CardCore::Piece>& ps) { e->W[r]->state_pieces_of(y, false, ps); }, false);
        e->each([&](CardCore* w) { w->set_slot_prev_m(y, 0); }, "set_prev_m");
        e->sl[y].hist.assign(pn.toks.begin(), pn.toks.end());
        target = new_conv(nullptr);
        target->segs.push_back(pn.kv);
        target->kv_n = L;
        target->ck.push_back(pn.st);
        pn.used = ++e->tick;
        copied = L;
        from_archive = true;
        pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
        if (e->log) fprintf(stderr, "[fastcore] archive: slot %d starts from the pinned system prefix (%d tokens, %.1f ms)\n", y, L,
                            pf.ms_restore);
    } else {
        const double t0 = FE::now_ms();
        y = acquire_slot(e, n, {});
        if (y < 0) return e->hold = nullptr, -1;
        e->bind(y);
        if (e->disk_from) {
            pf.ms_pool = FE::now_ms() - t0;
            const int upto = e->disk_from->L;
            e->job = [&](int r) { e->W[r]->kv_claim(upto); e->W[r]->dfl_forget(y); };
            e->run("acquire_slot");
            if (e->disk_load_direct(y)) {
                copied = L = upto;
                src = "disk";
                pf.ms_restore = FE::now_ms() - t0 - pf.ms_pool;
            }
        }
        if (!L) {
            e->job = [&](int r) { e->W[r]->reset_slot(y); e->W[r]->dfl_forget(y); };  // ()
            e->run("acquire_slot");
        }
        e->sl[y].hist.clear();
        target = new_conv(nullptr);
        if (L) {
            const std::vector<int>& k = e->disk_from->m.toks;
            e->sl[y].hist.assign(k.begin(), k.begin() + L);
            if (e->disk_from->whole) target->file_path = e->disk_from->path;  // (its next file replaces this one)
        }
    }
    e->hold = nullptr;
    // which drafter works best is remembered per conversation: kept only when its own slot goes on, reset for every
    // other start, on all cards at the same point
    if (!(s.c && s.live) && e->W[0]->dfl_on()) e->each([&](CardCore* w) { w->dfl_new_conv(y); }, "dfl_new_conv");
    const double ts_src = FE::now_ms();
    Slot& q = e->sl[y];
    if (q.conv != target) q.synced = false;
    q.conv = target;
    target->slot = y;
    target->once = once;
    if (!e->budget && !e->unparking) target->dk_no = !e->start_keep;  // (a one-shot request's conversation gets no file)
    q.dirty = false;
    q.batch_history = -1;
    q.synced = false;
    q.used = target->used = ++e->tick;
    e->idle_before_s = target->t_used > 0 ? FE::now_ms() / 1e3 - target->t_used : -1;
    target->t_used = FE::now_ms() / 1e3;
    if (!e->unparking) target->turns++;
    target->affinity = affinity;
    if (!e->budget) {  // archive off: forget the conversations without a slot
        for (auto it = e->convs.begin(); it != e->convs.end();)
            it = it->slot < 0 ? e->convs.erase(it) : std::next(it);
        target->ck.clear();
    }
    // the start resumed exactly at the system part's end from a conversation's checkpoint: that beginning is pinned now
    // if it is not
    if (e->pin_budget && hint == L && L > 0 && !s.pin && !s.live && s.st && !s.st->pend) {
        const double tq = FE::now_ms();
        e->pin_beginning(y, L, s.st);
        ms_pin = FE::now_ms() - tq;
    }
    pf.from_kind = src;
    pf.from_conv = s.c ? s.c->id : -1;
    pf.from_state = s.live ? nullptr : s.st;
    if (!strcmp(src, "archive")) {  // (the archived segments it read; target may be s.c itself: its own copy)
        for (auto& g : s.c->segs) if (g->t0 < L) pf.from_segments.push_back(g);
    } else if (s.pin) {
        pf.from_segments.push_back(s.pin->kv);
    }
    pf.reused = L;
    pf.copied = copied;
    pf.from_archive = from_archive;
    pf.idle_s = e->idle_before_s;
    pf.on = true;
    pf.slot = y;
    q.undo_at = -1;
    q.drafts_wanted = false;
    // a new request starts unconstrained, also on the devices (free_the_slot / fc_reset clear only the host flag)
    q.con = false;
    q.fz.clear(), q.fi = 0;
    q.pipeline_out.clear();
    q.pen = false;  // set_sampling (next) turns the penalty off; fc_set_penalty after it
    q.ban = false;  // a new request starts without a token ban (fc_ban_tokens after start_begin sets it again)
    q.cut = -1;     // (fc_cut_after after start_begin sets it again)
    q.lp = false;
    q.logprobs_batched = q.logprobs_step = false;
    q.drafts_at = -1;
    if (q.nolk) {
        q.nolk = false;
        e->each([&](CardCore* w) { w->set_no_lookup(y, false); }, "set_no_lookup");
    }
    // (the cards' list of banned tokens is cleared whatever the host remembers: several ways to free a slot reset only
    // the host's flag. Costs nothing until the first ban)
    e->job = [&](int r) {
        e->W[r]->set_constrained(y, false);
        e->W[r]->set_ban(y, nullptr, 0);
        e->W[r]->set_rules(y, nullptr, nullptr, nullptr, 0, 0);  // (fc_set_rules after start_begin sets them)
    };
    e->run("acquire_slot");
    q.active = true;  // taken (not evicted by another start) until released
    q.paused = false;
    if (e->W[0]->kv_stream()) e->update_top();  // KV in RAM: block-cache entries sized to the active regions
    q.admit = ++e->admit_tick;
    pf.ids.assign(ids, ids + n);
    pf.n = n;
    pf.i = L;
    pf.hint = hint;
    // pictures: their rows go into the picture table behind those of other prompts in progress; ids for the cards,
    // positions, the slot's shift of positions (0: text), and no table of pieces from an earlier prompt
    if (picture_rows_n) {
        int base = 0;
        for (auto& x : e->pfs)
            if (x.picture_rows) base = std::max(base, x.picture_first + x.picture_rows);
        if ((size_t)(base + picture_rows_n) > e->img_cap) {
            // (mode B: the micro-batches of other prompts in the stage queues read the old table until it is replaced)
            if (e->pipeline_engine)
                for (auto& x : e->pfs) e->pipeline_rest(x.slot, false);
            const size_t cap = std::max<size_t>(base + picture_rows_n, 2 * e->img_cap);
            bf16* t = nullptr;
            CUDA_CHECK(cudaSetDevice(e->devs[0]));
            CUDA_CHECK(cudaHostAlloc((void**)&t, cap * H * sizeof(bf16), cudaHostAllocMapped | cudaHostAllocPortable));
            if (base) memcpy(t, e->img, (size_t)base * H * sizeof(bf16));
            e->job = [&](int r) { e->W[r]->set_image_table(t); };
            e->run("acquire_slot");
            if (e->img) CUDA_CHECK(cudaFreeHost(e->img));
            e->img = t;
            e->img_cap = cap;
        }
        memcpy(e->img + (size_t)base * H, img, (size_t)picture_rows_n * H * sizeof(bf16));
        pf.dev.assign(ids, ids + n);
        for (int i = 0, j = 0; i < n; i++)
            if (ids[i] >= kImgToken) pf.dev[i] = kImgToken + base + j++;
        pf.r3.assign(rope3, rope3 + 3 * (size_t)n);
        pf.picture_first = base;
        pf.picture_rows = picture_rows_n;
    } else {
        delta = 0;
    }
    e->job = [&](int r) { e->W[r]->set_rope_slot(y, delta); e->W[r]->set_rope_chunk(y, 0, 0, nullptr); };
    e->run("acquire_slot");
    if (e->budget) {  // checkpoints of the committed state: the system end (hint), every ckpt_every, the prompt end - 1
        std::vector<int> c;
        if (hint > L && hint < n && hint >= e->ckpt_min) c.push_back(hint);
        // the divergence point from a known sequence (a third prompt sharing it resumes there)
        if (s.maxm > L + e->ckpt_min && s.maxm < n - 1) c.push_back(s.maxm);
        // not within ckpt_min rows after a resumed start L, which is a checkpoint already: the stop would split a short
        // addition into two batches, each reading all experts (90K + 1,024 rows: first token 180 -> 211 ms). A later
        // prompt that branches there resumes at most ckpt_min rows earlier
        if (e->ckpt_every > 0)
            for (int q2 = (L / e->ckpt_every + 1) * e->ckpt_every; q2 < n - 1; q2 += e->ckpt_every)
                if (!l_ck || L == 0 || q2 >= L + e->ckpt_min) c.push_back(q2);
        // The prompt's end is saved too; it is the slot's state anyway, so no batch is cut. A client that sends back
        // another text than the reply, or drops the thinking, resumes here; else its next turn computed this one's rows
        // again (about 300 per turn in agent runs). Only the latest is kept. SPEEDY_FC_CKPT_PE=0: off.
        const bool pe = options().checkpoint_prompt_end != 0;
        if (pe && n > L) c.push_back(n);
        // the starts of the last ckpt_tail messages, if past L + ckpt_min, so that a short addition is not split
        pf.marks.clear();
        // (where each batch copies over 10 GB of experts a stop costs a batch: a new prompt of 67K 10.9 -> 11.6 s,
        // though a changed last message 10.3 -> 0.95 s. So there only with SPEEDY_FC_CKPT_TAIL_SNAP=1; with fewer such
        // experts a stop costs 50 to 80 ms: on)
        bool tail_on = e->ckpt_tail > 0 && (e->messages_always || e->stops_are_cheap());
        if (e->ckpt_tail > 0 && (int)tail_on != e->messages_planned) {  // (the 10 GB rule switched at runtime, e.g. VRAM pressure)
            fprintf(stderr, "[fastcore] message-start checkpoints %s (host-backed experts per card %s 10 GB)\n", tail_on ? "on again" : "off",
                    tail_on ? "<=" : ">");
            e->messages_planned = tail_on;
        }
        for (int i = n - 1 - e->messages_gap; tail_on && i > L + e->ckpt_min && (int)pf.marks.size() < e->ckpt_tail; i--)
            if (ids[i] == e->ckpt_mark && i != hint) { pf.marks.push_back(i); c.push_back(i); }
        // the start of the last message, the reply's header: the same prompt again, or the same text with another
        // header, resumes there. With a long rest it replaces the stop at n - 1 and costs nothing; a short rest is
        // simply computed again (a stop costs about 35 ms). SPEEDY_FC_CKPT_TURN=0: off, 2: always
        const int turn_ck = options().checkpoint_last_message;
        bool turn = false;
        if (turn_ck > 1 || (turn_ck && n - 1 - L >= e->end_cut))
            for (int i = n - 1; i > L && i >= n - 256; i--)
                if (ids[i] == e->ckpt_mark) {
                    if (i != hint && std::find(pf.marks.begin(), pf.marks.end(), i) == pf.marks.end()) { pf.marks.push_back(i); c.push_back(i); }
                    turn = true;
                    break;
                }
        if (!turn && n - 1 - L >= e->end_cut) c.push_back(n - 1);  // a shorter rest is cheaper to redo than to split off
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        if (once) {  // only the shared prefix (hint) is worth a state
            pf.marks.clear();
            c.erase(std::remove_if(c.begin(), c.end(), [&](int x) { return x != hint; }), c.end());
        }
        pf.cks = c;
    }
    {  // expert cache: per-request summary of the previous generation (server log), then fresh counters (here, on a
       // start that goes ahead: a refused start retried while others decode neither prints nor resets them)
        const bool lg = options().log_expert_cache;
        if (!e->pipeline_engine) {
            if (lg && e->W[0]->ec_stats().dec_steps > 0) fprintf(stderr, "[fastcore] %s\n", ec_summary(e->W).c_str());
        } else if (lg) {  // (stats read on the stage threads: prompts in flight use the workers)
            long long ds = 0;
            e->each([&](CardCore* w) { if (w == e->W[0]) ds = w->ec_stats().dec_steps; }, "ec_stats");
            if (ds > 0) {
                std::string sm;
                e->each([&](CardCore* w) { if (w == e->W[0]) sm = ec_summary(e->W); }, "ec_stats");
                fprintf(stderr, "[fastcore] %s\n", sm.c_str());
            }
        }
        e->each([](CardCore* w) { w->ec_reset_stats(); }, "ec_reset");
    }
    {  // a start that held the caller (the server's scheduler loop) long: where the time went
        const double slow = options().log_slow_start_ms;
        const double t1 = FE::now_ms();
        if (slow > 0 && t1 - ts0 >= slow)
            fprintf(stderr, "[fastcore] slow start: slot %d, %d tokens, %d reused (%s): %.0f ms = disk check + drain %.0f, lookup %.0f, "
                    "slot + copy %.0f (pool %.0f, restore %.0f, live-end save %.0f), setup %.0f (prefix pin %.0f)\n", y, n, L, src,
                    t1 - ts0, ts_drain - ts0, ts_best - ts_drain, ts_src - ts_best, pf.ms_pool, pf.ms_restore, ms_save, t1 - ts_src,
                    ms_pin);
    }
    e->pfs.push_back(std::move(pf));
    e->last_prompt_slot = y;
    return e->many_slots ? y : 0;
}
