// Places for keys and values: regions, idle conversations, pauses, slots.
// A part of the session: included once, by session_tmp.cpp.

// KV in RAM (lazy pinning): the pool may grow to what the host can still pin; never below the regions in use
inline void FE::update_periods() {
    int top = 0;
    for (auto& q : sl) if (q.cap) top = std::max(top, q.base + q.cap);
    int v = W[0]->periods();
    for (int r = 0; r < ng; r++) v = std::min(v, W[r]->kv_ram_periods());
    np = std::max(top, v);
    if (periods_limit > 0) np = std::max(top, std::min(np, periods_limit));
}

inline void FE::update_top() {
    int top = 0;
    long long act = 0;
    for (auto& q : sl) {
        if (q.cap) top = std::max(top, q.base + q.cap);
        if (q.cap && q.active) act += (long long)q.cap * period;
    }
    const bool ram = W[0]->kv_stream();
    job = [&](int r) {
        if (ram) W[r]->set_kv_active(act);
        W[r]->set_kv_top(top);
        W[r]->kv_claim(0);  // expert-cache slots below the top -> KV (KV in RAM: block-cache entries of the active ones)
    };
    run("update_top");
}

// first gap of `need` periods not used by any slot but `skip`
inline int FE::first_gap(int need, int skip) const {
    std::vector<std::pair<int, int>> used;
    for (int i = 0; i < (int)sl.size(); i++)
        if (i != skip && sl[i].cap) used.push_back({sl[i].base, sl[i].base + sl[i].cap});
    std::sort(used.begin(), used.end());
    int at = 0;
    for (auto& [a, b] : used) {
        if (a - at >= need) return at;
        at = std::max(at, b);
    }
    return np - at >= need ? at : -1;
}

inline void FE::shift_region(int s, int to) {
    Slot& q = sl[s];
    if (q.base == to) return;
    pipeline_settle();  // mode B: steps run ahead of hist write rows past kv_len
    int n = kv_len(q);
    if (prompt_stages && prompt_stages->st && prompt_stages->slot == s) {  // a pipelined prompt writes this region: its rows past hist move too
        workers_rest();
        n = std::min(q.cap * period, std::max(n, prompt_stages->t1));
    }
    if (pipeline_engine)  // mode B: a prompt of this slot in the stage queues finishes first (its rows past hist move too)
        for (auto& x : pfs)
            if (x.slot == s && x.job) {
                pipeline_rest(s, false);
                n = std::min(q.cap * period, std::max(n, x.n));
            }
    const int from = q.base;
    job = [&](int r) { W[r]->kv_move(from, to, n); };
    run("move_region");
    q.base = to;
    n_move++;
    if (log) fprintf(stderr, "[fastcore] pool: slot %d moved %d -> %d (%d tokens)\n", s, from, to, n);
}

// pack the regions of all slots but `skip` from the bottom (moves go down only)
inline void FE::compact(int skip) {
    std::vector<int> ord;
    for (int i = 0; i < (int)sl.size(); i++)
        if (i != skip && sl[i].cap) ord.push_back(i);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return sl[a].base < sl[b].base; });
    int at = 0;
    for (int i : ord) {
        if (sl[i].base > at) shift_region(i, at);
        at = sl[i].base + sl[i].cap;
    }
}

inline bool FE::pack_for_batches(int s) {
    const bool on = options().pack_prompts != 0;
    if (!on || pipeline_engine || periods_limit > 0 || (prompt_stages && prompt_stages->st) || W[0]->kv_stream()) return false;
    for (auto& x : pfs)
        if (x.slot != s) return false;
    int top = 0, caps = 0;
    for (auto& q : sl)
        if (q.cap) { top = std::max(top, q.base + q.cap); caps += q.cap; }
    if (caps >= top) return false;  // packed already
    bool off = false, fits = true;
    for (CardCore* w : W) {
        if (!w->pf_big_on()) return false;
        off |= !w->al_room_below((long long)top * period);
        fits &= w->al_room_below((long long)caps * period);
    }
    if (!off || !fits) return false;
    const double t = now_ms();
    drain();
    if (bin) bdrop();  // (a batched step launched ahead may write a region that moves)
    const int nm0 = (int)n_move;
    compact(-1);
    update_top();
    rebind();
    int top1 = 0;
    for (auto& q : sl) if (q.cap) top1 = std::max(top1, q.base + q.cap);
    fprintf(stderr, "[fastcore] pool: regions packed down for the big prefill batches (%d moves), pool top %d -> %d of %d periods (%.1f ms)\n",
            (int)n_move - nm0, top, top1, np, now_ms() - t);
    return true;
}

// Lets s grow in place to `need` periods: the idle regions in the way move to the lowest gaps outside the new region, if
// the pool then ends no higher than with s in the first gap that fits. Reason: the expert cache uses the pool above the
// highest region, and a long conversation moved to a gap above all others would take that away (it ended at 238 of 256
// periods with 75 in use). Copies only go to free rows. false: nothing moved.
inline bool FE::move_above(int s, int need, const std::vector<int>& protect) {
    if (W[0]->kv_stream()) return false;  // KV in RAM: the top holds no expert cache; moving s is the smaller host copy
    const Slot& q = sl[s];
    if (q.base + need > np) return false;
    std::vector<int> blk;
    std::vector<std::pair<int, int>> used{{q.base, q.base + need}};
    int top_s = 0;  // the top when s moves instead
    for (int i = 0; i < (int)sl.size(); i++) {
        if (i == s || !sl[i].cap) continue;
        top_s = std::max(top_s, sl[i].base + sl[i].cap);
        if (sl[i].base < q.base + need && sl[i].base + sl[i].cap > q.base + q.cap) {
            if (sl[i].active || sl[i].paused || std::find(protect.begin(), protect.end(), i) != protect.end()) return false;
            blk.push_back(i);
        }
        used.push_back({sl[i].base, sl[i].base + sl[i].cap});  // (blockers too: no target overlaps current rows)
    }
    if (blk.empty()) return false;
    const int at_s = first_gap(need, s);
    top_s = at_s < 0 ? np : std::max(top_s, at_s + need);
    std::sort(blk.begin(), blk.end(), [&](int a, int b) { return sl[a].base < sl[b].base; });
    std::vector<int> to;
    int top = 0;
    for (int i : blk) {  // plan: the lowest gap for each, in order
        std::sort(used.begin(), used.end());
        int at = 0, g = -1;
        for (auto& [a, b] : used) {
            if (a - at >= sl[i].cap) { g = at; break; }
            at = std::max(at, b);
        }
        if (g < 0 && np - at >= sl[i].cap) g = at;
        if (g < 0) return false;
        to.push_back(g);
        used.push_back({g, g + sl[i].cap});
    }
    int after = q.base + need;  // the top once they moved (their old rows free)
    for (int i = 0; i < (int)sl.size(); i++)
        if (i != s && sl[i].cap && std::find(blk.begin(), blk.end(), i) == blk.end()) after = std::max(after, sl[i].base + sl[i].cap);
    for (size_t k = 0; k < blk.size(); k++) after = std::max(after, to[k] + sl[blk[k]].cap);
    if (after > top_s) return false;
    if (after == top_s && at_s >= 0) {  // a tie: the smaller copy moves (the others only when they hold no more rows than s; s needs a gap of its own)
        long long bt = 0;
        for (int i : blk) bt += kv_len(sl[i]);
        if (bt > kv_len(q)) return false;
    }
    for (auto& [a, b] : used) top = std::max(top, b);
    job = [&](int r) { W[r]->set_kv_top(top); W[r]->kv_claim(0); };  // the target rows leave the expert cache first
    run("displace_above");
    for (size_t k = 0; k < blk.size(); k++) shift_region(blk[k], to[k]);
    if (log) fprintf(stderr, "[fastcore] pool: slot %d grows in place, %zu idle region%s moved out of its way (top %d, %d if it moved)\n", s,
                     blk.size(), blk.size() > 1 ? "s" : "", after, top_s);
    return true;
}

// Gives slot s a region for `tokens` positions and the reserve: grows in place, moves to a gap, packs the others, or
// lets idle slots leave (not those in `protect`). After a move the bound slot is bound again.
// The second form only grows in place into free periods: for drafts nothing moves and nobody leaves.
inline bool FE::fits_now(int s, int tokens) {
    update_periods();
    if (tokens > np * period) return false;
    Slot& q = sl[s];
    const int need = std::min(np, periods_of(tokens + reserve));
    if (q.cap >= need) return true;
    if (!q.cap || q.base + need > np) return false;
    for (int i = 0; i < (int)sl.size(); i++)
        if (i != s && sl[i].cap && sl[i].base < q.base + need && sl[i].base + sl[i].cap > q.base + q.cap) return false;
    return give_region(s, tokens);  // (the in-place branch: free_above)
}

inline bool FE::give_region(int s, int tokens, const std::vector<int>& protect) {
    update_periods();
    Slot& q = sl[s];
    if (tokens > np * period) return false;
    const int need = std::min(np, periods_of(tokens + reserve));
    if (q.cap >= need) return true;
    {  // cannot fit next to the slots that are never evicted (active, protected): fail before evicting any
        long long fixed = 0;
        for (int i = 0; i < (int)sl.size(); i++)
            if (i != s && sl[i].cap && (sl[i].active || std::find(protect.begin(), protect.end(), i) != protect.end()))
                fixed += sl[i].cap;
        if (fixed + need > np) return false;
    }
    const double t0 = now_ms();
    auto free_above = [&]() {
        if (q.base + need > np) return false;
        for (int i = 0; i < (int)sl.size(); i++)
            if (i != s && sl[i].cap && sl[i].base < q.base + need && sl[i].base + sl[i].cap > q.base + q.cap) return false;
        return true;
    };
    if (q.cap && free_above()) {
    } else if (q.cap && move_above(s, need, protect)) {
    } else if (q.cap) {
        // s holds rows, and packing the others from the bottom could copy them over s before it moves. So either some
        // gap takes s (its own space counts), or the others make way: those below go down, s follows, those above go up
        while (true) {
            const int at = first_gap(need, s);
            if (at >= 0) {
                if (at != q.base) {
                    int top = at + need;  // the target rows leave the expert cache before the copy
                    for (auto& o : sl) if (o.cap) top = std::max(top, o.base + o.cap);
                    job = [&](int r) { W[r]->set_kv_top(top); W[r]->kv_claim(0); };
                    run("ensure_region");
                    shift_region(s, at);
                }
                break;
            }
            int others = 0;
            for (int i = 0; i < (int)sl.size(); i++)
                if (i != s && sl[i].cap) others += sl[i].cap;
            if (others + need <= np) {
                clear_around(s, need);
                break;
            }
            const int v = idle_to_leave(s, protect);
            if (v < 0) return false;
            free_the_slot(v, true, "a growing conversation needed its room");
        }
    } else {
        int at = first_gap(need, s);
        if (at < 0) {
            compact(s);
            at = first_gap(need, s);
        }
        while (at < 0) {
            const int v = idle_to_leave(s, protect);
            if (v < 0) return false;
            free_the_slot(v, true, "a growing conversation needed its room");
            compact(s);
            at = first_gap(need, s);
        }
        if (q.cap && at != q.base) {
            int top = at + need;  // the target rows leave the expert cache before the copy
            for (auto& o : sl) if (o.cap) top = std::max(top, o.base + o.cap);
            job = [&](int r) { W[r]->set_kv_top(top); W[r]->kv_claim(0); };
            run("ensure_region");
            shift_region(s, at);
        }
        q.base = at;
    }
    q.cap = need;
    rebind();  // (before update_top: its ec_tick reads the bound slot's offset)
    update_top();
    if (log) fprintf(stderr, "[fastcore] pool: slot %d region [%d, %d) periods for %d tokens (%.1f ms)\n", s, q.base, q.base + q.cap, tokens,
                     now_ms() - t0);
    return true;
}

// moves the other regions out of the way of s growing to `need` periods. Overlaps are safe: downward moves in rising
// order, upward moves in falling order
inline void FE::clear_around(int s, int need) {
    Slot& q = sl[s];
    job = [&](int r) { W[r]->set_kv_top(np); W[r]->kv_claim(0); };  // the whole pool leaves the expert cache first
    run("make_room_around");
    std::vector<int> lo, hi;
    for (int i = 0; i < (int)sl.size(); i++)
        if (i != s && sl[i].cap) (sl[i].base < q.base ? lo : hi).push_back(i);
    std::sort(lo.begin(), lo.end(), [&](int a, int b) { return sl[a].base < sl[b].base; });
    std::sort(hi.begin(), hi.end(), [&](int a, int b) { return sl[a].base > sl[b].base; });
    int at = 0;
    for (int i : lo) {
        if (sl[i].base > at) shift_region(i, at);
        at = sl[i].base + sl[i].cap;
    }
    if (q.base > at) shift_region(s, at);
    int top = np;
    for (int j : hi) {
        const int t = top - sl[j].cap;
        CHECK(t >= sl[j].base, "flash pool: region %d [%d, +%d) cannot move up to %d", j, sl[j].base, sl[j].cap, t);
        if (t > sl[j].base) shift_region(j, t);
        top = t;
    }
    CHECK(q.base + need <= top, "flash pool: no room around slot %d (%d + %d > %d)", s, q.base, need, top);
}

inline void FE::rebind() {
    const int b = sl[cs].base;
    job = [&](int r) { W[r]->use_slot(cs, b); };
    run("rebind");
}

inline void FE::reclaim_idle() {
    const bool fixed = options().give_back_s.set;
    const double Tfix = options().give_back_s.or_(30.0), Tfast = options().give_back_fast_s;
    // with KV in host memory an idle conversation costs the cards only its state block, so only the rule for that block
    // applies: one conversation per pass, nothing else leaves the archive for it, and there must be room for one more
    // copy. SPEEDY_FC_DYN_KVRAM=0: none leaves
    const bool kvram = options().reuse_idle_slots_host_kv != 0 && options().reuse_idle_slots != 0;
    const bool ram = W[0]->kv_stream();
    if ((fixed && Tfix <= 0) || !budget || !many_slots || !pfs.empty() || (ram && !kvram) || !W[0]->ec_enabled()) return;
    const double t = now_ms();
    if (t - reclaim_checked < 1000.0) return;
    reclaim_checked = t;
    long long live = 0, cap = 0;
    for (CardCore* w : W) { live += w->ec_live_pub_.load(); cap += w->ec_cap_pub_.load(); }
    auto idle_slot = [&](const Slot& q) { return q.conv && q.cap && !q.active && !q.paused && q.idle_ms > 0; };
    int top0 = 0, keep_p = 0;
    bool decoding = false;
    for (auto& q : sl) {
        if (!q.cap) continue;
        top0 = std::max(top0, q.base + q.cap);
        if (!idle_slot(q)) keep_p += q.cap;
        decoding |= q.active && !q.paused;
    }
    // The cache is short of memory, and an idle conversation's state block (117 MB for Qwen4) would help. Each new
    // conversation takes an unused slot and its block, which came back only after 30 s: one user after another ended
    // with all 16 blocks in use and 4 % slower decoding. So here the wait is SPEEDY_FC_EC_RECLAIM_SS_S, 10 s by default,
    // longer than most pauses for a tool. Only the wait is shorter: no older copy leaves for the write, a refused write
    // keeps the conversation on the card, and one conversation goes per pass, besides those idle for the full time.
    // SPEEDY_FC_EC_RECLAIM_SS=0: off.
    const bool ss_rule = options().give_back_short != 0;
    const double Tss = options().give_back_short_s;
    bool ss_press = false;
    if (ss_rule && decoding && std::any_of(sl.begin(), sl.end(), idle_slot))
        for (CardCore* w : W) {
            const int per = w->ec_ss_per_pub_.load();
            if (per > 0 && w->ec_short_pub_.load() >= per) { ss_press = true; break; }
        }
    const bool pressure = !ram && cap > 0 && live * 10 < cap * 9 && decoding && (top0 - keep_p) * 16 >= np;
    const bool ss_only = ss_press && !pressure && !fixed && Tss >= 0 && Tss < 30.0;
    if (ram && !ss_only) return;  // (KV in RAM: the state-block rule only)
    // with KV in host memory the copy needs additional host memory: not while the guard is giving some back
    const bool host_press = ram && (fc_hostmem::deficit() || fc_memp::holding());
    if (host_press) return;
    const double T = fixed ? Tfix : pressure ? Tfast : ss_only ? Tss : 30.0;
    // when memory is short, an idle conversation above all that generate leaves earlier (kve::at_once), because it alone
    // keeps the expert cache small. Wait: SPEEDY_FC_EC_RECLAIM_ABOVE_S, below 0: off; SPEEDY_FC_EC_RECLAIM_ABOVE_MIN=1:
    // only regions of 1/16 of the pool or more
    const double Tabove = options().give_back_above_s;  // 0.5 s: best turn time of 0 / 0.5 / min size
    const bool above_min = options().give_back_above_big_only != 0;
    int act_hi = -1;  // the end of the highest generating region (none: nothing is above one)
    for (auto& q : sl)
        if (q.cap && q.active && !q.paused) act_hi = std::max(act_hi, q.base + q.cap);
    if (act_hi < 0) act_hi = np + 1;
    std::vector<char> now1(sl.size(), 0);
    std::vector<kve::IdleSlot> idle;
    for (int i = 0; i < (int)sl.size(); i++)
        if (idle_slot(sl[i])) {
            kve::IdleSlot x{i, sl[i].cap, (t - sl[i].idle_ms) / 1000.0, rank_of(*sl[i].conv), !fixed && !ram && sl[i].base >= act_hi};
            now1[i] = x.idle_s < T && kve::at_once(x, pressure, Tabove, above_min, np);
            idle.push_back(x);
        }
    const std::vector<int> ord = kve::reclaim_order(idle, pressure, T, np, fixed ? -1.0 : Tabove, above_min);
    int n = 0, toks = 0, at_once = 0, n_ss = 0;
    kve::RefusedWrite refused;
    for (int i : ord) {  // each one leaves right after its write: a later writer may then evict it as older, not the other way round
        Slot& q = sl[i];
        const bool by_ss = ss_only && (ram || (t - q.idle_ms) / 1000.0 < 30.0);  // leaves only for the state-block rule (bounded)
        if (by_ss && n_ss >= 1) continue;
        if (ram) {  // checked before the write: the copy survives (room for one more of its
            // size), and a write above the request-path cap is left to pre_archive's chunks (it leaves on a later pass, synced)
            size_t need = 0, need_card = 0;
            bytes_to_write(i, need, need_card);
            const bool fits = slotp::copy_fits(aused(), bytes_copied(*q.conv), q.synced ? 0 : need, 0, archive_limit());
            if (!slotp::ram_reclaim_may(by_ss, n_ss, host_press, fits, q.synced, (long long)need_card, write_cap())) continue;
        }
        bool written = q.synced || sync(i, 1 << 30, true, pressure ? ROOM_OLDER : ROOM_NONE);
        if (!q.conv) continue;
        if (!written && now1[i]) continue;  // taken before its wait: it leaves only with its archive copy
        if (!written && q.conv->parked > 0) continue;  // a parked reply leaves only with its copy
        if (!written) {  // it does not fit: it stays in VRAM, or it is the first refused one and leaves anyway (any conversation)
            if (!refused.leaves(pressure)) continue;
        } else if (!q.synced || !q.conv->end || q.conv->toks.size() != q.hist.size()) {
            continue;  // (no end state)
        }
        if (!n) drain();  // (the single-step path may have a step launched ahead: the compaction below can move its region)
        toks += (int)q.hist.size();
        at_once += now1[i];
        n_ss += by_ss;
        free_the_slot(i, written, by_ss ? "reclaim: the expert cache wanted its state block" : "reclaim: the expert cache wanted its VRAM");
        n++;
    }
    if (!n) return;
    // with KV in host memory nothing is packed: no expert cache lives above the regions there, and the processor would
    // move the rows of conversations that generate (86 to 117 ms each time at 25K). The state block is back already, and
    // the slot was idle, so the active positions stay as they are
    if (!ram) {
        compact(-1);
        update_top();
    }
    rebind();
    int top1 = 0;
    for (auto& q : sl) if (q.cap) top1 = std::max(top1, q.base + q.cap);
    char why_at[48] = "";
    if (at_once) snprintf(why_at, sizeof why_at, "; %d above a generating one at once", at_once);
    fprintf(stderr, "[fastcore] pool: %d idle conversation%s (%d tokens, idle >= %.0f s%s) left VRAM for the expert cache "
            "(%s), pool top %d -> %d of %d periods (%.1f ms)\n", n, n > 1 ? "s" : "", toks, T, why_at,
            !refused.used ? "archived" : n > 1 ? "archived, one not: logged above" : "not archived: logged above", top0, top1, np, now_ms() - t);
}

// ---- preemption: active sequences that do not all fit the pool
inline bool FE::prefilling(int s) const {
    for (auto& x : pfs)
        if (x.slot == s) return true;
    return false;
}

// slot v leaves the pool: its KV rows -> its conversation's archive (synced up to its tokens), region freed
inline bool FE::pause_one(int v) {
    Slot& q = sl[v];
    if (q.paused || !q.active || !q.conv || !q.cap || q.pending < 0 || prefilling(v) || !budget) return false;
    // pipeline mode: the cards are up to SPEEDY_FC_PPB_AHEAD steps past the history; those steps are taken in first, so
    // the archive has every row
    const int hn0 = q.hist.size();
    pipeline_settle();
    if (v == cs) drain();
    if (bin) bdrop();  // a batched step launched ahead may write this slot's region
    const int hn = q.hist.size();
    if (!sync(v, hn, false) || q.conv->kv_n < hn) {
        if (log) fprintf(stderr, "[fastcore] pool: slot %d (%d tokens) cannot be paused: no archive room\n", v, hn);
        return false;
    }
    if (log)
        fprintf(stderr, "[fastcore] pool: slot %d paused at %d tokens (prio %d; %d of them from steps run ahead), region [%d, %d) freed\n",
                v, hn, prio_of(v), hn - hn0, q.base, q.base + q.cap);
    q.cap = 0;
    q.paused = true;
    q.pause_t = ++pause_tick;
    q.batch_history = -1;
    update_top();
    rebind();
    return true;
}

// a paused slot comes back (same rows, same state): only when the room left keeps every running sequence's floor
inline bool FE::resume_one(int v, const std::vector<int>& protect) {
    Slot& q = sl[v];
    if (!q.paused) return true;
    const int hn = q.hist.size();
    int held = 0, deficit = 0;
    for (int j = 0; j < (int)sl.size(); j++) {
        const Slot& x = sl[j];
        if (!x.active || x.paused) continue;
        held += x.cap;
        if (!prefilling(j)) deficit += std::max(0, smallest_for(x) - x.cap);
    }
    if (held + deficit + smallest_for(q) > np) return false;
    std::vector<int> pr = protect;
    pr.push_back(v);
    if (!give_region(v, hn + MAXP + 2, pr)) return false;
    const int b = q.base;
    Conv* c = q.conv;
    if (c->kv_n < hn)  // every row up to hn must come back from the archive (steps run ahead of a pause)
        fprintf(stderr, "[fastcore] BUG: slot %d resumes at %d tokens but its archive holds %d: the rows past it are lost\n", v, hn,
                c->kv_n);
    job = [&](int r) { W[r]->kv_claim(hn); };
    run("unpause_slot");
    for (auto& g : c->segs) copy_part(*g, b, g->t0, g->t1, hn);
    q.paused = false;
    if (log) fprintf(stderr, "[fastcore] pool: slot %d resumed at %d tokens in [%d, %d)\n", v, hn, q.base, q.base + q.cap);
    return true;
}

// Room for slot s's next step. When the running sequences do not all fit, the one admitted last pauses, all alike, but
// never one whose prompt is in progress. False: no room; s itself is paused (q.paused), or it is alone and too long for
// the pool.
inline bool FE::room_or_pause(int s, int tokens, const std::vector<int>& protect) {
    if (give_region(s, tokens, protect)) return true;
    while (true) {
        int v = -1, others = 0;
        for (int j = 0; j < (int)sl.size(); j++) {
            const Slot& x = sl[j];
            if (!x.active || x.paused || !x.cap || x.pending < 0 || prefilling(j)) continue;
            if (j != s) others++;
            if (v < 0 || fc_pool::pauses_first(x.admit, sl[v].admit)) v = j;
        }
        if (others == 0 || v < 0 || !pause_one(v)) return false;
        if (v == s) return false;
        if (give_region(s, tokens, protect)) return true;
    }
}

// paused slots of `slots` back in pause order (first paused first, no prio order), strictly head-of-line
inline void FE::resume_waiting(const int* slots, int n) {
    std::vector<int> pz;
    for (int i = 0; i < n; i++)
        if (sl.at(slots[i]).paused) pz.push_back(slots[i]);
    std::stable_sort(pz.begin(), pz.end(), [&](int a, int b) {
        return fc_pool::resumes_first(sl[a].pause_t, sl[b].pause_t);
    });
    for (int v : pz)
        if (!resume_one(v, std::vector<int>(slots, slots + n))) break;
}

inline int FE::free_slot() const {
    for (int i = 0; i < (int)sl.size(); i++)
        if (!sl[i].conv && !sl[i].active) return i;
    return -1;
}

inline int FE::claimed_slots() const {
    int a = 0;
    for (int i = 0; i < (int)sl.size(); i++) a += slot_claimed(i);
    return a;
}

// a claim costs the expert cache nothing on every rank (published every 64 launches by each worker: a heuristic)
inline bool FE::grow_free() const {
    const int a = claimed_slots();
    for (CardCore* w : W)
        if (w->ec_enabled() && w->ss_lending() && !slotp::grow_free_rank(w->ec_spare_pub_.load(), w->ec_ss_per_pub_.load(), a))
            return false;
    return true;
}

inline bool FE::back_slot(int y) {
    bool all = true;
    for (CardCore* w : W) all = all && w->ss_backed(y);
    if (all) return true;
    const double retry_ms = options().slot_map_retry_s * 1e3;
    if ((int)map_refused_at.size() < (int)sl.size()) map_refused_at.assign(sl.size(), -1e18);
    if (now_ms() - map_refused_at[y] < retry_ms) return false;  // (refused a moment ago: no new check per start)
    const double t0 = now_ms();
    const long long mv0 = W[0]->ss_map_moved_.load();
    int phase = 0;
    const int bad = slotp::back_all_or_none(
        ng,
        [&](std::vector<char>& ok) { job = [&](int r) { ok[r] = W[r]->ss_can_back(y); }; run("back_slot"); },
        [&](std::vector<char>& ok) { job = [&](int r) { ok[r] = W[r]->ss_map(y); }; run("back_slot"); },
        [&] { job = [&](int r) { W[r]->ss_unmap(y); }; run("back_slot"); }, &phase);
    if (bad < 0) {  // (one line per block, at most once per slot and process)
        fprintf(stderr, "[fastcore] slots: slot %d's state block backed on %d card%s (%.1f ms, %.0f MB of expert groups moved to host on GPU%d)\n", y,
                ng, ng > 1 ? "s" : "", now_ms() - t0, (W[0]->ss_map_moved_.load() - mv0) / 1048576.0, W[0]->device());
        return true;
    }
    n_map_refused++;
    map_refused_at[y] = now_ms();
    if (map_refused_logged == 0 || now_ms() - map_refused_log_t >= 60e3) {
        char since[96] = "";
        if (map_refused_logged > 0) snprintf(since, sizeof since, "; %lld refusals since the last line", n_map_refused - map_refused_logged);
        fprintf(stderr, "[fastcore] slots: grow refused on GPU%d (%s for slot %d's state block): an idle slot is reused, else the request "
                        "waits%s\n", W[bad]->device(), phase == 1 ? "no movable VRAM" : "the map failed after the moves, undone on every card", y, since);
        map_refused_log_t = now_ms();
        map_refused_logged = n_map_refused;
    }
    return false;
}

// the slots as the choice of a slot sees them (slot_policy.h): conversation, in use, claimed, protected, parked, idle
// time, turns, tokens, last use, experts in a lent block
inline std::vector<slotp::SlotView> FE::view_slots(const std::vector<int>& protect, double now_s) const {
    std::vector<slotp::SlotView> v(sl.size());
    for (int i = 0; i < (int)sl.size(); i++) {
        const Slot& q = sl[i];
        slotp::SlotView& x = v[i];
        x.conv = q.conv != nullptr;
        x.active = q.active;
        x.claimed = slot_claimed(i);
        x.protect = std::find(protect.begin(), protect.end(), i) != protect.end();
        if (!x.claimed)
            for (CardCore* w : W) x.res += i < 64 ? w->ss_res_pub_[i].load(std::memory_order_relaxed) : 0;
        for (CardCore* w : W) x.backed = x.backed && w->ss_backed(i);
        if (!q.conv) continue;
        x.parked = q.conv->parked;
        x.idle_s = q.idle_ms > 0 ? now_s - q.idle_ms / 1e3 : now_s - q.conv->t_used;
        x.turns = q.conv->turns;
        x.tokens = (long long)q.hist.size();
        x.used = rank_of(*q.conv).used;
    }
    return v;
}

// the bytes the copy of slot s still needs (rows [kv_n, hist) and the end state, rounded like take_piece): in all, and on
// the card with the most, because the cards write at the same time
inline void FE::bytes_to_write(int s, size_t& all, size_t& card) {
    all = card = 0;
    const Slot& q = sl[s];
    if (!q.conv) return;
    const int hn = (int)q.hist.size(), t0 = std::min(q.conv->kv_n, hn), b = q.base;
    std::vector<size_t> per(ng, 0);
    auto add = [&](const std::vector<size_t>& v) { for (int r = 0; r < ng; r++) per[r] += (v[r] + 4095) / 4096 * 4096; };
    if (hn > t0) add(sizes_of([&](int r, std::vector<CardCore::Piece>& ps) { W[r]->kv_pieces_at(b, t0, hn, ps); }));
    if (!q.dirty) add(sizes_of([&](int r, std::vector<CardCore::Piece>& ps) { W[r]->state_sizes_of(s, true, ps); }));
    for (size_t x : per) { all += x; card = std::max(card, x); }
}

// the bytes c's archive copy holds now (rows, end state, checkpoints: copy_bytes without the KV-in-RAM spare rule)
inline size_t FE::bytes_copied(const Conv& c) {
    size_t n = 0;
    for (auto& g : c.segs) n += blob_bytes(*g);
    if (c.end) n += blob_bytes(*c.end);
    for (auto& x : c.ck) n += blob_bytes(*x);
    return n;
}

// what a new prompt of n tokens will soon write into the archive: its checkpoints (slotp::incoming_states) and, with KV
// on the cards, its rows
inline size_t FE::prompt_bytes(int n) {
    size_t st = 0, rows = 0;
    for (size_t x : sizes_of([&](int r, std::vector<CardCore::Piece>& ps) { W[r]->state_sizes_of(0, true, ps); })) st += (x + 4095) / 4096 * 4096;
    if (!W[0]->kv_stream() && n > 0)
        for (size_t x : sizes_of([&](int r, std::vector<CardCore::Piece>& ps) { W[r]->kv_pieces_at(0, 0, n, ps); })) rows += (x + 4095) / 4096 * 4096;
    return (size_t)slotp::incoming_states(n, ckpt_every, ckpt_keep, end_cut, ckpt_tail) * st + rows;
}

inline void FE::pre_archive() {
    const bool dyn = options().reuse_idle_slots != 0, on = options().archive_ahead != 0;
    const bool kvram = options().reuse_idle_slots_host_kv != 0;
    const double chunk_ms = options().archive_ahead_ms;
    const long long chunk_b = (long long)std::max(1, options().archive_ahead_mb) << 20;
    if (!dyn || !on || !serves_now || !budget || pipeline_engine || !pfs.empty() || W.empty() || (W[0]->kv_stream() && !kvram) || !W[0]->ec_enabled() ||
        !W[0]->ss_lending())
        return;
    const double t = now_ms();
    int s = pre_slot;
    if (s >= 0 && (s >= (int)sl.size() || !sl[s].conv || sl[s].conv->id != ahead_conv || sl[s].synced || sl[s].active || sl[s].paused ||
                   sl[s].idle_ms <= 0))
        s = pre_slot = -1;  // (taken, finished or gone meanwhile)
    if (s >= 0 && t - ahead_piece_at < chunk_ms) return;
    if (s < 0 && t - ahead_checked < 1000.0) return;
    if (fc_hostmem::deficit() || fc_memp::holding()) return;  // (as fc_archive_more: no optional copies under host pressure)
    if (s < 0) {
        ahead_checked = t;
        int lent = 0;
        for (int i = 0; i < (int)sl.size(); i++) lent += !slot_claimed(i) && !sl[i].conv && !sl[i].active;
        if (!lent || grow_free()) return;  // a new conversation would grow: nothing to prepare
        const double t_warm = options().warm_s.or_(options().give_back_short_s);
        const long long warm_tok = options().warm_tokens;
        std::vector<slotp::SlotView> v = view_slots({}, t / 1e3);
        for (int i = 0; i < (int)sl.size(); i++)  // (whole copies and paused / un-released slots are not candidates)
            if (sl[i].synced || sl[i].paused || sl[i].idle_ms <= 0) v[i].active = true;
        s = slotp::prearch_pick(v, t_warm, warm_tok);
        if (s < 0) return;
        size_t need = 0, need_card = 0;
        bytes_to_write(s, need, need_card);
        if (!slotp::copy_fits(aused(), bytes_copied(*sl[s].conv), need, 0, archive_limit())) return;  // (it would not survive: no write)
        pre_slot = s;
        ahead_conv = sl[s].conv->id;
    }
    ahead_piece_at = t;
    Slot& q = sl[s];
    if (s == cs) drain();
    const int hn = (int)q.hist.size(), id = q.conv->id;
    bool ok = true, done = false;
    if (q.conv->kv_n < hn) {  // rows: one chunk of whole periods (as fc_archive_more)
        size_t per = 0;
        for (int r = 0; r < ng; r++) {
            std::vector<CardCore::Piece> ps;
            W[r]->kv_pieces_at(0, 0, period, ps);
            per = std::max(per, bytes_of(ps));
        }
        const long long np2 = std::max<long long>(1, chunk_b / (long long)std::max<size_t>(per, 1));
        const int upto = (int)std::min<long long>(hn, ((long long)q.conv->kv_n / period + np2) * period);
        ok = sync(s, upto, false, ROOM_NONE);
    } else {  // the end state: the copy is whole
        ok = sync(s, 1 << 30, true, ROOM_NONE);
        done = ok;
    }
    if (!ok) pre_slot = -1;
    if (done) {
        pre_slot = -1;
    }
    if ((log && done) || !ok)
        fprintf(stderr, "[fastcore] slots: idle conversation %d (slot %d, %d tokens) %s in idle time\n", id, s, hn,
                ok ? "archived" : "not archived (the archive cannot take it without evicting)");
}
