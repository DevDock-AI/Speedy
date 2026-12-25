// The archive: copies of conversations in host memory, pinned beginnings, and the search for a beginning a new prompt
// can reuse. A part of the session: included once, by session_tmp.cpp.

// the idle slot that leaves VRAM next (a generating one never does; not s, not `protect`); -1: none
inline int FE::idle_to_leave(int s, const std::vector<int>& protect, bool any_region) const {
    int v = -1;
    auto rank = [&](int i) { return sl[i].conv ? rank_of(*sl[i].conv) : kve::Rank{0}; };
    for (int i = 0; i < (int)sl.size(); i++) {
        if (i == s || (!any_region && !sl[i].cap) || sl[i].active || std::find(protect.begin(), protect.end(), i) != protect.end()) continue;
        if (v < 0 || kve::goes_first(rank(i), rank(v))) v = i;
    }
    return v;
}

// A prompt that resumed from st and the segments segs computed non-finite numbers: the reused bytes are suspect, so
// every holder lets go of them. Forks share their parent's bytes; dropping them only for the failed conversation would
// hand the same bytes to each retry.
// Archived conversation with one of the segments: it goes as a whole. With the state only: it loses that state.
// Conversation in a slot: it keeps its live rows and loses its copy. Pinned beginning with either: it goes. If the fault
// comes back after that, the reused bytes were not the cause.
inline void FE::drop_source(const std::shared_ptr<State>& st, const std::vector<std::shared_ptr<Seg>>& segs) {
    if (!st && segs.empty()) return;
    const kve::DropCount d = kve::drop_source(convs, st, segs, [](const Conv& c) { return c.slot >= 0; },
        [&](const Conv& c) { return (c.slot >= 0 && sl[c.slot].paused) || c.parked > 0; },
        [&](const Conv& c) { sl[c.slot].synced = false; });
    int npins = 0;
    for (auto it = pins.begin(); it != pins.end();) {
        bool hit = it->st == st;
        for (auto& x : segs) hit |= it->kv == x;
        if (hit && &*it != pin_in_use) {
            pinned_bytes -= it->bytes;
            it = pins.erase(it);
            pins_dropped++;
            npins++;
        } else {
            ++it;
        }
    }
    fprintf(stderr, "[fastcore] FAULT: the reused prefix is dropped (%d archived conversations, %d archive copies of resident ones, "
                    "%d checkpoints, %d pinned prefixes; %d paused / parked kept): a retry does not resume from it\n", d.gone, d.copies, d.states, npins, d.kept);
}

// Frees slot s. Its conversation stays in the archive (written first; required: others may have to go for it) or is lost
// when there is no room, with a log line. write = false: the caller has just failed to write it, so there is no second
// try. why: the reason for the log line, nullptr: no line.
inline void FE::free_the_slot(int s, bool write, const char* why) {
    Slot& q = sl[s];
    if (q.conv) {
        const double idle = q.conv->t_used > 0 ? (now_ms() / 1e3 - q.conv->t_used) : -1;
        if (write && budget && !q.synced) sync(s);
        if (dk && !q.synced) disk_save_direct(s);  // (no memory for a copy: its file, or it is lost)
        Conv* c = q.conv;
        c->slot = -1;
        const bool part = budget && !q.synced && !q.fault;
        // states past the archived rows are useless once the conversation has left its slot: a restore needs the rows
        // too, and with KV in host memory those can be gone already
        if (part) kve::cut(*c, c->kv_n);
        const bool keep_it = budget && kve::reachable(*c);
        const int id = c->id, prio = c->prio, kept = c->kv_n;
        const size_t u0 = hpool.used();
        if (dk && keep_it && q.synced && !q.fault) disk_queue(*c, false);
        if (!keep_it) forget(c);
        if (part && keep_it)
            fprintf(stderr, "[fastcore] archive: conversation %d (%zu tokens, prio %d) left VRAM, the archive could not take all of it: "
                            "a later turn resumes from an earlier state, %d tokens of rows kept (%.2f of %.2f GB used)\n", id, q.hist.size(), prio,
                    kept, aused() / 1e9, archive_limit() / 1e9);
        else if (part)
            fprintf(stderr, "[fastcore] archive: lost conversation %d (%zu tokens, prio %d, %.1f MB freed, %.2f of %.2f GB used): it left VRAM "
                            "and the archive could not take it\n", id, q.hist.size(), prio, (u0 - hpool.used()) / 1e6, aused() / 1e9, archive_limit() / 1e9);
        // one line per release (always on), unless the lines above have reported the loss; with the archive off a reused
        // slot is nothing to report
        if (why && budget && !(part && !keep_it)) {
            char it[24] = "n/a";
            if (idle >= 0) snprintf(it, sizeof it, "%.1f s", idle);
            fprintf(stderr, "[fastcore] slot %d released: conversation %d, %zu tokens, idle %s -> %s (%s)\n", s, id,
                    q.hist.size(), it, !keep_it ? "lost" : part ? "archive, earlier state only" : "archive", why);
        }
    }
    q = Slot{};
    for (CardCore* w : W) w->ss_release(s);  // its state block to the expert cache until it is used again
}

inline void FE::forget(Conv* c) {
    if (c->slot >= 0) { sl[c->slot].conv = nullptr; }
    for (auto it = convs.begin(); it != convs.end(); ++it)
        if (&*it == c) { convs.erase(it); return; }
}

// ---- archive plumbing
inline bool FE::host_ptr(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) { cudaGetLastError(); return true; }
    return a.type != cudaMemoryTypeDevice && a.type != cudaMemoryTypeManaged;
}

inline size_t FE::bytes_of(const std::vector<CardCore::Piece>& ps) {
    size_t s = 0;
    for (auto& p : ps) s += p.n;
    return s;
}

// copies between the pieces of every card and a blob (to_host: D2H), cards in parallel
inline void FE::xfer(HBlob& b, const std::function<void(int, std::vector<CardCore::Piece>&)>& pieces, bool to_host) {
    CHECK(to_host || b.layout == layout, "flash archive: a blob of layout %d restored into layout %d (TP and pipeline "
          "stages never share archived state)", b.layout, layout);
    job = [&](int r) {
        CUDA_CHECK(cudaSetDevice(W[r]->device()));
        std::vector<CardCore::Piece> ps;
        pieces(r, ps);
        size_t off = 0;
        const cudaStream_t s = W[r]->stream();
        for (auto& q : ps) {
            // with KV in host memory the K / V pieces are copied by the processor after the stream's work: a copy
            // between page-locked rows and ordinary memory would not be asynchronous anyway
            if (host_ptr(q.p)) {
                CUDA_CHECK(cudaStreamSynchronize(s));
                if (to_host) memcpy(b.p[r] + off, q.p, q.n);
                else memcpy(q.p, b.p[r] + off, q.n);
            } else if (to_host) CUDA_CHECK(cudaMemcpyAsync(b.p[r] + off, q.p, q.n, cudaMemcpyDefault, s));
            else CUDA_CHECK(cudaMemcpyAsync(q.p, b.p[r] + off, q.n, cudaMemcpyDefault, s));
            off += q.n;
        }
        CHECK(off == b.n[r], "flash archive: blob size mismatch (%zu vs %zu)", off, b.n[r]);
        CUDA_CHECK(cudaStreamSynchronize(s));
    };
    if (archive_checked() && !to_host) archive_verify(b, "state restore", -1);
    run("xfer");
    if (archive_checked() && to_host) { b.sum = archive_sum(b); b.sealed = true; }
}

inline void FE::archive_report(const char* what, const HBlob& b, const char* why, size_t nf) {
    static int said = 0;
    if (said++ < 400)
        fprintf(stderr, "[fastcore] ARCHIVE CHECK: %s: blob %p (%.1f MB) %s%s%zu non-finite\n", what, (const void*)&b, b.bytes / 1e6,
                why, *why ? ", " : "", nf);
}

inline size_t FE::bad_in_segment(const HBlob& g, int a, int z) {
    size_t c = 0;
    const bool f8 = !kv4_mode();
    for (int r = 0; r < ng && r < (int)g.p.size(); r++) {
        if (!g.p[r]) continue;
        std::vector<CardCore::Piece> ps;
        W[r]->kv_pieces_at(0, a, z, ps);
        size_t off = 0;
        for (size_t i = 0; i < ps.size() && off + ps[i].n <= g.n[r]; off += ps[i].n, i++) {
            const unsigned char* q = (const unsigned char*)g.p[r] + off;
            const int t = (int)(i % 5);
            if (t < 2) {
                if (f8) for (size_t j = 0; j < ps[i].n; j++) c += (q[j] & 0x7f) == 0x7f;
            } else if (t < 4) {
                const uint32_t* w = (const uint32_t*)q;
                for (size_t j = 0; j < ps[i].n / 4; j++) c += (w[j] & 0x7f800000u) == 0x7f800000u;
            } else {
                const uint16_t* w = (const uint16_t*)q;
                for (size_t j = 0; j < ps[i].n / 2; j++) c += (w[j] & 0x7f80u) == 0x7f80u;
            }
        }
    }
    return c;
}

inline void FE::archive_verify(const HBlob& b, const char* what, int seg_a, int seg_z) {
    const bool bad_sum = b.sealed && archive_sum(b) != b.sum;
    size_t nf = 0;
    if (seg_a >= 0) nf = bad_in_segment(b, seg_a, seg_z);
    else for (int r = 0; r < (int)b.p.size(); r++) if (b.p[r]) nf += arch_nf_f32(b, r);
    if (bad_sum || nf) archive_report(what, b, bad_sum ? "CHECKSUM MISMATCH (host bytes changed while archived)" : "", nf);
}

// archived segment g (positions [a, z), region base b) back to the card, positions below upto only: the pieces of the
// shorter range start at the same rows and are only shorter
inline void FE::copy_part(const HBlob& g, int b, int a, int z, int upto) {
    CHECK(g.layout == layout, "flash archive: a segment of layout %d restored into layout %d", g.layout, layout);
    const int z2 = std::min(z, upto);
    if (z2 <= a) return;
    job = [&](int r) {
        CUDA_CHECK(cudaSetDevice(W[r]->device()));
        std::vector<CardCore::Piece> full, part;
        W[r]->kv_pieces_at(b, a, z, full);
        W[r]->kv_pieces_at(b, a, z2, part);
        CHECK(part.size() == full.size() || part.empty(), "flash archive: segment pieces %zu vs %zu", part.size(), full.size());
        size_t off = 0;
        const cudaStream_t s = W[r]->stream();
        for (size_t i = 0; i < part.size(); i++) {
            CHECK(part[i].p == full[i].p && part[i].n <= full[i].n, "flash archive: segment piece %zu", i);
            if (host_ptr(part[i].p)) { CUDA_CHECK(cudaStreamSynchronize(s)); memcpy(part[i].p, g.p[r] + off, part[i].n); }
            else CUDA_CHECK(cudaMemcpyAsync(part[i].p, g.p[r] + off, part[i].n, cudaMemcpyDefault, s));
            off += full[i].n;
        }
        W[r]->kv_inval(b, a, z2);  // KV streaming: cached copies of the restored rows are stale
        CHECK(off == g.n[r] || part.empty(), "flash archive: blob size mismatch (%zu vs %zu)", off, g.n[r]);
        CUDA_CHECK(cudaStreamSynchronize(s));
    };
    if (archive_checked()) archive_verify(g, "segment restore", a, z);
    run("xfer_part");
}

inline std::vector<size_t> FE::sizes_of(const std::function<void(int, std::vector<CardCore::Piece>&)>& pieces) {
    std::vector<size_t> v(ng);
    for (int r = 0; r < ng; r++) {
        std::vector<CardCore::Piece> ps;
        pieces(r, ps);
        v[r] = bytes_of(ps);
    }
    return v;
}

inline size_t FE::archive_limit() {
    size_t used = aused(), cap = std::min(budget, used + hpool.pinned_free() + fc_hostmem::headroom());
    if (fc_memp::holding() && shortage_cap != SIZE_MAX) cap = std::min(cap, shortage_cap);  // (pressure: no growth)
    if (cap < budget) {
        if (cap_log.due(cap / 1e9))
            fprintf(stderr, "[fastcore] archive: host memory low, budget capped at %.1f of %.1f GB (%.1f GB used, "
                            "MemAvailable %.1f GB, margin %.1f GB)\n", cap / 1e9, budget / 1e9, used / 1e9,
                    fc_hostmem::available() / 1e9, fc_hostmem::margin() / 1e9);
    } else if (cap_log.last_gb >= 0) {
        fprintf(stderr, "[fastcore] archive: host memory ok again, budget %.1f GB\n", budget / 1e9);
        cap_log.reset();
    }
    return cap;
}

// Who leaves the archive first: the least recently used, all conversations alike. With KV in host memory the copies of
// conversations in a slot go even before that (first the rows, which the pool holds anyway, then all states but the last
// turn's end); otherwise they would push older conversations out of the archive.
inline kve::Rank FE::copy_rank(const Conv& c) const {
    kve::Rank r{c.used};
    if (c.slot >= 0 && W[0]->kv_stream()) r.spare = !c.segs.empty() ? 2 : kve::spare_states(c) ? 1 : 0;
    return r;
}

// the bytes v's removal frees at most: its own blobs, or only its rows (spare). Blobs that others hold too are counted,
// so the guard notices a removal that frees nothing
inline size_t FE::copy_bytes(const Conv& v) const {
    size_t n = 0;
    for (auto& g : v.segs) n += blob_bytes(*g);
    const int sp = copy_rank(v).spare;
    if (sp == 2) return n;
    if (v.end) n += blob_bytes(*v.end);
    const void* k = sp == 1 ? kve::last_turn_end(v) : nullptr;
    for (auto& x : v.ck)
        if (x.get() != k) n += blob_bytes(*x);
    return n;
}

// Removes one copy. A conversation in a slot loses only the copy, even while it generates; any other one is lost. Both
// are logged with the bytes they freed.
inline void FE::copy_leaves(Conv* v, const char* why) {
    const size_t u0 = hpool.used();
    const int id = v->id, prio = v->prio;
    const size_t toks = v->slot >= 0 ? sl[v->slot].hist.size() : v->toks.size();
    const double idle = v->t_used > 0 ? now_ms() / 1e3 - v->t_used : -1;
    const int sp = copy_rank(*v).spare;
    const bool res = v->slot >= 0, rows = sp == 2;
    if (rows) {
        kve::drop_rows(*v);
        sl[v->slot].synced = false;
    } else if (sp == 1) {
        kve::drop_spare_states(*v);
        sl[v->slot].synced = false;
    } else if (res) {
        kve::drop_copy(*v);
        sl[v->slot].synced = false;
    } else {
        for (auto it = convs.begin(); it != convs.end(); ++it)
            if (&*it == v) { convs.erase(it); break; }
    }
    char it[24] = "n/a";
    if (idle >= 0) snprintf(it, sizeof it, "%.1f s", idle);
    fprintf(stderr, "[fastcore] archive: %s conversation %d (%zu tokens, idle %s, prio %d, %.1f MB freed, %.2f GB used): %s\n",
            rows ? "archived rows dropped, still in the KV pool (states kept):" : sp == 1 ? "checkpoints dropped, still in the KV pool "
            "(its last turn end kept):" : res ? "copy dropped, still in VRAM:" : "lost", id, toks, it,
            prio, (u0 - hpool.used()) / 1e6, hpool.used() / 1e9, why);
}

inline int FE::compact_archive(size_t want) {
    const bool on = options().archive_compact;
    const size_t cap = (size_t)std::max(64, options().archive_compact_mb) << 20;
    if (!on || !want) return 0;
    if (now_ms() - moved_since >= 1000) { moved_since = now_ms(); moved_bytes = 0; }
    auto wait = [&] {
        if (waiting_since < 0) waiting_since = now_ms();
        return now_ms() - waiting_since < 30000 ? -1 : 0;
    };
    if (moved_bytes >= cap) return -1;  // (this second's copies are done: the next pass goes on)
    std::vector<const void*> busy;
    if (dk) dk->held(busy);
    std::sort(busy.begin(), busy.end());
    std::vector<HBlob*> blobs;
    auto add = [&](HBlob* b) {
        if (b && !std::binary_search(busy.begin(), busy.end(), (const void*)b)) blobs.push_back(b);
    };
    for (auto& c : convs) {
        for (auto& g : c.segs) add(g.get());
        add(c.end.get());
        for (auto& x : c.ck) add(x.get());
    }
    for (auto& x : pins) { add(x.kv.get()); add(x.st.get()); }
    std::sort(blobs.begin(), blobs.end());
    blobs.erase(std::unique(blobs.begin(), blobs.end()), blobs.end());
    std::vector<kve::Piece> pieces;
    for (HBlob* b : blobs)
        for (size_t i = 0; i < b->p.size(); i++)
            if (b->pinned[i] && b->p[i]) pieces.push_back(kve::Piece{&b->p[i], b->n[i]});
    const double t0 = now_ms();
    size_t moved = 0;
    int held = 0;
    const size_t got = kve::compact(hpool, pieces, want, cap - moved_bytes, moved, &held);
    moved_bytes += moved;
    if (got) {
        fprintf(stderr, "[fastcore] archive: compacted %.2f GB of copies into other slabs, %.1f GB returned to the host, nothing "
                        "lost (%.0f ms)\n", moved / 1e9, got / 1e9, now_ms() - t0);
    } else if (moved) {
        static double last = -1e18;  // (copies that emptied no slab: rare after the plan; logged once a minute)
        if (now_ms() - last > 60000) {
            last = now_ms();
            fprintf(stderr, "[fastcore] archive: compaction moved %.2f GB but returned no slab (a range was taken meanwhile)\n", moved / 1e9);
        }
    }
    return got ? 1 : held ? wait() : 0;
}

inline void FE::mem_guard(const Conv* keep) {
    if (!budget) return;
    size_t d = fc_hostmem::deficit();
    if (!d) { ep_gone = 0; waiting_since = -1; return; }
    d = fc_hostmem::deficit(true);
    if (!d) { ep_gone = 0; waiting_since = -1; return; }
    const size_t d0 = d, u0 = hpool.used(), p0 = hpool.pinned();
    // SPEEDY_FC_ARCHIVE_GUARD_BOUND=0: no limit, copies go until the machine reports more free memory
    const bool bounded = options().archive_guard_bound;
    bool evicted = false;
    const size_t ua = aused();
    kve::give_back([] { return fc_hostmem::deficit(true); }, [&](size_t x) { hpool.release(x); },
        [&](size_t x) { return compact_archive(x); }, [&] { return hpool.pinned_free(); },
        [&](size_t& cost) {
            Conv* v = copy_victim(keep);
            const size_t pb = pinned_bytes;
            if (!v && remove_pin("host memory low")) {  // (pinned prefixes: when no copy is left)
                cost = pb - pinned_bytes;
            } else if (v) {
                cost = copy_bytes(*v);
                copy_leaves(v, "host memory low");
            } else {
                return false;
            }
            evicted = true;
            return true;
        },
        ep_gone, (size_t)1 << 30, fc_hostmem::margin() / 2, bounded);
    if (evicted) { fc_drv::Reg g; fc_os::heap_trim(); }  // pageable copies: the allocator's free pages back to the host (once per pass)
    // (while other programs need the memory: what the guard removed is not written again, so the cap goes down by it,
    // but not by what leaves in normal use)
    if (shortage_held && shortage_cap != SIZE_MAX) shortage_cap -= std::min(shortage_cap, ua > aused() ? ua - aused() : (size_t)0);
    static double last_log = -1e18;  // a persistent deficit (nothing left to give) is logged once a minute
    const double tnow = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (hpool.pinned() == p0 && hpool.used() == u0 && tnow - last_log < 60) return;
    last_log = tnow;
    fprintf(stderr, "[fastcore] archive: host memory below the margin by %.1f GB (MemAvailable %.1f GB, margin %.1f GB): "
                    "archive %.1f -> %.1f GB used, %.1f -> %.1f GB pinned\n", d0 / 1e9, fc_hostmem::available(true) / 1e9,
            fc_hostmem::margin() / 1e9, u0 / 1e9, hpool.used() / 1e9, p0 / 1e9, hpool.pinned() / 1e9);
}

// Makes room for `need` more bytes so that `keep` can be written; false when it does not fit. keep itself is never
// touched, and nothing is removed for a write bigger than the whole archive.
// ROOM_REQUIRED: a request needs it, copies leave in the usual order. ROOM_OLDER: only copies that go before the writer
// anyway. ROOM_NONE: nothing leaves, for work in the background.
inline bool FE::make_room(size_t need, const Conv* keep, Room mode) {
    auto may_go = [&](const Conv& c) {
        if (mode == ROOM_NONE || copy_stays(c, keep)) return false;
        return mode != ROOM_OLDER || (keep && kve::goes_first(copy_rank(c), copy_rank(*keep)));
    };
    return kve::make_room(need, archive_limit(), [&] { return aused(); },
        [&] {
            std::vector<const void*> pinned;  // (a pinned prefix keeps its blobs alive, a disk write in progress too)
            for (auto& x : pins) { pinned.push_back(x.kv.get()); pinned.push_back(x.st.get()); }
            if (dk) dk->held(pinned);
            return kve::freeable(convs, may_go, pinned, [](const HBlob& b) { return blob_bytes(b); });
        },
        [&]() -> Conv* {
            Conv* v = mode == ROOM_NONE ? nullptr : copy_victim(keep);
            return v && may_go(*v) ? v : nullptr;
        },
        [&](Conv* v) { copy_leaves(v, "archive full"); });
}

template <class B>
std::shared_ptr<B> FE::take_piece(const std::vector<size_t>& sizes, const Conv* keep, Room mode) {
    size_t tot = 0;
    for (size_t s : sizes) tot += (s + 4095) / 4096 * 4096;
    mem_guard(keep);
    if (!make_room(tot, keep, mode)) return nullptr;
    auto b = std::make_shared<B>();
    b->layout = layout;
    if (!b->alloc(&hpool, sizes)) return nullptr;
    return b;
}

// committed / end state of slot s -> host
inline std::shared_ptr<State> FE::save_state(int s, bool pend, int kind, Room mode) {
    auto pc = [&](int r, std::vector<CardCore::Piece>& ps) { W[r]->state_pieces_of(s, pend, ps); };
    auto st = take_piece<State>(sizes_of(pc), sl[s].conv, mode);
    if (!st) return nullptr;
    xfer(*st, pc, true);
    if (archive_checked()) {
        size_t nf = 0;
        for (int r = 0; r < (int)st->p.size(); r++) if (st->p[r]) nf += arch_nf_f32(*st, r);
        if (nf) {
            char w[96];
            snprintf(w, sizeof w, "state save (slot %d, pos %zu, kind %d)", s, sl[s].hist.size(), kind);
            archive_report(w, *st, "", nf);
        }
    }
    st->pos = sl[s].hist.size();
    st->pend = pend;
    st->prev_m = 0;
    if (pend) {  // pending rows of the slot's last forward
        int pm = 0;
        each([&](CardCore* w) { if (w == W[0]) pm = w->slot_prev_m(s); }, "save_state");
        st->prev_m = pm;
    }
    st->kind = kind;
    return st;
}

// archive slot s's conversation: KV of [kv_n, min(hist, upto)); with `end`, then its end state
inline bool FE::sync(int s, int upto, bool end, Room mode) {
    Slot& q = sl[s];
    Conv* c = q.conv;
    if (!c || !budget) return false;
    pipeline_settle();  // mode B: the buffered steps become hist before it is read
    const int hn = q.hist.size();
    const double t0 = now_ms();
    if (c->kv_n > hn) kve::cut(*c, hn);  // the sequence was cut: drop what lies beyond
    const int t1 = std::min(hn, upto);
    const int t0p = c->kv_n, b = q.base;
    auto pc = [&](int r, std::vector<CardCore::Piece>& ps) { W[r]->kv_pieces_at(b, t0p, t1, ps); };
    if (mode == ROOM_OLDER) {  // rows and state fit together or nothing older goes: a state refused after the rows would lose both
        size_t need = 0;
        auto add = [&](const std::vector<size_t>& v) { for (size_t x : v) need += (x + 4095) / 4096 * 4096; };
        if (t1 > t0p) add(sizes_of(pc));
        if (t1 == hn && end && !q.dirty) add(sizes_of([&](int r, std::vector<CardCore::Piece>& ps) { W[r]->state_sizes_of(s, true, ps); }));
        if (need && !make_room(need, c, mode)) return false;
    }
    if (t1 > t0p) {
        auto sg = take_piece<Seg>(sizes_of(pc), c, mode);
        if (!sg) return false;
        xfer(*sg, pc, true);
        if (archive_checked())
            if (const size_t nf = bad_in_segment(*sg, t0p, t1)) {
                char w[96];
                snprintf(w, sizeof w, "segment save (slot %d, conversation %d, [%d, %d))", s, c->id, t0p, t1);
                archive_report(w, *sg, "", nf);
            }
        sg->t0 = t0p;
        sg->t1 = t1;
        c->segs.push_back(sg);
        c->kv_n = t1;
    }
    if (t1 < hn || !end) return true;
    c->toks = q.hist;
    c->end = nullptr;
    if (!q.dirty) {
        c->end = save_state(s, true, 0, mode);
        if (!c->end) return false;
    }
    q.synced = true;
    if (log) fprintf(stderr, "[fastcore] archive: conversation %d (slot %d) synced at %d tokens (%.1f ms, %.2f GB host, %.1f GB pinned)\n",
                     c->id, s, hn, now_ms() - t0, hpool.used() / 1e9, hpool.pinned() / 1e9);
    return true;
}

// ---- pinned prefixes (SPEEDY_FC_PREFIX_GB)
// drops the least recently used pinned beginning; false: there is none
inline bool FE::remove_pin(const char* why) {
    auto v = pins.end();
    for (auto it = pins.begin(); it != pins.end(); ++it)
        if (&*it != pin_in_use && (v == pins.end() || it->used < v->used)) v = it;
    if (v == pins.end()) return false;
    fprintf(stderr, "[fastcore] archive: pinned prefix %zu tokens dropped (%s; %.2f GB, pinned %.2f of %.2f GB)\n",
            v->toks.size(), why, v->bytes / 1e9, (pinned_bytes - v->bytes) / 1e9, pin_budget / 1e9);
    pinned_bytes -= v->bytes;
    pins.erase(v);
    pins_dropped++;
    return true;
}

inline Pin* FE::pin_for(const int* ids, int pos) {
    for (auto& x : pins)
        if ((int)x.toks.size() == pos && std::equal(x.toks.begin(), x.toks.end(), ids)) return &x;
    return nullptr;
}

// pin the system end of slot s at pos (its rows [0, pos) are in its region, st = its committed state at pos)
inline void FE::pin_beginning(int s, int pos, const std::shared_ptr<State>& st) {
    Slot& q = sl[s];
    Conv* c = q.conv;
    if (!pin_budget || !budget || !c || pos < ckpt_min || (int)q.hist.size() < pos) return;
    if (Pin* x = pin_for(q.hist.data(), pos)) {
        x->used = ++tick;
        return;
    }
    if (fc_memp::holding()) return;  // (host memory pressure: no new pinned prefix)
    if (!st || st->pos != pos || st->pend) return;
    const double t0 = now_ms();
    const int b = q.base;
    auto pc = [&](int r, std::vector<CardCore::Piece>& ps) { W[r]->kv_pieces_at(b, 0, pos, ps); };
    const std::vector<size_t> sizes = sizes_of(pc);
    size_t need = blob_bytes(*st);
    for (size_t x : sizes) need += (x + 4095) / 4096 * 4096;
    if (need > pin_budget) {
        fprintf(stderr, "[fastcore] archive: system prefix %d tokens not pinned (%.2f GB > SPEEDY_FC_PREFIX_GB %.2f)\n", pos,
                need / 1e9, pin_budget / 1e9);
        return;
    }
    const long long nd = pins_dropped;
    while (pinned_bytes + need > pin_budget && remove_pin("pin budget")) {}
    // a dropped pin's blobs that a conversation restored from it still holds now count in aused(): back under the budget
    if (pins_dropped != nd) make_room(0, c);
    if (pinned_bytes + need > pin_budget) return;
    mem_guard();
    if (fc_hostmem::headroom() < need) return;  // the host is short of memory
    auto kv = std::make_shared<Seg>();
    kv->layout = layout;
    if (!kv->alloc(&hpool, sizes)) return;
    xfer(*kv, pc, true);
    kv->t0 = 0;
    kv->t1 = pos;
    Pin p;
    p.toks.assign(q.hist.begin(), q.hist.begin() + pos);
    p.kv = kv;
    p.st = st;
    p.bytes = need;
    p.used = ++tick;
    pins.push_back(std::move(p));
    pinned_bytes += need;
    fprintf(stderr, "[fastcore] archive: pinned system prefix %d tokens of slot %d (%.2f GB: KV %.2f + state %.2f; "
                    "pinned %.2f of %.2f GB, %zu prefixes, %.1f ms)\n", pos, s, need / 1e9, (need - blob_bytes(*st)) / 1e9,
            blob_bytes(*st) / 1e9, pinned_bytes / 1e9, pin_budget / 1e9, pins.size(), now_ms() - t0);
}

inline FE::Src FE::best(const int* ids, int n, bool any_slot) {
    Src b;
    int brank = -1, maxm = 0;
    auto better = [&](int L, int rank) { return L > b.L || (L == b.L && L > 0 && rank > brank); };
    for (auto& c : convs) {
        if (c.slot >= 0 && sl[c.slot].paused) continue;  // no rows on the device; its archive belongs to the slot
        if (c.slot >= 0 && sl[c.slot].fault) continue;  // failed by the NaN guard (dropped on its release)
        const bool res = c.slot >= 0;
        // a generating slot: its checkpoints (rows below them do not change), not its live end
        const bool busy = res && sl[c.slot].active && !any_slot;
        const std::vector<int>& t = res ? sl[c.slot].hist : c.toks;
        int M = 0;
        const int lim = std::min<int>(t.size(), n);
        while (M < lim && t[M] == ids[M]) M++;
        maxm = std::max(maxm, M);
        if (res && !busy && !sl[c.slot].dirty && M == (int)t.size() && M < n && better(M, 3)) {
            b = Src{&c, M, nullptr, true};
            brank = 3;
        }
        if (!res && kve::end_usable(c, M) && M < n && better(M, 1)) {
            b = Src{&c, M, c.end, false};
            brank = 1;
        }
        for (auto& s : c.ck)
            if (kve::ck_usable(c, *s, M, res) && s->pos < n && better(s->pos, res ? 2 : 0)) {
                b = Src{&c, s->pos, s, false};
                brank = res ? 2 : 0;
            }
    }
    // a pinned prefix (host copy, like an archived checkpoint): only when no conversation offers as much
    for (auto& x : pins) {
        const int P = x.toks.size();
        if (P >= n || P < b.L || (P == b.L && b.c)) continue;
        if (!std::equal(x.toks.begin(), x.toks.end(), ids)) continue;
        maxm = std::max(maxm, P);
        b = Src{nullptr, P, x.st, false};
        b.pin = &x;
        brank = -1;
    }
    b.maxm = maxm;
    return b;
}
