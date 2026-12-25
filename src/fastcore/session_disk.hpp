// Conversations on disk.
// A part of the session: included once, by session_tmp.cpp.

inline void FE::files_counted() {
    int n = 0;
    long long b = 0;
    for (auto& x : disk_files)
        if (x.own) { n++; b += (long long)x.bytes; }
    dk_n = n;
    dk_b = b;
}

inline void FE::disk_remove(const std::string& path) {
    for (auto it = disk_files.begin(); it != disk_files.end(); ++it)
        if (it->path == path) {
            disk_bytes -= std::min(disk_bytes, it->bytes);
            disk_files.erase(it);
            break;
        }
    fc_os::file_remove(path);
}

// makes room for `need` more bytes in the budget and on the disk; the least recently used file goes first, also one of
// another configuration. false, and nothing is deleted, when even that would not be enough
inline bool FE::disk_make_room(uint64_t need) {
    if (need > disk_limit) return false;
    auto disk_short = [&](uint64_t extra) {
        return kvd::disk_space(disk_path, false) + extra < need + disk_writing + disk_free_min;
    };
    uint64_t files = 0;
    for (auto& x : disk_files) files += x.bytes;
    if (disk_short(files)) return false;
    while (disk_bytes + need > disk_limit || disk_short(0)) {
        auto lru = disk_files.end();
        for (auto it = disk_files.begin(); it != disk_files.end(); ++it)
            if (lru == disk_files.end() || it->last_s < lru->last_s) lru = it;
        if (lru == disk_files.end()) return false;
        fprintf(stderr, "[fastcore] disk cache: removed %s (%.2f GB, least recently used)\n", lru->path.c_str(), lru->bytes / 1e9);
        const std::string p = lru->path;
        disk_remove(p);
    }
    files_counted();
    return true;
}

// what a file of this conversation would hold, as a value: a new blob or length means a new file
inline uint64_t FE::disk_signal(const Conv& c) {
    std::vector<uint64_t> v{(uint64_t)c.toks.size(), (uint64_t)c.kv_n, (uint64_t)(uintptr_t)c.end.get()};
    for (auto& g : c.segs) v.push_back((uint64_t)(uintptr_t)g.get());
    for (auto& x : c.ck) v.push_back((uint64_t)(uintptr_t)x.get());
    return kvd::hash_bytes(v.data(), v.size() * 8) | 1;
}

// the file of a conversation whose copy in host memory is whole; false: it holds no state a start could use
inline bool FE::disk_job(const Conv& c, kvd::Job& j) {
    j.key = c.id;
    j.m.fp = disk_print;
    j.m.toks = c.toks;
    j.m.ng = ng;
    const int n = c.toks.size(), kv = std::min(c.kv_n, n);
    j.m.kv_n = kv;
    auto add = [&](const std::shared_ptr<HBlob>& b, int kind, int x, int y, int pend, int st_kind) {
        kvd::BlobMeta bm;
        bm.kind = kind; bm.a = x; bm.b = y; bm.pend = pend; bm.st_kind = st_kind;
        std::vector<const char*> ps;
        for (int r = 0; r < ng; r++) {
            bm.size.push_back(b->n[r]);
            ps.push_back(b->p[r]);
        }
        j.m.blobs.push_back(std::move(bm));
        j.ptr.push_back(std::move(ps));
        j.hold.push_back(b);
    };
    for (auto& g : c.segs)
        if (g->t0 < kv) add(g, kvd::KV_SEG, g->t0, g->t1, 0, 0);
    int states = 0;
    if (c.end && c.end->pos == n && kv >= n) {
        add(c.end, kvd::END_STATE, c.end->pos, c.end->prev_m, c.end->pend, c.end->kind);
        states++;
    }
    for (auto& x : c.ck)
        if (x != c.end && x->pos > 0 && x->pos <= kv) {
            add(x, kvd::CK_STATE, x->pos, x->prev_m, x->pend, x->kind);
            states++;
        }
    return states > 0;
}

// (the fingerprint in the name: the same text under another configuration is another file, never replaced by this one)
inline std::string FE::disk_name(const std::vector<int>& toks, const std::string& steer) const {
    char name[64];
    snprintf(name, sizeof name, "/%016llx_%d.qfk", (unsigned long long)(kvd::hash_bytes(toks.data(), toks.size() * 4) ^ kvd::hash_bytes(disk_print.data(), disk_print.size()) ^
                                                            (steer.empty() ? 0 : kvd::hash_bytes(steer.data(), steer.size()))), (int)toks.size());
    return disk_path + name;
}

// the bytes its file takes
inline uint64_t FE::disk_need(const kvd::Meta& m) const {
    return kvd::data_bytes(m) + (uint64_t)m.toks.size() * 4 + m.blobs.size() * (uint64_t)(20 + 16 * ng) + disk_print.size() + 64;
}

inline bool FE::disk_room_for(const Conv& c, int n, uint64_t need) {
    if (disk_make_room(need)) return true;
    const double t = now_ms();
    if (t - disk_room_logged > 60000) {
        disk_room_logged = t;
        fprintf(stderr, "[fastcore] disk cache: no room for conversation %d (%d tokens, %.2f GB; budget %.0f GB, %.2f GB used): it stays in memory only\n",
                c.id, n, need / 1e9, disk_limit / (double)(1ull << 30), disk_bytes / 1e9);
    }
    return false;
}

// Queues a file for a conversation whose copy in host memory is whole. Nothing is copied: the writer holds the blobs.
// Short conversations get none.
// force: the save when idle or at the end. Otherwise (it left the card) at most one file per conversation in
// SPEEDY_FC_DISK_MIN_S, and none when the disk is behind: the next save has it. eager (after each reply): no waiting
// time, the same limit of the queue; a write in progress finishes, and a newer file replaces only a queued one.
inline void FE::disk_queue(Conv& c, bool force, bool eager) {
    if (!dk || c.dk_no || (int)c.toks.size() < disk_shortest) return;
    const double t = now_ms();
    if (t < disk_retry_at) return;
    const uint64_t sig = disk_signal(c);
    if (sig == c.disk_signal || (!force && ((!eager && t - c.dk_ms < disk_min_ms) || dk->queued() >= 8))) return;
    kvd::Job j;
    if (!disk_job(c, j)) return;
    const uint64_t need = disk_need(j.m);
    if (!disk_room_for(c, (int)c.toks.size(), need)) return;
    j.path = disk_name(c.toks, j.m.steer);
    j.old_path = c.file_path;
    j.keep_free = disk_free_min;
    // eager: a write of this conversation in progress finishes. This file replaces that one too, so that one goes when
    // this is done, even if the conversation is gone by then
    if (eager) {
        std::string rp = dk->running_path(c.id);
        if (!rp.empty()) j.old_path = rp;
    }
    c.disk_signal = sig;
    c.dk_ms = t;
    disk_bytes += need;
    disk_writing += need;
    dk->push(std::move(j), need, !eager);
}

// finished writes into the index, a finished read into the archive
inline void FE::disk_collect() {
    if (!dk) return;
    if (disk_read && disk_read->done.load()) disk_read_done();
    for (kvd::Done& d : dk->take_done()) {
        disk_bytes -= std::min(disk_bytes, d.reserved);
        disk_writing -= std::min(disk_writing, d.reserved);
        disk_written(d);
    }
    files_counted();
}

// a write has ended: its file into the index, in place of the one before
inline void FE::disk_written(kvd::Done& d) {
    Conv* c = nullptr;
    for (auto& x : convs)
        if (x.id == d.key) c = &x;
    if (d.ok) {
        disk_forget(d.path);
        DkEnt en;
        en.path = d.path;
        en.bytes = d.m.data_off + d.m.total;
        en.last_s = wall_s();
        en.own = true;
        en.m = std::move(d.m);
        disk_bytes += en.bytes;
        disk_files.push_back(std::move(en));
        // the file it replaces, also when another write came between
        if (!d.old_path.empty() && d.old_path != d.path) disk_remove(d.old_path);
        if (c) {
            if (!c->file_path.empty() && c->file_path != d.path) disk_remove(c->file_path);
            c->file_path = d.path;
        }
        disk_pause = 60000;
        disk_retry_at = 0;
        fprintf(stderr, "[fastcore] disk cache: saved %zu tokens, %.2f GB in %.1f s (%s)\n", disk_files.back().m.toks.size(),
                disk_files.back().bytes / 1e9, d.ms / 1000.0, d.path.c_str());
    } else if (!d.cancelled) {
        if (c) c->disk_signal = 0;
        disk_retry_at = now_ms() + disk_pause;
        fprintf(stderr, "[fastcore] disk cache: write failed (%s): %s; no new writes for %.0f s, the conversation stays in memory only\n",
                strerror(d.err), d.path.c_str(), disk_pause / 1000.0);
        disk_pause = std::min(disk_pause * 2, 600000.0);
    }
}

// ---- without a copy in host memory. The archive's budget is 0, or the machine has less free memory than the copy would take
// (a PC with 32 GB, a small page file): then the files are written from the cards' rows and read into them, through one
// buffer of 16 MB that lives only that long. The caller waits, so it is done when nothing runs or when a conversation would
// be lost.
struct FE::DiskBuffer {
    std::unique_ptr<char[]> mem{new (std::nothrow) char[(size_t)16 << 20]};
    kvd::Buffer b{mem.get(), (size_t)16 << 20};
};
// n bytes between a piece on card r and the buffer, as xfer does
inline void FE::disk_piece(int r, char* to, const char* from, size_t n, bool to_host) {
    job = [&](int i) {
        if (i != r) return;
        CUDA_CHECK(cudaSetDevice(W[r]->device()));
        const cudaStream_t s = W[r]->stream();
        if (host_ptr(to_host ? from : to)) {  // (KV in host memory)
            CUDA_CHECK(cudaStreamSynchronize(s));
            memcpy(to, from, n);
            return;
        }
        CUDA_CHECK(cudaMemcpyAsync(to, from, n, cudaMemcpyDefault, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    };
    run("disk copy");
}

// the whole copy of slot s's conversation has no place in host memory, whoever leaves it
inline bool FE::no_copy_fits(int s) {
    if (!budget) return true;
    size_t need = 0, card = 0;
    bytes_to_write(s, need, card);
    return bytes_copied(*sl[s].conv) + need > archive_limit();
}

// Slot s's conversation from the cards to its file. true: written now
inline bool FE::disk_save_direct(int s) {
    Slot& q = sl[s];
    Conv* c = q.conv;
    if (!dk || !c || c->dk_no || c->once || q.active || q.paused || q.fault || q.synced || (int)q.hist.size() < disk_shortest || now_ms() < disk_retry_at) return false;
    if (s == cs) drain();
    else pipeline_settle();
    if (q.dirty || q.fault || !no_copy_fits(s)) return false;  // (dirty: no end state)
    const int n = q.hist.size();
    kvd::Done d;
    d.key = c->id;
    d.m.fp = disk_print;
    d.m.toks = q.hist;
    d.m.ng = ng;
    d.m.kv_n = n;
    d.path = disk_name(d.m.toks, d.m.steer);
    d.old_path = c->file_path;
    if (dk->has(d.path)) return false;
    for (auto& x : disk_files)
        if (x.path == d.path) return false;  // (written before, nothing new since)
    DiskBuffer b;
    if (!b.mem) return false;
    int pm = 0;
    each([&](CardCore* w) { if (w == W[0]) pm = w->slot_prev_m(s); }, "save_state");
    std::vector<std::vector<std::vector<kvd::Place>>> spots(2);
    for (int i = 0; i < 2; i++) {  // its rows, its end state
        kvd::BlobMeta bm;
        bm.kind = i ? kvd::END_STATE : kvd::KV_SEG;
        bm.a = i ? n : 0;
        bm.b = i ? pm : n;
        bm.pend = i;
        bm.size.resize(ng);
        spots[i].resize(ng);
        job = [&](int r) {  // (the cards' threads say where their pieces are, as in xfer)
            std::vector<CardCore::Piece> ps;
            if (i) W[r]->state_pieces_of(s, true, ps);
            else W[r]->kv_pieces_at(q.base, 0, n, ps);
            for (auto& x : ps) spots[i][r].push_back({x.p, x.n, x.n});
            bm.size[r] = bytes_of(ps);
        };
        run("disk copy");
        d.m.blobs.push_back(std::move(bm));
    }
    if (!disk_room_for(*c, n, disk_need(d.m))) return false;
    const double t0 = now_ms();
    d.ok = kvd::write_direct(d.path, d.m, spots, disk_free_min, b.b, [&](int r, const char* from, char* to, size_t k) { disk_piece(r, to, from, k, true); }, d.err);
    d.ms = now_ms() - t0;
    const bool ok = d.ok;
    disk_written(d);
    files_counted();
    return ok;
}

// The file chosen by disk_prepare into slot y, whose rows [0, L) are claimed. false: the slot holds nothing usable
inline bool FE::disk_load_direct(int y) {
    const DkDirect& f = *disk_from;
    const double t0 = now_ms();
    bool damaged = false;
    DiskBuffer b;
    bool ok = b.mem && f.fd >= 0;
    const int base = sl[y].base;
    for (size_t i : f.use) {
        if (!ok) break;
        const kvd::BlobMeta& m = f.m.blobs[i];
        const bool rows = m.kind == kvd::KV_SEG;
        std::vector<std::vector<kvd::Place>> v(ng);
        job = [&](int r) {
            std::vector<CardCore::Piece> full, part;
            if (rows) {
                W[r]->kv_pieces_at(base, m.a, m.b, full);
                W[r]->kv_pieces_at(base, m.a, std::min(m.b, f.L), part);  // (as copy_part: only positions below L)
            } else {
                W[r]->state_pieces_of(y, m.pend != 0, full);
                part = full;
            }
            for (size_t k = 0; k < full.size(); k++) v[r].push_back({full[k].p, full[k].n, k < part.size() ? part[k].n : 0});
        };
        run("disk copy");
        for (int r = 0; ok && r < ng; r++)
            ok = kvd::read_direct(f.fd, f.m, i, r, v[r], b.b, [&](int c, char* to, const char* from, size_t k) { disk_piece(c, to, from, k, false); }, damaged);
        if (!ok) break;
        if (rows) {  // KV streaming: cached copies of the rows are stale
            job = [&](int r) { W[r]->kv_inval(base, m.a, std::min(m.b, f.L)); };
            run("disk copy");
        } else {
            each([&](CardCore* w) { w->set_slot_prev_m(y, m.pend ? m.b : 0); }, "set_prev_m");
        }
    }
    if (f.fd >= 0) fc_os::file_forget(f.fd);
    DkEnt* en = nullptr;
    for (auto& x : disk_files)
        if (x.path == f.path) en = &x;
    if (ok) {
        fc_os::file_used(f.path);  // recently used
        if (en) en->last_s = wall_s();
        fprintf(stderr, "[fastcore] disk cache: %d of %zu tokens read into slot %d in %.2f s, no copy in host memory (%s)\n", f.L, f.m.toks.size(), y,
                (now_ms() - t0) / 1000.0, f.path.c_str());
        return true;
    }
    fprintf(stderr, "[fastcore] disk cache: %s refused (%s): the prompt prefills\n", f.path.c_str(),
            damaged ? "checksum mismatch, file removed" : !b.mem ? "no memory" : "read error");
    if (damaged) disk_remove(f.path);
    else if (en) en->fail_ms = now_ms();
    files_counted();
    return false;
}

// (the index entry only: the file on disk was just replaced)
inline void FE::disk_forget(const std::string& path) {
    for (auto it = disk_files.begin(); it != disk_files.end(); ++it)
        if (it->path == path) {
            disk_bytes -= std::min(disk_bytes, it->bytes);
            disk_files.erase(it);
            return;
        }
}

inline FE::DkPlan FE::disk_choose(const int* ids, int n) {
    DkPlan b;
    const double t = now_ms();
    for (auto& x : disk_files) {
        if (!x.own || t - x.fail_ms < 600000 || !x.m.steer.empty()) continue;
        const std::vector<int>& k = x.m.toks;
        int M = 0;
        const int lim = std::min<int>(k.size(), n);
        while (M < lim && k[M] == ids[M]) M++;
        int L = 0;
        bool whole = false;
        for (auto& bl : x.m.blobs) {
            if (bl.kind == kvd::END_STATE && M == (int)k.size() && M < n && bl.a == M && x.m.kv_n >= M) { L = M; whole = true; }
            else if (bl.kind == kvd::CK_STATE && !whole && bl.a <= M && bl.a < n && bl.a <= x.m.kv_n) L = std::max(L, bl.a);
        }
        if (L > b.L || (L == b.L && L > 0 && b.e && x.last_s > b.e->last_s)) b = DkPlan{&x, L, whole};
    }
    return b;
}

// the pieces of the file that this start needs, and the host memory they would take
inline uint64_t FE::disk_parts(const DkPlan& pl, std::vector<size_t>& use) {
    uint64_t tot = 0;
    const kvd::Meta& m = pl.e->m;
    for (size_t i = 0; i < m.blobs.size(); i++) {
        const kvd::BlobMeta& b = m.blobs[i];
        const bool want = pl.whole || (b.kind == kvd::KV_SEG ? b.a < pl.L : b.kind == kvd::CK_STATE && b.a == pl.L);
        if (!want) continue;
        use.push_back(i);
        for (uint64_t x : b.size) tot += (x + 4095) / 4096 * 4096;
    }
    return tot;
}

// Reads a file in the background: all of it when the conversation goes on, else the rows below L and the state at L. Its
// blobs take room in the archive now, in the usual order. false: not possible.
inline bool FE::disk_read_start(const DkPlan& pl) {
    auto l = std::make_unique<DkLoad>();
    l->path = pl.e->path;
    l->m = pl.e->m;
    l->L = pl.L;
    l->whole = pl.whole;
    const kvd::Meta& m = l->m;
    std::vector<size_t> use;
    const uint64_t tot = disk_parts(pl, use);
    auto refuse = [&](const char* why) {
        pl.e->fail_ms = now_ms();
        fprintf(stderr, "[fastcore] disk cache: %s not read back (%s, %.2f GB); the prompt prefills\n", l->path.c_str(), why, tot / 1e9);
        return false;
    };
    if (tot > archive_limit()) return refuse("larger than the archive allows");
    if ((l->fd = fc_os::file_open(l->path, fc_os::kRead)) < 0) return refuse(strerror(errno));
    for (size_t i : use) {
        const kvd::BlobMeta& b = m.blobs[i];
        std::vector<size_t> sz(b.size.begin(), b.size.end());
        std::shared_ptr<HBlob> h;
        if (b.kind == kvd::KV_SEG) {
            auto g = take_piece<Seg>(sz, nullptr);
            if (g) { g->t0 = b.a; g->t1 = b.b; }
            h = g;
        } else {
            auto x = take_piece<State>(sz, nullptr);
            if (x) { x->pos = b.a; x->prev_m = b.b; x->pend = b.pend; x->kind = b.st_kind; }
            h = x;
        }
        if (!h) {
            fc_os::file_close(l->fd);
            return refuse("no room in the archive");
        }
        l->items.emplace_back(i, std::move(h));
    }
    l->t0 = now_ms();
    DkLoad* p = l.get();
    try {
        p->th = std::thread([p] {
            bool ok = true, damaged = false;
            for (auto& it : p->items) {
                for (size_t r = 0; ok && r < it.second->p.size(); r++) {
                    const uint64_t off = kvd::blob_off(p->m, it.first, (int)r), sz = p->m.blobs[it.first].size[r];
                    if (!kvd::read_all(p->fd, it.second->p[r], sz, off)) ok = false;
                    else if (kvd::hash_bytes(it.second->p[r], sz) != p->m.blobs[it.first].hash[r]) { ok = false; damaged = true; }
                }
            }
            fc_os::file_forget(p->fd);
            fc_os::file_close(p->fd);
            p->ok = ok;
            p->damaged = damaged;
            p->done = true;
        });
    } catch (const std::exception& ex) {
        fc_os::file_close(l->fd);
        return refuse(ex.what());
    }
    disk_read = std::move(l);
    return true;
}

// the read is done: a conversation of the archive (slot -1), found by best() like any other, or the file refused
inline void FE::disk_read_done() {
    std::unique_ptr<DkLoad> l = std::move(disk_read);
    l->th.join();
    const double ms = now_ms() - l->t0;
    DkEnt* en = nullptr;
    for (auto& x : disk_files)
        if (x.path == l->path) en = &x;
    if (!l->ok) {
        fprintf(stderr, "[fastcore] disk cache: %s refused (%s): the prompt prefills\n", l->path.c_str(),
                l->damaged ? "checksum mismatch, file removed" : "read error");
        if (l->damaged) disk_remove(l->path);
        else if (en) en->fail_ms = now_ms();
        files_counted();
        return;
    }
    Conv d;
    d.id = next_id++;
    d.used = ++tick;
    const std::vector<int>& k = l->m.toks;
    d.toks.assign(k.begin(), l->whole ? k.end() : k.begin() + l->L);
    d.kv_n = l->whole ? l->m.kv_n : std::min(l->m.kv_n, l->L);
    size_t bytes = 0;
    for (auto& it : l->items) {
        const kvd::BlobMeta& b = l->m.blobs[it.first];
        bytes += it.second->bytes;
        if (b.kind == kvd::KV_SEG) d.segs.push_back(std::static_pointer_cast<Seg>(it.second));
        else if (b.kind == kvd::END_STATE) d.end = std::static_pointer_cast<State>(it.second);
        else d.ck.push_back(std::static_pointer_cast<State>(it.second));
    }
    d.dk_no = !l->whole;
    if (l->whole) {
        d.file_path = l->path;
        d.disk_signal = disk_signal(d);
    }
    const int id = d.id;
    convs.push_back(std::move(d));
    fc_os::file_used(l->path);  // recently used
    if (en) en->last_s = wall_s();
    fprintf(stderr, "[fastcore] disk cache: conversation %d read back, %d of %zu tokens, %.2f GB in %.2f s (%s)\n", id, l->whole ? (int)k.size() : l->L,
            k.size(), bytes / 1e9, ms / 1000.0, l->path.c_str());
}

// Before a start chooses its beginning: a file that has at least ckpt_min tokens more than memory is read first. 0: go
// on. 1: the read runs while others generate, the server asks again. When nothing else runs, it waits here. After
// SPEEDY_FC_DISK_LOAD_S the prompt is computed instead, and the read still ends in the archive.
inline int FE::disk_prepare(const int* ids, int n) {
    disk_collect();
    disk_from.reset();
    const DkPlan pl = disk_choose(ids, n);
    if (!pl.e || pl.L < best(ids, n, false).L + ckpt_min) return 0;
    if (disk_read) {
        if (disk_read->path != pl.e->path || disk_read->L != pl.L) return 0;  // one read at a time: this prompt does not wait for another's
    } else if (std::vector<size_t> use; disk_parts(pl, use) > archive_limit()) {  // no memory for a copy: the start reads it into its slot
        disk_from = std::make_unique<DkDirect>();
        disk_from->path = pl.e->path;
        disk_from->m = pl.e->m;
        disk_from->L = pl.L;
        disk_from->whole = pl.whole;
        disk_from->fd = fc_os::file_open(pl.e->path, fc_os::kRead);  // (open now: the file may go while the slot is made free)
        for (size_t i : use)  // of the states only the one at L
            if (!pl.whole || pl.e->m.blobs[i].kind != kvd::CK_STATE) disk_from->use.push_back(i);
        return 0;
    } else if (!disk_read_start(pl)) {
        return 0;
    }
    bool busy = !pfs.empty();
    for (auto& q : sl) busy |= q.active;
    if (busy && now_ms() - disk_read->t0 < disk_read_ms) return 1;
    while (!disk_read->done.load() && now_ms() - disk_read->t0 < disk_read_ms) fc_os::nap_ms(1);
    if (disk_read->done.load()) disk_read_done();
    else fprintf(stderr, "[fastcore] disk cache: %s still being read after %.0f s: the prompt prefills\n", disk_read->path.c_str(), disk_read_ms / 1000.0);
    return 0;
}

// The save when idle or at the end: every conversation with a whole copy. Idle ones without one get it now; what they
// push out has its file already, or a write in the queue.
inline void FE::disk_save_idle() {
    disk_collect();
    for (auto& c : convs)
        if (c.slot < 0 || (sl[c.slot].synced && !sl[c.slot].active && !sl[c.slot].fault)) disk_queue(c, true);
    for (int s = 0; s < (int)sl.size(); s++) {
        Slot& q = sl[s];
        if (!q.conv || q.synced || q.active || q.fault) continue;
        if (disk_save_direct(s)) continue;
        drain();
        if (sync(s) && q.synced) disk_queue(*q.conv, true);
    }
}

// All that decides a file's bytes: format, build, weights (path, size and date of each file), cards and their layout,
// bytes of a period and a state per card, KV in host or card memory, the positions and the n-gram table. A file that
// differs in any of these is refused.
inline std::string FE::dk_fingerprint(const std::string& model) {
    std::ostringstream fp;
    fc_os::FileInfo fi;
    if (fc_os::file_info(model, &fi) && fi.regular) fp << "file " << fi.size << ":" << fi.changed << "|";
    const std::string real = fc_os::real_path(model);
    fp << "qfk2|build " << fc_internal_build_id() << "|" << (real.empty() ? model : real);
    std::vector<std::string> names, files;
    fc_os::dir_list(model, names);
    for (const std::string& n : names)
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(n);
    std::sort(files.begin(), files.end());
    for (auto& n : files)
        if (fc_os::file_info(model + "/" + n, &fi)) fp << "|" << n << ":" << fi.size << ":" << fi.changed;
    fp << "|g" << ng << "|layout " << layout << "|ctx-period " << period << "|second " << speedy::fastcore::second_card_positions().load() << "|kv " << (W[0]->kv_stream() ? "ram" : "vram");
    // the version of the 4-bit format, so that 8-bit and 4-bit files never match; nothing is added for 8 bits
    if (kv4_mode()) fp << "|kvfmt kv4.1 h2654435761 g32 l16h c1-.9-.8-.7 nlo";
    char y[48];
    snprintf(y, sizeof y, "|yarn %.17g", yarn_factor());
    fp << y;
    // A long context computes its positions another way, so its rows and states have other bits than a short one's. What
    // counts is the kind in use, not the context itself: two long contexts may share files. It follows the context the
    // cards were set up with; the pool can have shortened the session's since.
    fp << "|positions " << (exact_positions(W[0]->built_for()) ? "exact" : "plain");
    for (const char* v : {"SPEEDY_FC_NGRAM", "SPEEDY_FC_MTP_FT", "SPEEDY_FC_MTP", "SPEEDY_FC_EXPERT_BITS", "SPEEDY_FC_EXPERTS_FROM"})
        if (const char* x = env_str(v)) fp << "|" << v << "=" << x;
    for (int r = 0; r < ng; r++) {
        std::vector<CardCore::Piece> a, b, c;
        W[r]->kv_pieces_at(0, 0, period, a);
        W[r]->state_sizes_of(0, false, b);  // (sizes only: slot 0's block stays lent)
        W[r]->state_sizes_of(0, true, c);
        fp << "|" << bytes_of(a) << "," << bytes_of(b) << "," << bytes_of(c);
    }
    return fp.str();
}

// a file passed its header: are its pieces exactly what this engine would copy? (xfer stops the process on a mismatch)
inline bool FE::disk_fits(const kvd::Meta& m) {
    if (m.ng != ng) return false;
    for (auto& b : m.blobs)
        for (int r = 0; r < ng; r++) {
            std::vector<CardCore::Piece> ps;
            if (b.kind == kvd::KV_SEG) W[r]->kv_pieces_at(0, b.a, b.b, ps);
            else W[r]->state_sizes_of(0, b.pend != 0, ps);
            if (bytes_of(ps) != b.size[r]) return false;
        }
    return true;
}

// At the end of the start (after the calibration, which drives the engine through the C API). Never stops the start
inline void FE::disk_init(const std::string& model) {
    const char* dir = options().disk_dir;
    if (!dir || !*dir) return;
    auto off = [&](const std::string& why) {
        fprintf(stderr, "[fastcore] WARNING: disk cache off for this run: %s. Conversations do not survive a restart; everything else works as usual\n", why.c_str());
    };
    disk_path = dir;
    fc_os::dir_make(disk_path);  // (an error shows at the lock file)
    disk_lock = fc_os::file_open((disk_path + "/.qfk.lock"), fc_os::kRead | fc_os::kWrite | fc_os::kCreate);
    if (disk_lock < 0) return off(disk_path + " is not writable: " + strerror(errno));
    if (!fc_os::file_lock(disk_lock, false)) return off(disk_path + " is in use by another server");
    disk_limit = (uint64_t)(std::max(0.0, options().disk_gb) * (1ull << 30));
    disk_free_min = disk_keep_free(disk_path);
    disk_shortest = options().disk_min_tokens.or_(disk_shortest);
    disk_min_ms = options().disk_min_s.or_(disk_min_ms / 1000.0) * 1000.0;
    disk_each_reply = options().disk_eager != 0;
    if (disk_each_reply) fprintf(stderr, "[fastcore] disk cache: eager (--disk-eager): every conversation is written after each reply once archived\n");
    disk_read_ms = options().disk_load_s.or_(disk_read_ms / 1000.0) * 1000.0;
    disk_print = dk_fingerprint(model);
    int other = 0, bad = 0, unfit = 0;
    kvd::remove_unfinished(disk_path);
    if (std::vector<std::string> names; fc_os::dir_list(disk_path, names)) {
        for (const std::string& nm : names) {
            const std::string path = disk_path + "/" + nm;
            auto ends = [&](const char* x) { const size_t k = strlen(x); return nm.size() > k && nm.compare(nm.size() - k, k, x) == 0; };
            if (!ends(".qfk")) continue;
            DkEnt en;
            en.path = path;
            const char* why = "";
            const kvd::Read v = kvd::read_header(path, disk_print, en.m, &why);
            if (v == kvd::RD_NOT_OURS) continue;
            if (v == kvd::RD_BAD) {
                fprintf(stderr, "[fastcore] disk cache: refused and removed %s: %s\n", path.c_str(), why);
                fc_os::file_remove(path);
                bad++;
                continue;
            }
            fc_os::FileInfo st;
            if (!fc_os::file_info(path, &st)) continue;
            en.bytes = (uint64_t)st.size;
            en.last_s = (double)st.changed;
            en.own = v == kvd::RD_OK && (int)en.m.toks.size() <= ctx && disk_fits(en.m);
            if (v == kvd::RD_OTHER) other++;
            else if (!en.own) unfit++;
            if (!en.own) en.m = kvd::Meta{};
            disk_bytes += en.bytes;
            disk_files.push_back(std::move(en));
        }
    }
    disk_make_room(0);
    files_counted();
    if (!budget) fprintf(stderr, "[fastcore] disk cache: no host memory for copies of conversations (archive 0 GB): they go straight from the cards to the disk and back\n");
    fc_os::ignore_size_limit();  // (a file size limit is a failed write, not the end of the server)
    try {
        dk = std::make_unique<kvd::Writer>();
    } catch (const std::exception& ex) {
        return off(ex.what());
    }
    fprintf(stderr, "[fastcore] disk cache %s: %d conversations, %.2f GB (budget %.0f GB, %.0f GB of the disk stay free, %.0f GB free now); refused: %d of another build, model or layout (kept, removed when room is needed), "
                    "%d that do not fit this configuration, %d damaged (removed)\n",
            disk_path.c_str(), dk_n.load(), dk_b.load() / 1e9, disk_limit / (double)(1ull << 30), disk_free_min / (double)(1ull << 30),
            kvd::disk_space(disk_path, false) / (double)(1ull << 30), other, unfit, bad);
}
