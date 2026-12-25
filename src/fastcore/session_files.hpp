// Conversations written to and read from disk on request.
// A part of the session: included once, by session_tmp.cpp.

// copies the idle conversations to the archive and queues their files; it does not wait for the disk, so a request that
// arrives now starts at once. fc_disk_flush waits
void fc_persist(void* p) {
    while (!fc_archive_more(p, 1LL << 40)) {}
    FE* e = (FE*)p;
    if (e->dk) e->disk_save_idle();
}
// until the queued files are written, at most `seconds`; 1: all done (or no disk cache), 0: the time ran out. Any thread
int fc_chats_on_disk_only(void* p) { return ((FE*)p)->dk && !((FE*)p)->budget; }
int fc_disk_flush(void* p, double seconds) {
    FE* e = (FE*)p;
    return !e->dk || e->dk->wait(seconds) ? 1 : 0;
}
// ---- session files: one conversation in a file of its own (the disk cache's format), written and read while the caller waits.
// The conversation used last, with its checkpoints.  > 0: its tokens; 0: refused (why); -1: an input / output error; -2: no memory
int fc_session_save(void* p, const char* path, long long* bytes, char* why, int nwhy) {
    FE* e = (FE*)p;
    auto no = [&](int rc, const std::string& w) { snprintf(why, (size_t)nwhy, "%s", w.c_str()); return rc; };
    e->drain();
    if (!e->budget) return no(0, "session files need the conversation cache in host memory");
    if (!e->pfs.empty()) return no(0, "a prompt is being read");
    Conv* c = nullptr;
    for (auto& x : e->convs)
        if (!c || x.used > c->used) c = &x;
    if (!c || (c->slot >= 0 && (e->sl[c->slot].active || e->sl[c->slot].fault || e->sl[c->slot].hist.empty()))) return no(0, "no complete session to save");
    if (c->slot >= 0 && !e->sl[c->slot].synced && !(e->sync(c->slot) && e->sl[c->slot].synced)) return no(-2, "not enough host memory for a copy of the conversation");
    if (e->disk_print.empty()) e->disk_print = e->dk_fingerprint(e->weights_path);
    kvd::Job j;
    if (!e->disk_job(*c, j)) return no(0, "no complete session to save");
    j.path = path;
    j.keep_free = FE::disk_keep_free(path);
    int err = 0;
    if (!kvd::write_file(j, nullptr, err)) {
        if (err != ENOSPC) return no(-1, std::string("writing the file failed: ") + strerror(err));
        char b[160];
        snprintf(b, sizeof b, "not enough free space on that disk: the file needs %.1f GB and %.0f GB stay free", kvd::data_bytes(j.m) / 1e9, j.keep_free / (double)(1ull << 30));
        return no(-1, b);
    }
    *bytes = (long long)(j.m.data_off + kvd::data_bytes(j.m));
    return (int)c->toks.size();
}
int fc_session_restore(void* p, const char* path, long long* bytes, char* why, int nwhy) {
    FE* e = (FE*)p;
    auto no = [&](int rc, const std::string& w) { snprintf(why, (size_t)nwhy, "%s", w.c_str()); return rc; };
    e->drain();
    if (!e->budget) return no(0, "session files need the conversation cache in host memory");
    if (!e->pfs.empty()) return no(0, "a prompt is being read");
    if (e->disk_print.empty()) e->disk_print = e->dk_fingerprint(e->weights_path);
    kvd::Meta m;
    const char* w = "";
    const kvd::Read v = kvd::read_header(path, e->disk_print, m, &w);
    if (v == kvd::RD_NOT_OURS) return no(0, "not a session file of this engine");
    if (v == kvd::RD_OTHER) return no(0, "the session was saved by another build, model or card layout");
    if (v == kvd::RD_BAD) return no(!fc_os::file_readable(path) ? -1 : 0, w);
    if ((int)m.toks.size() > e->ctx || !e->disk_fits(m) || !m.steer.empty()) return no(0, "the session does not fit this engine's settings");
    const int fd = fc_os::file_open(path, fc_os::kRead);
    if (fd < 0) return no(-1, strerror(errno));
    struct Close { int fd; ~Close() { fc_os::file_close(fd); } } cl{fd};
    Conv d;
    for (size_t i = 0; i < m.blobs.size(); i++) {
        const kvd::BlobMeta& b = m.blobs[i];
        const std::vector<size_t> sz(b.size.begin(), b.size.end());
        std::shared_ptr<HBlob> h;
        if (b.kind == kvd::KV_SEG) {
            auto g = e->take_piece<Seg>(sz, nullptr);
            if (g) { g->t0 = b.a; g->t1 = b.b; d.segs.push_back(g); }
            h = g;
        } else {
            auto x = e->take_piece<State>(sz, nullptr);
            if (x) {
                x->pos = b.a; x->prev_m = b.b; x->pend = b.pend; x->kind = b.st_kind;
                if (b.kind == kvd::END_STATE) d.end = x; else d.ck.push_back(x);
            }
            h = x;
        }
        if (!h) return no(-2, "not enough host memory to read the session");
        for (int r = 0; r < m.ng; r++)
            if (!kvd::read_blob(fd, m, i, r, h->p[r])) return no(0, "the session file is damaged");
    }
    d.id = e->next_id++;
    d.used = ++e->tick;
    d.t_used = FE::now_ms() / 1e3;
    d.toks = m.toks;
    d.kv_n = m.kv_n;
    e->convs.push_back(std::move(d));
    *bytes = (long long)(m.data_off + m.total);
    return (int)m.toks.size();
}
