// One step of several conversations.
// A part of the session: included once, by session_tmp.cpp.

// ---- batch tier: several slots in one step
// Pipeline mode: the slots run in groups through the stages, several steps per call (SPEEDY_FC_PPB_ROUNDS, one slot:
// SPEEDY_FC_PPB_ROUNDS1) while no prompt is being processed, so the pipeline fills and drains once per call and not once
// per step. A slot stops early at an end token, at its limit, where a stop string may begin (one step, so it can be
// undone), after 64 tokens, or when its region is full.
static int brows(FE* e, const Slot& q, int kb, int& lim, int nrun);
static void draft_rows_fit(std::vector<int>& rows, std::vector<int>& lims, int kb);

namespace {
struct LkStats {
    unsigned long long steps = 0, lookup_steps = 0, drafts_offered = 0, drafts_accepted = 0;
    unsigned long long rows = 0, match_sum = 0, match_max = 0, uploads = 0, bytes_uploaded = 0;
};
LkStats g_lookup_counts;
void log_lookup_counts(FE* e) {
    const int every = options().log_lookup_every;
    const bool on = options().log_lookup != 0;
    static unsigned long long last_print = 0;
    if (!on || every <= 0 || g_lookup_counts.steps < last_print + (unsigned long long)every) return;
    last_print = g_lookup_counts.steps;
    static LkStats prev;
    LkStats w;
    w.steps = g_lookup_counts.steps - prev.steps;
    w.lookup_steps = g_lookup_counts.lookup_steps - prev.lookup_steps;
    w.drafts_offered = g_lookup_counts.drafts_offered - prev.drafts_offered;
    w.drafts_accepted = g_lookup_counts.drafts_accepted - prev.drafts_accepted;
    w.rows = g_lookup_counts.rows - prev.rows;
    w.match_sum = g_lookup_counts.match_sum - prev.match_sum;
    w.uploads = g_lookup_counts.uploads - prev.uploads;
    w.bytes_uploaded = g_lookup_counts.bytes_uploaded - prev.bytes_uploaded;
    prev = g_lookup_counts;
    const double share = w.steps ? (double)w.lookup_steps / w.steps : 0.0;
    const double acc = w.drafts_offered ? (double)w.drafts_accepted / w.drafts_offered : 0.0;
    const double rows_per_step = w.steps ? (double)w.rows / w.steps : 0.0;
    const double match_mean = w.lookup_steps ? (double)w.match_sum / w.lookup_steps : 0.0;
    const int ch = e ? e->W[0]->corpus_head() : 0;
    unsigned long long cpk = 0;
    long long pk = 0;
    int chh = 0;
    if (e)
        for (int r = 0; r < e->ng; r++) {
            cpk += e->W[r]->batch_corpus_picks();
            pk += e->W[r]->batch_picks();
            if (r + 1 == e->ng) chh = e->W[r]->corpus_head();
        }
    static unsigned long long last_cpk = 0;
    const unsigned long long wcpk = cpk - last_cpk;
    last_cpk = cpk;
    fprintf(stderr, "[lkstats] corpus=%d corpusf=%d picks=%lld corpus_picks=%llu steps=%llu lookup_share=%.3f offered=%llu accepted=%llu accept_rate=%.3f "
                    "rows/step=%.2f match_mean=%.1f match_max=%llu uploads=%llu upload_mb=%.1f\n",
            ch, chh, pk, wcpk, w.steps, share, w.drafts_offered, w.drafts_accepted, acc,
            rows_per_step, match_mean, g_lookup_counts.match_max, w.uploads, w.bytes_uploaded / 1048576.0);
}
}
static void ppb_step(FE* e, const std::vector<int>& run, std::vector<int> lims, const std::vector<int>& idx, int kb, const int* slots, int n,
                     int* out, int* cnt) {
    const int nr = run.size();
    const bool stage_lookup = options().pipeline_lookup != 0;
    e->pipeline_drafts = kb;
    if (kb == 0) {  // no drafts (k = 0): host-driven forwards through the stages, one slot at a time
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            if (e->cs != run[j]) e->bind(run[j]);
            if ((int)q.hist.size() + 2 > e->ctx) { out[idx[j] * 64] = EOS; cnt[idx[j]] = 1; continue; }
            const int pos = q.hist.size();
            const int t = e->forward({q.pending}, pos);
            if (q.pen) {
                e->job = [&](int r) { e->W[r]->pen_host(&t, 1, pos + 1); };
                e->run("ppb_step");
            }
            q.pending = t;
            q.synced = false;
            q.undo_at = -1;
            if (q.remain >= 0) q.remain = std::max(0, q.remain - 1);
            out[idx[j] * 64] = t;
            cnt[idx[j]] = 1;
            q.count_drafts(false, 0, 1);
        }
        return;
    }
    // persistent pipeline (no prompt in flight; SPEEDY_FC_PPB_PERSIST=0: rounds per call as before)
    const bool persist = options().pipeline_persist != 0;
    if (persist && e->pfs.empty()) {
        // the slots' region room first (a move settles the pipeline: its steps go to pipeline_out, returned below)
        const int AH = std::max(1, options().pipeline_ahead);
        const int ahmax = std::max(1, std::min(AH, 64 / (kb + 1) - 1));
        const std::vector<int> prot(slots, slots + n);
        std::vector<PpEngine::BgReq> req(nr);
        std::vector<char> hold(nr);
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            hold[j] = q.stop_risk || q.drafts_wanted;  // stop strings: one step per call (the server checks the drafts first)
            const int ah = hold[j] ? 1 : ahmax;
            const int dp = std::max((int)q.hist.size(), e->pipeline_engine->bg_pos(run[j]));
            const int rw = stage_lookup ? std::max(kb + 1, e->W[0]->blk_lmax() + 1) : kb + 1;
            const int need = std::min(e->ctx, dp + (ah + 1) * rw + 2);
            e->give_region(run[j], need, prot);
        }
        std::vector<int> bases(e->sl.size());
        for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
        std::vector<int> rows(nr, kb + 1);
        if (stage_lookup && kb > 0 && e->W[0]->batch_lookup()) {
            const int lkctx0 = options().pipeline_lookup_context;
            for (int j = 0; j < nr; j++) {
                const int s = run[j];
                Slot& q = e->sl[s];
                if (q.batch_history == (int)q.hist.size() + 1 || !e->pipeline_engine->bg_at_host(s)) continue;
                std::vector<int> h = q.hist;
                h.push_back(q.pending);
                if (lkctx0 > 0 && (int)h.size() > lkctx0) h.erase(h.begin(), h.end() - lkctx0);
                e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
                e->run("ppb_step");
                q.batch_history = (int)q.hist.size() + 1;
                q.blk = 0;
                g_lookup_counts.uploads++;
                g_lookup_counts.bytes_uploaded += (unsigned long long)h.size() * sizeof(int) * (unsigned long long)e->ng;
            }
            for (int j = 0; j < nr; j++) rows[j] = brows(e, e->sl[run[j]], kb, lims[j], nr);
            draft_rows_fit(rows, lims, kb);
        }
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            PpEngine::BgReq& r = req[j];
            r.slot = run[j];
            r.rem = q.remain;
            r.lim = lims[j];
            r.rows = rows[j];
            r.ahead = hold[j] ? 1 : ahmax;
            r.pos = (int)q.hist.size();
            r.room = std::min(e->ctx, q.cap * e->period - e->reserve);
        }
        if (!e->pipeline_engine->bg_run(req, kb, bases)) {  // k or a base changed under running members: settle, start again
            e->pipeline_settle();
            for (int j = 0; j < nr; j++) req[j].pos = (int)e->sl[run[j]].hist.size(), req[j].rem = e->sl[run[j]].remain;
            CHECK(e->pipeline_engine->bg_run(req, kb, bases), "flash pipeline: persistent decode refused after a settle");
        }
        std::vector<int> em(nr, 0);
        for (int j = 0; j < nr; j++) {
            Slot& q = e->sl[run[j]];
            const int i = idx[j];
            if (!q.pipeline_out.empty()) {  // filed at a settle: these first (the slot already runs again)
                cnt[i] = std::min<int>(64, q.pipeline_out.size());
                std::copy(q.pipeline_out.begin(), q.pipeline_out.begin() + cnt[i], out + i * 64);
                q.pipeline_out.erase(q.pipeline_out.begin(), q.pipeline_out.begin() + cnt[i]);
                continue;
            }
            PpEngine::BgTake t;
            {
                FE::WaitMon wm(e, "mode B decode wait (bg_take)");
                t = e->pipeline_engine->bg_take(run[j], hold[j]);
            }
            e->pipeline_take(run[j], t, out + i * 64, &cnt[i]);
            if (q.fault) cnt[i] = 0;
            em[j] = cnt[i];
        }
        if (stage_lookup) {
            g_lookup_counts.steps += e->pipeline_lookup_on.steps;
            g_lookup_counts.lookup_steps += e->pipeline_lookup_on.lookup;
            g_lookup_counts.drafts_offered += e->pipeline_lookup_on.offered;
            g_lookup_counts.drafts_accepted += e->pipeline_lookup_on.accepted;
            g_lookup_counts.rows += e->pipeline_lookup_on.rows;
            g_lookup_counts.match_sum += e->pipeline_lookup_on.match;
            if (e->pipeline_lookup_on.match_max > g_lookup_counts.match_max) g_lookup_counts.match_max = e->pipeline_lookup_on.match_max;
            e->pipeline_lookup_on = FE::PpbLk();
            log_lookup_counts(e);
        }
        return;
    }
    const int R0 = std::max(1, options().pipeline_rounds), R1 = std::max(1, options().pipeline_rounds_one);
    const int R = e->pfs.empty() ? (nr == 1 ? R1 : R0) : 1;
    std::vector<int> rmax(nr, 1);
    const std::vector<int> prot(slots, slots + n);
    for (int j = 0; j < nr && R > 1; j++) {
        Slot& q = e->sl[run[j]];
        const int need = (int)q.hist.size() + R * (kb + 1) + 2;
        if (!q.stop_risk && need <= e->ctx && e->give_region(run[j], need, prot)) rmax[j] = std::min(R, 64 / (kb + 1));
    }
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    std::vector<std::vector<int>> toks(nr), steps(nr);
    std::vector<int> rem(nr);
    for (int j = 0; j < nr; j++) rem[j] = e->sl[run[j]].remain;
    auto cont = [&](int j, const int* t, int c, int* lim) {  // (the last stage's thread)
        for (int i = 0; i < c; i++) toks[j].push_back(t[i]);
        steps[j].push_back(c);
        bool eos = false;
        for (int i = 0; i < c; i++) eos |= t[i] == EOS || t[i] == EOS + 2;
        if (rem[j] >= 0) rem[j] = std::max(0, rem[j] - c);
        *lim = rem[j] > 0 ? std::min(kb, rem[j] - 1) : kb;
        return !eos && rem[j] != 0 && (int)steps[j].size() < rmax[j] && (int)toks[j].size() + kb + 1 <= 64;
    };
    std::vector<char> bad(nr, 0);
    std::vector<int> rows(nr, kb + 1), lkm(nr, 0);
    const int lkctx = options().pipeline_lookup_context;
    if (stage_lookup && kb > 0 && e->W[0]->batch_lookup()) {
        for (int s : run) {
            Slot& q = e->sl[s];
            const int want = (int)q.hist.size() + 1;
            if (q.batch_history == want) continue;
            std::vector<int> h = q.hist;
            h.push_back(q.pending);
            if (lkctx > 0 && (int)h.size() > lkctx) h.erase(h.begin(), h.end() - lkctx);
            e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
            e->run("ppb_step");
            q.batch_history = want;
            q.blk = 0;
            g_lookup_counts.uploads++;
            g_lookup_counts.bytes_uploaded += (unsigned long long)h.size() * sizeof(int) * (unsigned long long)e->ng;
        }
        for (int j = 0; j < nr; j++) rows[j] = brows(e, e->sl[run[j]], kb, lims[j], nr);
        draft_rows_fit(rows, lims, kb);
    }
    e->pipeline_engine->srv_decode(run, bases, lims, kb, R, cont, nullptr, &bad, stage_lookup ? &rows : nullptr, stage_lookup ? &lkm : nullptr);
    for (int j = 0; j < nr; j++)  // non-finite rows: only their slots fail
        if (bad[j]) e->fault(run[j], "batch step (pipeline)", (int)e->sl[run[j]].hist.size());
    if (stage_lookup) log_lookup_counts(e);
    for (int j = 0; j < nr; j++) {
        Slot& q = e->sl[run[j]];
        const int i = idx[j];
        if (q.fault) { cnt[i] = 0; continue; }
        const bool lkrows = stage_lookup && kb > 0 && lkm[j] > kb;
        size_t at = 0;
        for (int m : steps[j]) {
            q.undo_at = (int)q.hist.size();
            q.undo_rows = m;
            q.hist.push_back(q.pending);
            for (int t = 0; t + 1 < m; t++) q.hist.push_back(toks[j][at + t]);
            q.pending = toks[j][at + m - 1];
            q.count_drafts(lkrows, lims[j], m);
            if (lkrows) {
                q.blk_last = lims[j];
                q.blk_full = m - 1 >= lims[j];
            }
            at += m;
        }
        q.synced = false;
        q.lookup_old = true; q.ck = -1;
        q.batch_history = (stage_lookup && kb > 0 && e->W[0]->batch_lookup() && q.batch_history >= 0) ? q.batch_history + (int)toks[j].size() : -1;
        q.blk = stage_lookup ? lkm[j] : 0;
        q.remain = rem[j];
        if (stage_lookup) {
            g_lookup_counts.steps++;
            g_lookup_counts.rows += (unsigned long long)rows[j];
            g_lookup_counts.match_sum += (unsigned long long)lkm[j];
            if ((unsigned long long)lkm[j] > g_lookup_counts.match_max) g_lookup_counts.match_max = (unsigned long long)lkm[j];
            if (lkrows) {
                g_lookup_counts.lookup_steps++;
                g_lookup_counts.drafts_offered += (unsigned long long)(rows[j] - 1);
                {
                    const unsigned long long off = (unsigned long long)(rows[j] - 1);
                    const unsigned long long em  = (unsigned long long)(toks[j].size() - 1);
                    g_lookup_counts.drafts_accepted += em < off ? em : off;
                }
            }
        }
        for (size_t t = 0; t < toks[j].size(); t++) out[i * 64 + t] = toks[j][t];
        cnt[i] = (int)toks[j].size();
    }
}
void fc_set_concurrent(void*, int) {}
void fc_resume(void* p, int slot) {
    FE* e = (FE*)p;
    if (e->cs != slot) e->bind(slot);
}
// One step with drafts for n slots together: cnt[i] tokens of slots[i] at out[i * 64]. SPEEDY_FC_PROF_STEPS=a,b: a
// profiler records from batched step a to step b; steps launched ahead count too.
static void profiler_step() {
    static long long bstep = 0, pa = -1, pb = -1;
    static bool init = false;
    if (!init) { init = true; if (const char* v = options().profile_steps) sscanf(v, "%lld,%lld", &pa, &pb); }
    if (bstep == pa || bstep == pb) {
        if (bstep == pa) cudaProfilerStart(); else cudaProfilerStop();
    }
    bstep++;
}
// Takes the tokens of a finished step (nr segments) into the histories and the caller's arrays. A forced segment never
// goes past its forced tokens or the reply's limit.
static void fcap(FE*, const Slot& q, int& lim) {
    if (q.fz.empty()) return;
    lim = std::max(0, std::min(lim, (int)q.fz.size() - q.fi - 1));
    if (q.remain > 0) lim = std::min(lim, q.remain - 1);
}
// The forced output of every row (-1: none). Rows past a segment's limit repeat its last forced token: a valid id that
// is never given out. Returns false when nothing is forced.
static bool bfo(FE* e, const int* sl, int n, const int* rows, const int* lims, std::vector<int>& fo) {
    fo.clear();
    bool any = false;
    for (int j = 0; j < n; j++) {
        const Slot& q = e->sl[sl[j]];
        for (int i = 0; i < rows[j]; i++) fo.push_back(q.fz.empty() ? -1 : q.fz[q.fi + std::min(i, lims[j])]);
        any |= !q.fz.empty();
    }
    return any;
}
// a step's tokens of a forced slot: they must be its next forced tokens; the sequence ends when all came
static void forced_taken(FE* e, Slot& q, int slot, const int* t, int n) {
    if (q.fz.empty()) return;
    for (int i = 0; i < n; i++) {
        if (q.fi < (int)q.fz.size() && t[i] == q.fz[q.fi]) { q.fi++; continue; }
        fprintf(stderr, "[fastcore] BUG: forced tokens of slot %d: token %d where %d was forced (%d of %zu); forcing ends\n", slot,
                t[i], q.fi < (int)q.fz.size() ? q.fz[q.fi] : -1, q.fi, q.fz.size());
        q.fz.clear(), q.fi = 0;
        return;
    }
    if (q.fi >= (int)q.fz.size()) q.fz.clear(), q.fi = 0;
    (void)e;
}
// Returns true when a slot's cut token ended its tokens (then no step is launched ahead).
// SPEEDY_FC_ROWLOG writes a record per emitted row to SPEEDY_FC_ROWLOG_FILE (binary, little endian): int32 {step, slot,
// rows read before, row in segment, rows of segment, segments, rows, first row, input, output, ahead, sums}, uint64 hash
// of all tokens up to the input, 5 x {int32 id, float logit}, then `sums` floats per card.
static bool g_row_helper = false;
static std::vector<std::vector<float>> g_row_cand, g_row_tr;
static int g_row_step = 0;
static void row_log_read(FE* e, int nr) {  // the step's values, before anything else touches the cards
    const int M = e->W[0]->batch_row0(nr);
    auto& cand = g_row_cand;
    auto& tr = g_row_tr;
    cand.resize(e->ng), tr.resize(e->ng);
    g_row_step++;
    e->job = [&](int r) { e->W[r]->row_read(M, cand[r], tr[r]); };
    e->run("row log");
}
static void row_log_seg(FE* e, const int* grun, int j, int nr, const std::vector<int>& o, int m) {
    static FILE* f = [] { const char* p = getenv("SPEEDY_FC_ROWLOG_FILE"); return p && *p ? fopen(p, "wb") : nullptr; }();
    if (!f) return;
    const int M = e->W[0]->batch_row0(nr), step = g_row_step;
    const auto& cand = g_row_cand;
    const auto& tr = g_row_tr;
    const int lv = CardCore::rowlog() >= 2 ? CardCore::RT_SITES * 2 : 0;
    {
        const Slot& q = e->sl[grun[j]];
        const int r0 = e->W[0]->batch_row0(j), b = (int)q.hist.size() - m;  // (hist ends with this step's inputs)
        unsigned long long h = 1469598103934665603ull;
        for (int i = 0; i < b; i++) h = (h ^ (unsigned)q.hist[i]) * 1099511628211ull;
        for (int t = 0; t < m; t++) {
            h = (h ^ (unsigned)q.hist[b + t]) * 1099511628211ull;
            std::vector<std::pair<float, int>> v;
            for (int g = 0; g < e->ng; g++)
                for (int i = 0; i < 8; i++) {
                    const float* p = &cand[0][(((size_t)g * M + r0 + t) * kTopK + i) * 2];
                    int id;
                    memcpy(&id, p + 1, 4);
                    v.push_back({p[0], id});
                }
            std::partial_sort(v.begin(), v.begin() + 5, v.end(), [](auto& x, auto& y) { return x.first > y.first; });
            const int hd[12] = {step, grun[j], b + t, t, e->W[0]->batch_row0(j + 1) - r0, nr, M, r0, q.hist[b + t], o[(size_t)j * 64 + t], g_row_helper, lv};
            fwrite(hd, 4, 12, f);
            fwrite(&h, 8, 1, f);
            for (int i = 0; i < 5; i++) { fwrite(&v[i].second, 4, 1, f); fwrite(&v[i].first, 4, 1, f); }
            for (int r = 0; lv && r < e->ng; r++)
                for (int s = 0; s < CardCore::RT_SITES; s++) fwrite(&tr[r][((size_t)s * MAXM + r0 + t) * 2], 4, 2, f);
        }
    }
}
static bool bapply(FE* e, const int* grun, const int* glim, const int* gidx, int nr, const std::vector<int>& o,
                   const std::vector<int>& c, int* out, int* cnt) {
    if (const unsigned bad = e->take_nf()) {  // rows with non-finite values: their sequences fail, the others go on
        for (int j = 0; j < nr; j++) {
            const int r0 = e->W[0]->batch_row0(j);
            const unsigned rows = (glim[j] + 1 >= 32 ? ~0u : ((1u << (glim[j] + 1)) - 1)) << r0;
            if (r0 < 32 && (bad & rows)) e->fault(grun[j], "batch step", (int)e->sl[grun[j]].hist.size());
        }
    }
    const int kb = e->W[0]->batch_rps() - 1;
    bool cut = false;
    if (CardCore::rowlog()) row_log_read(e, nr);
    for (int j = 0; j < nr; j++) {
        Slot& q = e->sl[grun[j]];
        const int i = gidx[j], m = c[j];
        if (q.fault) { cnt[i] = 0; continue; }
        const bool forced = !q.fz.empty();
        q.undo_at = (int)q.hist.size();
        q.undo_rows = m;
        q.hist.push_back(q.pending);
        for (int t = 0; t + 1 < m; t++) q.hist.push_back(o[(size_t)j * 64 + t]);
        if (CardCore::rowlog()) row_log_seg(e, grun, j, nr, o, m);
        q.pending = o[(size_t)j * 64 + m - 1];
        q.synced = false;
        q.lookup_old = true; q.ck = -1;
        // the cards add the emitted tokens to their own history only when drafts are on; without drafts the next step
        // that has some uploads it again
        q.batch_history = (kb > 0 && e->W[0]->batch_lookup() && q.batch_history >= 0) ? q.batch_history + m : -1;
        if (q.remain >= 0) q.remain = std::max(0, q.remain - m);
        for (int t = 0; t < m; t++) out[i * 64 + t] = o[(size_t)j * 64 + t];
        cnt[i] = m;
        // a segment with more rows than k + 1 verified long lookup drafts (counted as lookup)
        const bool lkrows = q.fz.empty() && e->W[0]->batch_row0(j + 1) - e->W[0]->batch_row0(j) > kb + 1;
        forced_taken(e, q, grun[j], out + i * 64, m);
        q.blk = e->W[0]->batch_lk(j);
        q.blk_last = lkrows ? glim[j] : 0;
        q.blk_full = lkrows && m - 1 >= glim[j];
        if (!forced && q.cut >= 0) cut |= cut_after_token(e, grun[j], out + i * 64, cnt[i]);
        q.count_drafts(lkrows, glim[j], cnt[i]);  // (after the cut, the undone rows are not counted)
        q.logprobs_step = q.logprobs_batched && !q.con;  // (its rows: CardCore::lp_top)
        // the next step's drafts (this step's copy of the speculative row; not after a cut undid rows)
        if (q.drafts_wanted && cnt[i] == m && e->W[0]->fin_rows()) {
            const int* row = e->W[0]->fin_row(grun[j]);
            q.dr.assign(row + 1, row + MAXM);  // (as the single path: MAXM - 1 drafts)
            q.drafts_at = (int)q.hist.size(), q.drafts_after = q.pending;
            // the next segment verifies up to its long lookup drafts (brows: q.blk, never more), else kb
            q.drafts_n = std::min(MAXM - 1, std::max({e->k, kb, q.blk}));
        }
        if (q.con) {  // a constrained segment: the model's next drafts for the caller's plan (spec_io[0..])
            int* io = e->sio(grun[j]);
            // a cut that undid rows: the device's drafts follow the dropped tokens (fc_trim reset the state)
            io[0] = kb > 0 && cnt[i] == m ? e->W[0]->next_drafts(grun[j], std::min(kb, 15), io + 1) : 0;
            io[16] = 0;  // (the caller plans the next step's drafts)
        }
    }
    return cut;
}
// rows of a slot's next segment: 1 + kb, or 1 + its long lookup drafts (SPEEDY_FC_BLK_HI > 0) while the cards' history
// is current; lim: how many may be accepted
static void fcap(FE* e, const Slot& q, int& lim);
static int brows(FE* e, const Slot& q, int kb, int& lim, int nrun) {
    lim = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
    if (!q.fz.empty()) {  // a forced segment: as many forced tokens as a constrained step verifies (k + 1, at most 8)
        // (always 7 rows: measured slower for several conversations, probably because of the extra batch shapes; +0.6 %
        // at best)
        const int full = std::max(kb, std::min(e->k, 7));
        lim = full;
        fcap(e, q, lim);
        // the last piece keeps its full row count, rows past lim repeat the last forced token: no new batch shape to
        // record. Fewer rows only where the context ends
        return 1 + std::max(lim, std::min(full, e->ctx - (int)q.hist.size() - 2));
    }
    if (e->W[0]->blk_hi() <= 0 || q.blk <= kb || q.nolk || q.batch_history != (int)q.hist.size() + 1) return kb + 1;
    // SPEEDY_FC_BLK_L0 > 0: a run of long lookup drafts starts with that many and doubles while all are accepted. A copy
    // that breaks off early then costs few rows, and each row pulls experts for the whole batch
    const int l0 = options().batch_lookup_first;
    int L = q.blk;
    if (e->pipeline_engine) {
        const int cap = lkb::cap(MAXM, nrun, kb);
        if (L > cap) L = cap;
    }
    if (l0 > 0) L = std::min(L, q.blk_full ? std::max(l0, 2 * q.blk_last) : l0);
    if (q.remain > 0) L = std::min(L, q.remain - 1);
    L = std::min(L, e->ctx - (int)q.hist.size() - 2);  // (near the context end: fewer drafts, never an early end)
    // draft counts in steps of 4: fewer batch shapes to record; the next step takes the rest of the copy
    const int lq = std::max(1, options().batch_lookup_step);  // (1: any count)
    L = L / lq * lq;
    if (L <= kb) return kb + 1;
    lim = L;
    return 1 + std::max(kb, L);
}
// the rows of all segments within MAXM: the longest lookup segments shrink first (down to kb + 1)
static void draft_rows_fit(std::vector<int>& rows, std::vector<int>& lims, int kb) { lkb::fit(rows, lims, kb, MAXM); }
// Starts the next step of all listed slots at once, so that the cards work while the caller handles these tokens. Not
// after an end token, at a reply's limit, where a stop string may begin, while a prompt is being processed, without room
// for more rows, or after a fault. The next fc_step_batch with the same list takes the step; anything else drops it.
// SPEEDY_FC_BLOOKAHEAD=0: off.
static void bahead(FE* e, const int* slots, int n, int kb, const int* out, const int* cnt) {
    const bool on = options().launch_ahead_batch != 0;
    // (the per-slot stop-string flag only: the engine-wide hold_steps belongs to the single-sequence path)
    if (!on || !e->lookahead || e->pipeline_engine || kb <= 0 || !steps_beside_prompt(e) || n > MAXM / (kb + 1)) return;
    // every decoding slot is in this list: another slot's single step would drop the launched batch each round
    for (size_t s = 0; s < e->sl.size(); s++) {
        const Slot& q = e->sl[s];
        if (q.active && q.pending >= 0 && !q.paused && !e->prefilling((int)s) && std::find(slots, slots + n, (int)s) == slots + n) return;
    }
    std::vector<int> lims(n), rows(n);
    for (int i = 0; i < n; i++) {
        const Slot& q = e->sl.at(slots[i]);
        if (cnt[i] <= 0 || q.fault || q.con || q.paused || q.stop_risk || q.pending < 0 || q.remain == 0) return;
        if (q.drafts_wanted && !stop_ahead()) return;  // (SPEEDY_FC_STOP_AHEAD=0: as before the branch)
        // stop strings: the launched step must check the drafts that fc_drafts returns, not forced tokens
        if (q.drafts_wanted && (q.drafts_at != (int)q.hist.size() || q.drafts_after != q.pending || !q.fz.empty())) return;
        for (int t = 0; t < cnt[i]; t++) if (out[i * 64 + t] == EOS || out[i * 64 + t] == EOS + 2) return;
        if (e->W[0]->batch_lookup() && q.batch_history != (int)q.hist.size() + 1) return;
        rows[i] = brows(e, q, kb, lims[i], n);
        if (rows[i] > kb + 1 && !e->fits_now(slots[i], (int)q.hist.size() + rows[i] + 1)) {  // (k + 1 rows instead)
            rows[i] = kb + 1;
            lims[i] = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
            fcap(e, q, lims[i]);
        }
    }
    draft_rows_fit(rows, lims, kb);
    // a slot with stop strings: its next drafts come to the host with the step, all of them, so fc_drafts can return
    // what the next step may check (drafts_n)
    bool bw = false;
    for (int i = 0; i < n; i++) bw |= e->sl[slots[i]].drafts_wanted;
    std::vector<int> fo;
    const bool forced = bfo(e, slots, n, rows.data(), lims.data(), fo);
    e->reclaim_idle();  // (as the next call would, before its launch)
    const std::vector<int> all(slots, slots + n);
    for (int i = 0; i < n; i++) {
        const Slot& q = e->sl[slots[i]];
        const int hn = q.hist.size();
        if (hn + rows[i] + 1 > e->ctx || !e->give_region(slots[i], hn + rows[i] + 1, all)) return;
    }
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    e->job = [&](int r) {
        if (bw) e->W[r]->set_bwatch(true);
        e->W[r]->batch_launch_ahead(slots, bases.data(), lims.data(), n, kb, rows.data(), forced ? fo.data() : nullptr);
    };
    e->run("fc_step_batch");
    e->bin = true;
    e->ahead_drafts = kb;
    e->ahead_slots = all;
    e->ahead_limits = lims;
    e->ahead_rows_n = rows;
}

void fc_step_batch(void* p, const int* slots, int n, int* out, int* cnt) {
    FE* e = (FE*)p;
    CpHostHold cp_hold(e, -1, "a batched step");
    e->pp_idle_polls = 0;
    bool take = e->bin && !e->pipeline_engine && n == (int)e->ahead_slots.size() && std::equal(slots, slots + n, e->ahead_slots.begin());
    for (int i = 0; take && i < n; i++) {  // (a slot constrained, paused or faulted since the launch: dropped)
        const Slot& q = e->sl.at(slots[i]);
        // a stop risk that came up since the launch concerns this very step: it is taken, and it can still be undone
        // because nothing follows it. A limit lowered since then has dropped it already
        take = !q.con && !q.paused && !q.fault && (stop_ahead() || (!q.stop_risk && !q.drafts_wanted));
    }
    if (take) {
        profiler_step();
        // the step launched ahead for this slot list: its tokens, then maybe the next one ahead
        e->bin = false;
        const int nr = n, kb = e->ahead_drafts;
        const std::vector<int> lims = e->ahead_limits;
        std::vector<int> o((size_t)nr * 64), c(nr), idx(nr);
        for (int i = 0; i < nr; i++) idx[i] = i;
        e->job = [&](int r) {
            std::vector<int> oo((size_t)nr * 64), cc(nr);
            e->W[r]->batch_finish(oo.data(), cc.data());
            if (r == 0) { o = oo; c = cc; }
        };
        e->run("fc_step_batch");
        g_row_helper = true;
        const bool cut = bapply(e, slots, lims.data(), idx.data(), nr, o, c, out, cnt);
        g_row_helper = false;
        if (!cut) bahead(e, slots, n, kb, out, cnt);
        return;
    }
    if (!e->pipeline_engine) e->drain();  // (mode B: the persistent pipeline goes on; whatever needs the stages settles it)
    CHECK(n >= 1 && n <= MAXM, "flash step_batch: %d slots", n);
    {  // a slot listed twice: it steps once (its tokens at its first entry, the repeats get none) instead of reaching
       // batch_launch's one-segment-per-slot CHECK (refuse at the API, keep the CHECK as a backstop)
        bool dup = false;
        for (int i = 0; i < n && !dup; i++)
            for (int j = i + 1; j < n; j++) if (slots[i] == slots[j]) { dup = true; break; }
        if (dup) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true)) fprintf(stderr, "[fastcore] step_batch: a slot listed twice: it steps once\n");
            std::vector<int> u, at;
            for (int i = 0; i < n; i++) {
                cnt[i] = 0;
                if (std::find(u.begin(), u.end(), slots[i]) == u.end()) { u.push_back(slots[i]); at.push_back(i); }
            }
            std::vector<int> o(u.size() * 64), c(u.size());
            fc_step_batch(p, u.data(), (int)u.size(), o.data(), c.data());
            for (size_t k = 0; k < u.size(); k++) {
                cnt[at[k]] = c[k];
                std::copy(o.begin() + k * 64, o.begin() + k * 64 + std::min(64, std::max(0, c[k])), out + (size_t)at[k] * 64);
            }
            return;
        }
    }
    // Drafts per sequence, as for one sequence, but at most MAXM rows in all (SPEEDY_FC_BATCH_K caps them). More than
    // MAXM / 2 sequences are split into several launches, else there would be no row left for a draft.
    const int kcap = options().batch_drafts;
    const int ngrp = e->k > 0 && !e->pipeline_engine && n > MAXM / 2 ? (n + MAXM / 2 - 1) / (MAXM / 2) : 1;
    const int gmax = (n + ngrp - 1) / ngrp;
    // Qwen4-35B on one card: one draft per sequence from 4 sequences on (measured: 4 at once +3.2 %, 8 at once +1.6 %;
    // with 2 two drafts are better), because the experts' bytes grow with the rows. SPEEDY_FC_BATCH_K1_N=0: off
    const int k1n = options().batch_one_draft_from;
    const int kc1 = k1n > 0 && n >= k1n ? 1 : kcap;
    const int kb = e->k > 0 ? std::max(0, std::min({e->k, MAXM / gmax - 1, kc1})) : 0;
    std::vector<int> run, lims, idx;
    // Slots under token masks join the batch: their segment checks the caller's drafts (spec_io[16..]) with a mask per
    // row. They are never launched ahead, so only this step reads the caller's buffers. They still run alone in pipeline
    // mode, without drafts, with log-probabilities, and with SPEEDY_FC_CON_BATCH=0.
    const bool conb_on = options().batch_constrained != 0;
    auto conb = [&](const Slot& q) { return q.con && conb_on && !e->pipeline_engine && kb > 0 && !q.lp && q.fz.empty(); };
    auto conlim = [&](int s) {
        const Slot& q = e->sl[s];
        int l = std::max(0, std::min({e->sio(s)[16], kb, (int)CardCore::MASK_ROWS - 1}));
        if (q.remain > 0) l = std::min(l, q.remain - 1);
        return l;
    };
    for (int i = 0; i < n; i++)  // grammar-constrained slots step alone (their masks / drafts are per step)
        if (e->sl.at(slots[i]).con && e->sl[slots[i]].pending >= 0 && !conb(e->sl[slots[i]])) {
            if (e->sl[slots[i]].paused) { cnt[i] = 0; continue; }  // waits like any paused slot (resume_waiting below)
            if (e->cs != slots[i]) e->bind(slots[i]);
            Slot& qc = e->sl[slots[i]];
            if (e->pipeline_engine && !qc.pipeline_out.empty()) {  // (steps filed at a settle before it was constrained: those first)
                cnt[i] = std::min<int>(64, qc.pipeline_out.size());
                std::copy(qc.pipeline_out.begin(), qc.pipeline_out.begin() + cnt[i], out + i * 64);
                qc.pipeline_out.erase(qc.pipeline_out.begin(), qc.pipeline_out.begin() + cnt[i]);
                continue;
            }
            cnt[i] = e->pipeline_engine ? ppb_con_step(e, slots[i], out + i * 64) : fc_spec_step(p, out + i * 64);
            if (cnt[i] == 0 && !e->sl[slots[i]].fault) {
                // no tokens now: it was paused for room, or prompts hold the room. It waits; an end token here would cut
                // the reply off. Only a sequence that does not fit even alone ends.
                const Slot& qc2 = e->sl[slots[i]];
                const int need = (int)qc2.hist.size() + e->k + 2;
                if (qc2.paused || (!e->pfs.empty() && need <= e->ctx && need <= e->np * e->period)) continue;
                out[i * 64] = EOS;
                cnt[i] = 1;
            }
        }
    e->resume_waiting(slots, n);
    e->reclaim_idle();  // idle conversations out of VRAM for the expert cache (KV in VRAM, archive on)
    e->pre_archive();  // the next reuse's archive write in idle time
    for (int i = 0; i < n; i++) {
        Slot& q = e->sl.at(slots[i]);
        if (q.con && !conb(q)) continue;
        cnt[i] = 0;
        if (q.pending >= 0 && e->never_fits(q)) {
            out[i * 64] = EOS;
            cnt[i] = 1;
            continue;
        }
        if (q.pending < 0 || q.paused) continue;
        const int hn = q.hist.size();
        // rows for long lookup drafts only where the region has them already: nothing grows, moves or leaves for drafts
        int lim0;
        const int r0 = brows(e, q, kb, lim0, n);
        if (r0 > kb + 1 && !e->fits_now(slots[i], hn + r0 + 1)) q.blk = 0;
        const int need = hn + (q.blk || !q.fz.empty() ? r0 : kb + 1) + 1;
        if (need > e->ctx || !e->room_or_pause(slots[i], need, std::vector<int>(slots, slots + n))) {
            if (q.paused) continue;  // paused for a sequence worth more: no tokens until it resumes
            // the room is held by prompts being prefilled (never paused): wait for them (no tokens yet)
            if (!e->pfs.empty() && hn + kb + 2 <= e->ctx && hn + kb + 2 <= e->np * e->period) continue;  // fits the pool alone (give_region caps the reserve)
            out[i * 64] = EOS;  // no room even alone (longer than the pool / the context): the sequence ends
            cnt[i] = 1;
            continue;
        }
    }
    std::vector<int> rows;
    for (int i = 0; i < n; i++) {  // (a later slot may have paused an earlier one)
        Slot& q = e->sl.at(slots[i]);
        if ((q.con && !conb(q)) || q.pending < 0 || q.paused || cnt[i]) continue;
        run.push_back(slots[i]);
        int lim;
        rows.push_back(brows(e, q, kb, lim, n));
        lims.push_back(lim);
        idx.push_back(i);
    }
    if (run.empty()) return;
    // uneven rows only in one launch (several groups: every segment k + 1 rows, as before)
    if ((int)run.size() > std::max(1, MAXM / (kb + 1)) || e->pipeline_engine)
        for (size_t j = 0; j < run.size(); j++) {
            rows[j] = kb + 1;
            const Slot& q = e->sl[run[j]];
            lims[j] = q.remain > 0 ? std::min(kb, q.remain - 1) : kb;
            fcap(e, q, lims[j]);
        }
    else draft_rows_fit(rows, lims, kb);
    for (size_t j = 0; j < run.size(); j++)  // a constrained segment: k + 1 rows, its planned drafts
        if (e->sl[run[j]].con) { rows[j] = kb + 1; lims[j] = conlim(run[j]); }
    if (kb > 0 && e->W[0]->batch_lookup())  // batched lookup: the histories of slots whose tokens changed outside batched steps (F3: not at k = 0)
        for (int s : run) {
            Slot& q = e->sl[s];
            const int want = (int)q.hist.size() + 1;
            if (q.batch_history == want) continue;
            std::vector<int> h = q.hist;
            h.push_back(q.pending);
            e->job = [&](int r) { e->W[r]->set_bhist(s, h.data(), (int)h.size()); };
            e->run("fc_step_batch");
            q.batch_history = want;
            q.blk = 0;
        }
    // Without drafts the single step runs from the host, and nothing keeps the cards' copy of a slot's next row (token,
    // position, rows to commit, n-gram pair) up to date. A batched step without drafts therefore starts from the host's
    // values.
    if (!e->pipeline_engine && kb == 0 && e->k == 0) {  // (SPEEDY_FC_BATCH_K=0 with MTP on: the spec single path keeps the rows current)
        // one upload + one scatter kernel per card for all slots (no sync per slot)
        std::vector<int> rr;
        for (int s : run) {
            const Slot& q = e->sl[s];
            const int hn = (int)q.hist.size();
            rr.insert(rr.end(), {s, q.pending, hn, hn >= 1 ? q.hist[hn - 1] : EOS, hn >= 2 ? q.hist[hn - 2] : EOS});
        }
        e->job = [&](int r) { e->W[r]->slots_spec_reset_k0(rr.data(), (int)run.size()); };
        e->run("fc_step_batch");
    }
    if (e->pipeline_engine) {
        // tokens that the pipeline made before something else needed the stages go out first, whatever path makes the
        // steps now
        std::vector<int> run2, lims2, idx2;
        for (size_t j = 0; j < run.size(); j++) {
            Slot& q = e->sl[run[j]];
            if (q.pipeline_out.empty()) { run2.push_back(run[j]); lims2.push_back(lims[j]); idx2.push_back(idx[j]); continue; }
            const int i = idx[j];
            cnt[i] = std::min<int>(64, q.pipeline_out.size());
            std::copy(q.pipeline_out.begin(), q.pipeline_out.begin() + cnt[i], out + i * 64);
            q.pipeline_out.erase(q.pipeline_out.begin(), q.pipeline_out.begin() + cnt[i]);
        }
        if (!run2.empty()) ppb_step(e, run2, lims2, idx2, kb, slots, n, out, cnt);
        return;
    }
    std::vector<int> bases(e->sl.size());
    for (size_t s = 0; s < e->sl.size(); s++) bases[s] = e->sl[s].base;
    profiler_step();
    // one launch of at most MAXM / (kb + 1) sequences (more run as groups of near-equal size, in order)
    const int per = std::max(1, MAXM / (kb + 1));
    const int nall = run.size(), ng2 = (nall + per - 1) / per;
    bool cut = false;  // a slot's tokens ended at its cut token: nothing launched ahead
    for (int g = 0, j0 = 0; g < ng2; g++) {
        const int nr = (nall - j0 + (ng2 - g) - 1) / (ng2 - g);
        const int* grun = run.data() + j0;
        const int* glim = lims.data() + j0;
        std::vector<int> o((size_t)nr * 64), c(nr);
        std::vector<int> fo;
        const bool forced = bfo(e, grun, nr, rows.data() + j0, glim, fo);
        std::vector<CardCore::BCon> bc;  // its constrained segments
        for (int j = 0, r0 = 0; j < nr; r0 += rows[j0 + j], j++)
            if (e->sl[grun[j]].con) bc.push_back({grun[j], r0, glim[j] + 1, glim[j], e->mh(grun[j]), e->sio(grun[j]) + 17});
        bool bw = false;  // a slot with stop strings: its next drafts to the host with the step
        for (int j = 0; j < nr && stop_ahead(); j++) bw |= e->sl[grun[j]].drafts_wanted;
        e->job = [&](int r) {
            std::vector<int> oo((size_t)nr * 64), cc(nr);
            if (!bc.empty()) e->W[r]->set_bcon(bc.data(), (int)bc.size());
            if (bw) e->W[r]->set_bwatch(true);
            e->W[r]->batch_launch(grun, bases.data(), glim, nr, kb, rows.data() + j0, forced ? fo.data() : nullptr);
            e->W[r]->batch_finish(oo.data(), cc.data());
            if (r == 0) { o = oo; c = cc; }
        };
        e->run("fc_step_batch");
        cut |= bapply(e, grun, glim, idx.data() + j0, nr, o, c, out, cnt);
        j0 += nr;
    }
    if (ng2 == 1 && nall == n && !cut) bahead(e, slots, n, kb, out, cnt);  // (every listed slot stepped in this one launch)
}
