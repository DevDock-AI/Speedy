// Which tokens a reply may take: masks, forced and banned tokens, cuts, log-probabilities, stop strings. A part of the
// session: included once, by session_tmp.cpp.

// ---- grammar tier: structured output. fc_mask_buffer(slot): pinned [8][(vocab + 31) / 32] uint32 (bit t = token t allowed;
// row j: after the next token and drafts 1..j; row 0 also for the end of the prompt). fc_spec_io(slot): int[32], [0] the
// number of drafts and [1..] the drafts, written by every step; [16] how many the next step checks and [17..] which,
// written by the caller before it. fc_constrain(slot, 1) after a start turns it on, a new start or a release ends it.
// Such a slot is never launched ahead; it joins the batch with its mask rows, but runs alone in pipeline mode, with
// log-probabilities or with SPEEDY_FC_CON_BATCH=0.
unsigned* fc_mask_buffer(void* p, int slot) { FE* e = (FE*)p; e->sl.at(slot); return e->mh(slot); }
int* fc_spec_io(void* p, int slot) { FE* e = (FE*)p; e->sl.at(slot); return e->sio(slot); }
void fc_constrain(void* p, int slot, int on) {
    FE* e = (FE*)p;
    // pipeline mode: the slot steps alone through the stages; the last one applies the masks, and every stage has the
    // planned drafts in its row (ppb_con_step)
    if (slot == e->cs || e->pipeline_engine || e->bin) e->drain();  // nothing of this slot may be queued ahead (batched too)
    Slot& q = e->sl.at(slot);
    q.con = on != 0;
    if (q.con) {
        int* io = fc_spec_io(p, slot);
        io[0] = io[16] = 0;
        fc_mask_buffer(p, slot);
    }
    const unsigned* mh = q.con && slot == e->cs ? e->mh(slot) : nullptr;
    e->job = [&](int r) {
        e->W[r]->set_constrained(slot, on != 0);
        if (mh) e->W[r]->upload_mask(mh, 1);
    };
    e->run("fc_constrain");
}
// ---- fc_force(slot, ids, n): the next n tokens of the slot are ids, whatever the model says (the
// thinking limit's closing tokens). In a batch they are drafts that are all accepted, so the slot stays in it and is
// launched ahead as usual; alone it is a step with masks of one token. Ends by itself after the last token; n = 0 drops
// the rest. Returns 0 when refused (pipeline mode, no drafts, a slot under masks, SPEEDY_FC_FORCE_BATCH=0): the caller
// then uses masks.
int fc_force(void* p, int slot, const int* ids, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    Slot& q = e->sl[slot];
    const bool queued = (slot == e->cs && e->inflight) ||
                        (e->bin && std::find(e->ahead_slots.begin(), e->ahead_slots.end(), slot) != e->ahead_slots.end());
    if (n <= 0) {
        if (!q.fz.empty() && queued) e->drain();  // (a step launched ahead holds forced rows of it)
        q.fz.clear(), q.fi = 0;
        return 1;
    }
    const bool on = options().batch_forced_tokens != 0;
    if (!on || e->pipeline_engine || e->k <= 0 || q.con || !q.active || q.pending < 0 || q.fault) return 0;
    for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= VOCAB) return 0;
    if (queued) {  // a step of this slot launched ahead decoded past the point the sequence starts at: dropped
        e->n_force_drop++;
        e->drain();
    }
    q.fz.assign(ids, ids + n);
    q.fi = 0;
    e->n_force++;
    // (a close at a limit drops nothing: the limit is known, so no step runs past it. A close because the model repeats
    // itself comes without notice and can drop a step that was launched ahead: one step lost, the text is right; the
    // line below only reports it)
    if ((e->log && (e->n_force <= 2 || e->n_force % 50 == 0)) || (queued && e->n_force_drop <= 20))
        fprintf(stderr, "[fastcore] forced tokens: %lld sequences (%d tokens, slot %d), %lld dropped a step launched ahead\n",
                e->n_force, n, slot, e->n_force_drop);
    return 1;
}
// ---- banned tokens: ids[0, n) are never chosen in the slot's reply, on all
// paths of decoding. Batches and drafts stay. n = 0, the next start and a release clear it.
void fc_ban_tokens(void* p, int slot, const int* ids, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return;
    Slot& q = e->sl[slot];
    if (n <= 0 && !q.ban) return;
    if (n > speedy::fastcore::CardCore::BAN_W - 1) {  // (never a silent partial ban)
        fprintf(stderr, "[fastcore] fc_ban_tokens: %d ids, at most %d: refused\n", n, speedy::fastcore::CardCore::BAN_W - 1);
        return;
    }
    e->drain();  // nothing queued ahead under the old setting (the first ban also drops the cached graphs)
    q.ban = n > 0;
    e->each([&](CardCore* w) { w->set_ban(slot, ids, n); }, "fc_ban_tokens");
}
// ---- fc_cut_after(slot, tok): a step of the slot that gives tok ends there (a tool call must follow the thinking):
// rows checked past it are undone as by fc_trim, so the state fits the shorter reply, and no step is launched ahead
// after it. Forced tokens are never cut. tok < 0: off; a start and a release clear it. Returns 0 when refused (pipeline
// mode, no drafts): the caller keeps the masks.
int fc_cut_after(void* p, int slot, int tok) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    Slot& q = e->sl[slot];
    if (tok < 0) { q.cut = -1; return 1; }
    const bool on = options().cut_verified_rows != 0;
    if (!on || e->pipeline_engine || e->k <= 0 || tok >= VOCAB || !q.active) return 0;
    // (a step launched ahead was launched without the cut: dropped, the next step decodes with it)
    if ((slot == e->cs && e->inflight) ||
        (e->bin && std::find(e->ahead_slots.begin(), e->ahead_slots.end(), slot) != e->ahead_slots.end())) e->drain();
    q.cut = tok;
    return 1;
}
// The step just gave cnt tokens (out). Tokens after the cut token are undone and leave out. Returns true when the cut
// token came at all: then nothing is launched ahead, because the caller changes the decoding next. Not called for forced
// steps.
static bool cut_after_token(FE* e, int slot, const int* out, int& cnt) {
    Slot& q = e->sl[slot];
    if (q.cut < 0 || cnt <= 0 || q.fault) return false;
    int i = 0;
    while (i < cnt && out[i] != q.cut) i++;
    if (i >= cnt) return false;
    if (i + 1 < cnt) {
        const int drop = cnt - (i + 1);
        // the cut token's position (out[t] sits at undo_at + 1 + t, hist.size() = undo_at + cnt): it becomes the pending token
        const int pos = (int)q.hist.size() - drop;
        if (fc_trim(e, slot, pos)) {
            if (q.remain >= 0) q.remain += drop;
            cnt = i + 1;
            const bool clog = options().log_cuts != 0;  // (checks: which cuts undid rows)
            if (clog) fprintf(stderr, "[fastcore] cut after token %d of slot %d: %d verified rows undone\n", q.cut, slot, drop);
        } else {
            static std::atomic<int> said{0};
            if (said++ < 5) fprintf(stderr, "[fastcore] BUG: cut after token %d of slot %d refused (step not undoable)\n", q.cut, slot);
        }
    }
    return true;
}
// ---- logprobs tier: a constrained slot (fc_constrain first; ends with it) keeps the target head's raw logits of its steps
// and for the end of the prompt, before the mask. fc_logits_read: row i is what token i of the last step was chosen from
// (after a start: row 0); returns the vocabulary size, 0: no such row
void fc_logits_capture(void* p, int slot, int on) {
    FE* e = (FE*)p;
    if (slot == e->cs || e->pipeline_engine || e->bin) e->drain();
    if (slot >= 0 && slot < (int)e->sl.size()) e->sl[slot].lp = on != 0;  // (such a slot steps alone)
    e->job = [&](int r) { e->W[r]->set_lp(slot, on != 0); };
    e->run("fc_logits_capture");
}
int fc_logits_read(void* p, int slot, int row, float* out) {
    FE* e = (FE*)p;
    if (row < 0 || row >= (int)CardCore::MASK_ROWS) return 0;
    for (int t = 0; t < VOCAB; t++) out[t] = -INFINITY;
    for (int r = e->hw(); r < e->ng; r++) e->W[r]->lp_read(slot, row, out);
    return VOCAB;
}
// ---- fc_logits_batched(slot): a captured logprobs slot (fc_constrain + fc_logits_capture, every token
// allowed) joins the batch without masks. Each step then reduces its raw logits, as fc_logits_read would give them, to
// the best 64 per card and the parts of the log-sum-exp. fc_constrain(slot, 1) returns to full rows. Returns 0 when
// refused (pipeline mode, not captured, SPEEDY_FC_LP_BATCH=0): the caller keeps the masks.
int fc_logits_batched(void* p, int slot) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    const bool on = options().batch_logprobs != 0;
    Slot& q = e->sl[slot];
    if (!on || e->pipeline_engine || !q.lp || !q.con || !q.active || !e->many_slots) return 0;
    if (slot == e->cs || e->bin) e->drain();  // (nothing of it queued ahead under the constrained setting)
    q.con = false;
    q.logprobs_batched = true;
    q.logprobs_step = false;
    e->job = [&](int r) { e->W[r]->set_lp_batched(slot); };
    e->run("fc_logits_batched");
    return 1;
}
// Row `row` of the last step: the best n (at most 64) of all cards, largest first, and *lse = log of the sum of
// exp(logit) over the vocabulary, so log-probability = vals[t] - lse. 0: the step was no batched step of such a slot,
// use fc_logits_read; -1: no such row.
int fc_logits_top(void* p, int slot, int row, int* ids, float* vals, double* lse) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return -1;
    const Slot& q = e->sl[slot];
    if (!q.logprobs_batched || q.con) return 0;
    if (!q.logprobs_step) return -1;
    constexpr int K = CardCore::LP_K, NP = CardCore::LP_PARTS;
    std::vector<std::pair<float, int>> all;
    double mx = -INFINITY;
    std::vector<double> parts;
    std::vector<std::pair<float, float>> fix;  // (screen value, exact value) of the rescored candidates
    float c[K * 2], x[K];
    double pt[NP * 2];
    for (int r = e->hw(); r < e->ng; r++) {
        if (!e->W[r]->lp_top(slot, row, c, pt, x)) return -1;
        for (int i = 0; i < K; i++) {
            const float v = c[2 * i];
            int t;
            memcpy(&t, &c[2 * i + 1], 4);
            if (!(v > -FLT_MAX && std::isfinite(v) && t >= 0 && t < VOCAB)) continue;
            if (std::isfinite(x[i])) {  // the INT4 screen rescored it: its exact value (the greedy pick's), in the sum too
                all.push_back({x[i], t});
                fix.push_back({v, x[i]});
                mx = std::max(mx, (double)x[i]);
            } else
                all.push_back({v, t});
        }
        for (int i = 0; i < NP; i++)
            if (std::isfinite(pt[2 * i])) {
                parts.push_back(pt[2 * i]);
                parts.push_back(pt[2 * i + 1]);
                mx = std::max(mx, pt[2 * i]);
            }
    }
    double sum = 0.0;
    for (size_t i = 0; i < parts.size(); i += 2) sum += parts[i + 1] * std::exp(parts[i] - mx);
    if (!fix.empty() && std::isfinite(mx)) {  // the screen values of the rescored candidates out, their exact values in
        for (const auto& f : fix) sum -= std::exp((double)f.first - mx);
        sum = std::max(sum, 0.0);
        for (const auto& f : fix) sum += std::exp((double)f.second - mx);
    }
    *lse = std::isfinite(mx) && sum > 0.0 ? mx + std::log(sum) : INFINITY;
    std::stable_sort(all.begin(), all.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
    const int n = std::min<int>(K, all.size());
    for (int i = 0; i < n; i++) ids[i] = all[i].second, vals[i] = all[i].first;
    return n;
}

// ---- stops tier: the drafts of a slot's next step (for the caller's stop check) and the undo of the last step's rows
// past a stop (the reply then ends where its stop starts, and the slot's cached state matches the trimmed reply)
void fc_watch_stops(void* p, int slot, int on) { ((FE*)p)->sl.at(slot).drafts_wanted = on != 0; }
int fc_drafts(void* p, int slot, int* out) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(slot);
    if (e->k <= 0 || q.pending < 0) return 0;
    // noted when the last step finished: all the drafts the next step checks, also when it is launched already. No
    // waiting for the cards; the read below gives the same when nothing is under way
    if (!e->pipeline_engine && q.drafts_at == (int)q.hist.size() && q.drafts_after == q.pending && (int)q.dr.size() == MAXM - 1) {
        const int k = std::clamp(q.drafts_n, 0, MAXM - 1);
        for (int i = 0; i < k; i++) out[i] = q.dr[i];
        return k;
    }
    if (e->pipeline_engine && q.pipeline_out.empty()) {  // mode B: the last stage's row after the slot's last step (held: nothing in flight)
        std::vector<int> row;
        if (e->pipeline_engine->relay_row(slot, row)) {
            const int k = std::min(e->k, MAXM);
            for (int i = 0; i < k; i++) out[i] = row[1 + i];
            return k;
        }
    }
    int n = 0;
    const int hw = e->hw();
    e->job = [&](int r) { if (r == hw) n = e->W[hw]->next_drafts(slot, e->k, out); };
    e->run("fc_drafts");
    return n;
}
int fc_trim(void* p, int slot, int pos) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(slot);
    e->pipeline_settle();  // mode B: buffered steps join hist / undo_at before they are read
    const int hn = q.hist.size();
    if (pos >= hn) return 1;  // nothing processed past pos (the last token is pending)
    if (q.undo_at < 0 || pos < q.undo_at || pos >= q.undo_at + q.undo_rows) return 0;
    if (slot == e->cs && e->inflight) return 0;  // a step launched after it committed its rows
    if (e->bin && std::find(e->ahead_slots.begin(), e->ahead_slots.end(), slot) != e->ahead_slots.end()) return 0;  // (batched, as above)
    if (e->cs != slot) e->bind(slot);
    const int r = pos - q.undo_at;  // rows of the last step that stay (their commit is still deferred)
    q.pending = q.hist[pos];
    q.hist.resize(pos);
    q.pipeline_out.clear();  // undelivered tokens of settled steps lie past pos: dropped with them
    const int h1 = pos >= 1 ? q.hist[pos - 1] : EOS, h0 = pos >= 2 ? q.hist[pos - 2] : EOS;
    std::vector<int> d(std::max(1, e->k), q.pending);
    e->job = [&](int w) {
        e->W[w]->sv_load();
        e->W[w]->spec_init(q.pending, d.data(), e->k, pos, r, h1, h0);
        e->W[w]->sv_set_live();
        e->W[w]->set_prev_m(r);
    };
    e->run("fc_trim");
    if (e->pipeline_engine) e->pipeline_engine->relay_drop(slot);
    q.undo_at = -1;
    q.synced = false;
    q.lookup_old = true; q.ck = -1;
    q.batch_history = -1;
    e->lookup_next = 0;
    e->prev_lk = false;
    // (rows a pause archived past pos are not this sequence's any more: the sync of a later turn must write from pos)
    if (q.conv) kve::cut(*q.conv, pos);
    return 1;
}
