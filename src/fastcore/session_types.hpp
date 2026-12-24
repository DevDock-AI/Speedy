// What the session keeps per copy, conversation, slot and prompt worker.
// A part of the session: included once, by session_tmp.cpp.

struct Seg : HBlob { int t0 = 0, t1 = 0; };          // KV of the positions [t0, t1)
// SPEEDY_FC_ARCHIVE_CHECK=1: each piece of the archive gets a checksum when it reaches host memory and is checked when
// it is read back; a difference means that something overwrote it. Non-finite values are counted both times (a state:
// fp32; rows: fp8 K / V, fp32 scales and bf16 index keys, 5 pieces per layer)
static bool archive_checked() { const bool on = options().check_archive != 0; return on; }
static uint64_t archive_sum(const HBlob& b) {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (size_t r = 0; r < b.p.size(); r++) {
        const char* p = b.p[r];
        if (!p) continue;
        const size_t n = b.n[r], nw = n / 8;
        const uint64_t* w = (const uint64_t*)p;
        for (size_t i = 0; i < nw; i++) h = (h ^ w[i]) * 0x100000001b3ull + (h >> 29);
        for (size_t i = nw * 8; i < n; i++) h = (h ^ (unsigned char)p[i]) * 0x100000001b3ull;
        h ^= (uint64_t)r << 56;
    }
    return h;
}
// non-finite fp32 words of rank r's buffer (a state; its trailing step counter is a small int: finite)
static size_t arch_nf_f32(const HBlob& b, int r) {
    size_t c = 0;
    const uint32_t* w = (const uint32_t*)b.p[r];
    for (size_t i = 0, n = b.n[r] / 4; i < n; i++) c += (w[i] & 0x7f800000u) == 0x7f800000u;
    return c;
}
struct State : HBlob {                               // recurrent state after the positions [0, pos)
    int pos = 0, prev_m = 0;
    bool pend = false;                               // with the deferred-commit rows of the last step (end state)
    int kind = 0;                                    // 0 end of a sequence, 1 hint (system end), 2 prompt end - 1, 3 periodic, 4 turn end
};
// A known conversation: in a slot (its tokens are the slot's hist), in the archive, or both.
struct Conv {
    int id = 0;
    int slot = -1;                            // resident in this slot (-1: archive only)
    std::vector<int> toks;                    // tokens of the archived state (resident: as of the last sync)
    std::vector<std::shared_ptr<Seg>> segs;   // archived KV, in order (later segments overwrite), covering [0, kv_n)
    int kv_n = 0;
    std::shared_ptr<State> end;               // state at toks.size() incl. the pending rows (null: none / dirty)
    std::vector<std::shared_ptr<State>> ck;   // committed states at positions <= kv_n (resident: <= live tokens)
    int prio = 1;                             // scheduling value of its latest request (0 finished, 1 normal, 2 main thread): for the
                                              // log only; no order of eviction, reclaim or pause reads it
    unsigned long long used = 0, affinity = 0;
    double t_used = 0;                        // wall clock of its last use (s, steady): the idle time in the event lines
    int parked = 0;                           // parked replies of it (fc_park): its archive copy is never evicted
    // on disk (FE::dk): its file, what that holds, when it was queued last; dk_no: read back in part for a branch, never
    // written
    std::string file_path;
    uint64_t disk_signal = 0;
    double dk_ms = -1e18;
    bool dk_no = false;
    bool once = false;                        // a one-shot request's (fc_set_keep 0): forgotten at its release
    int turns = 0;                            // starts of it (requests; a fork starts at 0): a warm idle one (slot_policy.h)
};

// A pinned beginning (SPEEDY_FC_PREFIX_GB): the rows [0, n) and the state at n, where a system part with its tools ends.
// It never leaves with the archive's old copies, and conversations that start from it share its rows.
struct Pin {
    std::vector<int> toks;
    std::shared_ptr<Seg> kv;
    std::shared_ptr<State> st;
    size_t bytes = 0;         // host bytes of kv + st (counted in the pin budget, not the archive's)
    unsigned long long used = 0;
};
static size_t blob_bytes(const HBlob& b) {
    size_t t = 0;
    for (size_t x : b.n) t += (x + 4095) / 4096 * 4096;
    return t;
}

// A sequence slot: its recurrent state on the GPUs (CardCore slot s) and a region of the KV pool in periods.
struct Slot {
    Conv* conv = nullptr;     // resident conversation (null: free)
    std::vector<int> hist;    // processed tokens
    int pending = -1;         // emitted, not yet processed
    int base = 0, cap = 0;    // KV region [base, base + cap) in periods (cap 0: none)
    bool active = false;      // a reply is being generated (fc_start* .. fc_release)
    int ck = -1;              // drafts the slot's last single step kept for the next (-1: e->k; reset with lookup_old)
    bool dirty = false;       // a step launched ahead was dropped (see FE::drain)
    bool synced = false;      // the conversation's archive matches the device
    // A paused slot stays taken but has no region: its rows are in the archive, where they are held; its state, waiting
    // rows, drafts and lookup history stay in the slot's own memory on the cards.
    bool paused = false;
    unsigned long long admit = 0, pause_t = 0;  // admission / pause order
    bool lookup_old = false;    // its lookup history on the devices is behind (batched steps ran)
    int batch_history = -1;           // tokens of its batched-lookup history on the devices (-1: none / stale)
    int remain = -1;          // tokens the reply may still emit (fc_set_limit; -1: no limit)
    // stop sequences (fc_watch_stops / fc_trim): the last step's first row position and rows (-1: not undoable)
    int undo_at = -1, undo_rows = 0;
    bool drafts_wanted = false;
    bool stop_risk = false;     // a stop string may be near (fc_set_no_ahead): mode B steps it one round at a time
    bool con = false;         // grammar-constrained (fc_constrain); its host buffers live in FE (mask_host / spec_io)
    bool ban = false;         // a static token ban is on (fc_ban_tokens)
    int cut = -1;             // fc_cut_after: a step's tokens end at this token (-1: off)
    bool lp = false;          // logprobs on (fc_logits_capture): a constrained slot then steps alone (per-slot logits copy)
    // fc_logits_batched: log-probabilities from steps in the batch (reduced on the cards); logprobs_step: the last step was
    // one
    bool logprobs_batched = false, logprobs_step = false;
    // the next step's drafts, noted when the last step finished, so fc_drafts need not wait while a step launched ahead
    // runs. Valid while hist.size() == drafts_at and pending == drafts_after; drafts_n: how many the next step may check
    std::vector<int> dr;
    int drafts_at = -1, drafts_after = -1, drafts_n = 0;
    // forced tokens (fc_force): the reply gives them next whatever the model says; fz[fi..] are still to come. In a
    // batch they are drafts that are all accepted, alone the step uses masks
    std::vector<int> fz;
    int fi = 0;
    std::vector<int> pipeline_out; // mode B: tokens of steps the persistent pipeline made, filed at a settle, not yet returned
    bool pen = false;         // presence / frequency penalty on (fc_set_penalty): host-known tokens go to its counts
    bool nolk = false;        // lookup drafts off for this reply (fc_set_no_lookup: the server's loop guard)
    // long lookup drafts the cards found for the next batched step, valid while their history is up to date (batch_history ==
    // hist.size() + 1)
    int blk = 0;
    int blk_last = 0;         // drafts of its last batched step when that step verified long lookup drafts (else 0)
    bool blk_full = false;    // ... and all of them were accepted
    bool fault = false;       // the NaN guard failed this reply (FE::fault): its conversation is dropped, fc_release frees it
    // a prompt that failed after it resumed from stored rows: what it had read, dropped on release so that the next try
    // does not read the same bytes
    std::shared_ptr<State> f_st;
    std::vector<std::shared_ptr<Seg>> f_segs;
    unsigned long long used = 0;
    double idle_ms = 0;       // when its last reply ended (fc_release; 0: never released)
    // draft statistics since the slot was created (fc_draft_stats): steps, MTP drafted / accepted, lookup drafted / accepted
    // and by the draft's place (fc_draft_counts)
    speedy::fastcore::DraftCounts ds;
    void count_drafts(bool lookup, int drafted, int emitted) { ds.add(lookup, drafted, emitted); }
};

// SPEEDY_FC_PAR=pp_prefill: a long prompt goes to workers, one per card, that share the cards' experts, while the cards
// go on decoding. Its K / V reach the slot batch by batch, its state at the end; then the cards run the last row and
// decode. One such prompt at a time, from `thr` new tokens on (planned from the measured links, or
// SPEEDY_FC_PP_MIN_TOKENS).
struct PpHy {
    std::vector<int> bounds;
    std::vector<CardCore*> S;
    PpEngine* pp = nullptr;
    long long thr = -1;
    long long rows_when_busy = -1;  // D3 only: the threshold while another slot decodes (-1: thr as when idle)
    long long rows_limit = -1;   // the threshold the running / last started prompt was judged by
    std::thread drv;
    std::mutex mu;
    std::condition_variable cv;
    int st = 0;               // 0 idle, 1 the driver runs, 2 the driver finished (the state hand-over is next)
    int slot = -1, t0 = 0, t1 = 0, mb = 0;
    bool mtp = false;
    PpXfer* xf = nullptr;
    std::vector<int> toks;
    double t_start = 0;
    PpEngine::PfOut res;
    // SPEEDY_FC_PP_CP=1 (two cards): each worker has all layers, and the prompt is split by position (cp_prefill, handed
    // over by cp_handover)
    bool cp = false;
    long long cp_ctx = 0;     // the C workers' context: longer prompts prefill TP-wise
    CpCk ck;                  // the running prompt's cuts / checkpoint batches (read by the driver)
    std::shared_ptr<State> checkpoint_compare;  // SPEEDY_FC_CP_CK_CHECK=1 (test): the C workers' state at t1, compared with the TP slot's
};
