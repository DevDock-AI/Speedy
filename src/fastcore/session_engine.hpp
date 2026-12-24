// The session: its settings, conversations, slots and running work.
// A part of the session: included once, by session_tmp.cpp.

struct FE {
    std::vector<int> devs;
    int ng = 3, ctx = 0, kmax = 3;
    bool small = false;  // one small card (fc_stages::small_card): calibrated fit, slots before the context
    int small_tries = 0;  // loads after a load-time out of memory (in this process)
    long long small_kv_tokens = 0;  // SPEEDY_FC_KV=ram in small mode: the pool asked for (tokens; the fit caps it)
    // for a load that is tried again: the cards' sizes, whether the split is the one for small cards, and the extra
    // margin
    std::vector<double> small_sizes;
    bool split_by_room = false;
    double small_margin = 0;  // bytes per card the fit plans on top for a load margin above the calibrated one
    SafeTensors st, mst;
    HostTables ht;
    // the next prefill batch's n-gram rows, built while the current batch runs (fc_prefill_more_slot)
    std::unique_ptr<flash_ng::RowsAhead> ra;
    NgramDev ngd{};
    Comm comm;
    int dc_path[2] = {-1, -1};  // decode_calibrate's pick: single-sequence, batched steps (-1: not timed, comm.dxfer)
    std::vector<Plan> plans;
    std::vector<CardCore*> W;
    PpHy* prompt_stages = nullptr;      // SPEEDY_FC_PAR=pp_prefill (per-request hybrid), else null
    // SPEEDY_FC_PAR=pp: W are the pipeline's stages, one per card with whole layers, run by pipeline_engine's threads. Every job
    // runs on them too, after the bound slot is bound again: prompts in progress bind the stages in between
    PpEngine* pipeline_engine = nullptr;
    std::vector<int> layer_bounds;
    int layout = 0;           // archive layout tag: 1 TP, 2 + bounds hash: stages (a blob of one never restores into the other)
    // host-RAM plan at boot (host_budget.h): the n-gram table pinned or read from the page
    // cache, the archive and pinned-prefix budgets
    fc_hostbudget::In host_plan_in;
    double host_drafter_bytes = 0;  // the DFlash2 drafter's pinned bytes counted in host_plan_in.fixed (0: none)
    fc_hostbudget::Out hb;
    fc_disktier::In dt_in;  // the expert-tier probe (disk_tier.h; Qwen4)
    bool table_locked = true;
    // the machine runs short of memory (host_pressure.h): the rules, the archive's cap meanwhile (SIZE_MAX: none), and
    // the n-gram table's mapping per part and its page-locked copy, which the last stage gives up
    fc_memp::Policy mp{fc_memp::Config::from_env((double)fc_hostmem::margin())};
    size_t shortage_cap = SIZE_MAX;
    bool shortage_held = false;
    std::vector<const char*> table_in_file;
    const char* table_copy = nullptr;
    std::thread unlock_thread;
    std::atomic<bool> unlock_stop{false};
    std::atomic<int> unlock_state{0};  // 0 pinned / never, 1 the copy is being given back, 2 given back
    double archive_gb_plan() const;
    double pinned_gb_plan() const;
    // the worker with the head (tokens, logits, drafts): the last stage in PP (PP x TP: its rank 0)
    int hw() const { return pipeline_engine ? pipeline_engine->flat(pipeline_engine->nstage() - 1, 0) : 0; }
    void each(const std::function<void(CardCore*)>& fn, const char* tag = "each");
    void pipeline_rest(int s, bool cancel);
    int pp_idle_polls = 0;    // prefill calls since the last decode step (a pipelined prompt in flight: wait a little)
    void workers_rest();
    void workers_drop();
    // persistent workers
    std::function<void(int)> job;
    std::atomic<unsigned> go{0};  // (unsigned: wraps after 2^32 runs without undefined behaviour)
    std::atomic<int> done{0};
    std::atomic<bool> quit{false};
    // Idle workers poll for SPEEDY_FC_TP_SPIN_US after a job, because the jobs of one step follow each other closely,
    // then sleep on `go` and count themselves in `sleeping_workers`. Each change of `go` goes through wake_workers(), which wakes
    // them. Both sides are ordered strictly: either the worker sees the new `go` before it sleeps or wake_workers() sees the
    // worker's count, so no wake-up is lost.
    std::atomic<int> sleeping_workers{0};
    unsigned wake_workers();
    std::vector<std::thread> pool;
    // A worker that hangs in a driver call would let the server wait forever and say nothing. A watching thread ends the
    // process instead, with a report, after SPEEDY_FC_RUN_TIMEOUT_S (120 s; 0: off); whoever started the server can then
    // start it again.
    std::atomic<long long> job_started{0};           // steady-clock ns when the current run() started; 0: none
    std::atomic<const char*> run_tag{"-"};       // what it runs (the job's caller)
    std::atomic<unsigned> finished_job[16] = {};          // the run() generation each rank finished last
    std::thread mon;  // (finished_job zeroed in start_monitor)
    // sequence slots; cs = the slot the single-sequence path (prefill, speculative steps) is bound to
    std::vector<Slot> sl;
    int cs = 0, np = 0, period = 1536, reserve = 1024;
    long long cp_ctx = 0;  // the context of the prompt workers, fixed when their memory is sized
    int periods_limit = 0;  // while the stages hold the TP ranks' bands: the pool ends below them (periods)
    // page-locked mask buffers per slot. The caller keeps pointers into them, so they live outside Slot, which is
    // replaced when a conversation leaves
    std::vector<unsigned*> mask_host;
    std::vector<int*> spec_io_h;
    std::vector<unsigned> conmask;  // mode B: the mask rows of a constrained step (ppb_con_step)
    unsigned* mh(int s);
    int* sio(int s);
    Slot& S() { return sl[cs]; }
    // the single-sequence decode of slot cs
    int k = 0;               // drafts of the running sequence (0: plain decoding)
    int lookup_next = 0;         // device lookup drafts for the next step (SPEEDY_FC_LOOKUP=1; 0: MTP step)
    bool prev_lk = false;    // the last step was a lookup step (only the fill's MTP draft exists)
    // lookahead (fc_set_lookahead): a step launched ahead, not yet returned
    bool lookahead = true, hold_steps = false, inflight = false, ahead_lk = false;
    int ahead_ks = 0;
    // a batched step launched ahead (SPEEDY_FC_BLOOKAHEAD): the slots it is for, its segments and how many tokens each
    // may accept; the next call with the same slots takes it
    bool bin = false;
    int ahead_drafts = 0;
    std::vector<int> ahead_slots, ahead_limits, ahead_rows_n;
    void bdrop();
    bool many_slots = true;   // SPEEDY_FC_BATCH: the server sees every slot and steps several together (fc_step_batch)
    void drain();
    // pipeline rounds that stay in flight: they stop here, and the steps each slot has made become its history (the
    // tokens wait in pipeline_out). Called before anything else uses the stages or reads a history
    struct PpbLk { unsigned long long steps = 0, lookup = 0, offered = 0, accepted = 0, rows = 0, match = 0, match_max = 0; } pipeline_lookup_on;
    int pipeline_drafts = 0;
    bool pipeline_settling = false;
    void pipeline_take(int s, PpEngine::BgTake& t, int* out, int* cnt);
    void pipeline_settle();
    double idle_before_s = -1;      // idle seconds of the conversation the last start bound (its restore line)
    std::vector<bf16> ple;
    std::vector<int> outs;

    // ---- conversations: resident in slots and/or archived in host memory
    std::list<Conv> convs;
    HostPool hpool;
    size_t budget = 0;            // SPEEDY_FC_KV_ARCHIVE_GB (host bytes of all archives)
    std::list<Pin> pins;          // pinned system-end prefixes (SPEEDY_FC_PREFIX_GB; needs the archive)
    size_t pin_budget = 0, pinned_bytes = 0;
    long long pins_dropped = 0;
    // archive bytes in use: the host pool minus the pinned prefixes (their own budget)
    size_t aused() const { const size_t u = hpool.used(); return u > pinned_bytes ? u - pinned_bytes : 0; }
    // States kept per conversation: the system part's end, the latest prompt's end and the newest other one. With 6
    // instead of 3, 64 agent sessions of about 11K tokens did not fit a 48 GB archive and were computed again; with 3
    // all stayed. SPEEDY_FC_CKPT_KEEP changes it.
    bool start_keep = true;   // fc_set_keep: the next start's conversation is kept after its release
    int next_id = 1, ckpt_every = 8192, ckpt_min = 512, ckpt_keep = 3, end_cut = 4096;
    // States at the starts of a prompt's last ckpt_tail messages, on top of ckpt_keep (found by the role marker
    // ckpt_mark; not within messages_gap rows of the end). A client that changes or drops its last messages goes on from
    // there and not from the system part: 15.5 s -> 0.5 s per turn at 125K tokens. A state costs about 0.12 GB of host
    // memory; a client that only appends plans none. SPEEDY_FC_CKPT_TAIL=0: off.
    int ckpt_tail = 2, ckpt_mark = 248045, messages_gap = 16;
    bool messages_always = false;  // SPEEDY_FC_CKPT_TAIL_SNAP=1: also on cards with > 10 GB of host-backed experts
    int messages_planned = -1;     // whether the last start could plan them (logged when it changes)
    bool stops_are_cheap() const {  // every card <= 10 GB of host-backed experts: a prefill stop costs no expert restage
        for (CardCore* w : W) if (w->cold_bytes() > 10e9) return false;
        return true;
    }
    unsigned long long tick = 0;
    const Conv* hold = nullptr;   // the conversation a start is restoring from (never evicted meanwhile)
    const Pin* pin_in_use = nullptr;  // the pinned prefix a start is restoring from (remove_pin skips it meanwhile)
    long long n_move = 0;
    unsigned long long admit_tick = 0, pause_tick = 0;
    bool log = false;             // SPEEDY_FC_SLOT_LOG=1: archive / restore / pool events on stderr
    // prompt being prefilled (fc_start_begin .. fc_start_finish_slot)
    struct Pf {
        bool on = false;
        int slot = 0;
        std::vector<int> ids;
        int n = 0, i = 0, hint = 0, nxt = 0, reused = 0, copied = 0;
        bool from_archive = false;  // its reused rows came from the host archive (for the log)
        double idle_s = -1;         // its conversation's idle time before this start (the restore line)
        std::vector<int> cks;     // checkpoint positions still ahead (ascending)
        std::vector<int> marks;   // the message-start ones among them (kind 8)
        std::vector<int> drafts;
        // a prompt with pictures: ids for the cards (a picture row: kImgToken + its row in the picture table), (t, h, w)
        // positions of all rows, and its rows [picture_first, picture_first + picture_rows) in that table
        std::vector<int> dev, r3;
        int picture_first = 0, picture_rows = 0;
        double t_begin = 0, ms_restore = 0, ms_pool = 0;
        bool multi_end = false;   // its last rows ran in a batch with other prompts (fc_prefill_multi): MTP chain row per slot
        // SPEEDY_FC_PAR=pp: the prompt's batches in the stages' queues and its checkpoints, which the stages fill as the
        // batches pass; they are registered when the prompt is done
        std::shared_ptr<PpEngine::SrvJob> job;
        std::vector<std::shared_ptr<State>> checkpoint_states;
        std::vector<int> checkpoint_at;
        std::vector<int> ckk;     // their kinds (D3: periodic ones moved to a batch end stay periodic)
        bool workers_bad = false;       // its last row had non-finite values (the pipeline's guard of the prompt)
        // what the start resumed from: state, segments, conversation (-1: none) and kind. A fault in the prompt drops
        // them (drop_source)
        std::shared_ptr<State> from_state;
        std::vector<std::shared_ptr<Seg>> from_segments;
        int from_conv = -1;
        const char* from_kind = "new";
        bool pack_tried_for = false;  // pack_for_batches ran for this prompt
    };
    // Prompts in progress, each in its own slot, at most SPEEDY_FC_MAX_PREFILLS. Their pieces may run in any order, a
    // short prompt between those of a long one: the slot's state lies in its own storage in between.
    std::list<Pf> pfs;
    int max_pf = 2, last_prompt_slot = 0;
    // Parked replies (fc_park): the slot is free, its rows stay in it until a start needs it and then go to the archive,
    // from where a parked copy never leaves. Kept here: the host's fields and each card's rows for drafts, sampling and
    // penalties. fc_unpark goes on without computing the prompt again.
    struct ParkRec {
        int conv = 0;              // Conv::id
        std::vector<int> hist;
        int pending = -1, remain = -1, ck = -1;
        bool pen = false, nolk = false, drafts_wanted = false, stop_risk = false;
        unsigned long long affinity = 0;
        size_t bytes = 0;          // host bytes its archive copy takes at most (the half-budget cap)
        std::vector<std::vector<char>> dev;  // per card: CardCore::park_save
        int pf_slot = -1;          // the held copy did not serve: the slot whose rest is prefilled piece by piece (fc_unpark -4)
    };
    std::map<int, ParkRec> parked;
    int park_next = 1;
    long long n_force = 0, n_force_drop = 0;  // fc_force sequences / of them dropped a step launched ahead
    bool unparking = false;     // fc_unpark's start_begin: no live-end checkpoint (the reply goes on, it is no turn end)
    Conv* conv_by_id(int id);
    bf16* img = nullptr;          // image embedding table (pinned, mapped on every card): rows of the image prompts in flight
    size_t img_cap = 0;           // rows
    Pf* prompt_of(int slot);

    static long long now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // Pipeline mode: the server thread also waits outside run(); the watch covers those waits too. A wait for a prompt
    // is left out, a long one may take longer than the limit.
    struct WaitMon {
        FE* e;
        bool armed;
        WaitMon(FE* fe, const char* tag) : e(fe), armed(fe->job_started.load() == 0) {
            if (!armed) return;
            e->run_tag.store(tag);
            e->job_started.store(now_ns());
        }
        ~WaitMon() {
            if (armed) e->job_started.store(0);
        }
    };
    void run(const char* tag = "job");
    // The watch over run(): prints the job, the time and the cards that have not finished, then ends the process with
    // exit code 75. It calls no driver function, because the driver may be what hangs. Off under a profiler or a
    // debugger, where a batch can take minutes, unless SPEEDY_FC_RUN_TIMEOUT_S is set.
    static bool traced() { return fc_os::debugged(); }
    void start_monitor();
    void bind(int s);
    int forward(const std::vector<int>& toks, int pos);
    int mtp(const std::vector<int>& toks, int pos, bool chain);

    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // ---- KV pool regions (periods of 1536 positions = 512 rows on every card)
    int periods_of(int tokens) const { return std::max(1, (tokens + period - 1) / period); }
    void update_periods();
    void update_top();
    // valid KV positions of a slot (its tokens + the rows of a step past them)
    int kv_len(const Slot& q) const { return std::min(q.cap * period, (int)q.hist.size() + MAXP + 1); }
    int first_gap(int need, int skip) const;
    void shift_region(int s, int to);
    void compact(int skip);
    // Big prompt batches work at the end of the KV arrays. When a region reaches into that part, batches are halved,
    // although the regions below leave gaps. So the regions are packed down before prompt s's first batch. Only when no
    // other prompt is in progress and that memory is not lent; the copies stay on the card. SPEEDY_FC_PF_PACK=0: off.
    bool pack_for_batches(int s);
    bool move_above(int s, int need, const std::vector<int>& protect);
    bool fits_now(int s, int tokens);
    bool give_region(int s, int tokens, const std::vector<int>& protect = {});
    void clear_around(int s, int need);
    void rebind();
    int prio_of(int s) const { return sl[s].conv ? sl[s].conv->prio : 0; }
    // ---- who leaves first (kv_evict.h): the least recently used, all conversations alike
    static kve::Rank rank_of(const Conv& c) { return kve::Rank{c.used}; }
    int idle_to_leave(int s, const std::vector<int>& protect, bool any_region = false) const;
    // ---- non-finite numbers (CardCore::nf_check, SPEEDY_FC_GUARD=1): only the reply that has them fails
    // Its conversation and copies are dropped and never reused, the others go on. More than SPEEDY_FC_GUARD_MAX faults
    // within 5 minutes mean that something shared is broken (weights, expert cache), and the process ends. The same
    // prompt sent again counts once (guard_rule.h).
    std::vector<std::string> fault_text;  // per slot, until fc_slot_fault reads it
    std::vector<GuardEvent> fault_ev;
    unsigned take_nf();
    void fault(int s, const char* what, int pos);
    void drop_source(const std::shared_ptr<State>& st, const std::vector<std::shared_ptr<Seg>>& segs);
    void free_the_slot(int s, bool write = true, const char* why = "the pool needed its room");
    // ---- KV in VRAM: the expert cache lives in the pool above the highest region (update_top), so an idle
    // conversation's rows take memory from the experts of those that generate: measured -15 % tokens/s with 8 at once
    // after 4 prompts of 90K. So an idle conversation leaves the card, least recently used first, once its copy in the
    // archive is complete; coming back costs at most 0.12 s at 240K, never a new prompt. The rest is packed down and the
    // expert cache takes the rows. Checked at most once a second.
    // Short of memory means: the cache has less than 90 % of its slots, something generates now, and the idle regions
    // would free at least 1/16 of the pool. Then a conversation leaves after SPEEDY_FC_EC_RECLAIM_FAST_S seconds, else
    // after 30, and its write may push older copies out; the first one whose write is refused leaves anyway
    // (kve::RefusedWrite). When memory is not short, a write that does not fit leaves the conversation on the card.
    // SPEEDY_FC_EC_RECLAIM_S: a fixed time instead, 0: off.
    double reclaim_checked = 0;
    void reclaim_idle();
    void forget(Conv* c);

    static bool host_ptr(const void* p);
    static size_t bytes_of(const std::vector<CardCore::Piece>& ps);
    void xfer(HBlob& b, const std::function<void(int, std::vector<CardCore::Piece>&)>& pieces, bool to_host);
    // SPEEDY_FC_ARCHIVE_CHECK=1: a blob that is read back is checked for its sum and for non-finite values. seg_b >= 0:
    // rows of a region at that base, else a state
    void archive_report(const char* what, const HBlob& b, const char* why, size_t nf);
    size_t bad_in_segment(const HBlob& g, int a, int z);
    void archive_verify(const HBlob& b, const char* what, int seg_a, int seg_z = 0);
    void copy_part(const HBlob& g, int b, int a, int z, int upto);
    std::vector<size_t> sizes_of(const std::function<void(int, std::vector<CardCore::Piece>&)>& pieces);
    // the archive's limit now: its budget, or less when the machine cannot give that much (host_mem.h); logged while
    // that is so
    fc_hostmem::CapLog cap_log;
    size_t archive_limit();
    // ---- the one eviction loop: evict one, measure, repeat
    enum Room { ROOM_REQUIRED, ROOM_OLDER, ROOM_NONE };
    // the conversation whose copy goes next. Not `keep` (being written), not `hold` (a start reads it), not a paused
    // slot's, whose rows exist only there
    bool copy_stays(const Conv& c, const Conv* keep) const {
        return &c == keep || &c == hold || (c.slot >= 0 && sl[c.slot].paused) || c.parked > 0;
    }
    kve::Rank copy_rank(const Conv& c) const;
    Conv* copy_victim(const Conv* keep) {
        return kve::copy_victim(convs, [&](const Conv& c) { return copy_stays(c, keep); }, [&](const Conv& c) { return copy_rank(c); });
    }
    size_t copy_bytes(const Conv& v) const;
    void copy_leaves(Conv* v, const char* why);
    // When the machine is short of memory, the pieces in the least used blocks of the archive move into gaps of the
    // others, and the emptied blocks go back. Nothing is lost. A block is emptied only when all its pieces belong to
    // copies the archive lists and nobody reads or writes now, and when every piece has a place (host_slabs.h); else the
    // next block is tried. A block that takes pieces is not emptied in the same pass. The copies run on the scheduler's
    // thread, the only one that changes a listed piece.
    // Returns 1: a block went back, -1: none, one waits for a piece in use (then the caller waits too, at most 30 s per
    // shortage), 0: none.
    // At most SPEEDY_FC_ARCHIVE_COMPACT_MB are moved per second, however often the guard runs: each new piece of the
    // archive calls it.
    size_t moved_bytes = 0;
    double moved_since = -1e18, waiting_since = -1;
    int compact_archive(size_t want);
    // Another program took memory: below the margin the archive gives some back, first free blocks, then copies in the
    // usual order, then pinned beginnings. The limit counts all that this shortage has removed so far, not one pass,
    // because each new piece runs a pass. It is not reset when a block goes back, which would allow the same amount once
    // more per block.
    size_t ep_gone = 0;
    void mem_guard(const Conv* keep = nullptr);
    // ---- the machine runs short of memory (host_pressure.h): the response in stages, stepped by fc_mem_guard and fc_archive_more
    // (~1/s, the scheduler thread between steps; never from inside a step: take_piece's mem_guard keeps only the deficit guard)
    using PR = fc_memp::Policy::Result;
    size_t stage_memory_kept() const { return hpool.used() + hpool.pinned_free(); }  // the archive pool's host bytes (pinned + pageable)
    template <class Evict>
    size_t shortage_free(size_t want, Evict evict);
    bool unlock_failed = false;  // (the staging buffers could not be allocated: the table stays pinned, no retry)
    bool unlock_wait_logged = false;
    int table_unlock();
    size_t shortage_held_before = SIZE_MAX;  // the pool's host bytes after the previous action
    bool pins_to_drop() const;
    PR shortage_act(int s, size_t step, std::string& what);
    PR shortage_step(int s, size_t step, std::string& what);
    double shortage_last = -1e18;
    void answer_shortage();
    bool make_room(size_t need, const Conv* keep, Room mode = ROOM_REQUIRED);
    template <class B>
    std::shared_ptr<B> take_piece(const std::vector<size_t>& sizes, const Conv* keep, Room mode = ROOM_REQUIRED);
    std::shared_ptr<State> save_state(int s, bool pend, int kind, Room mode = ROOM_REQUIRED);
    bool sync(int s, int upto = 1 << 30, bool end = true, Room mode = ROOM_REQUIRED);
    bool remove_pin(const char* why);
    Pin* pin_for(const int* ids, int pos);
    void pin_beginning(int s, int pos, const std::shared_ptr<State>& st);
    // ---- the disk cache (--disk-cache, kv_disk.h): a tier under the host archive. Null: off,
    // and none of the code below runs. Only the scheduler's thread touches the index. The writer gets pieces that no
    // longer change; a read fills pieces that nobody else sees until disk_read_done. A disk error never costs a request: a
    // failed read means the prompt is computed, a failed write that the conversation stays in memory only.
    struct DkEnt {
        std::string path;
        kvd::Meta m;
        bool own = false;      // false: a valid file of another configuration or a longer context: not loaded, counts in the LRU
        uint64_t bytes = 0;
        double last_s = 0;     // wall clock, the file's modification time: LRU across restarts
        double fail_ms = -1e18;  // a read failed: not tried again for a while
    };
    struct DkLoad {
        std::string path;
        kvd::Meta m;
        int L = 0;
        bool whole = false;
        std::vector<std::pair<size_t, std::shared_ptr<HBlob>>> items;  // the blob's index in m, its memory
        int fd = -1;
        std::thread th;
        std::atomic<bool> done{false};
        bool ok = false, damaged = false;
        double t0 = 0;
    };
    std::unique_ptr<kvd::Writer> dk;
    std::unique_ptr<DkLoad> disk_read;
    std::string disk_path, disk_print, weights_path;  // weights_path: the weights' path (the fingerprint of a session file without a disk cache)
    std::list<DkEnt> disk_files;
    uint64_t disk_limit = 0, disk_free_min = 0, disk_bytes = 0, disk_writing = 0;  // disk_bytes: files + what queued writes will take
    int disk_shortest = 2048, disk_lock = -1;
    bool disk_each_reply = false;  // SPEEDY_FC_DISK_EAGER=1 (server --disk-eager): a file after every reply, once archived
    double disk_min_ms = 60000, disk_read_ms = 30000, disk_retry_at = 0, disk_pause = 60000, disk_room_logged = -1e18;
    std::atomic<int> dk_n{0};
    std::atomic<long long> dk_b{0};
    static double wall_s() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
    void files_counted();
    void disk_remove(const std::string& path);
    // bytes of that disk the engine's files leave free: SPEEDY_FC_DISK_RESERVE_GB (2 at least), else by the disk's size
    static uint64_t disk_keep_free(const std::string& path) {
        if (options().disk_keep_free_gb.set) return (uint64_t)(std::max(2.0, options().disk_keep_free_gb.or_(20.0)) * (1ull << 30));
        return kvd::default_keep_free(kvd::disk_space(path, true));
    }
    bool disk_make_room(uint64_t need);
    static uint64_t disk_signal(const Conv& c);
    bool disk_job(const Conv& c, kvd::Job& j);
    std::string disk_name(const std::vector<int>& toks, const std::string& steer) const;
    uint64_t disk_need(const kvd::Meta& m) const;
    bool disk_room_for(const Conv& c, int n, uint64_t need);
    void disk_queue(Conv& c, bool force, bool eager = false);
    void disk_written(kvd::Done& d);
    void disk_collect();
    void disk_forget(const std::string& path);
    // the longest start a file offers for this prompt: its end (the whole conversation continues), else the last state in the match.
    struct DkPlan { DkEnt* e = nullptr; int L = 0; bool whole = false; };
    DkPlan disk_choose(const int* ids, int n);
    uint64_t disk_parts(const DkPlan& pl, std::vector<size_t>& use);
    // without a copy in host memory (session_disk.hpp): the file that the start under way reads into its slot
    struct DkDirect {
        std::string path;
        kvd::Meta m;
        int L = 0, fd = -1;
        bool whole = false;
        std::vector<size_t> use;  // the pieces it needs
        DkDirect() = default;
        DkDirect(const DkDirect&) = delete;
        ~DkDirect() { if (fd >= 0) fc_os::file_close(fd); }
    };
    std::unique_ptr<DkDirect> disk_from;
    struct DiskBuffer;
    void disk_piece(int r, char* to, const char* from, size_t n, bool to_host);
    bool no_copy_fits(int s);
    bool disk_save_direct(int s);
    bool disk_load_direct(int y);
    bool disk_read_start(const DkPlan& pl);
    void disk_read_done();
    int disk_prepare(const int* ids, int n);
    void disk_save_idle();
    std::string dk_fingerprint(const std::string& model);
    bool disk_fits(const kvd::Meta& m);
    void disk_init(const std::string& model);
    // The best stored beginning for ids[0, n): conversation, positions to reuse, state to load (null: a slot's live
    // end). maxm: the longest beginning shared with any known sequence, a place worth a checkpoint.
    struct Src { Conv* c = nullptr; int L = 0; std::shared_ptr<State> st; bool live = false; int maxm = 0; Pin* pin = nullptr; };
    Src best(const int* ids, int n, bool any_slot);
    void add_ck(Conv* c, std::shared_ptr<State> s) {
        if (s && c) kve::add_ck(*c, s, ckpt_keep, ckpt_tail);
    }
    bool prefilling(int s) const;
    // region periods a running slot needs for its next step (+ the reserve: its floor)
    int smallest_for(const Slot& q) const { return std::min(np, periods_of((int)q.hist.size() + MAXP + 2 + reserve)); }
    bool pause_one(int v);
    bool resume_one(int v, const std::vector<int>& protect);
    // a paused slot whose context is too long for the whole pool would wait forever: it ends like a sequence that has no
    // room alone
    bool never_fits(const Slot& q) const { return q.paused && (long long)q.hist.size() + MAXP + 2 > (long long)np * period; }
    bool room_or_pause(int s, int tokens, const std::vector<int>& protect);
    void resume_waiting(const int* slots, int n);
    int free_slot() const;
    // ---- dynamic slots (src/slot_policy.h): the user's max is sl.size; a slot
    // is claimed while its state block is not lent to the expert cache. Where nothing is lent (pipeline, one slot,
    // SPEEDY_FC_SS_LEND=0, no cache) every slot counts as claimed. So does the bound slot: its release is noted, but it
    // is not lent while bound.
    bool slot_claimed(int i) const { return W.empty() || i == cs || !W[0]->ss_lent(i); }
    int claimed_slots() const;
    bool grow_free() const;
    long long n_map_refused = 0;  // lazy blocks no card could back (the start reused an idle slot or queued)
    // Memory for slot y's state block on every card or on none; true: it is there. First each card says whether it has
    // room (free memory plus movable experts, without changing anything), and only when all do, they move experts and
    // map the block. If one fails after all, the others undo theirs. The refusal is logged once, then at most once a
    // minute.
    std::vector<double> map_refused_at;  // per slot: when its block was last refused (a retry waits SPEEDY_FC_SLOT_MAP_RETRY_S, 2 s)
    double map_refused_log_t = -1e18;
    long long map_refused_logged = 0;
    bool back_slot(int y);
    bool serves_now = false;  // the load is done: the start-up calibration's starts are neither logged nor counted
    std::vector<slotp::SlotView> view_slots(const std::vector<int>& protect, double now_s) const;
    void bytes_to_write(int s, size_t& all, size_t& card);
    static size_t bytes_copied(const Conv& c);
    size_t prompt_bytes(int n);
    // the biggest archive write per card that a new request waits for (SPEEDY_FC_DYN_WRITE_MB, 256 MB is about 20K
    // tokens with KV in host memory; below 0: no limit). With a bigger one the request takes another slot, and the idle
    // conversation leaves later, in pieces
    static long long write_cap() {
        const long long c = options().reuse_write_mb < 0 ? -1 : (long long)options().reuse_write_mb << 20;
        return c;
    }
    // Writes the copy of the idle conversation that would leave next, ahead of time, while expert cache memory is short
    // and others generate. It stays in its slot; when the slot is needed the write is done already. Nothing else leaves
    // the archive for it. SPEEDY_FC_DYN_PREARCHIVE=0: off.
    // In pieces of SPEEDY_FC_DYN_PREARCHIVE_MB per card every SPEEDY_FC_DYN_PREARCHIVE_MS, so a step or a request waits
    // for a few ms and not for the whole write (161 ms at 60K). Conversations that are cold, and long ones from half the
    // warm time on. A new candidate at most once a second, and only if its copy will survive (slotp::copy_fits).
    double ahead_checked = 0, ahead_piece_at = 0;
    int pre_slot = -1, ahead_conv = -1;
    void pre_archive();
};
