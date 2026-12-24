// When other programs need host memory.
// A part of the session: included once, by session_tmp.cpp.

// gives `want` bytes of the pool back: free blocks, then gaps closed, then copies one by one (kve::give_back). Returns
// what the machine got
template <class Evict>
size_t FE::shortage_free(size_t want, Evict evict) {
    const size_t h0 = stage_memory_kept(), target = h0 > want ? h0 - want : 0;
    size_t ep = 0;
    bool evicted = false;
    kve::give_back([&] { return std::max(fc_hostmem::deficit(true), stage_memory_kept() > target ? stage_memory_kept() - target : (size_t)0); },
        [&](size_t x) { hpool.release(x); }, [&](size_t x) { return compact_archive(x); }, [&] { return hpool.pinned_free(); },
        [&](size_t& cost) { if (!evict(cost)) return false; evicted = true; return true; },
        ep, (size_t)1 << 30, (size_t)-1, true);
    if (evicted) { fc_drv::Reg g; fc_os::heap_trim(); }
    const size_t h1 = stage_memory_kept();
    return h0 > h1 ? h0 - h1 : 0;
}

// Last stage: the page-locked n-gram table is given up, and its rows come from the file in the page cache, same bytes,
// same results. All cards stop first; then a thread gives the copy back piece by piece in pauses of the scheduler. 1:
// done or under way, 0: not possible, -1: not now, a prompt is in progress.
inline int FE::table_unlock() {
    if (!table_locked || !table_copy || unlock_failed || table_in_file.size() != 128 || ht.ngram8.size() != 128 || options().ngram_by_page_faults)
        return 0;
    if (!pfs.empty()) return -1;
    if (prompt_stages) {
        std::lock_guard<std::mutex> l(prompt_stages->mu);
        if (prompt_stages->st != 0) return -1;
    }
    drain();
    if (ra) ra->drop();
    std::atomic<bool> ok{true};  // (mode B: the stage threads run the job in parallel)
    // First the buffers for reading from the file. Cards that have them already read the same bytes, and the locked copy
    // stays until all have them; if one gets none, the copy stays for good. Recorded graphs are dropped only on a card
    // that switched now, as they hold the old pointers.
    auto sw = [&](CardCore* w) {
        if (w->ngram_staged()) return;
        if (!w->start_ngram_stage(&ht, true)) { ok = false; return; }
        w->drop_all_graphs(nullptr);
    };
    int dev = 0;
    cudaGetDevice(&dev);
    each(sw, "ngram_unpin");
    if (prompt_stages && prompt_stages->pp) prompt_stages->pp->all([&](int, CardCore* w) { sw(w); });
    else if (prompt_stages) for (CardCore* w : prompt_stages->S) sw(w);
    cudaSetDevice(dev);  // (the scheduler thread's device as before: in TP `each` runs on this thread)
    if (!ok) {
        unlock_failed = true;
        fprintf(stderr, "[fastcore] host memory pressure: the n-gram table stays pinned (no host memory for the staging buffers)\n");
        return 0;
    }
    for (int i = 0; i < 128; i++) ht.ngram8[i] = (const uint8_t*)table_in_file[i];
    for (int i = 0; i < 128; i++) ngd.q8[i] = nullptr, ngd.shard[i] = nullptr;  // (nothing may read the pinned copy)
    // (the reading threads look at ht.ngram8 for each row; these writes are visible before the next launch, which is a
    // driver call, and before any request the card makes then)
    std::atomic_thread_fence(std::memory_order_seq_cst);
    {
        uintptr_t lo = ~(uintptr_t)0, hi = 0;
        for (const char* m : table_in_file) { lo = std::min(lo, (uintptr_t)m); hi = std::max(hi, (uintptr_t)m); }
        hi += (size_t)NGRAM_ROWS * ht.ngrb;
        if (options().ngram_no_read_ahead) fc_os::map_ahead((void*)(lo & ~(uintptr_t)4095), hi - (lo & ~(uintptr_t)4095), fc_os::Ahead::Random);
    }
    table_locked = false;
    hb.ngram_pinned = false;
    unlock_state = 1;
    const char* pin = table_copy;
    table_copy = nullptr;
    unlock_thread = std::thread([this, pin] {
        const double t0 = now_ms();
        for (int i = 0; i < 10 && !unlock_stop; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        size_t n = 0;
        double piece_ms = 0;
        int bad = 0;
        const bool done = !unlock_stop && unpin_host(pin, &unlock_stop, &n, &piece_ms, &bad);
        unlock_state = done ? 2 : 1;
        if (done)
            fprintf(stderr, "[fastcore] host memory pressure: n-gram table unpinned, %.1f GB returned to the host in %.1f s "
                            "(longest unregister %.0f ms; rows from the page cache now, pinned again at the next start)\n",
                    n / 1e9, (now_ms() - t0) / 1e3, piece_ms);
        else if (!unlock_stop)
            fprintf(stderr, "[fastcore] host memory pressure: %d pieces of the n-gram table's pinned copy failed to unregister "
                            "and stay held (the others went back); rows come from the page cache\n", bad);
    });
    return 1;
}

inline bool FE::pins_to_drop() const {
    for (auto& x : pins)
        if (&x != pin_in_use) return true;
    return false;
}

// one action of stage s
inline FE::PR FE::shortage_act(int s, size_t step, std::string& what) {
    const PR r = shortage_step(s, step, what);
    shortage_held_before = stage_memory_kept();
    return r;
}

inline FE::PR FE::shortage_step(int s, size_t step, std::string& what) {
    char b[256];
    // this action gave nothing, but the pool has shrunk since the last one, because the guard in the same call came
    // first: the response works, so the stage stays
    auto shrank = [&](const char* by) {
        const size_t h = stage_memory_kept();
        if (shortage_held_before == SIZE_MAX || h + ((size_t)64 << 20) >= shortage_held_before) return false;
        snprintf(b, sizeof b, "%.1f GB returned to the host since the last action (%s)", (shortage_held_before - h) / 1e9, by);
        what = b;
        return true;
    };
    switch (s) {
    case fc_memp::HOLD:
        if (shortage_held) return PR::EMPTY;
        shortage_held = true;
        shortage_cap = aused();
        snprintf(b, sizeof b, "archive held at %.1f GB, pinning and new pinned prefixes stopped", shortage_cap / 1e9);
        what = b;
        return PR::GAVE;
    case fc_memp::RELEASE: {
        const size_t p0 = hpool.pinned(), got = hpool.release((size_t)-1);
        if (!got) return PR::EMPTY;
        snprintf(b, sizeof b, "%.1f GB of free archive slabs returned (pinned %.1f -> %.1f GB)", got / 1e9, p0 / 1e9, hpool.pinned() / 1e9);
        what = b;
        return PR::GAVE;
    }
    case fc_memp::SHRINK: {
        const size_t u0 = aused();
        const size_t got = shortage_free(step, [&](size_t& cost) {
            Conv* v = copy_victim(nullptr);
            if (!v) return false;
            cost = copy_bytes(*v);
            copy_leaves(v, "host memory pressure");
            return true;
        });
        shortage_cap = std::min(shortage_cap, aused());
        // only memory the machine got counts. Copies that left a block still in use give nothing yet: WAIT while there
        // are more copies, EMPTY when there are none
        if (!got) return shrank("the archive's guard") ? PR::GAVE : copy_victim(nullptr) ? PR::WAIT : PR::EMPTY;
        snprintf(b, sizeof b, "archive %.1f -> %.1f GB used, %.1f GB returned to the host", u0 / 1e9, aused() / 1e9, got / 1e9);
        what = b;
        return PR::GAVE;
    }
    case fc_memp::PREFIXES: {
        const size_t p0 = pinned_bytes, n0 = pins.size();
        const size_t got = shortage_free(step, [&](size_t& cost) {
            const size_t pb = pinned_bytes;
            if (!remove_pin("host memory pressure")) return false;
            cost = pb - pinned_bytes;
            return true;
        });
        // blobs of a dropped pin that a restored conversation shares now count in aused(): back under the budget
        if (pins.size() != n0) make_room(0, nullptr);
        if (!got) return shrank("the archive's guard") ? PR::GAVE : pins_to_drop() ? PR::WAIT : PR::EMPTY;
        snprintf(b, sizeof b, "%zu pinned prefixes dropped (%.2f -> %.2f GB), %.1f GB returned to the host", n0 - pins.size(), p0 / 1e9,
                 pinned_bytes / 1e9, got / 1e9);
        what = b;
        return PR::GAVE;
    }
    case fc_memp::NGRAM: {
        // the table goes only after the archive and the pinned beginnings: copies can be left when several waits in a
        // row led here, or when one was written since
        if (copy_victim(nullptr)) {
            const PR r = shortage_step(fc_memp::SHRINK, step, what);
            return r == PR::GAVE ? PR::GAVE : PR::WAIT;
        }
        if (pins_to_drop()) {
            const PR r = shortage_step(fc_memp::PREFIXES, step, what);
            return r == PR::GAVE ? PR::GAVE : PR::WAIT;
        }
        const int r = table_unlock();
        if (r == 0) return PR::EMPTY;
        if (r < 0) {
            if (!unlock_wait_logged)
                fprintf(stderr, "[fastcore] host memory pressure: stage 5 waits for the prompts in flight\n");
            unlock_wait_logged = true;
            return PR::WAIT;
        }
        what = "n-gram table to the page cache, its pinned copy goes back in the background";
        return PR::GAVE;
    }
    }
    return PR::EMPTY;
}

inline void FE::answer_shortage() {
    const double now = fc_memp::now_s();
    if (now - shortage_last < 0.5) return;  // (fc_mem_guard and fc_archive_more both step it: at most twice a second)
    shortage_last = now;
    if (!mp.config().on) return;
    fc_memp::Monitor::get().start();
    const fc_memp::Reading r = fc_memp::Monitor::get().last();
    const fc_memp::Policy::Event ev = mp.step(r, now);
    if (ev.to < ev.from) {
        fprintf(stderr, "[fastcore] host memory pressure: calm for %.0f s, stage %d -> %d (%s)%s; %s\n",
                mp.config().recover_s * mp.recover_mult(), ev.from, ev.to, fc_memp::stage_name(ev.to),
                ev.to == 0 ? ": growth resumes" : "", fc_memp::describe(r).c_str());
        if (ev.to == 0) { shortage_held = false; shortage_cap = SIZE_MAX; unlock_wait_logged = false; shortage_held_before = SIZE_MAX; }
        if (ev.from == fc_memp::NGRAM && unlock_state.load())
            fprintf(stderr, "[fastcore] host memory pressure: the n-gram table stays in the page cache until the next start\n");
    }
    // a small deficit with no stalls and no swap-in: shed what it asks for, not a whole step
    const size_t step = ev.f.deficit_only ? std::min((size_t)mp.config().step, (size_t)ev.f.deficit + ((size_t)1 << 30))
                                          : (size_t)mp.config().step;
    for (int guard = 0; mp.act_due() && guard < 8; guard++) {
        const int s = mp.stage();
        if (s > fc_memp::NONE) fc_memp::g_stage().store(std::max(fc_memp::g_stage().load(), s));  // (holding before the action)
        std::string what;
        const PR res = shortage_act(s, step, what);
        const bool was_exh = mp.exhausted();
        mp.acted(now, res);
        if (res == PR::GAVE)
            fprintf(stderr, "[fastcore] host memory pressure: stage %d (%s): %s; %s\n", s, fc_memp::stage_name(s), what.c_str(),
                    fc_memp::describe(r).c_str());
        else if (mp.exhausted() && !was_exh)
            fprintf(stderr, "[fastcore] host memory pressure: stage %d, nothing left to give back (%s)\n", s, fc_memp::describe(r).c_str());
    }
    fc_memp::g_stage().store(mp.stage());
}
