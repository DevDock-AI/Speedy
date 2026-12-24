// Which way the cards exchange data while decoding: timed on real steps.
// A part of the session: included once, by session_tmp.cpp.

// FC_DECODE_COMM=auto: whether the cards exchange data directly or through host memory while decoding is decided by
// timing real steps of this model on this computer, once for one sequence and once for a batch. Timing the exchange
// alone misleads: on some boards direct writes slow down the work beside them (measured on three RTX 3090: 2.1 to 2.8
// times faster alone, yet 9 to 30 % slower in real steps). Both ways give the same tokens, so both time the same work: a
// fixed made-up prompt, the best token, no lookup drafts. Afterwards everything is forgotten, and the host buffers are
// freed when the direct way wins both.
static void decode_calibrate(FE* e, const char* model_dir, const std::string& extra) {
    const auto t0 = std::chrono::steady_clock::now();
    const int steps = std::max(4, options().exchange_timing_steps), warm = std::max(2, options().exchange_timing_warm);
    const double margin = options().exchange_timing_margin;
    // Rounds with one part each way, the median of each; host memory only when it is faster by the margin and wins at
    // least 3 of 4 rounds. Step times come in phases that last whole runs (9.3 or 12 ms for either way), so one part
    // each could pick the wrong way; where one way is really faster it wins every round.
    const int rounds = std::max(1, options().exchange_timing_rounds);
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };
    int hwins[2] = {0, 0};
    const int nbw = std::max(0, options().exchange_timing_batch);  // batched leg: 4 sequences (0: none)
    const int nb = e->many_slots && nbw >= 2 && (int)e->sl.size() >= nbw && !e->pipeline_engine ? nbw : 0;
    const std::string dkey = comm_decode_key(e->devs.data(), e->ng, e->comm.p2p, "QFN", model_dir, e->kmax, nb, steps, warm, margin, extra);
    {  // the start-up cache (comm_cache.h): the same cards, links, driver, build and model measured before
        DecodeCal dc;
        if (!e->comm.dcal_fresh && comm_decode_cache_get(dkey, dc)) {
            e->each([&](CardCore* w) { w->set_dpath(dc.x[0], dc.x[1]); }, "decode path");
            if (dc.x[0] == kXferP2P && dc.x[1] == kXferP2P) {
                e->each([&](CardCore* w) { w->free_dhost(); }, "decode path");
                comm_free_decode_host(e->comm);
            }
            e->comm.dxfer = dc.x[0];
            e->dc_path[0] = dc.x[0], e->dc_path[1] = dc.x[1];
            comm_decode_cache_log(dc);
            return;
        }
    }
    std::vector<int> ids(96);
    for (int i = 0; i < (int)ids.size(); i++) ids[i] = 1000 + (int)((i * 7919u + 13u) % 60000u);
    std::vector<int> out(64 * std::max(nb, 1)), cnt(std::max(nb, 1));
    const unsigned long long t0us = comm_now_us();  // (the busy check: GPU use by other processes since here)
    bool noisy = false;  // not cached: the pinning wait timed out (27B) or an extra leg failed
    CommBusyWatch bwatch(e->devs.data(), e->ng);  // (other processes' GPU use, polled after every leg: comm_cache.h)
    bwatch.start(comm_now_us());
    bool ok = true;
    // the lazy blocks backed before the legs: those the batched legs back are given back after them
    std::vector<unsigned long long> lazy_pre(e->ng);
    for (int r = 0; r < e->ng; r++) lazy_pre[r] = e->W[r]->ss_mapped_mask();
    // the dummy steps leave no trace in the expert cache (which groups are resident changes later outputs)
    e->each([&](CardCore* w) { w->ec_freeze(true); }, "decode calibration");
    // ms per step of one leg on path x (0 single, 1 batched); < 0: the leg could not run
    auto leg = [&](int x, bool batched, int xh = -1) -> double {  // xh: attention exchanges (-1: with x)
        const unsigned long long ls = comm_now_us();
        struct Poll { CommBusyWatch& w; unsigned long long t; ~Poll() { w.poll(t); } } poll{bwatch, ls};
        e->each([&](CardCore* w) { w->set_dpath(x, x, xh); }, "decode path");
        std::vector<int> slots;
        // lookup drafts on again for every slot that was started, whichever way this ends: the flag survives fc_reset
        struct Lk {
            FE* e;
            std::vector<int>& s;
            ~Lk() {
                for (int sl : s) fc_set_no_lookup(e, sl, 0);
                e->each([](CardCore* w) { w->lk_forget_k(); }, "lookup k reset");
            }
        } lk{e, slots};
        for (int i = 0; i < (batched ? nb : 1); i++) {
            std::vector<int> q = ids;
            q[0] += i;  // distinct prompts (no prefix reuse between the slots)
            if (fc_start3(e, q.data(), (int)q.size(), e->kmax, 0, 0) < 0) return -1.0;  // (returns the first token)
            const int sl = fc_last_slot(e);
            slots.push_back(sl);
            fc_set_no_lookup(e, sl, 1);
        }
        auto one = [&] {
            if (batched) fc_step_batch(e, slots.data(), (int)slots.size(), out.data(), cnt.data());
            else fc_spec_step(e, out.data());
        };
        for (int i = 0; i < warm; i++) one();
        e->drain();
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; i++) one();
        e->drain();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / steps;
        for (int sl : slots) fc_set_no_lookup(e, sl, 0);  // (before the reset; the guard repeats it harmlessly)
        fc_reset(e);
        return ms;
    };
    double tp[2] = {-1, -1}, th[2] = {-1, -1};
    int pick[2] = {kXferP2P, kXferP2P};
    for (int b = 0; b < (nb ? 2 : 1) && ok; b++) {
        std::vector<double> vp, vh;
        for (int r = 0; r < rounds && ok; r++) {
            const double p2 = leg(kXferP2P, b), h2 = leg(kXferHost, b);
            if (p2 < 0 || h2 < 0) ok = false;
            vp.push_back(p2), vh.push_back(h2);
            hwins[b] += h2 < p2;
        }
        if (!ok) break;
        tp[b] = median(vp), th[b] = median(vh);
        pick[b] = th[b] < (1.0 - margin) * tp[b] && hwins[b] >= rounds - rounds / 4 ? kXferHost : kXferP2P;
    }
    if (!ok) pick[0] = pick[1] = kXferP2P;
    if (!nb) pick[1] = pick[0];
    // when one case prefers host memory and the other does not, the steps run a mixture nobody has timed yet: two more
    // rounds time it, and it stays only if it still wins by the margin
    char mixed[200] = "";
    if (ok && nb && pick[0] != pick[1]) {
        const int b = pick[0] == kXferHost ? 0 : 1;
        // two pairs, direct and mixed in turn; the mixture must win both, because a single pair in a fast phase would
        // prove nothing
        std::vector<double> vm, vq;
        int mw = 0;
        for (int r = 0; r < 2 && ok; r++) {
            const double q2 = leg(kXferP2P, b), m2 = leg(kXferHost, b, 0);
            if (q2 < 0 || m2 < 0) ok = false;
            vq.push_back(q2), vm.push_back(m2);
            mw += m2 < (1.0 - margin) * q2;
        }
        const double mm = ok ? median(vm) : -1.0, mq = ok ? median(vq) : -1.0;
        const bool keep = ok && mw == 2;
        if (ok)
            snprintf(mixed, sizeof mixed, "; mixed pick: %s host memory with P2P attention exchanges %.2f ms/step vs P2P %.2f "
                     "(won %d/2): %s", b ? "batched" : "single sequence", mm, mq, mw, keep ? "kept" : "back to P2P");
        else  // (a part that did not run prints n/a)
            snprintf(mixed, sizeof mixed, "; mixed pick: %s host memory with P2P attention exchanges n/a (a leg failed): back "
                     "to P2P", b ? "batched" : "single sequence");
        if (!keep) pick[b] = kXferP2P;
        if (!ok) pick[0] = pick[1] = kXferP2P, ok = true, noisy = true;  // (a failed extra leg: P2P, not cached)
    }
    e->drain();
    e->each([&](CardCore* w) { w->ec_freeze(false); }, "decode calibration");
    // SPEEDY_FC_EC_VERIFY: the expert cache's slots right after the timing, whose steps must leave them as they were
    if (options().check_expert_cache) e->each([&](CardCore* w) { w->ec_verify("after calibration"); }, "ec_verify");
    e->each([&](CardCore* w) { w->set_dpath(pick[0], pick[1]); }, "decode path");  // (exchanges on host: both modes host)
    if (pick[0] == kXferP2P && pick[1] == kXferP2P) {  // the host candidates are not needed
        e->each([&](CardCore* w) { w->free_dhost(); }, "decode path");
        comm_free_decode_host(e->comm);
    }
    e->comm.dxfer = pick[0];
    e->dc_path[0] = pick[0], e->dc_path[1] = pick[1];
    fc_reset(e);
    // (no slot holds a conversation now. Blocks that were mapped only for the timing go back; experts that moved return
    // by themselves. Without memory for a part nothing is stored, see below)
    bool cs_added = false;  // (the bound slot's block among them: slot 0, always backed, is bound first)
    for (int r = 0; r < e->ng && e->cs < 64; r++) cs_added |= ((e->W[r]->ss_mapped_mask() & ~lazy_pre[r]) >> e->cs) & 1ull;
    if (cs_added) e->bind(0);
    e->job = [&](int r) {
        const unsigned long long add = e->W[r]->ss_mapped_mask() & ~lazy_pre[r];
        for (int s2 = 0; s2 < 64; s2++)
            if ((add >> s2) & 1ull) e->W[r]->ss_unmap(s2);
    };
    e->run("decode calibration: lazy blocks back");
    if (ok) {
        // not stored, so timed again at the next start: another program used the cards, or host memory won without all
        // rounds agreeing. A result for the direct way is always stored
        bool split = false;
        for (int b = 0; b < (nb ? 2 : 1); b++) split |= pick[b] == kXferHost && hwins[b] != rounds;
        std::string why;
        if (split || noisy || comm_cache_busy(e->devs.data(), e->ng, why, t0us, &bwatch)) {
            fprintf(stderr, "[comm] decode collectives: calibration not cached (%s)\n",
                    split ? "host pick not unanimous" : noisy ? "noisy: background pinning or a failed extra leg" : why.c_str());
        } else {
            DecodeCal dc;
            dc.x[0] = pick[0], dc.x[1] = pick[1];
            for (int b = 0; b < 2; b++) dc.tp[b] = tp[b], dc.th[b] = th[b];
            comm_decode_cache_put(dkey, dc);
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto nm = [](int x) { return x == kXferHost ? "pinned host memory" : "P2P SM stores"; };
    char bl[420] = "";
    if (nb) snprintf(bl, sizeof bl, "; batched (%d sequences): %s (P2P %.2f, host memory %.2f ms/step, host faster in %d/%d)", nb,
                     nm(pick[1]), tp[1], th[1], hwins[1], rounds);
    if (*mixed) strncat(bl, mixed, sizeof bl - strlen(bl) - 1);
    if (ok)
        fprintf(stderr, "[comm] decode collectives (FC_DECODE_COMM=auto, real decode steps, median of %d interleaved rounds of %d): single "
                        "sequence: %s (P2P %.2f, host memory %.2f ms/step, host faster in %d/%d)%s; calibration %.0f ms\n", rounds,
                steps, nm(pick[0]), tp[0], th[0], hwins[0], rounds, bl, ms);
    else
        fprintf(stderr, "[comm] decode collectives (FC_DECODE_COMM=auto): calibration could not run a decode step, P2P SM stores "
                        "(%.0f ms)\n", ms);
}
