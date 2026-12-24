// Loading: the plan for card and host memory, second tries, start of the engine, shutdown. A part of the session:
// included once, by session_tmp.cpp.

// the settings for drafts by confidence, as a part of the key under which the exchange timing is stored: empty at the
// defaults, so stored results stay valid; " conf 0" when off
static std::string conf_key(const CardCore* w) {
    if (!w->conf_on()) return " conf 0";
    if (w->conf_kmin() == 3 && w->conf_kmax() == 5 && std::fabs(w->conf_tau() - 0.60f) < 1e-6f) return "";
    char b[64];
    snprintf(b, sizeof b, " conf %d-%d-%.3f", w->conf_kmin(), w->conf_kmax(), w->conf_tau());
    return b;
}  // (below: it drives the engine through the C API)
// Access between the cards as the driver reports it, every ordered pair, nothing copied to check: for the modes without
// an exchange over all cards, and for KV in host memory on 4 cards before anything is loaded. FC_P2P=0: none.
static bool driver_access(const std::vector<int>& d) {
    if (!options().peer_access) return false;
    bool all = true;
    for (size_t a = 0; a < d.size() && all; a++)
        for (size_t b = 0; b < d.size(); b++) {
            int ok = 0;
            if (a != b && (cudaDeviceCanAccessPeer(&ok, d[a], d[b]) != cudaSuccess || !ok)) all = false;
        }
    (void)cudaGetLastError();
    return all;
}
// The automatic choice was TP on 4 cards, and the load ran out of card memory, which free memory alone does not
// foretell. A half-loaded engine cannot be taken apart here, so the same command starts again as a pipeline in a fresh
// process; what starts as a pipeline goes on to start. If that fails it returns, and the caller stops as before.
// Whether the prompt workers fit is decided before the KV pools exist (CardCore::set_d3_gate): each card says whether
// its pool has room for a worker's band. If one has not, every card gives the kept memory to its pool, and it does not
// lie idle later.
struct D3PreGate {
    std::mutex m;
    std::condition_variable cv;
    int n = 0, arrived = 0;
    bool off = false, done = false;
    std::vector<int> devs, unfit;
    std::vector<void*>* holds = nullptr;
};
static bool d3_pregate(void* c, int dev, bool fit) {
    D3PreGate* g = (D3PreGate*)c;
    std::unique_lock<std::mutex> lk(g->m);
    if (!fit) { g->off = true; g->unfit.push_back(dev); }
    if (++g->arrived >= g->n) { g->done = true; g->cv.notify_all(); }
    else g->cv.wait(lk, [g] { return g->done; });
    if (!g->off) return false;
    for (size_t r = 0; r < g->devs.size(); r++)
        if (g->devs[r] == dev && (*g->holds)[r]) {
            CUDA_CHECK(cudaSetDevice(dev));
            CUDA_CHECK(cudaFree((*g->holds)[r]));
            (*g->holds)[r] = nullptr;
        }
    return true;
}
static void start_again(const char* par, const char* tag, const char* msg);
static void start_again_as_pipeline() {
    start_again("pp", "1", "SPEEDY_FC_PAR=auto: tp could not start on these cards, restarting in pp (SPEEDY_FC_PAR=tp keeps the stop)");
}
// starts the process again with the same command line and environment, SPEEDY_FC_PAR=<par> and
// SPEEDY_FC_PAR_FALLBACK=<tag>; returns only when that failed, with a log line
static void start_again(const char* par, const char* tag, const char* msg) {
    static std::atomic_flag once = ATOMIC_FLAG_INIT;
    if (once.test_and_set()) fc_os::wait_forever();  // (another load thread is on it)
    fprintf(stderr, "[fastcore] %s\n", msg);
    fflush(stderr);
    std::vector<std::string> as = fc_stages::split_cmdline(fc_os::command_line());
    const std::vector<std::string> es = fc_stages::restart_env(fc_os::env_all(), par, tag);
    fc_log::drain();  // (the buffered lines before the new image replaces this one)
    if (as.size() > 1) fc_os::restart(as, es);
    const int err = errno;
    fc_log::resume();  // (still the old process: the buffered log again)
    fprintf(stderr, "[fastcore] the restart in %s failed: %s\n", par, strerror(err));
}
// A small card ran out of memory while loading: the half-loaded worker gives all back, and the plan goes one step lower.
// The context shrinks by 1/8 (not below 8,192), from the second try on also the number of slots (one card: 1, two: half)
// unless SPEEDY_FC_MAX_SEQS is set; a pool in host memory follows. At most 8 tries, then the clean exit 3. The caller
// loads new workers.
// Two cards: each gives its worker back (release_small), one takes the step (small_step) while the other waits, so both
// load again with the same context.
static size_t release_small(FE* e, int r) {
    (void)cudaGetLastError();
    const size_t freed = e->W[r] ? e->W[r]->release_failed_load(true) : 0;
    (void)fc_ws_release_dev(e->devs[r]);  // (the card's workspace reservations too: the next load reserves anew)
    e->W[r] = nullptr;  // (the object stays: no destructor; nothing points at it, its card entries are gone)
    return freed;
}
static void small_step(FE* e, bool drop_on, size_t freed) {
    const long long c0 = e->ctx;
    const int s0 = std::clamp(max_seqs_env(), 1, kMaxSlots);
    const bool slots_fixed = options().conversations.set;
    // the bytes that were missing when the expert budget stopped the load (g_small_short): the context goes down by at
    // least that much at once, and the slots stay. Without that number: one step of 1/8, and fewer slots from the second
    // try (fc_stages::small_retry_step)
    const long long short_b = g_small_short().exchange(0);
    g_small_abort().store(false);  // (both ranks are at the gate: the next attempt starts clean)
    CardCore::dt_meets_reset();      // (and so do the disk tier's meetings, a timed-out one too)
    const bool kvr = kv_ram_mode() && e->small_kv_tokens > 0;
    const int lazy1 = speedy::fastcore::slot_lazy_flag().load() ? 1 : s0;
    auto need = [&](long long c) {
        return fc_stages::small_need(lazy1, c, kvr ? fc_stages::small_kv_pool(s0, c, e->small_kv_tokens) : 0, e->ng);
    };
    const fc_stages::SmallRetry st = fc_stages::small_retry_step(c0, s0, e->small_tries, (double)short_b, slots_fixed, e->ng, need);
    const long long c1 = st.ctx;
    const int s1 = st.slots;
    const char* who = e->ng == 2 ? "on two cards" : "";
    if (st.stop) {
        // (prompt batch sizes the user set are not lowered, so they are named. SPEEDY_FC_DISK_PFB is not: its batch gets
        // its memory after the experts, as much as there is)
        const bool pfb_set = options().big_prompt_batches.set || options().biggest_prompt_batch.set;
        fprintf(stderr, "[fastcore] small-VRAM mode: out of device memory at load%s%s with context %lld and %d sequence slot%s, %s: the "
                "start is refused (lower --max-ctx or SPEEDY_FC_MAX_SEQS%s, or free memory on the cards)\n", *who ? " " : "", who, c0, s0,
                s0 > 1 ? "s" : "", e->small_tries >= 8 ? "8 retries done" : "no lower step left",
                pfb_set ? ", or the set SPEEDY_FC_PFB / SPEEDY_FC_PFB_BIG (the prefill batch buffers)" : "");
        fflush(stderr);
        fc_load_oom_exit("out of device memory at load");
    }
    // what was decided from the free memory at the start is decided again from what is free now, after both cards gave
    // their worker back: the block drafter (only switched off here, never on, and not when the user set it) and a split
    // by room (no --split, SPEEDY_FC_SMALL_SPLIT on)
    {
        std::vector<double> frs;
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            for (int d : e->devs) {
                size_t f = 0, t = 0;
                if (cudaSetDevice(d) != cudaSuccess || cudaMemGetInfo(&f, &t) != cudaSuccess) { frs.clear(); break; }
                frs.push_back((double)f);
            }
            (void)cudaSetDevice(cur);
        }
        (void)cudaGetLastError();
        if ((int)frs.size() == e->ng && (int)e->small_sizes.size() == e->ng) {
            const double fmin = *std::min_element(frs.begin(), frs.end());
            const double tot = e->small_sizes[fc_stages::smaller_card(e->small_sizes)];
            if (g_small_dfl() && !env_set("SPEEDY_FC_DFLASH") && !fc_stages::small_dfl(e->ng, tot, fmin)) {
                g_small_dfl() = false;
                fprintf(stderr, "[fastcore] small-VRAM mode: %.1f GiB free on the smaller card now (below the %.1f GiB line): MTP drafts instead "
                        "of DFlash2 from this retry on\n", fmin / 1073741824.0, fc_stages::small_dfl_line(e->ng) / 1073741824.0);
            }
            if (e->split_by_room) {
                const double fixed = fc_stages::small_need(s1, std::min<long long>(c1, 32768), 0, e->ng);
                std::vector<double> w = fc_stages::small_split(e->small_sizes, frs, fixed);
                if (w.empty()) w = default_group_weights(e->ng);
                const std::vector<Plan> np = make_plan(e->ng, w);
                bool same = np.size() == e->plans.size();
                for (size_t r = 0; same && r < np.size(); r++) same = np[r].gcard == e->plans[r].gcard;
                if (!same) {
                    e->plans = np;
                    fprintf(stderr, "[fastcore] small-VRAM mode: expert groups %.0f %% on GPU%d / %.0f %% on GPU%d from this retry on (room after "
                            "the %.1f GB part without experts: %.1f / %.1f GB)\n", w[0] / (w[0] + w[1]) * 100, e->devs[0],
                            w[1] / (w[0] + w[1]) * 100, e->devs[1], fixed / 1e9, std::max(0.0, frs[0] - fixed) / 1e9,
                            std::max(0.0, frs[1] - fixed) / 1e9);
                }
            }
        }
    }
    e->small_tries++;
    e->ctx = (int)c1;
    g_slots_pick() = s1;
    if (kv_ram_mode() && e->small_kv_tokens > 0) {  // (KV in host RAM: the pool's VRAM keys follow the slots' contexts)
        e->small_kv_tokens = std::min(e->small_kv_tokens, fc_stages::small_kv_pool(s1, c1, e->small_kv_tokens));
        set_kv_ram_plan(e->small_kv_tokens);
    }
    g_load_drop.begin(e->ng, drop_on, {"ple_embedding"});  // (the layer files are read again)
    fprintf(stderr, "[fastcore] small-VRAM mode: out of device memory at load%s%s (%.2f GB of VRAM given back%s); loading again in this "
            "process with the fit %s (retry %d of at most 8): context %lld -> %lld, %d -> %d sequence slot%s%s\n",
            *who ? " " : "", who, freed / 1e9, e->ng == 2 ? " by both ranks" : "",
            short_b > 0 ? ("lower by the " + std::to_string((long long)(short_b / 1048576)) + " MB per card the load was short + " +
                           std::to_string((long long)(fc_stages::kSmallRetryRoomB / 1048576)) + " MB of room").c_str() : "one step lower",
            e->small_tries, c0, c1, s0, s1, s1 > 1 ? "s" : "",
            kv_ram_mode() && e->small_kv_tokens > 0 ? (", KV pool in host RAM " + std::to_string(e->small_kv_tokens) + " tokens").c_str() : "");
    fflush(stderr);
}
static void small_load_retry(FE* e, int r, bool drop_on) { small_step(e, drop_on, release_small(e, r)); }
// The free memory of the smallest card. A server that is still ending holds some: waits up to 10 s while the free memory
// grows and is less than `need`, and longer while another program holds 1 GB or more on our cards.
static std::vector<double> free_bytes(const std::vector<int>& devs) {
    std::vector<double> v;
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    for (int d : devs) {
        size_t f = 0, t = 0;
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMemGetInfo(&f, &t));
        v.push_back((double)f);
    }
    CUDA_CHECK(cudaSetDevice(cur));
    return v;
}
static double wait_for_vram(const std::vector<int>& devs, double need, int* dmin) {
    double fmin = 1e30;
    *dmin = devs[0];
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    for (int d : devs) {
        size_t f = 0, t = 0;
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMemGetInfo(&f, &t));
        if ((double)f < fmin) { fmin = (double)f; *dmin = d; }
    }
    CUDA_CHECK(cudaSetDevice(cur));
    int flat = 0;
    for (int t = 0; t < 10 && need > fmin; t++) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        double f2 = 1e30;
        for (int d : devs) {
            size_t f = 0, tt = 0;
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaMemGetInfo(&f, &tt));
            f2 = std::min(f2, (double)f);
        }
        CUDA_CHECK(cudaSetDevice(cur));
        const bool rising = f2 > fmin + 256e6;
        fmin = f2;
        flat = rising || fc_gpu_others::big_holder(devs.data(), (int)devs.size()) ? 0 : flat + 1;
        if (flat >= 3) break;  // (three flat seconds with no such holder: nothing is exiting)
    }
    return fmin;
}
// the buffered engine log lines, written now (the server calls it before os._exit, which skips atexit; fc_log.h)
void fc_log_drain() { fc_log::drain(); }
// Room for a picture encoder on card dev: while less than `bytes` is free, the experts of that card used least move to
// host memory, as far as they can; they come back by themselves once the memory is free again. Call with the driver gate
// held (fc_drv::hold(true)), so no job runs. Returns the bytes free afterwards.
long long fc_vram_lend(void* p, int dev, long long bytes) {
    FE* e = (FE*)p;
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    CUDA_CHECK(cudaSetDevice(dev));
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    const size_t low = (size_t)options().vram_low_mb << 20;  // (the engine's own low mark stays free too)
    // one move has a limit (SPEEDY_FC_VRAM_STEP_MB): repeat until there is room or nothing moves. In pipeline mode the
    // stages move experts by themselves: nothing is lent, the caller sees what is free
    for (int pass = 0; !e->pipeline_engine && bytes > 0 && fr < (size_t)bytes + low && pass < 256; pass++) {
        size_t want = (size_t)bytes + low - fr, moved = 0;
        for (CardCore* w : e->W)
            if (w && w->device() == dev && want > 0) {
                const size_t m = w->vram_lend(want, "vision encoder");
                moved += m;
                want = m >= want ? 0 : want - m;
            }
        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        if (!moved) break;
    }
    CUDA_CHECK(cudaSetDevice(cur));
    return (long long)fr;
}
// `bytes` of every card stay free for another program from now on; 0: the engine uses all again. Between requests only.
// out: the smallest free bytes of a card, the experts that may be on the cards now, all of them
void fc_vram_hold(void* p, long long bytes, long long* out) {
    FE* e = (FE*)p;
    e->drain();
    fc_drv::hold(true);
    std::vector<int> devs;
    for (CardCore* w : e->W) {
        w->vram_hold((size_t)std::max(0LL, bytes));
        if (std::find(devs.begin(), devs.end(), w->device()) == devs.end()) devs.push_back(w->device());
    }
    for (int d : devs) fc_vram_lend(p, d, bytes);
    for (CardCore* w : e->W) w->vram_back();
    out[0] = -1;
    for (int d : devs) {
        const long long fr = fc_vram_lend(p, d, 0);
        out[0] = out[0] < 0 ? fr : std::min(out[0], fr);
    }
    fc_drv::hold(false);
    out[1] = out[2] = 0;
    for (CardCore* w : e->W) {
        long long v = 0, h = 0;
        w->expert_tiers(v, h);
        const CardCore::EcStats& s = w->ec_stats();
        out[1] += v + s.live_slots - (long long)((w->vram_lent() + GRP_BYTES - 1) / GRP_BYTES);
        out[2] += v + s.slots;
    }
}
void* fc_create(const char* model_dir, const char* devices, int max_t, const char* split_s) {
    fc_log::install();  // no log write may block a step (FC_LOG_ASYNC=0: off)
    (void)kv4_mode();  // the KV format (SPEEDY_FC_KV_BITS) before any plan sizes the pool
    fc_stages::Par par = fc_stages::Par::AUTO;
    bool pptp = false;
    std::string par_note;  // why the mode differs from the request (refusals)
    fc_stages::Par par_req = fc_stages::Par::AUTO;  // what SPEEDY_FC_PAR asked for
    bool d3_default = false;  // the 2-card D3 default was taken (its line comes after the card check)
    {  // SPEEDY_FC_PAR (pp_plan.h): auto (default: tp or pp, from the measured links below), tp, pp (prompts and
       // replies go through the cards layer by layer) or pp_prefill (long prompts go to prompt workers, decoding is tp;
       // refused below SPEEDY_FC_PP_A_MIN_GB per card)
        std::string err;
        if (!fc_stages::parse_par(options().parallel_mode, &par, &err, true)) { fprintf(stderr, "fastcore: %s\n", err.c_str()); return nullptr; }
        par_req = par;
        g_cp_peer = cp_peer_ok(split(devices && *devices ? devices : "0,1,2", ','));
        g_cp_host = !g_cp_peer && split(devices && *devices ? devices : "0,1,2", ',').size() == 2 && options().prompt_workers_through_host.or_(fc_os::windows_rules()) != 0;
        g_cp_ok = g_cp_peer || g_cp_host;
        if (g_cp_host)
            fprintf(stderr, "[fastcore] 2 cards without peer access: D3 exchanges through pinned host memory (SPEEDY_FC_CP_HOST=0: plain TP2)\n");
        // Qwen4-35B-A3B on 2 cards: decoding is tp, and prompts with at least SPEEDY_FC_CP_MIN_TOKENS new tokens go to
        // two workers that split them by position. Shorter ones, and all that the workers cannot do, run as tp.
        // SPEEDY_FC_PAR=tp: no workers; SPEEDY_FC_PP_CP=0: split by layers.
        if (par == fc_stages::Par::AUTO && !kv_ram_mode() && split(devices && *devices ? devices : "0,1,2", ',').size() == 2 && !g_cp_ok)
            fprintf(stderr, "[fastcore] 2 cards without peer access (or FC_P2P=0): plain TP2 (D3 needs P2P)\n");
        // long contexts on 2 cards: no workers above SPEEDY_FC_CP_AUTO_CTX, because they take about 4.5 GB per card from
        // the KV pool (24 GB cards: 0.89M tokens and not 1.63M, too few for one conversation of 1M). With
        // SPEEDY_FC_PP_CP=0 none above 262,144: the stages would need rows for the whole context.
        // SPEEDY_FC_PAR=pp_prefill forces them
        const bool ndev2 = split(devices && *devices ? devices : "0,1,2", ',').size() == 2;
        const long long cp_auto = options().prompt_workers_context, ctx_c = std::min<long long>(max_t, MODEL_CTX);
        const bool mode_a = options().prompt_workers.or_(1) == 0;
        // experts with 6 bits (12.4 GB per card on 2 cards): a worker does not fit beside them (5.7 GB free, 8.8 GB
        // needed). Without workers from the start the KV pool gets that memory. SPEEDY_FC_PAR=pp_prefill forces them
        auto int6_experts = [&] {
            if (!model_dir) return false;
            SafeTensors pst;
            // (layer 0's experts file holds the tag: only its header; other layouts: every file as the
            // main listing below)
            const std::string e0 = std::string(model_dir) + "/experts-00.safetensors";
            if (std::vector<std::string> names; fc_os::file_readable(e0)) pst.open(e0);
            else if (fc_os::dir_list(model_dir, names)) {
                for (const std::string& n : names) {
                    if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors" && n.rfind("mtp", 0) != 0) pst.open_scanned(std::string(model_dir) + "/" + n, "fastcore: ");
                }
            }
            return ckpt_int6(pst);
        };
        using choices::TwoCards;
        choices::TwoCardsIn two;
        two.kv_in_ram = kv_ram_mode();
        two.connected = g_cp_ok;
        two.context = ctx_c;
        two.longest = cp_auto;
        two.longest_staged = NATIVE_CTX;
        two.staged = mode_a;
        const bool choose = par == fc_stages::Par::AUTO && ndev2;
        const TwoCards plan2 = choose ? choices::two_cards(two, int6_experts) : TwoCards::NotConnected;
        if (choose && plan2 == TwoCards::LongContext) {
            par = fc_stages::Par::TP;
            par_note = "2-card default above a " + std::to_string(mode_a ? (long long)NATIVE_CTX : cp_auto) + "-token context: plain TP2";
            if (mode_a)
                fprintf(stderr, "[fastcore] 2 cards, context %lld > 262144 with SPEEDY_FC_PP_CP=0: plain TP2 (the pipeline stages "
                        "would hold K / V of the whole context; SPEEDY_FC_PAR=pp_prefill forces them)\n", ctx_c);
            else
                fprintf(stderr, "[fastcore] 2 cards, context %lld > %lld (SPEEDY_FC_CP_AUTO_CTX): plain TP2 (D3 would cost the KV pool "
                        "~4.5 GB per card; SPEEDY_FC_PAR=pp_prefill forces D3)\n", ctx_c, cp_auto);
        }
        if (choose && plan2 == TwoCards::WideExperts) {
            par = fc_stages::Par::TP;
            par_note = "2-card default with INT6 experts: plain TP2";
            fprintf(stderr, "[fastcore] 2 cards with INT6 experts: plain TP2 (D3's context-parallel workers do not fit next "
                    "to the INT6 experts; their VRAM goes to the KV pool; SPEEDY_FC_PAR=pp_prefill forces D3)\n");
        }
        if (choose && plan2 == TwoCards::PromptWorkers) {
            par = fc_stages::Par::PP_PREFILL;
            par_note = "2-card default: D3 (SPEEDY_FC_PAR=tp: plain TP2)";
            d3_default = true;  // (announced after the card-size check below, not before it)
        }
        // more than 3 cards: tp only when SPEEDY_FC_PAR=tp asks for it, since it is not proven there; where a fallback
        // would choose it, the start is refused
        const int ndev = (int)split(devices && *devices ? devices : "0,1,2", ',').size();
        auto refuse4 = [&](const char* what) {
            fprintf(stderr, "fastcore: %s; on %d cards the parallel mode is pp (pipeline stages): not started\n", what, ndev);
        };
        // PP x TP (SPEEDY_FC_PAR=pptp, opt-in): mode B whose stages are TP groups; from here on it runs mode B's paths
        if (par == fc_stages::Par::PPTP) { pptp = true; par = fc_stages::Par::PP; }
        if (par == fc_stages::Par::AUTO && kv_ram_mode() && ndev > kMaxTp) {  // (auto is pp on 5+ cards; checked here, before
            // anything is built: a late refusal tears down a half-built engine)
            fprintf(stderr, "fastcore: SPEEDY_FC_KV=ram is not supported by the pipeline stages, and on %d cards the parallel mode is "
                    "pp (pipeline stages): not started (use SPEEDY_FC_KV=vram)\n", ndev);
            return nullptr;
        }
        if (par == fc_stages::Par::PP && kv_ram_mode() && ndev > 3) {
            refuse4(pptp ? "SPEEDY_FC_PAR=pptp needs the KV in VRAM (SPEEDY_FC_KV=ram is not supported by the pipeline stages)"
                         : "SPEEDY_FC_PAR=pp needs the KV in VRAM (SPEEDY_FC_KV=ram is not supported by the pipeline stages)");
            return nullptr;
        }
        if (par == fc_stages::Par::PP && kv_ram_mode()) {
            fprintf(stderr, "fastcore: SPEEDY_FC_PAR=pp needs the KV in VRAM (SPEEDY_FC_KV=ram is not supported by the pipeline stages): tp used\n");
            par = fc_stages::Par::TP;
            pptp = false;  // (the TP fallback must not keep the PP x TP set-up)
            par_note = "pp refused: SPEEDY_FC_KV=ram";
        }
        if (par == fc_stages::Par::PP_PREFILL && !options().prompt_stages_force) {
            // stages share the cards with the decoding: below SPEEDY_FC_PP_A_MIN_GB their memory comes from the experts,
            // and each stage then copies the rest of its experts per pass (3 x 24 GB: a prompt of 90K takes 18 to 37 s,
            // not 13, and a step 15.6 ms, not 11). Qwen4-35B-A3B is small enough: a stage's 8.3 GB of experts, half of
            // which the card has anyway, fit on 24 GB cards (SPEEDY_FC_PP_VIEW_RES)
            const double min_gb = options().prompt_stages_min_gb;
            // workers split by position, 2 cards, Qwen4: they need all experts on the cards (12 GB each), their own
            // memory (4.5 GB) and a band (4.1 GB at 262K), so a card below 20 GB would fail the check after the load
            // too. Refused here at once; the line says what is needed
            const bool d3 = ndev == 2 && split_by_position();
            int xi = -1;
            for (auto& x : split(devices && *devices ? devices : "0,1,2", ',')) {
                xi++;
                cudaDeviceProp pr;
                if (cudaGetDeviceProperties(&pr, std::stoi(x)) != cudaSuccess) { (void)cudaGetLastError(); continue; }
                // SPEEDY_FC_TEST_VRAM_GB, a test, counts here too, so that a pretended small card goes the way of a real
                // one
                pr.totalGlobalMem = (size_t)vram_total_for_mode((double)pr.totalGlobalMem, xi);
                if (!choices::holds_prompt_worker((double)pr.totalGlobalMem, min_gb) && d3) {
                    // (the context as fc_create resolves it, max_t <= 0 = the native one)
                    const long long cc = cp_ctx_of(std::min<long long>(max_t > 0 ? max_t : NATIVE_CTX, MODEL_CTX));
                    fprintf(stderr, "[fastcore] D3 off: GPU%s has %.1f GB, below the %.0f GB per card D3 needs (SPEEDY_FC_PP_A_MIN_GB): next to "
                            "the TP rank with every expert resident, each card's context-parallel worker needs %.2f GB + a %.2f GB band "
                            "(in the KV pool when the pool can lend it, else its own). "
                            "Plain TP2 (SPEEDY_FC_PP_A_FORCE=1 skips this check; the fit check after the load still applies)\n",
                            x.c_str(), pr.totalGlobalMem / 1e9, min_gb, worker_kept_bytes() / 1e9, worker_band_bytes(cc, ndev) / 1e9);
                    par = fc_stages::Par::TP;
                    par_note = "D3 off: cards below SPEEDY_FC_PP_A_MIN_GB";
                    break;
                }
                if (!choices::holds_prompt_worker((double)pr.totalGlobalMem, min_gb)) {
                    if (ndev > 3) {
                        refuse4("SPEEDY_FC_PAR=pp_prefill needs more memory per card (SPEEDY_FC_PP_A_MIN_GB)");
                        return nullptr;
                    }
                    fprintf(stderr, "fastcore: SPEEDY_FC_PAR=pp_prefill needs >= %.0f GB per card (GPU%s has %.1f GB; on smaller cards it is "
                            "slower than tp in prefill and decode): tp used (SPEEDY_FC_PP_A_FORCE=1 overrides)\n", min_gb, x.c_str(),
                            pr.totalGlobalMem / 1e9);
                    par = fc_stages::Par::TP;
                    break;
                }
            }
        }
        if (d3_default && par == fc_stages::Par::PP_PREFILL)  // (only when the cards keep it)
            fprintf(stderr, "[fastcore] 2 cards: TP2 decode + context-parallel prefill of long prompts (D3; SPEEDY_FC_PAR=tp: plain TP2)\n");
        if (par == fc_stages::Par::PP_PREFILL && kv_ram_mode() && ndev > 3) {
            refuse4("SPEEDY_FC_PAR=pp_prefill needs the KV in VRAM (SPEEDY_FC_KV=ram is not supported by the stages)");
            return nullptr;
        }
        if (par == fc_stages::Par::PP_PREFILL && kv_ram_mode()) {
            fprintf(stderr, "fastcore: SPEEDY_FC_PAR=pp_prefill needs the KV in VRAM (SPEEDY_FC_KV=ram is not supported by the stages): tp used\n");
            par = fc_stages::Par::TP;
        }
    }
    FE* e = new FE();
    const std::string model = model_dir;
    for (auto& x : split(devices && *devices ? devices : "0,1,2", ',')) e->devs.push_back(std::stoi(x));
    e->ng = e->devs.size();
    std::vector<std::vector<int>> groups;  // PP x TP: the stages' cards
    if (pptp) {
        std::string err;
        groups = pptp_groups(e->devs, &err);
        for (auto& g : groups)
            for (int d : g)
                if (std::find(e->devs.begin(), e->devs.end(), d) == e->devs.end()) err = "SPEEDY_FC_PP_MAP names GPU" + std::to_string(d) + ", not in the devices";
        if (groups.empty() || !err.empty()) { fprintf(stderr, "fastcore: %s\n", err.c_str()); delete e; return nullptr; }
    }
    const bool forced = par != fc_stages::Par::AUTO;
    const bool user_par = par_req != fc_stages::Par::AUTO;  // SPEEDY_FC_PAR itself, not a 2-card default
    const bool box = box_report_wanted(e->devs, pptp);  // (remote diagnosis: 4+ cards, PP x TP, SPEEDY_FC_BOX_REPORT=1)
    // tp runs on 2 to 4 cards (on 4 the automatic choice needs proven access between them); with prompt stages on 2 or 3
    if (!forced && e->ng > kMaxTp) par = fc_stages::Par::PP;
    const int tp_max = par == fc_stages::Par::PP_PREFILL ? 3 : kMaxTp;
    const int tp_min = par == fc_stages::Par::TP || !forced ? 1 : 2;  // the model fits one card: a 1-rank TP plan
    if ((par == fc_stages::Par::PP && (e->ng < 2 || e->ng > 16)) || (par != fc_stages::Par::PP && (e->ng < tp_min || e->ng > tp_max))) {
        fprintf(stderr, "fastcore: %s GPUs required (%d given)\n", par == fc_stages::Par::PP ? "2 to 16" : tp_max == 3 ? (tp_min == 1 ? "1 to 3" : "2 or 3") : (tp_min == 1 ? "1 to 4" : "2 to 4"), e->ng);
        delete e;
        return nullptr;
    }
    fc_diag::install_fatal_handler();  // a native backtrace on SIGSEGV & co. , then Python's faulthandler
    {  // the first CUDA call: a clear message when CUDA cannot be used (an old process on the GPUs, a driver error)
        int nd = 0;
        const cudaError_t ce = cudaGetDeviceCount(&nd);
        if (ce != cudaSuccess) { fc_diag::explain_start_failure("cudaGetDeviceCount", ce); delete e; return nullptr; }
    }
    {  // one fastcore process per GPU (gpu_guard.h)
        const std::string busy = fc_gpu_guard::acquire(e->devs);
        if (!busy.empty()) { fprintf(stderr, "fastcore: %s\n", busy.c_str()); delete e; return nullptr; }
    }
    // (KV in host memory needs tp. With 4 cards the automatic choice is refused here, before anything is built, when the
    // driver reports no access between them; the check with real data can still refuse it later)
    if (!forced && e->ng == kMaxTp && kv_ram_mode() && !driver_access(e->devs)) {
        fprintf(stderr, "fastcore: SPEEDY_FC_KV=ram is not supported by the pipeline stages, and on 4 cards without peer access between "
                "all of them the parallel mode is pp (pipeline stages): not started (use SPEEDY_FC_KV=vram, or SPEEDY_FC_PAR=tp)\n");
        delete e;
        return nullptr;
    }
    if (box) fputs(box_report(e->devs).c_str(), stderr);
    fputs(cuda_code_summary(e->devs).c_str(), stderr);
    {  // LAZY module loading (CUDA started by another library first, e.g. torch for --vision): load our kernels now
        double ps = 0;
        const int np = preload_kernels(e->devs, &ps);
        if (np >= 0 && np < 200)  // (a stripped library: only the exported kernels were found)
            fprintf(stderr, "[fastcore] warning: CUDA module loading is LAZY and only %d engine kernels could be listed (a stripped "
                    "library?): the others load at their first launch; set CUDA_MODULE_LOADING=EAGER to avoid it\n", np);
        if (np >= 0)
            fprintf(stderr, "[fastcore] CUDA module loading is LAZY (CUDA was started before the engine, e.g. by the vision "
                    "encoder): %d engine kernels loaded on every card now (%.1f s), not at their first launch while serving "
                    "(SPEEDY_FC_PRELOAD=0: off)\n", np, ps);
        else if (np == -2)
            fprintf(stderr, "[fastcore] warning: CUDA module loading is LAZY and the engine's kernels could not be listed "
                    "(no symbol table): they load at their first launch; set CUDA_MODULE_LOADING=EAGER to avoid it\n");
    }
    // Qwen 3.8 Flash-Next: more than its 262,144 positions only with YaRN and KV in host memory (SPEEDY_FC_KV=ram), up
    // to 262,144 x the factor (SPEEDY_FC_YARN, else context / 262,144), 4M at most
    if (MODEL_CTX > NATIVE_CTX && env_set("SPEEDY_FC_YARN") && yarn_factor() > 0)
        fprintf(stderr, "fastcore: SPEEDY_FC_YARN=%g: YaRN on top of the native 1,048,576 positions (original context 1,048,576); "
                "none is needed up to 1M\n", yarn_factor());
    if (MODEL_CTX > NATIVE_CTX && max_t > MODEL_CTX) {  // Qwen4: native up to 1M, KV in VRAM; no YaRN above it
        fprintf(stderr, "fastcore: context %d > %d (the model's positions): context %d used\n", max_t, MODEL_CTX, MODEL_CTX);
        max_t = MODEL_CTX;
    }
    if (max_t > MODEL_CTX) {  // (Flash-Next only: the Qwen4 build is clamped just above)
        if (!kv_ram_mode()) {
            // (with the room it saw: the smallest card's free VRAM and the fit's per-card estimate, tp_fixed_need)
            int dm = e->devs[0];
            const double fr = wait_for_vram(e->devs, 0.0, &dm);  // (need 0: no wait)
            const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
            fprintf(stderr, "fastcore: context %d > %d (YaRN) needs SPEEDY_FC_KV=ram (the KV pool in host RAM): context %d used. "
                    "Smallest card GPU%d: %.1f GB free; with the KV in VRAM on %d card%s with %d sequence slots the %d-token "
                    "context needs about %.1f GB per card (dense weights, slot state, KV, buffers; experts can stay in host RAM); "
                    "the context fit (SPEEDY_FC_CTX_FIT, on by default) lowers it further when that does not fit\n",
                    max_t, NATIVE_CTX, NATIVE_CTX, dm, fr / 1e9, n, n > 1 ? "s" : "", S, NATIVE_CTX,
                    fc_stages::tp_fixed_need(n, S, NATIVE_CTX) / 1e9);
            max_t = NATIVE_CTX;
        } else {
            max_t = std::min(max_t, 4 * 1024 * 1024);
            if (!env_set("SPEEDY_FC_YARN")) set_yarn_factor((double)max_t / NATIVE_CTX);
            if (yarn_factor() > 0) max_t = std::min<long long>(max_t, (long long)(yarn_factor() * NATIVE_CTX));
            else fprintf(stderr, "fastcore: context %d with SPEEDY_FC_YARN off: positions above %d are outside the trained range\n", max_t, NATIVE_CTX);
        }
    }
    e->ctx = max_t > 0 ? max_t : NATIVE_CTX;
    e->kmax = options().mtp_drafts;
    // One card below 18 GiB (fc_stages::small_vram_pick): first the slots, the most of 4, 2 or 1 whose memory without
    // experts fits at min(context, 32K), then the context, planned below. SPEEDY_FC_MAX_SEQS set: that many slots.
    // SPEEDY_FC_SMALL_VRAM=0: the rules for big cards. Decided anew for each engine.
    g_small_card() = false;
    g_small_dfl() = false;
    g_slots_pick() = 0;
    g_small_short().store(0);  // (no shortfall or abort left from an engine made before)
    g_small_abort().store(false);
    CardCore::dt_meets_reset();
    std::vector<double> small_weights;  // the mixed pair's expert-group weights (empty: default)
    {
        const bool q4 = shape::Built::kSmallCards;
        test_vram_log("[fastcore] ", stderr);  // (every card's size, ignored entries named)
        // (two cards: the smaller card decides; its size, free memory and index. 
        // the reduction is fc_stages::smaller_card)
        std::vector<double> tots;
        for (int i = 0; i < e->ng; i++) {
            cudaDeviceProp pr{};
            const bool okp = cudaGetDeviceProperties(&pr, e->devs[i]) == cudaSuccess;
            (void)cudaGetLastError();
            tots.push_back(vram_total_for_mode(okp ? (double)pr.totalGlobalMem : 0.0, i));
        }
        const int ism = fc_stages::smaller_card(tots);
        const double tot = tots[ism];
        const int dsm = e->devs[ism];
        e->small_tries = 0;
        double fr = 0;
        // (two cards: plain TP2, or auto, which the pick keeps on TP2 in small mode: PP2 has no Qwen4 decode path)
        const bool plain_tp = fc_stages::small_plain_tp(par, pptp);
        if (q4 && e->ng <= 2 && (e->ng == 1 || plain_tp) && fc_stages::small_card(e->ng, tot)) {
            int dm = e->devs[0];
            fr = wait_for_vram(e->devs, fc_stages::small_fixed(1, std::min<long long>(e->ctx, 32768), e->ng), &dm);
        }
        const fc_stages::SmallPick sp = fc_stages::small_vram_pick(q4, options().small_cards.or_(1) != 0, e->ng, kv_ram_mode(), tot, fr,
                                                                 e->ctx, options().conversations.set ? options().conversations.or_(16) : 0,
                                                                 plain_tp);
        if (sp.on) {
            e->small = true;
            g_small_card() = true;
            g_small_dfl() = sp.dflash;
            g_slots_pick() = sp.slots;
            const int S = std::clamp(max_seqs_env(), 1, kMaxSlots);
            // (every card with its own size and free memory; the fit plans against the
            // smallest free value, which may be the bigger card's)
            std::string who;
            std::vector<double> frs;
            {
                int cur = 0;
                CUDA_CHECK(cudaGetDevice(&cur));
                for (int i = 0; i < e->ng; i++) {
                    size_t f = 0, t = 0;
                    CUDA_CHECK(cudaSetDevice(e->devs[i]));
                    CUDA_CHECK(cudaMemGetInfo(&f, &t));
                    frs.push_back((double)f);
                    char b[96];
                    snprintf(b, sizeof b, "%sGPU%d %.1f GiB (%.1f GiB free)", i ? ", " : "", e->devs[i], tots[i] / 1073741824.0, f / 1073741824.0);
                    who += b;
                }
                CUDA_CHECK(cudaSetDevice(cur));
            }
            if (e->ng == 2) {
                const int fi = frs[1] < frs[0] ? 1 : 0;
                char b[160];
                snprintf(b, sizeof b, "; the fit plans each card against GPU%d's free memory (the smaller)", e->devs[fi]);
                who = "two cards in TP2: " + who + b;
            }
            fprintf(stderr, "[fastcore] small-VRAM mode: %s: routed experts in pinned host RAM, the hot "
                    "ones cached on the card (slower decode than a 24 GB card); %d sequence slot%s%s, %s, %s, expert cache decay %g / "
                    "%d copies per launch (SPEEDY_FC_SMALL_VRAM=0: off)\n", who.c_str(), S,
                    S > 1 ? "s" : "", options().conversations.set ? " (SPEEDY_FC_MAX_SEQS)" : "",
                    kv_ram_mode() ? "KV in host RAM (SPEEDY_FC_KV=ram), the context and the pool's VRAM keys fitted next" : "the context fitted next",
                    // (on a 16 GB-class card the line names where SPEEDY_FC_DFLASH=1 pays)
                    !env_int("SPEEDY_FC_DFLASH", dfl_default()) ? (env_set("SPEEDY_FC_DFLASH") ? "MTP drafts (SPEEDY_FC_DFLASH=0)"
                                                               : fc_stages::small_dfl_code_hint(e->ng, fr)
                                                                   ? "MTP drafts (DFlash2 off: faster on prose here; SPEEDY_FC_DFLASH=1 is faster on English code and math)"
                                                                   : "MTP drafts (DFlash2 off)")
                    : sp.dflash ? (env_set("SPEEDY_FC_DFLASH") ? "DFlash2 drafter (SPEEDY_FC_DFLASH=1)" : "DFlash2 drafter (SPEEDY_FC_DFLASH=0: MTP)")
                    : "DFlash2 drafter on (SPEEDY_FC_DFLASH=1)",
                    env_double("SPEEDY_FC_EC_DECAY", 0.99), env_int("SPEEDY_FC_EC_COPIES", 64));
            // two unequal cards, no split by the user: the experts are divided by the room each has beside all else
            // (fc_stages::small_split; SPEEDY_FC_SMALL_SPLIT=0: half and half)
            e->small_sizes = tots;
            e->split_by_room = e->ng == 2 && !(split_s && *split_s) && options().small_cards_split != 0;
            if (e->split_by_room) {
                const double fixed = fc_stages::small_need(S, std::min<long long>(e->ctx, 32768), 0, e->ng);
                small_weights = fc_stages::small_split(tots, frs, fixed);
                if (!small_weights.empty())
                    fprintf(stderr, "[fastcore] small-VRAM mode, mixed pair: expert groups %.0f %% on GPU%d / %.0f %% on GPU%d (room after the "
                            "%.1f GB part without experts: %.1f / %.1f GB; SPEEDY_FC_SMALL_SPLIT=0: even, --split sets it)\n",
                            small_weights[0] * 100, e->devs[0], small_weights[1] * 100, e->devs[1], fixed / 1e9,
                            std::max(0.0, frs[0] - fixed) / 1e9, std::max(0.0, frs[1] - fixed) / 1e9);
            }
        } else if (options().small_cards.set || test_vram_any()) {  // the flags have no effect here: say why
            fprintf(stderr, "[fastcore] small-VRAM mode off: %s; SPEEDY_FC_SMALL_VRAM / SPEEDY_FC_TEST_VRAM_GB have no effect\n", sp.why);
        }
    }
    // expert groups per card: the split (one weight per GPU), else the default for the GPU count (3: 176,160,176)
    std::vector<double> wts = default_group_weights(e->ng);  // (one weight per GPU: 4 cards equal)
    if (!small_weights.empty()) wts = small_weights;  // a mixed pair in small mode
    if (split_s && *split_s) {
        std::vector<double> v;
        for (auto& x : split(split_s, ',')) v.push_back(std::stod(x));
        if ((int)v.size() == e->ng) wts = v;
        else fprintf(stderr, "fastcore: split %s has %zu weights for %d GPUs: default split used\n", split_s, v.size(), e->ng);
    }
    auto t0 = std::chrono::steady_clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    if (!open_model(e->st, model, "fastcore: ")) { fprintf(stderr, "fastcore: cannot open %s\n", model_dir); delete e; return nullptr; }
    if (const std::string bad = ckpt_dims_mismatch(e->st); !bad.empty()) {
        fprintf(stderr, "fastcore: %s\n", bad.c_str());
        delete e;
        return nullptr;
    }
    ckpt_format_init(e->st);  // the group size (INT6 checkpoint) before anything is sized
    fc_stages::ckpt_nf4() = fc_stages::ckpt_nf4_of(e->st) || (ckpt_int6(e->st) && e->st.has("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"));  // plan bytes (NF4 / kf tag on any layer, INT6)
    fc_stages::ckpt_grp_bytes() = (double)g_grp_bytes;  // one source (core.hpp GRP_BYTES4 / GRP_BYTES6)
    disk_tier_config() = DiskTierCfg{};  // (this engine's: no plan yet)
    disk_tier_config().model_dir = model;
    open_model_mtp(e->mst, model);
    open_mtp_ft(e->mst, model);
    // The n-gram table with 8 bits (ngram_int8.safetensors, tools/convert_ngram_int8.py) is used when the model has it:
    // 51.8 GB of host memory and not 102.4, with a smaller loss than two runs differ. SPEEDY_FC_NGRAM=bf16: the full
    // one, int8: only this one, q6: a copy with 6 bits (tools/convert_ngram_lowbit.py; ngram_fmt.h).
    const char* ngv = options().ngram_table;
    // (unset: the INT8 table when present, else a low-bit copy when that is the only one, else BF16)
    const int ngf = ngram_fmt_env(ngv, [&](int f) {
        return e->st.has("model.language_model.layers.1.ple.ple_embedding." + ngram_tensor(f, 0));
    });
    CHECK(ngf >= 0, "SPEEDY_FC_NGRAM=%s: use bf16, int8, q6, q5 or q4g32", ngv ? ngv : "");
    CHECK(e->st.has("model.language_model.layers.1.ple.ple_embedding." + ngram_tensor(ngf, 0)), "%s",
          ngram_missing_msg(ngv, ngf).c_str());
    const bool ng8 = ngf != NG_BF16;  // (a quantized table: byte rows)
    e->ht.ngfmt = ngf;
    e->ht.ngrb = ngram_row_bytes(ngf);
    {
        const TensorInfo& emb = e->st.get("model.language_model.embed_tokens.weight");
        e->ht.embed = (const bf16*)pin_host(emb.data, emb.nbytes);
        const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = e->st.get(pe + ngram_tensor(ngf, i));
            const std::string se = ngram_shape_err(ngf, t.dtype, t.shape, NGRAM_ROWS);
            CHECK(se.empty(), "%s: %s", (pe + ngram_tensor(ngf, i)).c_str(), se.c_str());
            if (ng8) e->ht.ngram8.push_back((const uint8_t*)t.data);
            else e->ht.ngram.push_back((const bf16*)t.data);
        }
        if (ng8) e->ht.ngram8_file(e->st);  // (the mapping's file and offsets, for the disk tier's row reads)
        memcpy(e->ht.mult, e->st.get(pe + "layer_multipliers").data, 24);
        memcpy(e->ht.vsz, e->st.get(pe + "ngram_heads_vocab_sizes").data, 8 * PLE_HEADS);
        memcpy(e->ht.voff, e->st.get(pe + "ngram_heads_offsets").data, 8 * PLE_HEADS);
    }
    fprintf(stderr, "[fastcore %.0fs] tensors mapped, embed pinned\n", secs());
    {  // the plan for host memory (host_budget.h): first the experts (estimated), then the n-gram table, then the archive and pinned beginnings
        namespace hb = fc_hostbudget;
        hb::In& in = e->host_plan_in;
        in.tag = "[fastcore] ";
        in.qfn = true;
        in.total = (double)fc_hostmem::total();
        in.avail = (double)fc_hostmem::available(true);
        {
            const fc_hostmem::CgroupMem cg = fc_hostmem::cgroup_mem();
            in.cg_limit = cg.limit;
            in.cg_anon = cg.anon;
        }
        in.margin_now = (double)fc_hostmem::margin();
        if (options().host_reserve_gb.or_(-1.0) >= 0) in.reserve = options().host_reserve_gb.or_(-1.0) * 1e9;
        in.base = std::max(0.0, options().host_base_gb.or_(6.0)) * 1e9;
        in.fixed = (double)e->st.get("model.language_model.embed_tokens.weight").nbytes;
        // the two-stage head's pinned bf16 rows (one copy of the vocabulary rows per engine, ~1 GB)
        if (options().int4_head_candidates > 0) in.fixed += (double)VOCAB * H * 2;
        // the block drafter's page-locked tables and rows per slot count on every card, but only when it can load: not
        // with pipeline stages. They are given back after the load if it did not load
        if (env_int("SPEEDY_FC_DFLASH", dfl_default()) && !pptp && par != fc_stages::Par::PP) {  // (off on a small card)
            e->host_drafter_bytes = CardCore::dfl_host_bytes(options().block_rows_in_host_memory ? std::clamp(max_seqs_env(), 1, kMaxSlots) : 0,
                                               (int)e->devs.size());
            in.fixed += e->host_drafter_bytes;
        }
        std::vector<int> ud;
        for (int d : e->devs) if (std::find(ud.begin(), ud.end(), d) == ud.end()) ud.push_back(d);
        std::vector<double> fr;
        int cur = 0;
        CUDA_CHECK(cudaGetDevice(&cur));
        for (int d : ud) {
            size_t f = 0, t = 0;
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaMemGetInfo(&f, &t));
            fr.push_back((double)f);
        }
        CUDA_CHECK(cudaSetDevice(cur));  // (the current device as before)
        in.cards = (int)ud.size();
        in.experts = hb::qfn_expert_host_est(in.cards, fr, (double)GRP_BYTES);  // the checkpoint's group size
        if (fc_os::windows_rules()) {  // WDDM: what the cards may map of host memory, together about the adapters' non-local budget (DXGI);
           // every shared buffer is mapped into each card, so a card may have 90 % of the smallest limit / cards
           // (FC_WIN_PIN_CAP_GB: per card, 0: no limit)
            double bmin = 0;
            for (int d : ud) {
                cudaDeviceProp pr;
                if (cudaGetDeviceProperties(&pr, d) != cudaSuccess) { cudaGetLastError(); continue; }
                const double b = fc_os::card_host_budget(pr.luid);
                if (b > 0 && (bmin == 0 || b < bmin)) bmin = b;
            }
            const double user = options().windows_pin_cap_gb.set ? std::max(0.0, options().windows_pin_cap_gb.or_(0.0)) * 1e9 : -1;
            in.pin_cap = user >= 0 ? user : 0.9 * bmin / std::max(1, in.cards);
            fprintf(stderr, "[fastcore] WDDM: host memory the cards may map: %.1f GB per card (%s; non-local budget %.1f GB, %d cards)\n",
                    in.pin_cap / 1e9, user >= 0 ? "FC_WIN_PIN_CAP_GB" : "90 % of the budget / cards", bmin / 1e9, in.cards);
        }
        uintptr_t lo = ~(uintptr_t)0, hi = 0;
        const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = e->st.get(pe + ngram_tensor(ngf, i));
            lo = std::min(lo, (uintptr_t)t.data);
            hi = std::max(hi, (uintptr_t)t.data + t.nbytes);
        }
        in.ngram = (double)(hi - lo);
        in.ngram_user = options().ngram_pinned.set ? (options().ngram_pinned.or_(1) ? 1 : 0) : -1;
        in.ngram_can_map = ng8 || options().ngram_by_page_faults;  // (staged rows need a quantized table; BF16 only through HMM)
        in.arch_def = 48e9;
        in.pref_def = 8e9;
        if (options().archive_gb.set) in.arch_user = std::max(0.0, options().archive_gb.or_(48.0)) * 1e9;
        if (options().prefix_gb.set) in.pref_user = std::max(0.0, options().prefix_gb.or_(8.0)) * 1e9;
        in.arch_env = "SPEEDY_FC_KV_ARCHIVE_GB";
        in.pref_env = "SPEEDY_FC_PREFIX_GB";
        set_kv_ram_plan(-1);  // (a second engine in the process starts from the request again)
        if (kv_ram_mode()) {  // the KV pool in host memory, page-locked at the start
            const double w = (double)e->ctx, seats = (double)std::clamp(max_seqs_env(), 1, kMaxSlots);
            in.kv_tok = kv_ram_tok_bytes();
            in.kv_want = std::max(w, (double)kv_ram_tokens()) * kv_ram_tok_bytes();
            in.kv_seats = seats * w * kv_ram_tok_bytes();
            in.kv_one = w * kv_ram_tok_bytes();
        }
        double waited = 0;
        static std::vector<int> hb_devs;  // (busy(): a previous server alive on our cards)
        hb_devs = e->devs;
        e->hb = hb::plan_wait(in, [] { return (double)fc_hostmem::available(true); }, options().host_memory_wait_s, &waited,
                              [] { return fc_gpu_others::big_holder(hb_devs.data(), (int)hb_devs.size()); });
        if (waited > 0)
            fprintf(stderr, "[fastcore] host RAM plan: MemAvailable was short at start; waited %.0f s for it (FC_RAM_WAIT_S), now "
                    "%.1f GB\n", waited, in.avail / 1e9);
        e->table_locked = e->hb.ngram_pinned;
        if (in.kv_want > 0) set_kv_ram_plan((long long)(e->hb.kv / kv_ram_tok_bytes() + 0.5));
        for (auto& w : e->hb.warn) fprintf(stderr, "[fastcore] host RAM plan: warning: %s\n", w.c_str());
        if (const std::string h = fc_hostmem::page_file_hint((size_t)(e->hb.pinned + e->hb.archive + e->hb.prefix)); !h.empty())
            fprintf(stderr, "[fastcore] host RAM plan: warning: %s\n", h.c_str());
        {  // expert tiers: the RAM tier the host can pin for the cold experts (disk_tier.h), before the load
            fc_disktier::In& t = e->dt_in;
            t.total = in.total;
            t.avail = in.avail;
            t.cg_limit = in.cg_limit;
            t.cg_anon = in.cg_anon;
            if (options().host_reserve_gb.set) t.reserve = in.reserve;
            if (options().host_base_gb.set) t.base = in.base;
            t.pin_cap = in.pin_cap;
            t.fixed = in.fixed;
            t.pinned_other = e->hb.kv;  // (the SPEEDY_FC_KV=ram pool pinned at start)
            t.ngram = in.ngram;
            t.ngram_pinned = e->hb.ngram_pinned;
            // the disk tier's n-gram row cache (table not pinned), before the RAM tier is sized
            if (options().ngram_row_cache)
                t.ngram_rowcache = fc_disktier::ngram_rowcache_bytes((size_t)std::max(0, options().ngram_row_cache_mb) << 20, e->ht.ngrb);
            t.unit = (double)NGRP * (double)GRP_BYTES;
            // the MTP block's experts stay on the device and push as many trunk experts to the host
            const bool mtp_e = e->mst.has("mtp.layers.0.mlp.experts.gate_up_proj.weight_packed");
            t.cold = std::min((double)LAYERS * NE * t.unit, in.experts + (mtp_e ? (double)NE * t.unit : 0.0));
            // the floor : disk_tier.h floor_experts, rows = every slot's verify rows (MTP k = 2: 3 rows)
            t.floor = (double)fc_disktier::floor_experts(NE, TOPK, 3LL * std::clamp(max_seqs_env(), 1, kMaxSlots)) * t.unit;
            if (options().disk_tier_ram_gb.set) t.ram_cap = std::max(0.0, options().disk_tier_ram_gb.or_(0.0)) * 1e9;
            const fc_disktier::Out o = fc_disktier::plan(t);
            fprintf(stderr, "[fastcore] expert tiers (plan before the load): ~%lld routed experts host-backed (estimate, 40 trunk layers%s); "
                    "%s -> %lld in RAM, %lld on disk\n", o.n_cold, mtp_e ? " + the MTP block's VRAM" : "", fc_disktier::probe(t, o).c_str(),
                    o.n_ram, o.n_disk);
            fc_disktier::In tu = t;  // (the engine sizes its RAM tier from this plan, the cold experts unbounded:
            tu.cold = 1e15;          // the real count is known only after the expert budget)
            disk_tier_config().plan_tier = fc_disktier::plan(tu).tier;
            disk_tier_config().plan_floor = t.floor;
            disk_tier_config().open_room = fc_open::room(disk_tier_config().plan_tier, o.hb_rule, hb::eff_avail(in) - in.margin_now,
                                                         e->hb.ngram_pinned ? in.ngram : 0.0, e->hb.kv);
        }
    }
    // The n-gram table is copied into page-locked memory in the background while the workers load; the cards read it
    // there in a step, the host for prompts. Not page-locked (the plan, or SPEEDY_FC_NGRAM_PIN=0): a host thread reads
    // the rows from the file.
    std::vector<const char*> ng_host(128);
    // NUMA (several nodes): the n-gram table interleaved over the GPUs' nodes, cold experts on each GPU's node
    std::vector<int> ng_nodes;
    if (numa_nodes() > 1) {
        std::string nl;
        for (int d : e->devs) {
            const int nd = gpu_numa_node(d);
            nl += (nl.empty() ? "" : ", ") + std::string("GPU") + std::to_string(d) + " node " + std::to_string(nd);
            if (nd >= 0 && std::find(ng_nodes.begin(), ng_nodes.end(), nd) == ng_nodes.end()) ng_nodes.push_back(nd);
        }
        if (ng_nodes.empty()) ng_nodes = {-1};  // no GPU's node known: numa_place interleaves over all nodes
        fprintf(stderr, "[fastcore] NUMA: %s; cold experts on each GPU's node, n-gram table %s\n", nl.c_str(),
                ng_nodes[0] < 0 ? "interleaved over all nodes (GPU nodes unknown)"
                : ng_nodes.size() > 1 ? "interleaved over the GPUs' nodes" : "on the GPUs' node");
    }
    double ng_secs = 0;
    size_t ng_bytes = 0;
    std::promise<void> ng_prom;
    std::shared_future<void> ng_done = ng_prom.get_future().share();
    std::thread ng_th([&] {
        const double a = secs();
        uintptr_t lo = ~(uintptr_t)0, hi = 0;
        auto tens = [&](int i) -> const TensorInfo& {
            const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
            return e->st.get(pe + ngram_tensor(ngf, i));
        };
        for (int i = 0; i < 128; i++) {
            const TensorInfo& t = tens(i);
            lo = std::min(lo, (uintptr_t)t.data);
            hi = std::max(hi, (uintptr_t)t.data + t.nbytes);
        }
        size_t foff = 0;
        const std::string fpath = e->st.file_of((const void*)lo, &foff);
        // SPEEDY_FC_NGRAM_PIN=0: the table stays in the file, read through the page cache. With SPEEDY_FC_NGRAM_HMM=1
        // the cards read it there themselves, which needs NVIDIA's open kernel modules.
        // The plan went by the machine's size; now there must really be room beside the margin and the experts still to
        // come. If not, the file is used, and the load does not end for lack of memory.
        bool pinned = e->table_locked;
        // (SPEEDY_FC_KV=ram: + the pool's floor, one window; it is pinned after the table, and shrinks before the table goes)
        const size_t ng_next = std::max<size_t>(fc_hostmem::margin(), (size_t)e->host_plan_in.experts) + (size_t)std::max(0.0, e->host_plan_in.kv_one);
        if (pinned && fc_hostmem::available(true) < (hi - lo) + ng_next + ((size_t)2 << 30) && e->host_plan_in.ngram_can_map) {
            fprintf(stderr, "[fastcore] host RAM: MemAvailable %.1f GB at pinning time is short for the %.1f GB n-gram table "
                    "(+ %.1f GB for the experts or the margin, and a KV pool in RAM of one window): read from the page cache instead\n", fc_hostmem::available() / 1e9,
                    (hi - lo) / 1e9, ng_next / 1e9);
            pinned = false;
            e->table_locked = false;
        }
        if (!pinned) {
            // (the staged rows need no HMM: only SPEEDY_FC_NGRAM_HMM=1, where the GPU reads the mapping itself)
            int pma = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, e->devs[0]));
            CHECK(pma || !options().ngram_by_page_faults,
                  "SPEEDY_FC_NGRAM_HMM=1 needs GPU access to pageable host memory (HMM, NVIDIA open kernel modules)");
            // rows are read at random places, so nothing around them is read ahead: each row of 162 bytes would fetch
            // 128 KB (48 GB in 4 minutes)
            if (options().ngram_no_read_ahead)
                fc_os::map_ahead((void*)(lo & ~(uintptr_t)4095), hi - (lo & ~(uintptr_t)4095), fc_os::Ahead::Random);
        }
        char* pin = !pinned ? (char*)lo
                    : fpath.empty() ? pin_host((const void*)lo, hi - lo, 32, true, ng_nodes)
                                    : pin_host_file(fpath, foff, hi - lo, (const void*)lo, 32, ng_nodes);
        e->table_in_file.assign(128, nullptr);
        for (int i = 0; i < 128; i++) e->table_in_file[i] = (const char*)tens(i).data;  // (the file mapping: stage 5's page-cache path)
        if (pinned && ng8) e->table_copy = pin;
        for (int i = 0; i < 128; i++) {
            const char* h = pin + ((uintptr_t)tens(i).data - lo);
            void* dp = (void*)h;
            if (pinned) CUDA_CHECK(cudaHostGetDevicePointer(&dp, (void*)h, 0));
            if (ng8) e->ngd.q8[i] = (const uint8_t*)dp;
            else e->ngd.shard[i] = (const bf16*)dp;
            ng_host[i] = h;
        }
        e->ngd.is8 = ng8;
        e->ngd.fmt = ngf;
        ng_bytes = hi - lo;
        ng_secs = secs() - a;
        ng_prom.set_value();
    });
    // (4 cards: only for tp, asked for or possible because the driver reports access; the choice then checks real data.
    // The pipeline's stages and groups make their own)
    const bool comm_built = fc_stages::comm_wanted(e->ng, par, pptp, e->ng == 4 && !forced && driver_access(e->devs));
    // (SPEEDY_FC_TEST_TP4_WINDOW=err|stall, test only: the same on fewer cards, with a CUDA error or a stall in the window)
    const char* t4w = options().test_window_of_four;
    // the data check on 4 cards must not stop a computer that would run as a pipeline: after an error, or no progress
    // for SPEEDY_FC_RUN_TIMEOUT_S (0: no limit), the process starts again in that mode. KV in host memory has no such
    // way out
    const bool p4window = comm_built && !forced && !kv_ram_mode() && (e->ng == 4 || t4w);
    std::shared_ptr<std::atomic<bool>> p4done = std::make_shared<std::atomic<bool>>(false);
    if (p4window) {
        fc_set_load_oom_fallback(start_again_as_pipeline, true);
        const double tmo = options().stuck_card_s.or_(120.0);
        if (tmo > 0)
            std::thread([p4done, tmo, t4w] {
                const double lim = t4w && !strcmp(t4w, "stall") ? 5.0 : tmo;
                for (double t = 0; t < lim && !p4done->load(); t += 0.25) std::this_thread::sleep_for(std::chrono::milliseconds(250));
                if (p4done->load()) return;
                fprintf(stderr, "[fastcore] SPEEDY_FC_PAR=auto: the peer access check did not finish in %.0f s\n", lim);
                start_again_as_pipeline();
            }).detach();
    }
    if (comm_built) {
        e->comm = comm_create(e->ng, ARU_MAX * H, H);
        comm_enable_p2p(e->comm, e->devs.data());
        e->comm.dcal_want = true;  // decode collectives: timed on real decode steps at the end of fc_create (decode_calibrate)
        e->comm.pp_stages = par == fc_stages::Par::PP;  // (log text; auto picks below and says so there)
        if (p4window && t4w && !strcmp(t4w, "err")) CUDA_CHECK(cudaErrorUnknown);
        if (p4window && t4w && !strcmp(t4w, "stall")) for (;;) fc_os::nap_ms(1000);
        comm_select_path(e->comm, e->devs.data(), "SPEEDY_FC_COMM", true);  // probe + prefill transfer path (before the workers)
    }
    if (p4window) {
        p4done->store(true);
        fc_set_load_oom_fallback(nullptr);
    }
    {  // the host -> card link (expert staging): sizes the prefill batches on slow links (core.hpp probe_host_link)
        const double g = probe_host_link(e->devs);
        set_host_link_gbps(g);
        fprintf(stderr, "[fastcore] host -> card link: %.1f GB/s (slowest card%s)\n", g, env_int("SPEEDY_FC_TEST_LINK_HOST", 0) ? ", emulated" : "");
    }
    // per-card calibration (heterogeneous cards: the pipeline split and the pick; SPEEDY_FC_TEST_SLOW_CARD slows a card first)
    std::string cal_line;
    if (options().time_the_cards) {
        cal_line = pp_calibrate(e->devs);
        fprintf(stderr, "[fastcore] cards: %s\n", cal_line.c_str());
    }
    {  // the automatic choice of tp or pp for this run (pp_plan.h pick_par: measured links and a cost per request, 4 and 8 at once)
        fc_stages::PickIn in;
        in.cards = pp_cards();
        in.n = e->ng;
        // (without access between the cards every exchange goes through host memory, whatever comm.xfer says: it keeps
        // its default then)
        in.tp_path = e->ng <= kMaxTp ? (e->comm.p2p ? e->comm.xfer : 2) : 0;
        bool p2p = e->ng <= kMaxTp && e->comm.p2p;
        for (int a = 0; a < e->ng && p2p; a++)
            for (int b = 0; b < e->ng; b++) {
                int ok = 0;
                if (a != b && (cudaDeviceCanAccessPeer(&ok, e->devs[a], e->devs[b]) != cudaSuccess || !ok)) p2p = false;
            }
        (void)cudaGetLastError();
        // (no card-wide comm in this run, forced mode B on 4+ cards: what the driver says, not "no")
        if (!comm_built && !pptp) p2p = driver_access(e->devs);
        in.p2p = p2p;
        in.h2d = host_link_gbps() > 0 ? host_link_gbps() * 1e9 : 24.8e9;
        double vram = 1e30;
        for (int i = 0; i < e->ng; i++) {  // (SPEEDY_FC_TEST_VRAM_GB as in the small-mode rule)
            cudaDeviceProp pr;
            if (cudaGetDeviceProperties(&pr, e->devs[i]) == cudaSuccess) vram = std::min(vram, vram_total_for_mode((double)pr.totalGlobalMem, i));
        }
        (void)cudaGetLastError();
        in.vram = vram < 1e30 ? vram : 24e9;
        in.tp_x_ms_tok = options().auto_exchange_ms_token;
        in.tp_x_ms_step = options().auto_exchange_ms_step;
        in.P = options().auto_prompt_tokens;
        in.D = options().auto_reply_tokens;
        in.margin = options().auto_margin;
        in.rounds = std::max(1, options().pipeline_rounds);
        in.persist = options().pipeline_persist != 0;
        {  // how many requests at once the choice weighs: 1, 4, 8, not more than this server runs (SPEEDY_FC_PAR_AUTO_C=a,b,..)
            std::vector<int> cs;
            if (const char* v = options().auto_conversations)
                for (const char* q = v; *q;) { const int c = atoi(q); if (c > 0) cs.push_back(c); while (*q && *q != ',') q++; if (*q) q++; }
            if (cs.empty()) cs = {1, 4, 8};
            const int ms = std::clamp(max_seqs_env(), 1, kMaxSlots);  // (the slots: CardCore::num_slots, created later, at most kMaxSlots)
            for (int& c : cs) c = std::min(c, ms);
            std::sort(cs.begin(), cs.end());
            cs.erase(std::unique(cs.begin(), cs.end()), cs.end());
            in.cs = cs;
        }
        if (!forced && e->ng == kMaxTp) {
            in.verified = !comm_built || e->comm.p2p_verified;  // (no comm: no peer access, pick_par says that first)
            if (!kv_ram_mode() && comm_built) {  // (the requested context: the fit below would shrink it, mode B keeps it)
                const double need = fc_stages::tp_fixed_need(e->ng, std::clamp(max_seqs_env(), 1, kMaxSlots), e->ctx);
                int dm = 0;
                in.tp_fits = need <= wait_for_vram(e->devs, need, &dm);
            }
        }
        const fc_stages::PickOut po = fc_stages::pick_par(in);
        // (SPEEDY_FC_PAR_FALLBACK=d3off: the first start ended with D3 off and its VRAM idle, start_again)
        const char* fb = options().parallel_fallback;
        const bool fb_d3 = fb && !strcmp(fb, "d3off");
        std::string why = fb_d3 ? "D3 ended off at the first start with its VRAM idle: restarted in plain TP2, the KV pool takes that memory"
                          : fb && *fb ? "auto: tp could not start on these cards, restarted in pp"
                          : forced && user_par ? std::string("forced by SPEEDY_FC_PAR=") + (pptp ? "pptp" : fc_stages::par_name(par))
                          // (a mode set by the defaults for 2 cards is not the user's SPEEDY_FC_PAR; par_note has the
                          // reason)
                          : forced ? std::string("auto")
                          : "auto: " + po.why;
        if (!forced) {
            par = po.par;
            // (more than 3 cards: no tp without access between them. KV in host memory was refused above unless the
            // driver reported it)
            if (par == fc_stages::Par::PP && kv_ram_mode()) {
                if (e->ng > 3 && !(in.p2p && in.verified)) {  // (the data check took peer access away, or did not run; the load threads run: a plain stop)
                    fprintf(stderr, "fastcore: SPEEDY_FC_KV=ram is not supported by the pipeline stages, and on 4 cards without verified peer "
                            "access the parallel mode is pp (pipeline stages): not started (use SPEEDY_FC_KV=vram, or SPEEDY_FC_PAR=tp)\n");
                    fflush(stderr);
                    fc_log::drain();
                    fc_os::leave(3);
                }
                par = fc_stages::Par::TP;
                why = "auto: SPEEDY_FC_KV=ram needs TP";
            }
            if (fc_stages::small_par_override(par, e->small) != par) { par = fc_stages::Par::TP; why = "auto: two small cards run TP2 in small-VRAM mode"; }
            if (par == fc_stages::Par::TP && e->ng > kMaxTp) {
                fprintf(stderr, "fastcore: TP runs on 2 to 4 GPUs (%d given)\n", e->ng);
                delete e;
                return nullptr;
            }
            // (test only: the same on fewer cards, with one of the test hooks of these stops)
            const bool t_arm = !kv_ram_mode() && par == fc_stages::Par::TP && (options().test_load_no_memory || env_int("SPEEDY_FC_TEST_TP_RAM_STOP", 0) || options().test_load_context_stop);
            if (fc_stages::restart_armed(e->ng, forced, kv_ram_mode(), par) || t_arm) fc_set_load_oom_fallback(start_again_as_pipeline);
            // (SPEEDY_FC_TEST_PICK_PP=1, test only: the next lines on fewer cards; the pick lands on pp after the comm was built)
            const bool t_pp = options().test_pick_stages != 0;
            if (t_pp) par = fc_stages::Par::PP;
            // (a pipeline on 4 cards after all: the stages have their own exchanges, so this one's buffers leave the
            // cards and the access is closed; the stages open and check their neighbours themselves)
            if (par == fc_stages::Par::PP && (e->ng > 3 || t_pp) && comm_built) {
                comm_free_p2p(e->comm, e->devs.data());
                for (int a : e->devs) {
                    (void)cudaSetDevice(a);
                    for (int b : e->devs)
                        if (a != b) (void)cudaDeviceDisablePeerAccess(b);
                }
                (void)cudaGetLastError();
                (void)cudaSetDevice(e->devs[0]);
                fprintf(stderr, "[comm] decode collectives: none across cards, no calibration (pipeline mode B: its stages do not use the TP collectives)\n");
            }
        }
        if (!par_note.empty()) why += "; " + par_note;
        if (po.uneven && !forced && !cal_line.empty())  // (a pick decided by the calibration shows its numbers)
            fprintf(stderr, "[fastcore] the cards count as uneven for the mode pick: %s\n", cal_line.c_str());
        char est[640] = "";
        if (!po.tp_req.empty()) {
            int k = snprintf(est, sizeof est, "; model per request (%lldK-token prompt, %d-token reply): prefill TP %.2f s / B %.2f s", in.P / 1024,
                             in.D, po.tp_pf_s, po.pp_pf_s);
            for (size_t i = 0; i < in.cs.size() && k > 0 && k < (int)sizeof est; i++)
                k += snprintf(est + k, sizeof est - k, ", c=%d TP %.2f s (%.0f tok/s) / B %.2f s (%.0f tok/s)", in.cs[i], po.tp_req[i], po.tp_agg[i],
                              po.pp_req[i], po.pp_agg[i]);
        }
        static const char* const kPath[3] = {"P2P", "copy engine", "host-staged"};
        // (what is known here. The prefill path: comm.xfer. Decode's: timed at the end of fc_create, printed there as well)
        std::string paths;
        const bool stages = par == fc_stages::Par::PP;
        if (pptp) paths = "TP exchanges per group";
        else if (!comm_built) paths = "TP exchanges not probed in this mode, decode collectives none across cards";
        else {
            paths = std::string(stages ? "TP prefill exchanges (not used in this mode) would be " : "TP prefill exchanges ") + kPath[std::clamp(in.tp_path, 0, 2)] + ", decode collectives ";
            paths += stages ? "none across cards" : !e->comm.p2p ? "pinned host memory" : e->comm.dcal ? "timed at the end of the start-up"
                     : e->comm.dxfer == kXferHost ? "pinned host memory" : "P2P SM stores";
        }
        char xm[80] = "";  // (the TP exchange model's inputs: from the probed path, so none without a probe)
        // (decode timed at the end of the start-up: no model figure here, the measured line comes then)
        const bool dtimed = !pptp && comm_built && !stages && e->comm.p2p && e->comm.dcal;
        if ((comm_built || pptp) && !dtimed) snprintf(xm, sizeof xm, " (model: +%.3f ms/token, +%.1f ms/step)", po.x_ms_tok, po.x_ms_step);
        fprintf(stderr, "[fastcore] parallel mode: %s (%s); probe: %d cards, peer access %s, %s%s, "
                "host link %.1f GB/s%s\n", fc_stages::par_name(par), why.c_str(), e->ng,
                pptp ? "per group" : !in.p2p ? "no" : !comm_built ? "yes (driver; the stage hops check their pairs)" : !in.verified ? "yes (not verified)" : "yes",  // (PP x TP: no card-wide probe, the stage lines below say)
                paths.c_str(), xm, in.h2d / 1e9, est);
        if (par == fc_stages::Par::PP && !forced && comm_built)  // (auto: the [comm] lines above were printed before this pick)
            fprintf(stderr, "[comm] the prefill transfers above are the TP path: the pipeline stages have no per-layer exchanges\n");
        // (variables, not setenv: the n-gram thread is running)
        if (par == fc_stages::Par::PP && !options().peer_access)
            pp_set_no_p2p();  // (FC_P2P=0: the stages' hop through pinned host memory too)
        if (par == fc_stages::Par::PP)  // (the micro-batch planner's host link)
            pp_set_h2d_probe(in.h2d / 1e9);
        if (par == fc_stages::Par::PP && !options().pipeline_lookup && options().lookup_drafts && !g_lookup_off.load()) {
            g_lookup_off.store(true);  // (device lookup drafts: not on the stages)
            fprintf(stderr, "[fastcore] SPEEDY_FC_PAR=pp: lookup drafts off (not supported by the pipeline stages)\n");
        }
    }
    if (e->ng <= kMaxTp && par != fc_stages::Par::PP) e->plans = make_plan(e->ng, wts);
    const std::vector<int> draft_ids = fc_side::token_rank(model_aux(model, "token_rank.bin"), 65536, VOCAB);
    const fc_side::Lists cold = fc_side::cold_experts(options().cold_experts_file ? options().cold_experts_file : model_aux(model, "cold_experts.json"), LAYERS, NE);
    std::vector<float> prior;  // expert-cache seed: per-token routing probabilities [48][512] (tools/flash_expert_prior.py)
    {
        const std::string pf = options().expert_use_file ? options().expert_use_file : model_aux(model, "expert_prior.bin");
        if (FILE* f = fopen(pf.c_str(), "rb")) {
            prior.resize((size_t)LAYERS * NE);
            // the file must hold exactly LAYERS x NE floats (another model's prior: refused, with a note)
            if (fread(prior.data(), 4, prior.size(), f) != prior.size() || fgetc(f) != EOF) {
                fprintf(stderr, "[fastcore] %s: not %d x %d floats (another model's file?): no expert prior\n", pf.c_str(), LAYERS, NE);
                prior.clear();
            }
            fclose(f);
        }
    }
    {  // the archive's and pinned prefixes' host registrations after load: charged to the expert budget
        const double agb = e->archive_gb_plan(), pgb = e->pinned_gb_plan();  // (host-RAM plan; the defaults: 48 + 8)
        double plan = agb > 0 && options().archive_pinned ? (agb + std::max(0.0, pgb)) * 1e9 : 0.0;
        // at most what the host can pin now (MemAvailable above the host margin)
        plan = std::min(plan, std::max(0.0, (double)fc_hostmem::available(true) - (double)fc_hostmem::margin()));
        speedy::fastcore::set_host_reg_plan(plan);
        if (plan > 0 && archive_early()) {  // the archive pinned before the load (sized by the plan before
                                            // the load; what the plan after it does not keep is given back there)
            const double t0 = secs();
            const size_t got = e->hpool.preload((size_t)plan, (size_t)std::max(16, options().archive_slab_mb) << 20);
            fprintf(stderr, "[fastcore] archive pool (early, SPEEDY_FC_ARCHIVE_EARLY): %.1f of %.1f GB pinned before the load (%.1f s)\n",
                    got / 1e9, plan / 1e9, secs() - t0);
        }
    }
    // The context the cards can hold (tp, KV on the cards). What each card needs besides experts (dense weights, states,
    // KV pool, buffers) grows with it, while experts can all stay in host memory. So a card too small for the wanted
    // context gets the longest that fits, and below the shortest a clear refusal (fc_stages::tp_fixed_need).
    // SPEEDY_FC_CTX_FIT=0: the context as wanted. The same with prompt stages; a pipeline is planned in pp_plan.h.
    bool ctx_fit = options().shorten_context != 0;
    // SPEEDY_FC_CTX_FIT=0 counts only when the part without experts fits (tp_fixed_real, measured for Qwen4): else the
    // load would run out of memory, so the context is shortened anyway. (Qwen 3.8: tp_fixed_need is that number already,
    // and 0 simply means off)
    if (!ctx_fit && par != fc_stages::Par::PP && !kv_ram_mode()) {
        const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
        const double real = fc_stages::tp_fixed_real(n, S, e->ctx);
        int dm = e->devs[0];
        const double fr = wait_for_vram(e->devs, real, &dm);
        if (real > fr) {
            fprintf(stderr, "[fastcore] SPEEDY_FC_CTX_FIT=0 ignored: the whole %d-token context needs about %.1f GB per card even with every "
                    "expert group in host RAM (KV, slot state, dense weights), GPU%d has %.1f GB free: the context is fitted instead "
                    "(next line)\n", e->ctx, real / 1e9, dm, fr / 1e9);
            ctx_fit = true;
        }
    }
    // (small cards with KV in host memory too: the arrays of one context lie on the cards as usual, and the index keys
    // of the whole pool, fc_stages::small_need; the pool is cut to what fits. With two cards all index keys are counted
    // on each, which is the upper limit)
    const bool small_kvr = e->small && kv_ram_mode();
    speedy::fastcore::slot_lazy_flag().store(false);  // (set only by the fit below; pp / pptp / KV in RAM: never)
    if (small_kvr) {
        const long long asked = std::max<long long>(e->ctx, kv_ram_tokens()), plan = kv_ram_plan();
        e->small_kv_tokens = plan >= 0 ? std::max<long long>(e->ctx, std::min(asked, plan)) : asked;
    }
    if (par != fc_stages::Par::PP && (!kv_ram_mode() || small_kvr) && ctx_fit) {
        const int n = std::max(1, e->ng), S = std::clamp(max_seqs_env(), 1, kMaxSlots);
        // Slots 2 and up get their state block only when they are first used, from memory of experts, and the plan
        // counts one block. Only where this gives more context, so on small cards: elsewhere all blocks are made at
        // load, because lent blocks serve the expert cache, and that decodes faster than the same memory with fixed
        // experts (12 GB, 16 slots: 179 and 175 tokens/s, not 163 and 155). SPEEDY_FC_SLOT_LAZY=0: never, 2: always
        // where possible. Never with a pipeline or prompt stages.
        const bool lazy_ok = speedy::fastcore::slot_lazy_planned(e->devs, par == fc_stages::Par::PP || pptp, S);
        // (Windows has no such mapping of memory on demand: all blocks at load)
        if (fc_os::windows_rules() && S > 1 && options().slots_on_demand != 0 && (e->small || options().slots_on_demand == 2))
            fprintf(stderr, "[fastcore] dynamic slots: lazy slot memory is off on Windows (it needs host-NUMA VMM memory, Linux only): every "
                            "slot's state block is allocated at load\n");
        // (the start-up wait is against the full plan, every slot's block; both fits below use that
        // one free value)
        int Sf = S;
        // (one small card: the measured part without experts, tp_fixed_real, and what the system needs,
        // fc_stages::small_os_margin. SPEEDY_FC_TEST_SMALL_UNDER_GB, a test: plans that much too little, so the second
        // try is needed)
        const double under = e->small ? std::max(0.0, options().test_small_short_gb) * 1e9 : 0.0;
        if (under > 0) fprintf(stderr, "[fastcore] SPEEDY_FC_TEST_SMALL_UNDER_GB: the small-VRAM fit plans %.1f GB less (test only)\n", under / 1e9);
        // what the load keeps free (CardCore::load_margin: SPEEDY_FC_EC_MARGIN_MB, the registration of the archive,
        // recorded graphs) beyond what the measured numbers hold: planned here, or a normal start would stop at the
        // expert budget and try again. The largest of all cards
        e->small_margin = 0;
        if (e->small) {
            double mmax = 0;
            for (int r = 0; r < n; r++) mmax = std::max(mmax, speedy::fastcore::load_margin_total_mb(r));
            e->small_margin = fc_stages::small_margin_extra(mmax);
            if (e->small_margin > 0)
                fprintf(stderr, "[fastcore] small-VRAM mode: the load keeps %.0f MB free per card (SPEEDY_FC_EC_MARGIN_MB, the GPU mappings of "
                        "the host memory registered after load, graph room), %.0f MB more than the fit's calibrated margin: planned "
                        "before the load\n", mmax, e->small_margin / 1048576.0);
        }
        // two cards of different size: when an even split of the positions has no room for the context, by the room of each card
        if (e->small && n == 2 && !small_kvr && e->ng == 2 && fc_stages::small_split_mixed(e->small_sizes) && !options().second_card_positions.set) {
            const std::vector<double> room = free_bytes(e->devs);
            long long c = e->ctx;
            int second;
            while (!(second = fc_stages::small_kv_second(Sf, c, room, e->small_margin - under)) && c > 8192) c = std::max<long long>(8192, (c - 8192) / 8192 * 8192);
            if (second && second != 512) {
                speedy::fastcore::second_card_positions() = second;
                speedy::fastcore::share_positions(e->plans);
                fprintf(stderr, "[fastcore] context %lld: GPU%d holds %d and GPU%d %d of every 1024 positions (SPEEDY_FC_KV_SECOND sets the second)\n",
                        c, e->devs[0], 1024 - second, e->devs[1], second);
            }
        }
        // (an uneven split: the smaller card decides, and it holds the smaller share)
        const int second = speedy::fastcore::second_card_positions();
        const double share = n == 2 ? std::min(second, 1024 - second) / 512.0 : 1.0;
        auto need = [&, share](long long asked) {
            const long long c = e->small && !small_kvr ? (long long)(asked * share) : asked;
            return e->small ? fc_stages::small_need(Sf, c, small_kvr ? fc_stages::small_kv_pool(S, c, e->small_kv_tokens) : 0, n) - under + e->small_margin
                            : fc_stages::tp_fixed_need(n, Sf, c);
        };
        int dmin = e->devs[0];
        // (SPEEDY_FC_TEST_TP_CTX_STOP=1, test only: the refusal below with the auto fallback armed)
        const double fmin = options().test_load_context_stop && fc_load_oom_fallback_armed() ? 1e6 : wait_for_vram(e->devs, need(e->ctx), &dmin);
        const long long cmin = std::min<long long>(8192, e->ctx);
        // (this margin never refuses a start that would load: it is at most what the lowest plan leaves)
        if (e->small_margin > 0) {
            const double x0 = e->small_margin;
            e->small_margin = 0;
            Sf = lazy_ok && S > 1 ? 1 : S;  // (the lowest plan: lazy slots charge one block; re-checked below when they are not picked)
            const double room = fmin - need(cmin);
            Sf = S;
            e->small_margin = std::clamp(room, 0.0, x0);
            if (e->small_margin < x0)
                fprintf(stderr, "[fastcore] small-VRAM mode: only %.0f of the %.0f MB of extra margin fit even at %lld tokens: planned that much\n",
                        e->small_margin / 1048576.0, x0 / 1048576.0, cmin);
        }
        // (steps of 1/8: a small shortfall costs a little context, not half, L8)
        auto fit = [&](int sl) {
            Sf = sl;
            return fc_stages::ctx_fit(e->ctx, fmin, need);
        };
        long long c_full = fit(S);
        const long long c_lazy = lazy_ok && S > 1 ? fit(1) : c_full;
        // (small cards only: on 16 GB with the normal rules it also gave a longer context, but the memory was then
        // missing in the expert cache: 8,690 slots and not 11,327, decoding 2.4 % slower. With the rules for small cards
        // 12 and 16 GB reach 262,144 anyway, so only 8 GB cards change)
        const bool lazy = fc_stages::slot_lazy_pick(lazy_ok, S, c_full, c_lazy, e->small, options().slots_on_demand);  // (2: always, where it can)
        Sf = lazy ? 1 : S;
        speedy::fastcore::slot_lazy_flag().store(lazy);
        long long c = lazy ? c_lazy : c_full;
        if (!lazy && e->small_margin > 0 && need(c) > fmin) {  // (every block at load: the extra margin only as far as it fits)
            e->small_margin = std::max(0.0, e->small_margin - (need(cmin) - fmin));
            c = c_full = fit(S);
            fprintf(stderr, "[fastcore] small-VRAM mode: every slot's block at load: %.0f MB of extra margin planned\n", e->small_margin / 1048576.0);
        }
        if (lazy)
            fprintf(stderr, "[fastcore] dynamic slots: lazy slot memory: context %lld instead of %lld (the fit charges 1 of %d slots' state; the "
                            "others are backed on first use; SPEEDY_FC_SLOT_LAZY=0: all at load)\n", c_lazy, c_full, S);
        if (need(c) > fmin) {
            char adv[128] = "";  // (the slot advice only when there is more than one slot)
            if (S > 1 && !lazy)  // (lazy: the fit charges one slot already)
                snprintf(adv, sizeof adv, ", fewer slots (SPEEDY_FC_MAX_SEQS=1 needs about %.1f GB)",
                         (e->small ? fc_stages::small_fixed(1, cmin, n) : 1.58e9 + 5.46e9 / n + fc_stages::tp_ctx_tok_bytes() * (double)cmin / n + 0.9e9) / 1e9);
            fprintf(stderr, "fastcore: not enough GPU memory: GPU%d has %.1f GB free; %s on %d card%s with %d sequence slots needs "
                    "about %.1f GB per card even at a %lld-token context (dense weights, slot state, KV, buffers; the experts can all stay "
                    "in host memory). Use more cards%s, or cards with more memory\n",
                    dmin, fmin / 1e9, "the model", n, n > 1 ? "s" : "", S, need(c) / 1e9, cmin,
                    adv);
            fflush(stderr);
            fc_load_oom_fallback();  // (SPEEDY_FC_PAR=auto on 4 cards picked tp: restart in pp)
            ng_th.join();  // (the n-gram table pinning thread runs since above)
            delete e;
            return nullptr;
        }
        if (c < e->ctx) {
            // What the user can do, in this order: fewer slots (same speed, more context), then SPEEDY_FC_CTX_FIT=0 (the
            // whole context; experts that no longer fit are read from host memory, slower). The second names the bytes
            // that would be read from there (tp_fixed_real), and is left out when even the part without experts would
            // not fit.
            std::string lev;
            char t[400];
            if (S > 1 && !lazy) {  // (lazy: fewer slots buy no context)
                auto need1 = [&](long long x) {
                    return e->small ? fc_stages::small_need(1, x, small_kvr ? fc_stages::small_kv_pool(1, x, e->small_kv_tokens) : 0, n) - under +
                                          e->small_margin
                                    : fc_stages::tp_fixed_need(n, 1, x);
                };
                long long c1 = e->ctx;
                while (c1 > cmin && need1(c1) > fmin) c1 = std::max<long long>(cmin, (c1 - std::max<long long>(c1 / 8, 8192)) / 8192 * 8192);
                if (c1 >= e->ctx) snprintf(t, sizeof t, "1) SPEEDY_FC_MAX_SEQS=1 (one conversation at a time) fits the whole %lld; ", (long long)e->ctx);
                else snprintf(t, sizeof t, "1) fewer slots: SPEEDY_FC_MAX_SEQS=1 (one conversation at a time) fits %lld; ", c1);
                lev = t;
            }
            const double real = fc_stages::tp_fixed_real(n, S, e->ctx), ex = fc_stages::tp_routed_expert_bytes(n);
            if (real < fmin) {
                const double host = std::clamp(ex - (fmin - real), 0.0, ex);
                snprintf(t, sizeof t, "%sFLASH_CTX_FIT=0 serves the whole %lld with about %.1f of the %.1f GB of expert groups per card "
                         "read from host RAM instead (estimate; slower decode, more host RAM)", S > 1 ? "2) " : "", (long long)e->ctx,
                         host / 1e9, ex / 1e9);
            } else {
                snprintf(t, sizeof t, "%sFLASH_CTX_FIT=0 does not help here: the whole %lld needs about %.1f GB per card even with every "
                         "expert group in host RAM (KV, slot state, dense weights), more than the %.1f GB free: that load would run out "
                         "of memory", S > 1 ? "(" : "", (long long)e->ctx, real / 1e9, fmin / 1e9);
                if (S > 1) strncat(t, ")", sizeof t - strlen(t) - 1);
            }
            lev += t;
            fprintf(stderr, "[fastcore] context %lld -> %lld tokens to fit the cards' memory (GPU%d %.1f GB free; the fit plans about %.1f GB "
                    "per card at %lld with %d slots, %.1f GB at %lld). For more context: %s; --max-ctx sets a context directly\n",
                    (long long)e->ctx, c, dmin, fmin / 1e9, need(e->ctx) / 1e9, (long long)e->ctx, S, need(c) / 1e9, c, lev.c_str());
            e->ctx = (int)c;
        }
        if (small_kvr) {  // the pool: what the VRAM left at this context holds of its keys, at most the pool asked for
            const double left = std::max(0.0, fmin - need(e->ctx));
            const long long p0 = fc_stages::small_kv_pool(S, e->ctx, e->small_kv_tokens);
            // (each card holds 1 / n of the pool's keys, fc_stages::small_need)
            const long long p = fc_stages::small_kv_pool_cap(e->small_kv_tokens, p0, left, n);
            if (p < e->small_kv_tokens) {
                fprintf(stderr, "[fastcore] small-VRAM mode, KV in host RAM: pool %lld -> %lld tokens (all conversations together; its "
                        "indexer keys stay in VRAM, %.0f B per token: %.2f GB%s)\n", e->small_kv_tokens, p, fc_stages::kv_ram_idx_tok(),
                        p * fc_stages::kv_ram_idx_tok() / n / 1e9, n > 1 ? " per card" : "");
                e->small_kv_tokens = p;
                set_kv_ram_plan(p);
            }
        }
    }
    // Small cards: when the loading thread runs out of memory it throws (CardCore::set_load_oom_throw), and the worker
    // loads again in this process with the plan one step lower. On any other thread it is the clean exit 3. With two
    // cards both agree on the next try (SmallTpGate).
    if (e->small && !fc_load_oom_fallback_armed())
        fc_set_load_oom_fallback([] {
            // (the driver's error does not say which memory ran out: with less than 1 GiB free on the card it was the
            // card's, and a lower plan helps; else it was host memory, and loading again would not)
            size_t f = 0, t = 0;
            const bool dev = cudaMemGetInfo(&f, &t) != cudaSuccess || f < ((size_t)1 << 30);
            (void)cudaGetLastError();
            if (CardCore::load_oom_throw_on() && dev) throw QeDevOom();
            if (!dev) fprintf(stderr, "[fastcore] out of pinned host memory at load (%.1f GB of the card free): the start is refused\n", f / 1e9);
            fc_load_oom_exit(dev ? "out of device memory at load" : "out of pinned host memory at load");
        });
    e->W.resize(e->ng);
    e->layout = 1;
    // SPEEDY_FC_PAR=pp_prefill: the memory of the prompt stages (dense weights, KV for the context, copies of experts,
    // batch buffers; the last also the draft layer and the head) stays free while the cards fill up with experts
    std::vector<int> pp_bounds_v;
    std::vector<void*> workers_have;
    D3PreGate d3g;
    const bool cp_mode = par == fc_stages::Par::PP_PREFILL && e->ng == 2 && split_by_position();
    {  // D3: the TP ranks' main streams (decode graphs) at the highest priority, the C workers' at the default
       // (lowest): the card's free units take decoding first, the prompt workers fill the rest; results stay the same.
       // SPEEDY_FC_CP_PRIO=0: all the same priority
        const int on = options().prompt_workers_yield;  // (default on: user 12-04, the ~5 % TTFT cost accepted)
        int lo = 0, hi = 0;
        if (cp_mode && on && cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess) CardCore::set_tp_stream_prio(hi);
        else (void)cudaGetLastError();
    }
    if (cp_mode) {  // the C workers: their band (K / V, batch rows, ring) in the TP KV arrays, their own part held
        for (int r = 0; r < e->ng; r++) {
            if (r == 0) e->cp_ctx = cp_ctx_of(e->ctx);
            CardCore::set_pp_lend(e->devs[r], (size_t)worker_band_bytes(e->cp_ctx, e->ng));
            const double want = worker_kept_bytes();
            void* h = nullptr;
            CUDA_CHECK(cudaSetDevice(e->devs[r]));
            if (cudaMalloc(&h, (size_t)want) != cudaSuccess) { (void)cudaGetLastError(); h = nullptr; }
            fprintf(stderr, "[fastcore] CP hybrid: GPU%d keeps %.2f GB for its context-parallel worker while the TP rank loads%s\n",
                    e->devs[r], want / 1e9, h ? "" : " (failed: no room)");
            workers_have.push_back(h);
        }
        pp_bounds_v = {0, LAYERS, LAYERS};
        gemm_reserve_multi(true);
        // (one rank per card: the gate is a barrier of the load threads; a failed hold decides it at once)
        if (options().prompt_workers_fit && e->devs.size() == 2 && e->devs[0] != e->devs[1]) {
            d3g.n = e->ng;
            d3g.devs = e->devs;
            d3g.holds = &workers_have;
            for (int r = 0; r < e->ng; r++)
                if (!workers_have[r]) { d3g.off = true; d3g.unfit.push_back(e->devs[r]); }
            CardCore::set_d3_gate(d3_pregate, &d3g);
        }
    } else
    if (par == fc_stages::Par::PP_PREFILL) {
        std::string err;
        pp_bounds_v = pp_bounds(e->ng, 65536, false, &err);
        if (pp_bounds_v.empty()) { fprintf(stderr, "fastcore: %s\n", err.c_str()); return nullptr; }
        const fc_stages::ModelBytes mb;
        const double xmb = env_double("SPEEDY_FC_PF_STAGE_XMB", 2048) * 1048576.0;
        for (int r = 0; r < e->ng; r++) {
            const bool last = r == e->ng - 1;
            // resident copies of the other ranks' groups instead of the staging ring (SPEEDY_FC_PP_VIEW_RES)
            const bool res = options().prompt_stages_view != 0;
            const fc_stages::StageMem m = fc_stages::stage_mem(mb, fc_stages::Card{}, pp_bounds_v[r], pp_bounds_v[r + 1], last, true, 8704, 0, res ? 0.0 : 1.04e9);
            double want = options().prompt_stages_mb.set ? options().prompt_stages_mb.or_(0) * 1048576.0
                                : m.fixed + (double)e->ctx * m.kv_tok + (last ? mb.mtp_experts : 0.0) +
                                  (res ? fc_stages::view_res_bytes(mb, pp_bounds_v[r], pp_bounds_v[r + 1], e->ng) + 0.5e9
                                       : std::max(0.0, xmb - 1.04e9) + 0.75e9);
            // the stage's big buffers in the TP rank's band (SPEEDY_FC_PP_LEND, default on): only the rest kept here
            if (res && options().prompt_stages_lend) {
                CardCore::set_pp_lend(e->devs[r], CardCore::stage_arena_bytes(pp_bounds_v[r], pp_bounds_v[r + 1], last, true, e->ctx, e->ng));
                const fc_stages::StageMem m0 = fc_stages::stage_mem(mb, fc_stages::Card{}, pp_bounds_v[r], pp_bounds_v[r + 1], last, true, 0, 0, 0.0);
                if (!options().prompt_stages_mb.set) want = m0.fixed - mb.ctx_overhead + (last ? mb.mtp_experts : 0.0) + 0.6e9;
            }
            void* h = nullptr;
            CUDA_CHECK(cudaSetDevice(e->devs[r]));
            if (cudaMalloc(&h, (size_t)want) != cudaSuccess) { (void)cudaGetLastError(); h = nullptr; }
            fprintf(stderr, "[fastcore] PP hybrid: GPU%d keeps %.2f GB for its prefill stage (layers %d-%d) while the TP rank loads%s\n",
                    e->devs[r], want / 1e9, pp_bounds_v[r], pp_bounds_v[r + 1] - 1, h ? "" : " (failed: no room)");
            workers_have.push_back(h);
        }
        gemm_reserve_multi(true);  // a TP rank and a stage per card, each with its own serving thread
    }
    if (par == fc_stages::Par::PP) {  // mode B: one stage worker per card (whole layers), the planner's split
        std::string err;
        const int nst = pptp ? (int)groups.size() : e->ng;
        e->layer_bounds = pptp ? pptp_bounds(groups, options().pipeline_split_context, &err)
                             : pp_bounds(e->ng, options().pipeline_split_context, true, &err);
        if (e->layer_bounds.empty()) { fprintf(stderr, "fastcore: %s\n", err.c_str()); return nullptr; }
        ng_done.wait();  // (the stages size their expert budgets at load: after the host registrations)
        std::vector<int> tps;
        if (pptp) {  // PP x TP: every rank of every stage (the server's workers W, ng = all of them)
            for (auto& g : groups) tps.push_back((int)g.size());
            e->W = pp_make_groups(groups, e->layer_bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd);
            e->ng = (int)e->W.size();
            e->devs.clear();
            for (CardCore* w : e->W) e->devs.push_back(w->device());
        } else {
            e->W = pp_make_stages(e->devs, e->layer_bounds, e->ctx, e->st, e->ht, &e->mst, cold, prior, draft_ids, e->ngd);
        }
        e->plans = make_stage_plans(e->layer_bounds, tps);
        int maxb = 0;
        for (CardCore* w : e->W) maxb = std::max(maxb, w->pf_batch());
        e->pipeline_engine = new PpEngine(e->W, std::max(maxb, MAXP));
        fc_drv::async_steps().fetch_add(1);  // (stage threads step on their own: drv_gate.h)
        e->pipeline_engine->on_touch = [e] { e->pipeline_settle(); };
        unsigned long long hsh = 1469598103934665603ull;
        for (int b : e->layer_bounds) hsh = (hsh ^ (unsigned)b) * 1099511628211ull;
        for (int t : tps) hsh = (hsh ^ (unsigned)(1000 + t)) * 1099511628211ull;  // (PP x TP: another layout per group sizes)
        e->layout = 2 + (int)(hsh % 1000000007ull);
        std::string ls;
        for (int s2 = 0; s2 < nst; s2++) {
            std::string cards;
            for (CardCore* w : e->W)
                if (w->plan().stage == s2) cards += (cards.empty() ? "GPU" : "+GPU") + std::to_string(w->device());
            ls += (s2 ? ", " : "") + cards + " " + std::to_string(e->layer_bounds[s2]) + "-" + std::to_string(e->layer_bounds[s2 + 1] - 1);
        }
        fprintf(stderr, "[fastcore %.0fs] pipeline (%s): %d stages, layers %s\n", secs(), pptp ? "PP x TP, SPEEDY_FC_PAR=pptp" : "mode B", nst, ls.c_str());
    } else {
        set_card_ranks(e->devs);  // (a card listed twice: SM partitions)
        // While loading, a layer file leaves the page cache once all cards have its experts; else the whole files would
        // pile up there beside the page-locked memory until the load ends. FC_LOAD_DROP=0: off; off too with
        // SPEEDY_FC_WEIGHTS_COLD=0. (The n-gram table keeps its pages: it is being copied, or read from the file while
        // serving)
        const bool drop_on = options().drop_loaded_files != 0 && options().drop_files_after_load != 0;
        g_load_drop.begin(e->ng, drop_on, {"ple_embedding"});
        // one thread per card. Two workers on one card (a card listed twice) load one after the other, and each takes
        // its share of what is free then
        std::vector<std::thread> th;
        std::vector<int> udev;
        for (int r = 0; r < e->ng; r++) if (std::find(udev.begin(), udev.end(), e->devs[r]) == udev.end()) udev.push_back(e->devs[r]);
        // Two small cards: when either runs out of memory, both load again in this process. Each thread comes to the
        // gate after its try; if one failed, both give their workers back, the last to arrive takes the step down
        // (small_step) while the other waits, and both load with the same context. A card listed twice has no gate: the
        // clean exit 3.
        fc_stages::RankGate tpg;  // (pp_plan.h, unit-tested)
        tpg.n = e->ng;
        const bool tp_gate = e->small && e->ng == 2 && (int)udev.size() == e->ng;
        const bool oom_throw = e->small && (e->ng == 1 || tp_gate);
        for (int d : udev)
            th.emplace_back([&, d] {
                std::vector<int> mine;
                for (int r = 0; r < e->ng; r++) if (e->devs[r] == d) mine.push_back(r);
                for (size_t j = 0; j < mine.size(); j++) {
                    const int r = mine[j];
                    // One small card: a lack of memory throws on this thread, the half-loaded worker gives back card
                    // memory, page-locked memory and streams, and it loads again in this process with the plan one step
                    // lower, on Linux and Windows alike.
                    struct SmallThrow {
                        bool on;
                        explicit SmallThrow(bool o) : on(o) { if (on) CardCore::set_load_oom_throw(true); }
                        ~SmallThrow() { if (on) CardCore::set_load_oom_throw(false); }
                    };
                    for (;;) {
                        CUDA_CHECK(cudaSetDevice(d));
                        // (made outside the part that can throw: its few KB always fit, and a constructor that threw
                        // would leave nothing to clean up)
                        e->W[r] = new CardCore(e->plans[r], e->devs[r], e->comm, e->ctx);
                        bool oom = false, aborted = false;
                        try {
                            SmallThrow guard(oom_throw);
                            e->W[r]->set_cold(cold);
                            e->W[r]->set_expert_prior(prior);
                            e->W[r]->set_draft_vocab(draft_ids);
                            if (mine.size() > 1) { e->W[r]->set_card_share(1.0 / (double)(mine.size() - j)); e->W[r]->set_card_workers((int)mine.size()); }
                            const double a = secs();
                            e->W[r]->load(e->st, e->ht, &e->mst);
                            const double b = secs();
                            // the expert budget (alloc_state) reads the free device memory: after the host registrations
                            ng_done.wait();
                            const double c = secs();
                            e->W[r]->alloc_state();
                            fprintf(stderr, "[fastcore %.0fs] GPU%d: weights %.1f s, wait for the n-gram table %.1f s, state + expert groups %.1f s\n",
                                    secs(), e->devs[r], b - a, c - b, secs() - c);
                        } catch (const QeLoadAbort&) {  // (the other rank ran out, this one stopped early)
                            if (!oom_throw) throw;
                            oom = aborted = true;
                        } catch (const QeDevOom&) {
                            if (!oom_throw) throw;  // (only small mode throws here)
                            oom = true;
                            if (tp_gate) g_small_abort().store(true);  // (the other rank stops at its next check point)
                        } catch (const std::bad_alloc&) {  // (host heap: a lower VRAM fit does not help)
                            if (!oom_throw) throw;
                            fprintf(stderr, "[fastcore] out of host memory at load: the start is refused\n");
                            fc_load_oom_exit("out of host memory at load");
                        }
                        if (!tp_gate) {
                            if (!oom) break;
                            small_load_retry(e, r, drop_on);  // (returns only when a lower step is left)
                            continue;
                        }
                        // (two cards: the rank that ran out gives its memory back before it waits for the other)
                        const size_t fr = oom ? release_small(e, r) : 0;
                        if (aborted) fprintf(stderr, "[fastcore] GPU%d: load stopped early: the other card ran out of device memory\n", d);
                        else if (oom) fprintf(stderr, "[fastcore] GPU%d: out of device memory at load: its rank waits for the other card's load\n", d);
                        if (!tpg.sync(oom, fr, [](bool, size_t) {})) break;  // (no rank ran out: loaded)
                        const size_t fr2 = oom ? 0 : release_small(e, r);
                        // (one step, or exit 3; this round has no out-of-memory flag, so the gate's byte count resets after it)
                        tpg.sync(false, fr2, [&](bool, size_t all) { small_step(e, drop_on, all); });
                    }
                }
            });
        for (auto& t : th) t.join();
        CardCore::set_d3_gate(nullptr, nullptr);  // (the C workers' own alloc_state: no gate)
        // / the drafter and its D3 tap buffer on every rank or on none; FC_Q35: big
        // prefill batches on every rank or on none
        CardCore::dfl_agree(e->W.data(), e->ng);
        CardCore::route_prior_init(e->W.data(), e->ng);
        if (g_load_drop.on())
            fprintf(stderr, "[fastcore %.0fs] model files: page cache of each layer dropped once loaded (%.1f GB of file ranges; FC_LOAD_DROP=0 keeps it)\n",
                    secs(), g_load_drop.dropped() / 1e9);
        g_load_drop.begin(0, false);  // (workers made later, e.g. pipeline stages, keep the plain load)
    }
    fprintf(stderr, "[fastcore %.0fs] weights loaded\n", secs());
    if (box) fputs(layout_report(e->W).c_str(), stderr);
    ng_th.join();
    for (int i = 0; i < 128; i++) {
        if (ng8) e->ht.ngram8[i] = (const uint8_t*)ng_host[i];
        else e->ht.ngram[i] = (const bf16*)ng_host[i];
    }
    memcpy(e->ngd.mult, e->ht.mult, sizeof(e->ngd.mult));
    memcpy(e->ngd.vsz, e->ht.vsz, sizeof(e->ngd.vsz));
    memcpy(e->ngd.voff, e->ht.voff, sizeof(e->ngd.voff));
    fprintf(stderr, "[fastcore %.0fs] n-gram table %s %s (%.1f GB, %.1f s, overlapped with the weight load)\n", secs(),
            ngf == NG_Q8 ? "INT8" : ngf == NG_BF16 ? "BF16" : ngram_fmt_name(ngf), !e->table_locked ? "mapped, not pinned (page cache)" : "pinned",
            ng_bytes / 1e9, ng_secs);
    for (int r = 0; r < e->ng; r++) {
        for (int g = 0; g < e->ng && !e->pipeline_engine; g++) {
            e->W[r]->set_peer(g, e->W[g]->xrecv(), e->W[g]->xflags());
            e->W[r]->set_qpeer(g, e->W[g]->xqrecv(), e->W[g]->xqflags());
            e->W[r]->set_ipeer(g, e->W[g]->xirecv(), e->W[g]->xiflags());
            e->W[r]->set_agpeer(g, e->W[g]);
        }
        e->W[r]->set_ngram(e->ngd);
        if (!e->table_locked && !(options().ngram_by_page_faults))
            e->W[r]->start_ngram_stage(&e->ht);  // rows staged by a host thread (SPEEDY_FC_NGRAM_HMM=1: the GPU reads the mapping)
        fprintf(stderr, "[fastcore] GPU%d: %.2f GB weights+state, %.2f GB cold experts in host memory, %.2f GiB free\n", e->devs[r],
                e->W[r]->weight_gb(), e->W[r]->host_gb(), e->W[r]->free_bytes() / 1073741824.0);
    }
    if (options().test_held_vram_mb.set)
        for (int r = 0; r < e->ng; r++) e->W[r]->test_hog(options().test_held_vram_mb.or_(0));
    for (int r = 1; r < e->ng && !e->pipeline_engine; r++)  // (mode B: the pipeline's stage threads run the jobs)
        e->pool.emplace_back([e, r] {
            speedy::fastcore::tl_serving = true;
            unsigned seen = 0;
            // SPEEDY_FC_TEST_RUN_STALL=S, a test of the watch over run(): the last worker stands still in its first job,
            // S seconds after the start, as if stuck in the driver
            static const double stall = options().test_stall_s;
            const auto t_ready = std::chrono::steady_clock::now();
            // the spin before a worker sleeps (see sleeping_workers); -1: never sleeps (the old busy wait)
            const int spin_us = options().worker_spin_us;
            while (true) {
                unsigned g = e->go.load(std::memory_order_acquire);
                if (g == seen) {
                    const auto t0 = std::chrono::steady_clock::now();
                    while ((g = e->go.load(std::memory_order_acquire)) == seen &&
                           (spin_us < 0 || std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(spin_us)))
                        std::this_thread::yield();
                    while (g == seen) {  // idle: sleep until wake_workers() (fc_destroy bumps it too)
                        e->sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                        e->go.wait(seen, std::memory_order_seq_cst);
                        e->sleeping_workers.fetch_sub(1, std::memory_order_seq_cst);
                        g = e->go.load(std::memory_order_acquire);
                    }
                }
                if (e->quit.load()) return;
                seen = g;
                if (stall >= 0 && r == e->ng - 1 &&
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ready).count() >= stall) {
                    fprintf(stderr, "[test] rank %d stalls in job '%s' (SPEEDY_FC_TEST_RUN_STALL)\n", r, e->run_tag.load());
                    while (!e->quit.load()) std::this_thread::sleep_for(std::chrono::seconds(1));
                    return;
                }
                e->job(r);
                e->finished_job[r].store(g);
                e->done.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    e->start_monitor();
    e->ple.resize((size_t)MAXM * H);
    e->outs.resize(MAXM);
    for (int r = 0; r < e->ng; r++) e->W[r]->reset();
    {  // host-RAM archive of the conversations (0: off, only the live sequence is reused)
        {  // host-RAM plan with the real host-backed experts (the plan before the load used an estimate): the archive and
            // prefixes never grow past it; then the one start-up line
            namespace hb = fc_hostbudget;
            double xb = 0;
            for (CardCore* w : e->W) xb += w->host_gb() * 1e9;
            if (e->host_drafter_bytes > 0 && !e->W[0]->dfl_on()) {  // the drafter did not load: its pinned bytes back
                e->host_plan_in.fixed -= e->host_drafter_bytes;
                e->host_drafter_bytes = 0;
            }
            hb::In in = e->host_plan_in;
            in.experts = xb;
            in.ngram_user = e->table_locked ? 1 : 0;  // (decided before the load)
            if (in.kv_want > 0) {  // the pool as the cards pinned it (fixed now)
                const double kb = (double)e->W[0]->kv_pool_positions() * kv_ram_tok_bytes();
                in.kv_want = in.kv_seats = in.kv_one = kb;
            }
            hb::Out o = hb::plan(in);
            e->hb.kv = o.kv;  // (the start-up line and /api/stats: the real experts, table and pool)
            e->hb.pinned = o.pinned;
            if (!e->table_locked && e->hb.ngram_pinned) {  // (the table went to the page cache when it was read: the line and /api/stats say so)
                e->hb.ngram_pinned = false;
                e->hb.ngram_cache = o.ngram_cache;
                e->hb.reduced = true;
                e->hb.why.push_back("n-gram table not pinned: MemAvailable short when it was read; read from the page cache instead");
            }
            // the smaller archive of the two plans, with its reasons; the one before the load also decided how much host
            // memory is mapped
            if (o.archive + o.prefix < e->hb.archive + e->hb.prefix) {
                auto is_cut = [](const std::string& w) { return !w.rfind("archive", 0) || !w.rfind("pinned prefixes", 0); };
                e->hb.why.erase(std::remove_if(e->hb.why.begin(), e->hb.why.end(), is_cut), e->hb.why.end());
                for (auto& w : o.why) if (is_cut(w)) e->hb.why.push_back(w);
                e->hb.archive = o.archive;
                e->hb.prefix = o.prefix;
                e->hb.reduced = true;
            }
            // warnings with the real size of the experts (the estimate does not know context, slots, KV in host memory
            // or the mode): a page-locked table that no longer fits is named
            for (std::string w : o.warn) {
                if (in.ngram_user != e->host_plan_in.ngram_user && !w.rfind("SPEEDY_FC_NGRAM_PIN=1: ", 0))
                    w = "with the real host-backed experts (" + std::to_string((int)(xb / 1e9 + 0.5)) + " GB, estimate " +
                        std::to_string((int)(e->host_plan_in.experts / 1e9 + 0.5)) + " GB): " + w.substr(19);
                if (std::find(e->hb.warn.begin(), e->hb.warn.end(), w) != e->hb.warn.end()) continue;
                fprintf(stderr, "[fastcore] host RAM plan: warning: %s\n", w.c_str());
                e->hb.warn.push_back(w);
            }
            hb::In shown = e->host_plan_in;  // (the line shows the real expert bytes; the estimate goes to the JSON)
            shown.experts = xb;
            std::string ln = hb::line(shown, e->hb);
            const std::string est = "(estimate)";
            const size_t at = ln.find(est);
            if (at != std::string::npos) {
                char b[64];
                snprintf(b, sizeof b, "(estimate %.1f GB)", e->host_plan_in.experts / 1e9);
                ln.replace(at, est.size(), b);
            }
            fprintf(stderr, "%s\n", ln.c_str());
            {  // the expert tiers with the real counts (groups / NGRP: experts on one card; TP: expert equivalents,
               // each term rounded on its own); with the disk tier: RAM = the tier's experts now
                long long gv = 0, gh = 0, gd = 0;
                bool dt = false;
                for (CardCore* w : e->W) { w->expert_tiers(gv, gh, &gd); dt = dt || w->dt_on(); }
                if (gv + gh + gd > 0) {
                    fc_disktier::In t = e->dt_in;
                    t.cold = (double)(gh + gd) * (double)GRP_BYTES;
                    t.ngram_pinned = e->table_locked;
                    const fc_disktier::Out o = fc_disktier::plan(t);
                    const long long nv = std::llround((double)gv / NGRP), nh = std::llround((double)gh / NGRP);
                    const long long nt = std::llround((double)(gv + gh + gd) / NGRP), nd = std::max(0LL, nt - nv - nh);
                    fprintf(stderr, "[fastcore] experts: %lld routed: %lld in VRAM, %lld in host RAM (pinned, %.1f GB), %lld on disk%s; %s%s\n", nt, nv, nh,
                            gh * (double)GRP_BYTES / 1e9, nd, dt ? " (disk tier: expert group file, O_DIRECT reads)" : "", fc_disktier::probe(t, o).c_str(),
                            !dt && o.needed ? fc_hostbudget::fmt(": %.0f of them would belong on disk (SPEEDY_FC_DISK_TIER=0 or no disk tier: pinned)",
                                                                 (double)o.n_disk).c_str() : "");
                }
            }
        }
        const double gb = e->archive_gb_plan();  // (host-RAM plan; default 48, SPEEDY_FC_KV_ARCHIVE_GB wins)
        e->budget = gb > 0 ? (size_t)(gb * 1e9) : 0;
        e->ckpt_every = std::max(0, options().checkpoint_every.or_(e->ckpt_every));  // 0 (or below): no periodic checkpoints
        e->ckpt_min = options().checkpoint_min.or_(e->ckpt_min);
        e->end_cut = options().end_cut.or_(e->end_cut);
        e->reserve = options().slot_reserve.or_(e->reserve);
        e->sl.assign(e->W[0]->num_slots(), Slot{});
        e->np = e->W[0]->periods();
        for (CardCore* w : e->W) e->np = std::min(e->np, w->periods());
        e->period = e->W[0]->period();
        for (CardCore* w : e->W) e->period = std::min(e->period, w->period());  // (PP x TP: stages of different ranks)
        {  // the window one conversation is served (fc_max_context, the start checks) fits the pool it lives in: never more
           // positions than np periods hold. Normally the pool is at least as big as the context and nothing changes
            const long long pool = (long long)e->np * e->period;
            if (pool < e->ctx) {
                fprintf(stderr, "[fastcore] context: requested %d tokens, KV pool %lld tokens: serving a %lld-token context per "
                        "conversation (longer requests are refused; SPEEDY_FC_KV_RAM_TOKENS / more GPU memory give a larger pool)\n",
                        e->ctx, pool, pool);
                e->ctx = (int)pool;
            }
        }
        if (options().checkpoints_kept.set) e->ckpt_keep = std::max(1, options().checkpoints_kept.or_(e->ckpt_keep));
        e->ckpt_tail = std::max(0, std::min(8, options().checkpoint_messages.or_(e->ckpt_tail)));
        e->ckpt_mark = options().message_start_token.or_(e->ckpt_mark);
        e->messages_gap = std::max(0, options().checkpoint_end_gap.or_(e->messages_gap));
        e->messages_always = options().checkpoint_messages_always != 0;
        if (e->ckpt_tail) {
            const bool on = e->messages_always || e->stops_are_cheap();
            e->messages_planned = on;
            if (on)
                fprintf(stderr, "[fastcore] checkpoints at the last %d message starts: on (token %d, not within %d rows of the prompt end%s)\n",
                        e->ckpt_tail, e->ckpt_mark, e->messages_gap, e->messages_always ? "; SPEEDY_FC_CKPT_TAIL_SNAP=1" : "");
            else
                fprintf(stderr, "[fastcore] checkpoints at the last %d message starts: off on this machine (> 10 GB of host-backed experts per card: "
                        "each prefill stop restages them); SPEEDY_FC_CKPT_TAIL_SNAP=1 turns them on\n", e->ckpt_tail);
        }
        e->log = options().log_slots;
        e->many_slots = options().batch_steps;
        e->max_pf = e->many_slots ? std::max(1, std::min(CardCore::PFSEG_MAX, options().prompts_at_once)) : 1;
        const bool pin = options().archive_pinned;
        // pinned system prefixes: their own host budget next to the archive's (0: off)
        const double pgb = e->pinned_gb_plan();  // (host-RAM plan; default 8, SPEEDY_FC_PREFIX_GB wins)
        e->pin_budget = e->budget && pgb > 0 ? (size_t)(pgb * 1e9) : 0;
        // the whole budget is page-locked from the start on: right after the load that takes 0.2 to 0.3 s per GB, while
        // serving with little memory free 6 to 16. It still waits for pauses and for free memory (HostPool::start).
        // SPEEDY_FC_ARCHIVE_HEADROOM_GB=n: only n GB ahead of use
        const double head = options().archive_headroom_gb.or_((e->budget + e->pin_budget) / 1e9);
        // Blocks of SPEEDY_FC_ARCHIVE_SLAB_MB: a job that comes while one is being page-locked waits for it, 1.9 s with
        // 1 GB when memory is short. The archive's pieces are per layer, some tens of MB, so 128 MB are enough.
        // Blocks locked before the load: what the final plan does not need goes back now, and nothing is locked in the
        // background afterwards, because that is what failed there.
        const bool early = archive_early() && e->hpool.pinned() > 0;
        if (early) {
            const size_t want = e->budget && pin ? e->budget + e->pin_budget : 0, have = e->hpool.pinned();
            if (have > want) e->hpool.release(have - want);
            fprintf(stderr, "[fastcore] archive pool (early): %.1f GB pinned before the load, %.1f GB kept (the plan after the load)\n",
                    have / 1e9, e->hpool.pinned() / 1e9);
        }
        if (e->budget && pin && !early)
            e->hpool.start(e->budget + e->pin_budget, (size_t)std::max(16, options().archive_slab_mb) << 20, (size_t)(head * 1e9));
        fprintf(stderr, "[fastcore] %zu sequence slots over a pool of %d periods; archive: %.1f GB host budget%s, checkpoints every %d tokens, "
                "pinned system prefixes %.1f GB\n", e->sl.size(), e->np, e->budget / 1e9, pin ? " (pinning in the background)" : " (pageable)",
                e->ckpt_every, e->pin_budget / 1e9);
        if (e->many_slots && e->sl.size() > 1)
            fprintf(stderr, "[fastcore] dynamic slots: max %zu, %d claimed at start%s\n", e->sl.size(), e->claimed_slots(),
                    options().reuse_idle_slots == 0 ? " (SPEEDY_FC_DYN_SLOTS=0: a new conversation takes a fresh slot first, as 2.0)"
                    : !e->W[0]->ss_lending() ? " (no state-block lending here: every slot stays claimed, as 2.0)"
                    : "; a new conversation grows into a lent slot only while the expert cache is not short, every resident one is "
                      "busy or the idle ones are warm, else it reuses an idle one's slot");
    }
    bool d3_off = false;  // D3 ended off after the TP load: its memory becomes expert-cache slots below
    bool d3_oom = false;  // D3 ended off because a C worker's load ran out of memory (the only case for the restart below)
    if (par == fc_stages::Par::PP_PREFILL) {
        int nohold = -1;
        for (size_t r = 0; r < workers_have.size(); r++) {
            if (workers_have[r]) { CUDA_CHECK(cudaSetDevice(e->devs[r])); CUDA_CHECK(cudaFree(workers_have[r])); }
            else if (nohold < 0) nohold = e->devs[r];
        }
        // The prompt workers must fit too: after the load each card needs their memory free, and their band if the KV
        // pool could not lend it (a pool cut short by other programs; the worker's load then ran out of memory). Else no
        // workers. SPEEDY_FC_CP_FIT=0: not checked; a failed load is still caught.
        int nofit = -1;
        const bool pre_off = cp_mode && d3g.off;  // decided before the KV pools were sized
        if (pre_off) {
            std::string ds;
            for (int d : d3g.unfit) ds += (ds.empty() ? "GPU" : ", GPU") + std::to_string(d);
            fprintf(stderr, "[fastcore] D3 off: %s could not keep its context-parallel worker (%.2f GB + its %.2f GB band: the band does "
                    "not fit the KV pool sized from the VRAM left, or the %.2f GB could not be kept free at start). Decided before "
                    "the KV pools were sized: their memory went to the KV pool and the expert cache. Plain TP2 (SPEEDY_FC_CP_FIT=0 "
                    "tries anyway)\n", ds.c_str(), worker_kept_bytes() / 1e9, worker_band_bytes(e->cp_ctx, e->ng) / 1e9, worker_kept_bytes() / 1e9);
            nohold = -1;
        }
        if (!pre_off && nohold < 0 && cp_mode && options().prompt_workers_fit) {
            for (int r = 0; r < e->ng && nofit < 0; r++) {
                size_t fr = 0, tot = 0;
                CUDA_CHECK(cudaSetDevice(e->devs[r]));
                if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void)cudaGetLastError(); continue; }
                const bool band = e->W[r]->lend_line_frac() < 1.0;
                const double bb = worker_band_bytes(e->cp_ctx, e->ng), need = worker_kept_bytes() + (band ? 0.0 : bb);
                if ((double)fr < need) {
                    nofit = e->devs[r];
                    char why[160];
                    if (band) snprintf(why, sizeof why, "%.2f GB; its band is in the KV pool", worker_kept_bytes() / 1e9);
                    else snprintf(why, sizeof why, "%.2f GB + its %.2f GB band: the KV pool is too small to lend it", worker_kept_bytes() / 1e9, bb / 1e9);
                    fprintf(stderr, "[fastcore] D3 off: GPU%d has %.2f GB free after the TP rank's load, its context-parallel worker needs "
                            "%.2f GB (%s). Plain TP2 (SPEEDY_FC_CP_FIT=0 tries anyway)\n", nofit, fr / 1e9, need / 1e9, why);
                } else {
                    fprintf(stderr, "[fastcore] CP hybrid: GPU%d fit: %.2f GB free after the TP rank's load, %.2f GB needed (band %s)\n",
                            e->devs[r], fr / 1e9, need / 1e9, band ? "in the KV pool" : "own");
                }
            }
        }
        // (the new start below is only for workers that ran out of memory while loading. In the other cases the pool has
        // that memory already, or a new start would give the same pool)
        bool cw_oom = false;
        if (pre_off || nohold >= 0 || nofit >= 0 || (cw_oom = !pp_hybrid_init(e, model, pp_bounds_v, cold, prior, draft_ids))) {
            // the stage would not fit next to the TP rank (its load would abort): degrade to tp, never abort
            if (nohold >= 0 && cp_mode)
                fprintf(stderr, "[fastcore] D3 off: GPU%d could not keep the context-parallel worker's %.2f GB free while the TP rank "
                        "loaded. Plain TP2\n", nohold, worker_kept_bytes() / 1e9);
            else if (nohold >= 0)
                fprintf(stderr, "[fastcore] PP hybrid: no room for the prefill stage on GPU%d (its memory could not be kept free while "
                        "the TP rank loaded): the pipeline is off, every prompt prefills in tp\n", nohold);
            // the cards filled up with experts while the workers' memory was kept free; it is free now and becomes
            // expert cache, after the drafter's buffers for the workers are gone too (below)
            d3_off = cp_mode;
            d3_oom = cp_mode && cw_oom;
        }
    }
    // the block drafter's buffers for the workers stay only when there are workers that fill them; else their memory
    // goes back
    for (CardCore* w : e->W) w->dfl_d3_unused();
    if (d3_off) {
        for (CardCore* w : e->W) w->ec_add_free("D3 off");
        // When all experts are on the cards, the cache has no use for this memory, about 4.5 GB per card, and the KV
        // pool cannot grow in place: other arrays lie behind it. So the process starts again without workers
        // (SPEEDY_FC_PAR=tp), and its pool gets the memory. Only after workers ran out of memory, when every card would
        // keep SPEEDY_FC_D3_OFF_RESTART_GB idle (0: never), and when the pool was sized by card memory or experts are
        // still read from host memory.
        const double rgb = options().prompt_workers_reload_gb;
        double idle = 1e30;
        bool gain = false;
        // (ec_uncached reads the cache's tables without a lock: their thread has not started yet, and the only writer is
        // the call above on this thread)
        bool vram_pool = false;
        for (CardCore* w : e->W) {
            idle = std::min(idle, (double)w->idle_bytes());
            vram_pool = vram_pool || w->kv_auto();
            gain = gain || w->kv_auto() || w->ec_uncached() > 0;
        }
        if (d3_oom && rgb > 0 && gain && idle >= rgb * 1e9) {
            char m[320];
            snprintf(m, sizeof m, "D3 off (a context-parallel worker's load ran out of memory) with %.2f GB per card idle: restarting "
                     "in plain TP2 (SPEEDY_FC_PAR=tp), whose load gives that memory to %s (SPEEDY_FC_D3_OFF_RESTART_GB=0 keeps this start)",
                     idle / 1e9, vram_pool ? "the KV pool" : "resident expert groups");
            fc_set_load_oom_fallback(nullptr);
            start_again("tp", "d3off", m);
        }
    }
    // the pipeline / context-parallel workers on a TP rank's card are this process's memory there (vram_tick)
    if (e->prompt_stages)
        for (CardCore* s : e->prompt_stages->S)
            for (CardCore* w : e->W)
                if (w->device() == s->device()) { w->card_peer_add(s); s->card_peer_add(w); }
    {  // after the load nothing reads the model's files except an n-gram table that stayed in its file (experts in host
        // memory, embedding and draft layer are copies). But they are the newest in the page cache, and the table's
        // pages would leave first. So the files leave it now, except one that is still read (decided by address).
        // SPEEDY_FC_WEIGHTS_COLD=0: they stay.
        if (options().drop_files_after_load) {
            auto in_use = [e](const void* base, size_t n) {
                const char *b = (const char*)base, *x = b + n;
                for (const uint8_t* q : e->ht.ngram8) if ((const char*)q >= b && (const char*)q < x) return true;
                for (const bf16* q : e->ht.ngram) if ((const char*)q >= b && (const char*)q < x) return true;
                return false;
            };
            const double t0 = secs();
            const long long c0 = meminfo_cached();
            PageOut o = e->st.page_out(in_use);
            const PageOut om = e->mst.page_out(in_use);
            o.dropped += om.dropped;
            o.requested += om.requested;
            o.measured = o.measured && om.measured;
            if (o.measured)
                fprintf(stderr, "[fastcore %.0fs] model files: %.1f GB of page cache paged out in %.1f s (SPEEDY_FC_WEIGHTS_COLD=0 keeps it)\n",
                        secs(), o.dropped / 1e9, secs() - t0);
            else  // (files of another user: the kernel reports their cache state only to the owner)
                fprintf(stderr, "[fastcore %.0fs] model files: page-out of %.1f GB requested in %.1f s, host page cache %.1f GB smaller "
                        "(SPEEDY_FC_WEIGHTS_COLD=0 keeps it)\n",
                        secs(), o.requested / 1e9, secs() - t0, (c0 - meminfo_cached()) / 1e9);
        }
    }
    if (e->comm.dcal && (e->pipeline_engine || !e->comm.p2p)) {  // mode B: the stages have their own 1-card comms
        if (e->pipeline_engine) fprintf(stderr, "[comm] decode collectives: none across cards, no calibration (pipeline mode B: its stages do not use the TP collectives)\n");
        else fprintf(stderr, "[comm] decode collectives: no calibration (no peer access), pinned host memory\n");
        comm_free_decode_host(e->comm);
        e->comm.dcal = false;
    }
    if (e->comm.dcal)  // (expert split, context and slots in the cache key: they change the decode step)
        decode_calibrate(e, model_dir, std::string("split ") + (split_s ? split_s : "") + " ctx " + std::to_string(e->ctx) +
                                           " slots " + std::to_string(e->sl.size()) +
                                           conf_key(e->W[0]));  // (a step checks another number of rows with them)
    fc_set_load_oom_fallback(nullptr);  // (the load is over: from here a stop stays a stop)
    if (!e->pipeline_engine) {  // how decoding exchanges data is known now: next to the mode's line
        auto nm = [&](int x) { return !e->comm.p2p || x == kXferHost ? "pinned host memory" : "P2P SM stores"; };
        const int d0 = e->dc_path[0] >= 0 ? e->dc_path[0] : e->comm.dxfer, d1 = e->dc_path[1] >= 0 ? e->dc_path[1] : d0;
        fprintf(stderr, "[fastcore] parallel mode %s, decode collectives: single sequence %s, batched %s\n", e->prompt_stages ? "pp_prefill" : "tp", nm(d0), nm(d1));
    }
    e->weights_path = model;
    e->disk_init(model);
    if (!e->pipeline_engine && flash_ng::RowsAhead::enabled() && options().big_prompt_batches.or_(1) != 0) {  // (pinned rows for base batches now)
        make_row_helper(e);
        e->ra->reserve(e->W[0]->pf_batch_base());
    }
    fc_memp::Monitor::get().start();  // (runtime host-memory pressure: sampled from now on, host_pressure.h)
    // with slots on demand the number of seats is the most that run at once. Scripts look for "ready, context N": keep
    // that first)
    fprintf(stderr, "[fastcore %.0fs] ready, context %d, max seats %d, kv %s\n", secs(), e->ctx,
            e->many_slots ? (int)e->sl.size() : 1, e->W[0]->kv_stream() ? "ram" : "vram");
    e->serves_now = true;
    for (CardCore* w : e->W) w->set_serving();  // (the whole load done: the VRAM-pressure check and serving-time reclaims start)
    if (e->prompt_stages)
        for (CardCore* w : e->prompt_stages->S) w->set_serving();
    return e;
}

void fc_destroy(void* p) {
    FE* e = (FE*)p;
    if (!e) return;
    if (e->bin) e->bdrop();  // (a batched step launched ahead: waited for, kept nothing)
    e->hpool.stop();  // the archive pool's pinning thread ends before anything is torn down
    if (e->disk_read) {  // (its blobs and fd belong to the read thread until it ends)
        e->disk_read->th.join();
        e->disk_read.reset();
    }
    e->dk.reset();  // the queued files are written first
    e->unlock_stop = true;
    if (e->unlock_thread.joinable()) e->unlock_thread.join();
    e->drain();
    e->workers_drop();
    for (auto& x : e->pfs) e->pipeline_rest(x.slot, true);
    if (e->ra) e->ra->stop();
    e->quit.store(true);
    e->wake_workers();  // wakes the sleeping rank workers (they see quit before they take a job)
    for (auto& t : e->pool) t.join();
    if (e->mon.joinable()) e->mon.join();
    if (e->pipeline_engine) fc_drv::async_steps().fetch_sub(1);  // (a later TP engine in this process is gated again)
    for (CardCore* w : e->W) if (w) w->dt_stop();  // its threads, pinned slabs and descriptors
    for (CardCore* w : e->W) if (w) w->free_head_host();  // the two-stage head's pinned rows (~1 GB)
    // GPU memory is released at process exit
}
