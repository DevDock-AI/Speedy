// src/fastcore/cold.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
void CardCore::ec_init() {
    int n = 0;
    std::vector<Layer*> ls;
    for (auto& L : L_) ls.push_back(&L);
    for (Layer* L : ls) { L->coff = n; n += L->ncold; }
    ec_n_ = n;
    ec_st_.ncold = n;
    ec_on_ = n > 0 && !(env_int("SPEEDY_FC_EC", 1) == 0) && !(views() && vres_ && vres_x_ == 0);  // (all resident: nothing to cache)
    // the expert-cache slots cover the K / V arrays from the top down and know the big-batch tails, not the
    // prefill-stage band [lend_off_, al_off_): cache copies and the stage's band rows could overwrite each other. Bands are
    // made only when every expert group is resident (no cold groups), so this should never fire; if it does, the cold
    // groups are read from host memory without the cache (correct, slower) instead of sharing rows with the band
    if (ec_on_ && lend_arr_) {
        ec_on_ = false;
        fprintf(stderr, "[fastcore] GPU%d: %d cold expert groups next to the prefill-stage band: dynamic expert cache off (host reads)\n", dev_, n);
    }
    if (!n) return;
    ec_tab_d_ = (uintptr_t*)dalloc((size_t)n * sizeof(uintptr_t));
    CUDA_CHECK(cudaHostAlloc((void**)&ec_tab_h_, (size_t)n * sizeof(uintptr_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&ec_touch_h_, n, cudaHostAllocMapped | cudaHostAllocPortable));
    memset(ec_touch_h_, 0, n);
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&ec_touch_d_, ec_touch_h_, 0));
    ec_host_.resize(n);
    ec_src_.resize(n);
    std::vector<double> prior(n, 0.0);
    // [win] expert-cache admissions (Linux candidate): with many host-backed groups (2 cards: 16.7 GB per card, batched
    // steps of 16-32 rows miss ~1,100 groups per card and step) the slow decay (0.999 per launch) kept old residents
    // "hotter" than new misses, so admissions stopped at the hysteresis long before the copy cap. 0.99 per launch makes
    // the cache follow the recent routing; batched steps admit up to 128 groups per launch (ec_admit_late), single-
    // sequence launches keep 16 (128 there: 2 cards narrative 210 -> 196 tok/s, the copies compete with the step's own
    // host reads). 2 cards: decode hit rate 60 -> 70 %, c=4 252 -> 266-286 tok/s, c=8 344 -> 344-365, c=1 code
    // 225 -> 251, narrative within noise; 3 cards unchanged. Only where groups are read from changes: bit-identical.
    // SPEEDY_FC_EC_DECAY / SPEEDY_FC_EC_COPIES (both) / SPEEDY_FC_EC_COPIES_B (batched) override.
    const bool win = fc_os::windows_rules();
    const double kEcDecay0 = win ? 0.99 : 0.999;
    const int kEcCopiesB0 = win ? 128 : ec_maxcopy_;
    // one small card (8 / 12 / 16 GB, g_small_card): the cache holds 0-45 % of the experts and every step is
    // miss-bound, so it follows the recent routing (0.99 per launch) and admits up to 64 groups per single-sequence launch
    // (128 batched): A-KF c=1 code / narrative 12 GB 135.2 / 102.5 -> 157.1 / 121.7 tok/s, 8 GB 75.7 / 52.0 -> 92.5 / 70.2,
    // 16 GB 252.4 / 206.2 -> 286.8 / 230.0; md5 unchanged. 24 GB cards and several cards: as before, except
    // two cards in small mode (smaller card < 14 GiB): both TP ranks take these constants
    const bool small = g_small_card(), open = !open_pieces_.empty();
    const double kEcDecay = small ? 0.99 : open ? fc_open::kDecay : kEcDecay0;
    const int kEcCopiesB = small ? 128 : open ? fc_open::kCopiesBatched : kEcCopiesB0;
    if ((small || open) && !env_set("SPEEDY_FC_EC_COPIES")) ec_maxcopy_ = fc_open::kCopies;
    const double decay = env_double("SPEEDY_FC_EC_DECAY", kEcDecay);  // per launch
    ec_logd_ = std::log(decay);
    ec_order_ = options().admit_late.or_(0);
    ec_hyst_ = env_double("SPEEDY_FC_EC_HYST", ec_hyst_);
    ec_maxcopy_ = env_int("SPEEDY_FC_EC_COPIES", ec_maxcopy_);
    ec_maxcopy_b_ = env_int("SPEEDY_FC_EC_COPIES_B", env_set("SPEEDY_FC_EC_COPIES") ? ec_maxcopy_ : kEcCopiesB);
    for (int li = 0; li < LAYERS; li++) {
        const Layer& L = L_[li];
        for (int j = 0; j < L.ncold; j++) {
            const int ci = L.coff + j;
            ec_host_[ci] = (uintptr_t)cold_d(L, j);
            ec_src_[ci] = cold_h(L, j);
            if ((int)ec_prior_.size() == LAYERS * NE) prior[ci] = ec_prior_[(size_t)li * NE + L.cexp[j]];
        }
    }
    ec_slot_of_.assign(n, -1);
    ec_pend_.assign(n, 0);
    ec_ls_.assign(n, -1e300);
    // prior: steady-state count of a group routed with probability p per token, ~3 tokens per launch
    for (int ci = 0; ci < n; ci++)
        if (prior[ci] > 0) ec_ls_[ci] = std::log(3.0 * prior[ci] / (1.0 - decay));
    for (int ci = 0; ci < n; ci++) ec_revert(ci);  // (disk tier: its RAM slot or absent)
    for (const Layer& L : L_)  // resident view copies: device memory, read in place
        for (int j = 0; j < (int)L.cdev.size() && j < L.ncold; j++)
            if (L.cdev[j] == 2) ec_tab_h_[L.coff + j] = ec_host_[L.coff + j];
    if (ec_on_) {
        // SPEEDY_FC_EC_OPEN: the opened room first, so the seed below puts the most used groups there, where they were
        for (auto& [q, m] : open_pieces_) {
            fx_pieces_.push_back({q, m, (int)ec_slots_.size(), true});
            lend_own_.push_back({(uintptr_t)q, 0});
            for (int i = 0; i < m; i++) {
                EcSlot sl;
                sl.addr = q + (size_t)i * GRP_BYTES;
                sl.off = (size_t)-1 >> 1;  // (never under KV rows)
                sl.ci = -1;
                sl.live = true;
                sl.fx = true;
                CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                ec_slots_.push_back(sl);
            }
        }
        if (open) {
            ec_use_.start(n);
            if (env_int("SPEEDY_FC_VRAM_ADAPT", 1)) vadapt_ = true;
        }
        const size_t nopen = ec_slots_.size();
        std::vector<Layer*> kvl = ls;
        if (has_mtp_) kvl.push_back(&mtp_);
        const size_t asz = (size_t)srows_ * NKV * kv_hb();
        const int per = (int)(asz / GRP_BYTES);
        for (Layer* L : kvl) {
            if (!L->full || !L->kc || cpdyn_) continue;  // (dynamic band: the K / V address space is not mapped)
            for (uint8_t* base : {L->kc, L->vc})
                for (int s2 = 0; s2 < per; s2++) {
                    EcSlot sl;
                    sl.off = asz - (size_t)(s2 + 1) * GRP_BYTES;
                    sl.addr = (char*)base + sl.off;
                    sl.ci = -1;
                    sl.live = true;
                    sl.al = al_arr_ && !kvs_ && sl.off + GRP_BYTES > al_off_;  // also big-batch rows (al_*)
                    CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                    ec_slots_.push_back(sl);
                }
        }
        // KV streaming: the indexer keys cover the whole (host-sized) pool; the tail above the contexts' blocks holds
        // expert-cache slots too (taken back as the contexts grow, like the K / V tails)
        const size_t iasz = (size_t)(rows_ / IDX_R) * IDX_HD * 2;
        if (kvs_)
            for (Layer* L : kvl) {
                if (!L->full || !L->ikb) continue;
                for (int s2 = 0; s2 < (int)(iasz / GRP_BYTES); s2++) {
                    EcSlot sl;
                    sl.off = iasz - (size_t)(s2 + 1) * GRP_BYTES;
                    sl.addr = (char*)L->ikb + sl.off;
                    sl.ci = -1;
                    sl.live = true;
                    sl.ik = true;
                    CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                    ec_slots_.push_back(sl);
                }
            }
        // slots ordered by offset descending (the last to be reclaimed by a growing context first; indexer-key slots
        // by their share of the array)
        // (the KV tails shared with big batches, al, after the others: filled last, like the bt slots)
        std::stable_sort(ec_slots_.begin() + nopen, ec_slots_.end(), [&](const EcSlot& a, const EcSlot& b) {
            if (a.al != b.al) return b.al;
            if (a.ik == b.ik) return a.off > b.off;
            return (double)a.off / (a.ik ? iasz : asz) > (double)b.off / (b.ik ? iasz : asz);
        });
        // the big-batch buffer tails (bt): after the KV slots (filled last), taken back for every big prefill batch
        static const bool bt_on = env_int("SPEEDY_FC_PFB_LEND", 1);
        for (auto& [base, len] : bt_regs_) {
            if (!bt_on) break;
            const size_t a0 = ((size_t)base + 255) & ~(size_t)255, end = (size_t)base + len;
            for (size_t a = a0; a + GRP_BYTES <= end; a += GRP_BYTES) {
                EcSlot sl;
                sl.off = 0;
                sl.addr = (char*)a;
                sl.ci = -1;
                sl.live = true;
                sl.bt = true;
                CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                ec_slots_.push_back(sl);
                ec_st_.bt_slots++;
            }
        }
        // the state blocks of the sequence slots (after everything else: filled last; live while their
        // slot holds no conversation). Not on pipeline stages (their slots follow the driver's batches).
        ss_on_ = env_int("SPEEDY_FC_SS_LEND", 1) && !p_.pp() && ss_regs_.size() > 1 && ss_regs_.size() <= 64;
        if (ss_on_) ss_want_ = (ss_regs_.size() >= 64 ? ~0ull : (1ull << ss_regs_.size()) - 1) & ~(1ull << cur_slot_);  // (no conversations yet)
        // the lent blocks (backed, not the bound slot) are live from the start and seeded with the other slots
        // below: they started empty and filled at the copy rate during the first request (12 GB, 16 slots: first request
        // -9 %). SPEEDY_FC_SS_SEED=0: off (lent from the first tick, empty)
        static const bool ss_seed = env_int("SPEEDY_FC_SS_SEED", 1) != 0;
        const unsigned long long lent0 = slotp::seed_lent0(ss_on_, ss_seed, ss_want_.load(), ss_mapped_.load(), cur_slot_);
        ss_taken_ = lent0;
        for (int s = 0; ss_on_ && s < (int)ss_regs_.size(); s++) {
            const size_t a0 = ((size_t)ss_regs_[s].first + 255) & ~(size_t)255, end = (size_t)ss_regs_[s].first + ss_regs_[s].second;
            for (size_t a = a0; a + GRP_BYTES <= end; a += GRP_BYTES) {
                EcSlot sl;
                sl.off = (size_t)-1 >> 1;  // (never under KV rows: the frozen-calibration and KV-bound checks skip it)
                sl.addr = (char*)a;
                sl.ci = -1;
                sl.live = ((lent0 >> s) & 1ull) != 0;  // (else lent from the first tick after ss_release)
                sl.ss = s;
                CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
                ec_slots_.push_back(sl);
            }
        }
        mkstream(&ec_cs_, cudaStreamNonBlocking, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&ec_evt_, cudaEventDisableTiming));
        // seed: the hottest cold groups by the router-trace prior (ties by index) into the slots, synchronously
        std::vector<int> ord(n);
        for (int i = 0; i < n; i++) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return prior[a] > prior[b]; });
        static const int seed_max = env_int("SPEEDY_FC_EC_SEED", 1 << 30);
        // (the state-block slots come last in ec_slots_; those lent from the start (lent0) are seeded too, never
        // the bound slot's or an unbacked block's: the seed walks the seedable slots, not the first indices)
        std::vector<int> ss_of(ec_slots_.size());
        std::vector<char> live(ec_slots_.size());
        for (size_t i = 0; i < ec_slots_.size(); i++) ss_of[i] = ec_slots_[i].ss, live[i] = ec_slots_[i].live;
        const std::vector<int> seedable = slotp::seedable_slots(ss_of, live);  // (review L9: unit-tested)
        const int ns = std::min<int>({n, (int)seedable.size(), seed_max});
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaEventRecord(a, ec_cs_));
        for (int k = 0, k2 = 0; k < n && k2 < ns; k++) {
            const int i = seedable[k2];
            const int ci = ord[k];
            // (from its RAM slot; review N6: a group that is not in RAM is not seeded, no
            // single-group disk reads; without the disk tier every group is seeded as before)
            if (!ec_src_copy(ec_slots_[i].addr, ci, ec_cs_, false)) continue;
            k2++;
            ec_slots_[i].ci = ci;
            ec_slot_of_[ci] = i;
            auto dl = dt_lock();
            ec_tab_h_[ci] = (uintptr_t)ec_slots_[i].addr;
        }
        CUDA_CHECK(cudaEventRecord(b, ec_cs_));
        dt_pin_commit(ec_cs_);
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (ns && ms > 0) ec_st_.seed_gbs = (double)ns * GRP_BYTES / (ms * 1e6);
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
        ec_st_.slots = ec_slots_.size();
        ec_bound_ = 0;
    }
    CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)n * sizeof(uintptr_t), cudaMemcpyHostToDevice));
    host_experts_start();
}

// issue #59: a D3 C worker whose load ran out of memory used to keep its partial allocations (2 x 16 GB cards:
// the TP ranks then served with that VRAM idle). Everything it made on the device goes back here
size_t CardCore::release_failed_load(bool tp_rank) {
    CUDA_CHECK(cudaSetDevice(dev_));
    if (tp_rank && dfl_) dfl_drop(true);  // (review L3) the drafter (SPEEDY_FC_DFLASH=1): its stores, codebook reference
    (void)cudaDeviceSynchronize();  // (load time: no work in flight on this card that is not this worker's or finished)
    (void)cudaGetLastError();
    const size_t had = wbytes_;
    drop_all_graphs(nullptr);
    dt_release();  // the RAM tier, its threads and the group file
    host_experts_stop();
    // (review L3) the lazy slot blocks: chunks released, address ranges freed (small_load_retry loads again)
    for (auto& r : ss_vr_) r.free_all();
    ss_vr_.clear();
    ss_mapped_ = ~0ull;
    ss_host_ = 0;
    oom_reserve_free();  // (review L3: its graph-instantiate reserve, if alloc_state ran; outside allocs_)
    free_head_host();    // (review L3: the two-stage head's pinned rows, if its load got that far)
    for (auto& [p, n] : allocs_) {
        const uintptr_t a = (uintptr_t)p;
        auto it = std::find_if(vmm_ranges_.begin(), vmm_ranges_.end(), [&](const auto& r) { return r.first == a; });
        if (it == vmm_ranges_.end()) { cudaFree(p); continue; }
        size_t off = 0;
        for (size_t sz : it->second) { cuMemUnmap((CUdeviceptr)(a + off), sz); off += sz; }  // (handles released below / owned by the TP rank)
        size_t va_n = n;  // (a big-batch buffer: its whole reserved range, not only the backed rows)
        for (const BtLazy& z : bt_lazy_) if ((uintptr_t)z.va == a) va_n = z.tot_b;
        cuMemAddressFree((CUdeviceptr)a, va_n);
    }
    allocs_.clear();
    vmm_ranges_.clear();
    bt_lazy_.clear();
    bt_gran_ = 0;
    for (unsigned long long h : al_pool_) cuMemRelease((CUmemGenericAllocationHandle)h);
    for (unsigned long long h : lend_pool_) cuMemRelease((CUmemGenericAllocationHandle)h);
    al_pool_.clear();
    lend_pool_.clear();
    for (auto& c : vch_) cuMemRelease((CUmemGenericAllocationHandle)(c.host ? c.hhost : c.hdev));
    vch_.clear();
    for (size_t k = 0; k < cp_kvva_.size(); k++) {  // dynamic K / V: VA only (mapped per prompt, TP rank's chunks)
        if (k < cp_kvmap_.size() && cp_kvmap_[k]) cuMemUnmap((CUdeviceptr)cp_kvva_[k], cp_kvmap_[k]);
        cuMemAddressFree((CUdeviceptr)cp_kvva_[k], cp_kvres_);
    }
    cp_kvva_.clear();
    cp_kvmap_.clear();
    arena_.clear();
    // (review L1: every stream it made out of the watchdog first: st_ and cst_ are registered, the slot is TP rank 0's too)
    for (cudaStream_t q : mk_streams_) fc_wd_unstream(wdid_, (void*)q);
    for (cudaStream_t q : mk_streams_) cudaStreamDestroy(q);
    mk_streams_.clear();
    st_ = nullptr;
    if (st_part_) cudaStreamDestroy(st_part_);  // (review L3: the SM partition's streams and hand-off event, cp_part_init)
    if (cpst_part_) cudaStreamDestroy(cpst_part_);
    if (part_ev_) cudaEventDestroy(part_ev_);
    st_part_ = cpst_part_ = nullptr;
    part_ev_ = nullptr;
    part_share_ = {};
    if (!tp_rank)  // (a TP rank's comm is the engine's, kept for the next worker)
        for (void* q : {(void*)comm_.ll, (void*)comm_.data, (void*)comm_.flags}) if (q) cudaFreeHost(q);  // (its own 1-card comm: host buffers only)
    comm_.ll = nullptr;
    comm_.data = nullptr;
    comm_.flags = nullptr;
    if (tp_rank) {  // its pinned host memory: the next worker pins its own (no double host RAM)
        size_t hb = 0;
        if (kvh_lazy_) {  // (review L2) lazy KV in RAM: every slab registered so far (whole slabs from row 0), then the mappings
            for (const HArr& a : kvh_arr_) {
                for (int a0 = 0; a0 < rows_; a0 += std::max(1, kvh_slab_))
                    if (cudaHostUnregister(a.p + (size_t)a0 * a.row) != cudaSuccess) { (void)cudaGetLastError(); break; }
                fc_os::zeros_release(a.p, (size_t)rows_ * a.row);
            }
            kvh_arr_.clear();
            kvh_pinned_ = 0;
        }
        auto mapped_free = [](void* d) {  // (a mapped buffer known by its device address: the host pointer frees it)
            if (!d) return;
            cudaPointerAttributes a{};
            if (cudaPointerGetAttributes(&a, d) == cudaSuccess && a.hostPointer && cudaFreeHost(a.hostPointer) == cudaSuccess) return;
            (void)cudaGetLastError();
        };
        auto layer_host = [&](Layer& L) {
            if (L.hgroups_h) {  // host-backed expert groups (pin_host)
                size_t n = 0;
                if (unpin_host(L.hgroups_h, nullptr, &n)) hb += n;
                L.hgroups_h = nullptr;
                L.hgroups = nullptr;
            }
            // KV in host RAM (cudaHostAlloc at a mapped device address; lazy pinning: reserved address space, kept)
            if (!kvh_lazy_)
                for (void* d : {(void*)L.kvp.m.hk, (void*)L.kvp.m.hv, (void*)L.kvp.m.hks, (void*)L.kvp.m.hvs}) mapped_free(d);
            L.kvp.m.hk = L.kvp.m.hv = nullptr;
            L.kvp.m.hks = L.kvp.m.hvs = nullptr;
        };
        for (Layer& L : L_) layer_host(L);
        layer_host(mtp_);
        hb += kvs_host_;
        kvs_host_ = 0;
        // the staging rows and step buffers in pinned host memory (cudaHostAlloc)
        for (void** q : {(void**)&ackh_, (void**)&cposh_, (void**)&rbch_h_, (void**)&segslot_h_, (void**)&rsl_h_, (void**)&hsl_h_,
                         (void**)&pfmo_h_, (void**)&tok_h_, (void**)&pos_h_, (void**)&out_h_, (void**)&ple_h_, (void**)&pfh_tok_,
                         (void**)&pfh_mt_, (void**)&pfh_pos_, (void**)&pfh_out_, (void**)&pfh_ple_, (void**)&em_h_, (void**)&drh_,
                         (void**)&lpc_h_, (void**)&lps_h_, (void**)&lpx_h_, (void**)&kvrb_h_, (void**)&bseg_h_, (void**)&bem_h_,
                         (void**)&nf_h_, (void**)&nfr_h_, (void**)&pfs_tabv_h_, (void**)&ec_tab_h_, (void**)&ec_touch_h_})  // (review L4)
            if (*q) { cudaFreeHost(*q); *q = nullptr; }
        mapped_free(hagf_);  // (review L4: mapped, known by the device address)
        mapped_free(hxf_);
        hagf_ = hxf_ = nullptr;
        // (review M1) the host staging rows of the prefill exchanges without peer access (alloc_staging, comm_.xfer
        // == kXferHost: two consumer cards): posix_memalign + cudaHostRegister (Windows with SPEEDY_FC_XZC bits 2 / 4: cudaHostAlloc
        // mapped). Kept by a failed load before: one pair per card and retry, pinned host RAM next to the routed experts
        auto rows_free = [&](void* q, bool host_alloc) {
            if (!q) return;
            if (host_alloc) {
                if (cudaFreeHost(q) != cudaSuccess) (void)cudaGetLastError();
                return;
            }
            if (cudaHostUnregister(q) != cudaSuccess) (void)cudaGetLastError();
            fc_os::mem_free(q);
        };
        rows_free(hag_h_, xzc_ag_);
        rows_free(hx_, xzc_qx_ != 0);
        if (hag_h_ || hx_) hb += hstage_b_;
        hag_h_ = nullptr;
        hx_ = nullptr;
        hstage_b_ = 0;
        {  // (review N2) a released TP rank (nothing keeps the worker): the events of alloc_state /
           // alloc_staging / ec_init (one per expert-cache slot included: thousands per load), kept by a failed load before
           // (the device is idle: synchronized above, graphs dropped)
            auto ev = [](cudaEvent_t& e) {
                if (e && cudaEventDestroy(e) != cudaSuccess) (void)cudaGetLastError();
                e = nullptr;
            };
            for (EcSlot& sl : ec_slots_) ev(sl.ev);
            ec_slots_.clear();
            ec_slot_of_.clear();
            ev(hev_fork_), ev(hev_join_), ev(evs_), ev(evm_), ev(pfe0_), ev(pfe1_), ev(ec_evt_), ev(xcf_);
            for (auto& e : hev_in_) ev(e);
            for (auto& e : evp_) ev(e);
            for (auto& e : evd_) ev(e);
            for (auto& e : acke_) ev(e);
            for (auto& p2 : evr_) for (auto& e : p2) ev(e);
            for (auto& e : pfs_cp_) ev(e);
            for (auto& e : pfs_used_) ev(e);
            for (auto& e : xce_) ev(e);
        }
        // the decode exchanges through host memory (comm_.dhost, two cards): their host slots and their device
        // pull slots live outside allocs_ (free_dhost frees them while serving). A failed load left them behind: 132 MB of
        // VRAM per card and retry (2 x 8 GB, measured), so every retry started with less than the one before
        for (void* q : {(void*)xrecvH_, (void*)xqrecvH_, (void*)xirecvH_, (void*)xflagsH_, (void*)xqflagsH_, (void*)xiflagsH_})
            if (q) comm_host_free(q);
        xrecvH_ = xqrecvH_ = xirecvH_ = nullptr;
        xflagsH_ = xqflagsH_ = xiflagsH_ = nullptr;
        for (void* q : {(void*)xrecvdH_, (void*)xqrecvdH_, (void*)xflagdH_, (void*)xqflagdH_, (void*)xiflagdH_, (void*)xpcntH_})
            if (q) (void)cudaFree(q);
        xrecvdH_ = xqrecvdH_ = nullptr;
        xflagdH_ = xqflagdH_ = xiflagdH_ = xpcntH_ = nullptr;
        if (!comm_.p2p && p_.ngpu > 1)  // (palloc without peer access: the QSA exchanges' receive slots in mapped pinned host memory)
            for (void** q : {(void**)&xrecv_, (void**)&xflags_, (void**)&xqrecv_, (void**)&xqflags_, (void**)&xirecv_, (void**)&xiflags_}) {
                mapped_free(*q);
                *q = nullptr;
            }
        {  // (review L9) out of the card's GEMM-hook list (the object itself stays: no destructor runs on a half-loaded worker;
           // what it keeps is its host-side bookkeeping, a few MB per retry, at most 8)
            std::lock_guard<std::mutex> lk(gemm_hook_mu());
            auto& v = gemm_hook_card()[dev_];
            v.erase(std::remove(v.begin(), v.end(), this), v.end());
        }
        host_bytes_ = 0;
        if (dev_first_) {  // (the next worker on this card is its first again: watchdog identity, GEMM hook)
            std::lock_guard<std::mutex> lk(card_workers_mu());
            std::vector<int>& v = card_workers();
            if (auto it = std::find(v.begin(), v.end(), dev_); it != v.end()) v.erase(it);
        }
        if (hb && p_.rank == 0) fprintf(stderr, "[fastcore] GPU%d: %.2f GB of pinned host memory of the failed load given back\n", dev_, hb / 1e9);
    }
    g_s1.release();  // (this thread's load scratch: the load threw before its own release)
    g_s2.release();
    g_s3.release();
    g_hs.release();
    (void)cudaGetLastError();
    wbytes_ = 0;
    return had;
}

int CardCore::ec_add_free(const char* why) {
    if (!ec_on_ || !ec_n_ || p_.pp()) return 0;
    CUDA_CHECK(cudaSetDevice(dev_));
    int unc = 0;  // cold groups without a device copy now
    for (int ci = 0; ci < ec_n_; ci++) unc += ec_slot_of_[ci] < 0 && !ec_pend_[ci];
    const long long fr = (long long)free_bytes(), margin = (long long)(load_margin().total_mb * 1048576.0);
    const long long avail = (long long)((double)(fr - margin) * card_share_);
    // (review M3b: capped by every cold group, not by those uncached now: the KV-tail slots a growing context takes back
    // hand their groups to the empty fx slots through the admissions, so this VRAM is not idle in a long conversation)
    const long long want = std::min<long long>(avail > 0 ? avail / (long long)GRP_BYTES : 0, ec_n_);
    std::vector<char*> addrs;
    const long long piece = std::max<long long>(1, (256LL << 20) / (long long)GRP_BYTES);  // (pieces: no single huge block needed)
    while ((long long)addrs.size() < want) {
        const long long n = std::min<long long>(piece, want - (long long)addrs.size());
        char* q = (char*)dalloc_try((size_t)n * GRP_BYTES);
        if (!q) break;
        fx_pieces_.push_back({q, (int)n, (int)(ec_slots_.size() + addrs.size()), true});
        lend_own_.push_back({(uintptr_t)q, 0});  // (review L6, SPEEDY_FC_LEND_CHECK: the whole block is lent to the cache)
        for (long long i = 0; i < n; i++) addrs.push_back(q + (size_t)i * GRP_BYTES);
    }
    std::vector<int> cand;
    for (int ci = 0; ci < ec_n_; ci++)
        if (ec_slot_of_[ci] < 0 && !ec_pend_[ci]) cand.push_back(ci);
    const size_t k = std::min(cand.size(), addrs.size());
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [&](int a2, int b2) { return ec_ls_[a2] > ec_ls_[b2]; });
    for (size_t i = 0; i < addrs.size(); i++) {
        EcSlot sl;
        sl.addr = addrs[i];
        sl.off = (size_t)-1 >> 1;  // (never under KV rows: the frozen-calibration and KV-bound checks skip it)
        sl.ci = -1;
        sl.live = true;
        sl.fx = true;
        CUDA_CHECK(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
        if (i < k && ec_src_copy(sl.addr, cand[i], ec_cs_, false)) {  // (only groups in RAM)
            sl.ci = cand[i];
            ec_slot_of_[sl.ci] = (int)ec_slots_.size();
            auto dl = dt_lock();
            ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
        }
        ec_slots_.push_back(sl);
    }
    if (!addrs.empty()) {
        dt_pin_commit(ec_cs_);
        CUDA_CHECK(cudaStreamSynchronize(ec_cs_));
        CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice));
        ec_st_.slots = ec_slots_.size();
        // (review M3a: the VRAM-pressure check runs for the fx pieces even without resident chunks; SPEEDY_FC_VRAM_ADAPT=0: off)
        if (env_int("SPEEDY_FC_VRAM_ADAPT", 1)) vadapt_ = true;
    }
    fprintf(stderr, "[fastcore] GPU%d %s: %.2f GB free above the %.0f MB load margin -> %zu dedicated expert-cache slots (%.2f GB, "
            "%zu filled now, the rest as the cache admits; given back first under VRAM pressure), %d of %d cold groups still "
            "read from host memory\n", dev_, why, std::max(0LL, fr - margin) / 1e9, margin / 1048576.0, addrs.size(),
            addrs.size() * (double)GRP_BYTES / 1e9, k, unc - (int)k, ec_n_);
    return (int)addrs.size();
}

size_t CardCore::idle_bytes() const {
    const long long fr = (long long)free_bytes(), margin = (long long)(load_margin().total_mb * 1048576.0);
    return fr > margin ? (size_t)((double)(fr - margin) * card_share_) : 0;
}

int CardCore::ec_uncached() const {
    if ((int)ec_slot_of_.size() < ec_n_ || (int)ec_pend_.size() < ec_n_) return ec_n_;  // (no cache built: all host-read)
    int unc = 0;
    for (int ci = 0; ci < ec_n_; ci++) unc += ec_slot_of_[ci] < 0 && !ec_pend_[ci];
    return unc;
}

// VRAM pressure: the fx pieces go back before any resident chunk moves (they hold colder groups, and freeing
// them costs no copy). Their groups are read from the host copy again (table entry | 1, as an evicted slot), the table
// update is ordered on the work stream and every stream of this worker drains before the memory is freed (kernels in
// flight may read a slot). Called from vram_tick only, i.e. at ec_tick's start between launches (no launch is being
// assembled with slot addresses), never inside a capture. The newest pieces first; returns the bytes freed
size_t CardCore::ec_fx_shed(size_t need) {
    if (need == 0 || fx_pieces_.empty() || !st_) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    std::vector<size_t> pick;
    size_t tot = 0;
    for (size_t i = fx_pieces_.size(); i-- > 0 && tot < need;)
        if (fx_pieces_[i].held) { pick.push_back(i); tot += (size_t)fx_pieces_[i].n * GRP_BYTES; }
    if (pick.empty() || !vmove_begin()) return 0;  // (mode A: a prompt in the pipeline: later)
    CUDA_CHECK(cudaSetDevice(dev_));
    int out = 0;
    for (size_t i : pick)
        for (int s2 = fx_pieces_[i].s0; s2 < fx_pieces_[i].s0 + fx_pieces_[i].n; s2++) {
            EcSlot& sl = ec_slots_[s2];
            if (sl.ci >= 0) {
                ec_pend_[sl.ci] = 0;  // (a copy in flight into it: drained below before the free)
                ec_revert(sl.ci);
                ec_slot_of_[sl.ci] = -1;
                sl.ci = -1;
                out++;
            }
            sl.live = false;
        }
    CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    ec_dirty_ = false;
    vram_quiesce();
    const double f0 = free_bytes() / 1048576.0;
    size_t freed = 0;
    for (size_t i : pick) {
        FxPiece& pc = fx_pieces_[i];
        const size_t b = (size_t)pc.n * GRP_BYTES;
        CUDA_CHECK(cudaFree(pc.base));
        for (size_t j = 0; j < allocs_.size(); j++)
            if (allocs_[j].first == pc.base) { allocs_.erase(allocs_.begin() + j); break; }
        for (size_t j = 0; j < lend_own_.size(); j++)
            if (lend_own_[j].first == (uintptr_t)pc.base) { lend_own_.erase(lend_own_.begin() + j); break; }
        wbytes_ -= b;
        fx_off_bytes_ += b;
        pc.held = false;
        pc.base = nullptr;
        freed += b;
    }
    vmove_end();
    fprintf(stderr, "[fastcore] GPU%d VRAM pressure: %.0f MB free, %.0f MB of dedicated expert-cache slots given back first (%d groups "
            "read from host memory again; %.0f MB of them given back now), %.0f MB free after\n", dev_, f0, freed / 1048576.0, out,
            fx_off_bytes_ / 1048576.0, free_bytes() / 1048576.0);
    return freed;
}

// the way back (vram_regrow, after every resident chunk is back): the oldest given-back piece allocated again
// if it fits in max_bytes; its slots come back empty and live, the admissions refill them
size_t CardCore::ec_fx_regrow(size_t max_bytes) {
    if (!fx_off_bytes_ || !st_) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st_, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return 0; }
    for (FxPiece& pc : fx_pieces_) {
        if (pc.held) continue;
        const size_t b = (size_t)pc.n * GRP_BYTES;
        if (b > max_bytes) return 0;
        CUDA_CHECK(cudaSetDevice(dev_));
        char* q = (char*)dalloc_try(b);
        if (!q) return 0;
        pc.base = q;
        pc.held = true;
        lend_own_.push_back({(uintptr_t)q, 0});
        for (int i = 0; i < pc.n; i++) {
            EcSlot& sl = ec_slots_[pc.s0 + i];
            sl.addr = q + (size_t)i * GRP_BYTES;
            sl.ci = -1;
            sl.live = true;
        }
        fx_off_bytes_ -= b;
        fprintf(stderr, "[fastcore] GPU%d VRAM free again: %.0f MB of dedicated expert-cache slots back (empty, refilled as the cache "
                "admits; %.0f MB still given back), %.0f MB free\n", dev_, b / 1048576.0, fx_off_bytes_ / 1048576.0, free_bytes() / 1048576.0);
        return b;
    }
    return 0;
}

// touches of the last launch -> statistics, access counts, copy candidates are collected by ec_tick
void CardCore::ec_freeze(bool on) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (ec_n_) memset(ec_touch_h_, 0, ec_n_);
    ec_kind_ = -1;
    ec_frozen_ = on;
    if (on) return;
    // KV in RAM: the calibration's block cache sat on frozen expert slots, which are restored below: drop its entries
    // (the next tick sizes it again; review qfn_fix136 M3)
    if (kvs_ && ec_n_ && ec_on_) kvs_set_pe(0);  // (without the expert cache the block cache keeps all P blocks)
    // the slots the frozen launches' KV rows went over (ec_tick): their groups back from the host copy, the cache as before
    bool any = false;
    for (auto& sl : ec_slots_)
        if (sl.fz) {
            sl.fz = false;
            // (from its RAM slot; review N6: a group no longer in RAM leaves the slot empty, the
            // admissions refill it, instead of a synchronous single-group disk read)
            if (!ec_src_copy(sl.addr, sl.ci, ec_cs_, false)) {
                if (ec_slot_of_[sl.ci] >= 0 && &ec_slots_[ec_slot_of_[sl.ci]] == &sl) ec_slot_of_[sl.ci] = -1;
                sl.ci = -1;
                continue;
            }
            auto dl = dt_lock();
            ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
            any = true;
        }
    if (!any) return;
    dt_pin_commit(ec_cs_);
    CUDA_CHECK(cudaStreamSynchronize(ec_cs_));
    CUDA_CHECK(cudaMemcpy(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice));
}
void CardCore::ec_collect() {
    if (!ec_n_ || ec_kind_ < 0 || ec_frozen_) return;
    const bool dtk = dt_ && ec_kind_ == 0;  // decode's uses: the RAM tier's LRU order (review N7: the touched keys)
    if (dtk) dt_tk_.clear();
    long long t = 0, ms = 0;
    const bool in_use = !ec_use_.at.empty() && ec_kind_ == 0;
    if (in_use) ec_use_.step++;
    for (int ci = 0; ci < ec_n_; ci++) {
        if (!ec_touch_h_[ci]) continue;
        ec_touch_h_[ci] = 0;
        t++;
        if (in_use) ec_use_.note(ci);
        if (dtk) {
            const int key = dt_key(ci);
            if (dt_tk_.empty() || dt_tk_.back() != key) dt_tk_.push_back(key);
        }
        if (ec_tab_h_[ci] & 1) ms++;
        // decayed count += 1 at the launch's time; decode launches only (a prefill batch touches nearly every group:
        // no frequency information, it would flatten the counts)
        if (ec_kind_ == 0) {
            const double cur = ec_ls_[ci] > -1e299 ? std::exp(ec_ls_[ci] + ec_now_ * ec_logd_) : 0.0;
            ec_ls_[ci] = std::log(cur + 1.0) - ec_now_ * ec_logd_;
        }
        if ((ec_tab_h_[ci] & 1) && ec_on_ && !ec_pend_[ci] && ec_slot_of_[ci] < 0) ec_cand_.push_back(ci);
    }
    if (ec_kind_ == 0) {
        if (dtk) dt_touch(dt_tk_);
        ec_st_.dec_steps++;
        ec_st_.dec_touch += t;
        ec_st_.dec_miss += ms;
        ec_st_.step_miss.push_back((unsigned short)std::min<long long>(ms, 65535));
    } else {
        ec_st_.pf_calls++;
        ec_st_.pf_touch += t;
        ec_st_.pf_miss += ms;
    }
    ec_kind_ = -1;
}

// (staging skip, pfs_plan: the cache slots a staged batch reads keep their groups until the next tick, because every
// copy into a slot is issued here or by ec_admit_late (batched steps, after their launch), on ec_cs_ behind an event
// recorded on st_, and the batch ends with a sync of st_)
void CardCore::ec_tick(int ctx_end, int kind, bool adm) {
    host_step_ = false;
    if (lend_arr_) lend_note((long long)ctx_end + ctx_off_);
    if (vready_) vram_tick();
    if (kvs_ && kvh_lazy_)  // KV in RAM: the host rows of every position in use pinned before the launch
        kv_host_ensure((int)((std::max<long long>(ctx_end + ctx_off_, kv_top_) + p_.period - 1) / p_.period), true);
    if (!ec_n_) return;
    if (ec_frozen_) {  // (decode calibration) nothing learned; slots under this launch's KV rows read the host copy (ec_freeze restores them)
        memset(ec_touch_h_, 0, ec_n_);
        ec_kind_ = -1;
        const long long c = (long long)std::max<long long>(ctx_end + ctx_off_, kv_top_);
        const long long r = std::min<long long>(kvs_ ? rows_ : srows_, (c + p_.period - 1) / p_.period * p_.own + options().kv_margin_rows);
        // KV in RAM: the block cache in use for these rows, as the tick below sets it, so the calibration times the
        // decode step serving runs (before, Pe stayed 0: every KV read from host rows; ec_freeze review 1)
        if (kvs_) kvs_set_pe((int)(std::min<long long>((long long)kvs_P_ * IDX_R, (r + IDX_R - 1) / IDX_R * IDX_R) / IDX_R));
        const size_t kb = (size_t)r * NKV * kv_hb(), ib = (size_t)((r + IDX_R - 1) / IDX_R) * IDX_HD * 2;
        bool ch = false;
        for (auto& sl : ec_slots_)
            if (!sl.bt && sl.ss < 0 && !sl.fz && sl.ci >= 0 && sl.off < (sl.ik ? ib : kb)) {
                sl.fz = true;
                ec_revert(sl.ci);
                ch = true;
            }
        if (ch) CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
        return;
    }
    const int own_end = ctx_end;  // this launch's context (relative to its region)
    ctx_end = (int)std::max<long long>(ctx_end + ctx_off_, kv_top_);  // sequence slots: the region's offset, all regions
    ec_collect();
    ec_kind_ = kind;
    if (!ec_on_) return;
    if (kind == 0) ec_now_++;  // the clock of the decayed counts: decode launches
    if (host_experts_ && kind == 0) host_experts_tick();
    if ((++ec_pub_n_ & 63) == 1) {  // (published for the idle reclaim on another thread)
        int live = 0, nss = 0;
        for (auto& sl : ec_slots_) { live += sl.live; nss += (sl.ss >= 0 || sl.fx) && !sl.live; }  // (given-back fx too)
        ec_live_pub_.store(live);
        // (cold groups fewer than slots, larger cards: what can ever be live is the demand, else "short" was false pressure, review Low 3)
        // (review M1: the state blocks of slots that hold a conversation can never be live: not counted)
        ec_cap_pub_.store((int)std::min<long long>((long long)ec_slots_.size() - nss, cold_bytes() / (long long)GRP_BYTES));
        // what the cache lacks with every state block lent (given-back fx pieces do not count), and one
        // sequence slot's share of the state-block slots: the idle reclaim weighs idle conversations' blocks with them
        int nfx = 0, nssb = 0, nkv = 0;
        // (review L3: nkv = cache slots that live KV rows cover now, never live while the context holds them;
        // review L1: not the big-batch tails (bt) or KV tails (al while al_taken_: all of them lie above the
        // KV rows then) lent to a prefill: they come back when it ends)
        int nun = 0;  // (cache slots in unbacked lazy blocks: not lendable until their slot is first used)
        for (auto& sl : ec_slots_) { nfx += sl.fx && !sl.live; nssb += sl.ss >= 0; nkv += !sl.live && sl.ss < 0 && !sl.fx && !sl.bt && !(sl.al && al_taken_); nun += sl.ss >= 0 && !ss_backed(sl.ss); }
        ec_short_pub_.store((int)std::max<long long>(0, cold_bytes() / (long long)GRP_BYTES - ((long long)ec_slots_.size() - nfx - nun)));
        ec_ss_per_pub_.store(ss_on_ && !ss_regs_.empty() ? (nssb + (int)ss_regs_.size() - 1) / (int)ss_regs_.size() : 0);  // (review L3: rounded up)
        ec_spare_pub_.store(((long long)ec_slots_.size() - nfx - nkv - nun) - cold_bytes() / (long long)GRP_BYTES);  // 
        if (ss_on_) {
            int res[64] = {};
            for (auto& sl : ec_slots_)
                if (sl.ss >= 0 && sl.ss < 64 && sl.live && sl.ci >= 0) res[sl.ss]++;
            for (int s = 0; s < 64 && s < (int)ss_regs_.size(); s++) ss_res_pub_[s].store(res[s], std::memory_order_relaxed);
        }
    }
    // copies that landed: switch the table entries to the device slots
    for (auto& sl : ec_slots_)
        if (sl.ci >= 0 && ec_pend_[sl.ci] && cudaEventQuery(sl.ev) == cudaSuccess) {
            ec_pend_[sl.ci] = 0;
            {
                auto dl = dt_lock();  // (review L6)
                ec_tab_h_[sl.ci] = (uintptr_t)sl.addr;
            }
            ec_dirty_ = true;
        }
    // KV pool first: slots overlapping the rows of positions < ctx_end (+ margin) go back to the pool
    const long long c = std::max<long long>(ctx_end, options().keep_rows_for);  // no max_ctx_ clamp (pool positions; see kv_bound_rows)
    long long rws = std::min<long long>(kvs_ ? rows_ : srows_, (c + p_.period - 1) / p_.period * p_.own + options().kv_margin_rows);
    size_t ibound = 0;
    if (kvs_) {  // streaming: the block cache grows with the contexts up to its P blocks, the expert cache keeps the rest
        ibound = (size_t)((rws + IDX_R - 1) / IDX_R) * IDX_HD * 2;  // indexer keys of every row in use (by pool row: all regions)
        // the block cache (fully associative) only needs entries for the active contexts (kv_act_): an idle region's
        // blocks need none
        if (kv_act_ >= 0) {
            const long long ca = std::max<long long>(std::max<long long>(kv_act_, own_end), options().keep_rows_for);
            rws = std::min(rws, std::min<long long>(rows_, (ca + p_.period - 1) / p_.period * p_.own + options().kv_margin_rows));
        }
        rws = std::min<long long>((long long)kvs_P_ * IDX_R, (rws + IDX_R - 1) / IDX_R * IDX_R);
        kvs_set_pe((int)(rws / IDX_R));
    }
    const size_t bound = (size_t)rws * NKV * kv_hb();
    std::vector<int> killed;
    std::vector<std::pair<int, int>> copies;  // (slot, group)
    // (the bound slot's storage is written back by ws_save: never lent while bound)
    // (an unbacked lazy block is never lent: no memory behind its cache slots)
    // (nor a block in host memory, ss_map_host: cache slots there would be slower than the host copy's zero-copy)
    const unsigned long long ssw = ss_on_ ? ss_want_.load() & ~(1ull << cur_slot_) & ss_mapped_.load() & ~ss_host_ : 0ull;
    static const bool reseed_on = env_int("SPEEDY_FC_EC_RESEED", 1) != 0;
    const bool reseed = reseed_on && lend_rows_ > 0;  // (Qwen4 one-rank chunk-buffer lending only)
    std::vector<int> seed_slots;
    if (bound != ec_bound_ || ibound != ec_ibound_ || bt_want_ != bt_taken_ || al_want_ != al_taken_ || (ss_on_ && ssw != ss_taken_)) {
        CHECK(!al_want_ || bound <= al_off_, "fastcore: big batch on the KV tails with the KV rows in use past them (%zu > %zu)", bound, al_off_);
        for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
            EcSlot& sl = ec_slots_[s2];
            if (sl.fx) continue;  // (no KV under it: live unless its piece was given back, ec_fx_shed / ec_fx_regrow)
            const bool kvlive = sl.off >= (sl.ik ? ibound : bound);
            const bool live = sl.ss >= 0 ? ((ssw >> sl.ss) & 1) != 0 : sl.bt ? !bt_want_ : kvlive && !(sl.al && al_want_);
            // lent to a big batch (bt, or a KV tail the KV does not use): no zeroing, its group comes back after it
            const bool lend = sl.ss < 0 && (sl.bt || (sl.al && al_want_ && kvlive));
            if (sl.live && !live) {
                if (lend) sl.prev = sl.ci;
                if (sl.ci >= 0) {
                    if (ec_pend_[sl.ci]) { CUDA_CHECK(cudaStreamWaitEvent(st_, sl.ev, 0)); ec_pend_[sl.ci] = 0; ec_st_.ev_kv_pend++; }
                    ec_revert(sl.ci);
                    ec_slot_of_[sl.ci] = -1;
                    sl.ci = -1;
                    ec_dirty_ = true;
                    ec_st_.ev_kv++;
                }
                // (a borrowed tail is overwritten by the batch: no zeroing; a state block is zeroed whole by ss_claim, its
                // slot's state must not be touched here: review L4)
                if (!lend && sl.ss < 0) killed.push_back(s2);
            } else if (!sl.live && live) {
                ec_st_.revived++;
                // a borrowed tail comes back: its groups are copied in again right away (the cache as before the batch)
                if ((sl.bt || sl.al) && sl.prev >= 0 && ec_slot_of_[sl.prev] < 0 && !ec_pend_[sl.prev]) {
                    sl.ci = sl.prev;
                    ec_slot_of_[sl.ci] = s2;
                    ec_pend_[sl.ci] = 1;
                    copies.push_back({s2, sl.ci});
                } else if (sl.bt && sl.ci < 0 && reseed) {
                    seed_slots.push_back(s2);
                }
                sl.prev = -1;
            }
            sl.live = live;
        }
        // re-seed: lent slots that come back empty take the hottest host-backed groups (decayed count,
        // seeded from the router prior), so the chunk buffers lent between prefills hold experts again for decode
        if (!seed_slots.empty()) {
            std::vector<int> cand;
            for (int ci = 0; ci < (int)ec_slot_of_.size(); ci++)
                if (ec_slot_of_[ci] < 0 && !ec_pend_[ci]) cand.push_back(ci);
            const size_t k = std::min(cand.size(), seed_slots.size());
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [&](int a2, int b2) { return ec_ls_[a2] > ec_ls_[b2]; });
            for (size_t i = 0; i < k; i++) {
                EcSlot& sl = ec_slots_[seed_slots[i]];
                sl.ci = cand[i];
                ec_slot_of_[sl.ci] = seed_slots[i];
                ec_pend_[sl.ci] = 1;
                copies.push_back({seed_slots[i], sl.ci});
            }
            ec_st_.reseeded += k;
        }
        ec_bound_ = bound;
        ec_ibound_ = ibound;
        bt_taken_ = bt_want_;
        al_taken_ = al_want_;
        ss_taken_ = ssw;
    }
    if (adm) {
        const size_t nrest = copies.size();
        ec_admissions(copies, nrest);
    }
    ec_issue(killed, copies);
}

void CardCore::ec_admissions(std::vector<std::pair<int, int>>& copies, size_t nrest, int cap) {
    const int maxcopy = cap >= 0 ? cap : ec_maxcopy_;
    // admissions: candidates by decayed count (desc), into free live slots, then over the coldest residents
    if (!ec_cand_.empty() && maxcopy > 0) {
        std::sort(ec_cand_.begin(), ec_cand_.end(), [&](int a, int b) { return ec_ls_[a] > ec_ls_[b]; });
        std::vector<int>& fr = ec_fr_;
        std::vector<int>& vic = ec_vic_;
        fr.clear();
        vic.clear();
        // SPEEDY_FC_EC_LOWFIRST=1: stress test, free slots lowest offset first (the next ones a growing context reclaims)
        static const bool lowfirst = env_int("SPEEDY_FC_EC_LOWFIRST", 0);
        // one pass that keeps only what the loop below can use: at most `need` free slots (the lowest
        // indices, as the full list's front) and the `need` coldest residents (bounded max-heap on the decayed count,
        // then ascending), instead of every slot in two lists + a partial sort (35 us of the c=1 host turnaround).
        // SPEEDY_FC_EC_SCAN_FULL=1: the old full lists
        static const bool full = env_int("SPEEDY_FC_EC_SCAN_FULL", 0);
        const size_t need = std::min<size_t>(ec_cand_.size(), (size_t)maxcopy);
        const auto may_go = [&](int g) { return !ec_pend_[g] && !ec_use_.busy(g, ec_touch_h_); };
        bool vsorted = false;
        if (full || lowfirst) {
            for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
                const EcSlot& sl = ec_slots_[s2];
                if (!sl.live) continue;
                if (sl.ci < 0) fr.push_back(s2);
                else if (may_go(sl.ci)) vic.push_back(s2);
            }
            if (lowfirst) std::reverse(fr.begin(), fr.end());
        } else {
            auto& vh = ec_vh_;  // (ascending decayed count)
            fc_open::pick_slots((int)ec_slots_.size(), need, [&](int s2) { return std::pair<bool, int>(ec_slots_[s2].live, ec_slots_[s2].ci); },
                                may_go, ec_ls_, fr, vh);
            for (auto& pr : vh) vic.push_back(pr.second);
            vsorted = true;
        }
        size_t fi = 0, vi = 0;
        for (int ci : ec_cand_) {
            if ((int)(copies.size() - nrest) >= maxcopy) break;
            if (ec_slot_of_[ci] >= 0 || ec_pend_[ci]) continue;  // (review M2: revived this tick, or a copy in flight)
            int s2 = -1;
            if (fi < fr.size()) {
                s2 = fr[fi++];
            } else {
                if (!vsorted) {
                    const size_t k = std::min<size_t>(vic.size(), maxcopy);
                    std::partial_sort(vic.begin(), vic.begin() + k, vic.end(),
                                      [&](int a, int b) { return ec_ls_[ec_slots_[a].ci] < ec_ls_[ec_slots_[b].ci]; });
                    vsorted = true;
                }
                if (vi >= vic.size()) break;
                const int v = ec_slots_[vic[vi]].ci;
                const double sv = ec_ls_[v] > -1e299 ? std::exp(ec_ls_[v] + ec_now_ * ec_logd_) : 0.0;
                const double sc = std::exp(ec_ls_[ci] + ec_now_ * ec_logd_);
                if (sc <= sv + ec_hyst_) break;  // candidates only get colder, victims only hotter
                s2 = vic[vi++];
                ec_revert(v);
                ec_slot_of_[v] = -1;
                ec_st_.ev_freq++;
                ec_dirty_ = true;
            }
            EcSlot& sl = ec_slots_[s2];
            sl.ci = ci;
            ec_slot_of_[ci] = s2;
            ec_pend_[ci] = 1;
            copies.push_back({s2, ci});
        }
    }
    ec_cand_.clear();
}
void CardCore::ec_issue(const std::vector<int>& killed, const std::vector<std::pair<int, int>>& copies) {
    if (ec_dirty_) {
        CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
        ec_dirty_ = false;
    }
    for (int s2 : killed) CUDA_CHECK(cudaMemsetAsync(ec_slots_[s2].addr, 0, GRP_BYTES, st_));
    if (!copies.empty()) {
        CUDA_CHECK(cudaEventRecord(ec_evt_, st_));
        if (ec_hold_) ec_held_ = copies;  // (step_reach .. ec_copies_go: nothing looks at the slots in between)
        else ec_copy(copies);
    }
}
// SPEEDY_FC_EC_ADMIT_LATE=2: the copies of this step's bookkeeping, now that the step is launched
void CardCore::ec_copies_go() {
    ec_hold_ = false;
    if (ec_held_.empty()) return;
    ec_copy(ec_held_);
    ec_held_.clear();
}
void CardCore::ec_copy(const std::vector<std::pair<int, int>>& copies) {
    {
        // the copies start after everything queued so far on the work stream (readers of evicted slots, table update)
        CUDA_CHECK(cudaStreamWaitEvent(ec_cs_, ec_evt_, 0));
        // SPEEDY_FC_EC_DELAY=ns: stress test, the copies land late (slot reclaim / pointer switch vs in-flight copies)
        static const unsigned delay = (unsigned)env_int("SPEEDY_FC_EC_DELAY", 0u);
        if (delay) k_spin<<<1, 1, 0, ec_cs_>>>(delay);
        for (auto& [s2, ci] : copies) {
            if (!ec_src_copy(ec_slots_[s2].addr, ci, ec_cs_, false)) {  // (its expert left RAM since: no admission)
                if (ec_slots_[s2].ci == ci) ec_slots_[s2].ci = -1;
                if (ec_slot_of_[ci] == s2) ec_slot_of_[ci] = -1;
                ec_pend_[ci] = 0;
                continue;
            }
            CUDA_CHECK(cudaEventRecord(ec_slots_[s2].ev, ec_cs_));
        }
        dt_pin_commit(ec_cs_);
        ec_st_.copies += copies.size();
    }
}
void CardCore::ec_admit_late(int most) {
    if (!ec_n_ || ec_frozen_ || !ec_on_) return;  // (as ec_tick: no admissions then)
    std::vector<std::pair<int, int>> copies;
    ec_admissions(copies, 0, most);
    ec_issue({}, copies);
}

// slot s holds no conversation (FE: evicted / never used): its state block may hold expert groups (the
// next ec_tick makes its cache slots live). Its state is garbage from then on: every touch of the slot goes through
// ss_claim first.
void CardCore::ss_release(int s) {
    if (!ss_on_ || s < 0 || s >= (int)ss_regs_.size()) return;
    ss_want_ |= 1ull << s;
}
// slot s is used (bound, reset, restored, stepped, its state read or written): its block back from the cache,
// synchronously and before any access: the cache slots out of the table (pending copies waited for), the table update
// and the zeroing of the whole block on the work stream, then a sync (callers write the state on other streams too)
void CardCore::ss_claim(int s) {
    // a lazy block is backed before its slot's first touch (the driver maps it on every rank in acquire_slot and
    // falls back to a reuse or a queue when it cannot); this is the last line for any other path
    // (review L4) such a path is logged (it should not exist) and degrades: VRAM as in acquire_slot, else the
    // block in host memory (slower, never a fault). Only with neither device nor pinned host memory left does the process stop
    // (touching the unbacked range would fault)
    if (!ss_backed(s) && s < (int)ss_vr_.size()) {
        fprintf(stderr, "[fastcore] GPU%d: slot %d used before its lazy state block was backed (a path outside acquire_slot): backing it "
                "now\n", dev_, s);
        if (!ss_map(s) && !ss_map_host(s))
            CHECK(false, "fastcore: GPU%d: slot %d's state block could not be backed (no VRAM and no pinned host memory)", dev_, s);
    }
    if (!ss_on_ || s < 0 || s >= (int)ss_regs_.size()) return;
    const unsigned long long b = 1ull << s;
    ss_want_ &= ~b;
    if (!(ss_taken_ & b)) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    // (launches still queued on st_ read the old table / slot bytes: the table update and the zeroing are queued after them)
    for (auto& sl : ec_slots_) {
        if (sl.ss != s || !sl.live) continue;
        if (sl.ci >= 0) {
            if (ec_pend_[sl.ci]) { CUDA_CHECK(cudaStreamWaitEvent(st_, sl.ev, 0)); ec_pend_[sl.ci] = 0; ec_st_.ev_kv_pend++; }
            ec_revert(sl.ci);
            ec_slot_of_[sl.ci] = -1;
            sl.ci = -1;
        }
        sl.live = false;
    }
    ss_taken_ &= ~b;
    CUDA_CHECK(cudaMemcpyAsync(ec_tab_d_, ec_tab_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    ec_dirty_ = false;
    CUDA_CHECK(cudaMemsetAsync(ss_regs_[s].first, 0, ss_regs_[s].second, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// back slot s's lazy block: room from resident expert chunks first when the card has less free than the block plus
// the VRAM low mark (vram_reclaim: chunks to host; never dalloc, which would drop every cached graph), then its chunk mapped and
// zeroed on the work stream. false: no VRAM for it (nothing kept; the driver unmaps the ranks that did map, then reuses or queues).
// The driver asks every rank ss_can_back first (review M2), so a rank moves groups only when every rank can back the block.
// (review M3) refused when the moves leave less free than the block plus half the low mark (else the map
// pushes the out-of-memory to the next graph / workspace allocation). Only the owning card maps it (review L1).
// SPEEDY_FC_TEST_SLOT_MAP_FAIL=<rank> (test only): that rank's ss_can_back says no (before any move; review L8: the TP path where
// the other ranks would have moved groups). SPEEDY_FC_TEST_SLOT_MAP_FAIL_LATE=<rank>: that rank refuses here, after its moves
bool CardCore::ss_map(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    CUDA_CHECK(cudaSetDevice(dev_));
    const auto t0 = std::chrono::steady_clock::now();
    fc_vmm::Range& r = ss_vr_[s];
    static const size_t low = (size_t)options().vram_low_mb << 20;
    static const int test_late = env_int("SPEEDY_FC_TEST_SLOT_MAP_FAIL_LATE", -1);
    size_t moved = 0;
    for (int i = 0; i < 4; i++) {  // (vram_reclaim moves in bounded steps)
        const size_t fr = free_bytes();
        if (fr >= r.total + low) break;
        const size_t m = vram_reclaim(r.total + low - fr, i ? nullptr : "a conversation slot's state block is backed");
        if (!m) break;
        moved += m;
    }
    ss_map_moved_.fetch_add((long long)moved, std::memory_order_relaxed);  // (counted refused or not: the moves happened)
    size_t add = 0;
    const size_t fr = free_bytes();
    const bool room = fr >= r.total + low / 2 && test_late != p_.rank;
    if (!room || !r.map_upto(r.total, st_, &add, false)) {
        r.release_above(0);
        (void)cudaGetLastError();
        fprintf(stderr, "[fastcore] GPU%d: slot %d's state block (%.0f MB) not backed: %.0f MB free after moving %.0f MB of expert groups%s\n", dev_, s,
                r.total / 1048576.0, free_bytes() / 1048576.0, moved / 1048576.0,
                test_late == p_.rank ? " (SPEEDY_FC_TEST_SLOT_MAP_FAIL_LATE)" : !room ? " (below the block plus half the low mark)" : "");
        return false;
    }
    wbytes_ += add;
    ss_mapped_ |= 1ull << s;
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    ss_map_n_.fetch_add(1, std::memory_order_relaxed);
    ss_map_us_.fetch_add(us, std::memory_order_relaxed);
    return true;
}
// (review M2) what vram_reclaim could move to host now: the device-resident chunks, as far as the host margin
// allows (vram_move keeps 2 GB of headroom), at most ss_map's 4 passes of SPEEDY_FC_VRAM_STEP_MB; 0 where it would move nothing
size_t CardCore::vram_movable() {
    if (!vadapt_ || g_vstate.load() != 0) return 0;
    if (vtid_.load() != std::thread::id{} && !vram_owner_here()) return 0;
    static const size_t step = std::max<size_t>(1, env_int("SPEEDY_FC_VRAM_STEP_MB", 256)) << 20;
    size_t dev = 0;
    for (const auto& c : vch_) dev += c.host ? 0 : c.bytes;
    const size_t hr = fc_hostmem::headroom(true), keep = (size_t)2 << 30;
    return std::min({dev, hr > keep ? hr - keep : (size_t)0, 4 * step});
}
bool CardCore::ss_can_back(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    static const int test_fail = env_int("SPEEDY_FC_TEST_SLOT_MAP_FAIL", -1);
    if (test_fail == p_.rank) return false;
    static const size_t low = (size_t)options().vram_low_mb << 20;
    const size_t need = ss_vr_[s].total + low, fr = free_bytes();
    return fr >= need || fr + vram_movable() >= need;
}
// (review L4) the block in pinned host memory on the card's NUMA node (the expert chunks' host side), mapped for
// this card only; false: the host has no room for it either (the host margin and 2 GB stay free, as vram_move)
bool CardCore::ss_map_host(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || ss_backed(s) || ss_vr_[s].empty()) return true;
    CUDA_CHECK(cudaSetDevice(dev_));
    fc_vmm::Range& r = ss_vr_[s];
    if (fc_hostmem::headroom(true) < r.total + ((size_t)2 << 30)) return false;
    CUdevice cd;
    int numa = -1;
    if (cuDeviceGet(&cd, dev_) == CUDA_SUCCESS) cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
    if (!r.map_upto(r.total, st_, nullptr, false, numa < 0 ? 0 : numa)) {
        r.release_above(0);
        (void)cudaGetLastError();
        return false;
    }
    ss_mapped_ |= 1ull << s;
    ss_host_ |= 1ull << s;
    fprintf(stderr, "[fastcore] GPU%d: slot %d's state block (%.0f MB) is in host memory (no VRAM for it): that slot decodes slower\n", dev_, s,
            r.total / 1048576.0);
    return true;
}
// undo a map of a slot that was never used (another rank refused): out of the cache first if it was lent meanwhile
void CardCore::ss_unmap(int s) {
    if (s < 0 || s >= (int)ss_vr_.size() || !ss_backed(s) || ss_vr_[s].empty()) return;
    CUDA_CHECK(cudaSetDevice(dev_));
    const unsigned long long b = 1ull << s;
    const bool want = (ss_want_.load() & b) != 0;
    if (ss_taken_ & b) ss_claim(s);  // (cache slots out of the table, pending copies waited for)
    if (want) ss_want_ |= b;
    CUDA_CHECK(cudaStreamSynchronize(st_));
    ss_mapped_ &= ~b;
    const size_t freed = ss_vr_[s].release_above(0);
    if (!(ss_host_ & b)) wbytes_ -= std::min(wbytes_, freed);  // (a host block was never counted)
    ss_host_ &= ~b;
}

const CardCore::EcStats& CardCore::ec_stats() {
    ec_collect();
    int res = 0, live = 0;
    for (auto& sl : ec_slots_) { live += sl.live; res += sl.live && sl.ci >= 0 && !ec_pend_[sl.ci]; }
    ec_st_.resident = res;
    ec_st_.live_slots = live;
    host_stats(ec_st_);
    return ec_st_;
}

__global__ void k_jobtrap(const int* njobs, int bound) {
    if (*njobs > bound) { printf("[fastcore] FATAL: prefill MoE job list %d > grid %d (expert work would be skipped)\n", *njobs, bound); __trap(); }
}
// SPEEDY_FC_EC_VERIFY: slot / ring contents vs their host groups (k_csum formula on both sides)
static unsigned long long host_csum(const char* p, size_t bytes) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    unsigned long long s = 0;
    for (size_t i = 0; i < bytes / 4; i++) s += (unsigned long long)w[i] * (1 + (i & 255));
    return s;
}
int CardCore::ec_verify(const char* where) {
    if (dt_) return 0;  // (no host copy of every cold group: SPEEDY_FC_DISK_VERIFY=1 checks each read instead)
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    struct Item { const char* dev; const char* host; int ci; int slot; int li; const char* kind; };
    std::vector<Item> it;
    if (ec_hsum_.size() != ec_src_.size()) ec_hsum_.assign(ec_src_.size(), 0);
    auto layer_of = [&](int ci) { for (int li = 0; li < LAYERS; li++) if (ci >= L_[li].coff && ci < L_[li].coff + L_[li].ncold) return li; return -1; };
    for (int s2 = 0; s2 < (int)ec_slots_.size(); s2++) {
        const EcSlot& sl = ec_slots_[s2];
        if (!sl.live || sl.ci < 0 || ec_pend_[sl.ci]) continue;
        if (ec_tab_h_[sl.ci] != (uintptr_t)sl.addr) continue;  // the table does not point here (yet)
        if (views()) { const int li = layer_of(sl.ci); if (li >= 0 && L_[li].cdev[sl.ci - L_[li].coff]) continue; }  // (peer VRAM source)
        it.push_back({sl.addr, ec_src_[sl.ci], sl.ci, s2, layer_of(sl.ci), sl.bt ? "cache(bt tail)" : sl.ss >= 0 ? "cache(slot state)" : "cache"});
    }
    // (staging skip: the ring positions of groups the last staged batch read from cache slots were not copied)
    const bool skipped = !views() && !pfs_res_.empty();
    if (pfs_ring_)
        for (int li = LAYERS - 2; li < LAYERS; li++) {
            const Layer& L = L_[li];
            for (int j = 0; j < std::min(L.ncold, pfs_capn()); j++)
                if ((L.cdev.empty() || !L.cdev[j]) && !(skipped && pfs_res_[L.coff + j]))
                    it.push_back({pfs_addr(li & 1, j), cold_h(L, j), -1, j, li, "staging ring"});
        }
    if (it.empty()) return 0;
    if (!ec_vsum_d_) ec_vsum_d_ = (unsigned long long*)dalloc((ec_slots_.size() + 2 * (size_t)std::max(1, pfs_cap_)) * 8);
    CUDA_CHECK(cudaMemsetAsync(ec_vsum_d_, 0, it.size() * 8, st_));  // (all on st_: a non-blocking stream)
    for (size_t k = 0; k < it.size(); k++)
        k_csum<<<64, 256, 0, st_>>>(reinterpret_cast<const uint32_t*>(it[k].dev), GRP_BYTES / 4, ec_vsum_d_ + k);
    std::vector<unsigned long long> d(it.size());
    CUDA_CHECK(cudaMemcpyAsync(d.data(), ec_vsum_d_, it.size() * 8, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    int bad = 0, bad_ring = 0, bad_cache = 0;
    for (size_t k = 0; k < it.size(); k++) {
        unsigned long long h;
        if (it[k].ci >= 0) { if (!ec_hsum_[it[k].ci]) ec_hsum_[it[k].ci] = host_csum(it[k].host, GRP_BYTES); h = ec_hsum_[it[k].ci]; }
        else h = host_csum(it[k].host, GRP_BYTES);
        if (h != d[k]) {
            if (it[k].ci < 0) bad_ring++; else bad_cache++;
            if (bad == 0) {  // details of the first mismatch: zero words and the first differing word
                std::vector<uint32_t> dv(GRP_BYTES / 4);
                CUDA_CHECK(cudaMemcpy(dv.data(), it[k].dev, GRP_BYTES, cudaMemcpyDeviceToHost));
                const uint32_t* hv = reinterpret_cast<const uint32_t*>(it[k].host);
                size_t zd = 0, zh = 0, first = (size_t)-1, ndiff = 0;
                for (size_t w = 0; w < dv.size(); w++) {
                    zd += dv[w] == 0; zh += hv[w] == 0;
                    if (dv[w] != hv[w]) { ndiff++; if (first == (size_t)-1) first = w; }
                }
                fprintf(stderr, "[ec_verify] rank %d first mismatch (%s slot %d group %d layer %d): %zu of %zu words differ, first at word %zu (dev %08x host %08x); zero words dev %zu host %zu\n",
                        p_.rank, it[k].kind, it[k].slot, it[k].ci, it[k].li, ndiff, dv.size(), first, dv[first], hv[first], zd, zh);
            }
            if (bad < 4) fprintf(stderr, "[ec_verify] rank %d %s: MISMATCH %s slot %d group %d layer %d\n", p_.rank, where, it[k].kind, it[k].slot, it[k].ci, it[k].li);
            bad++;
        }
    }
    fprintf(stderr, "[ec_verify] rank %d %s: %zu groups checked, %d mismatches (ring %d, cache %d); ring cap %d, layer 46/47 ncold %d/%d\n", p_.rank, where,
            it.size(), bad, bad_ring, bad_cache, pfs_cap_, L_[LAYERS - 2].ncold, L_[LAYERS - 1].ncold);
    return bad;
}
// SPEEDY_FC_GSUM: per-group sums of nb groups at stride GRP_BYTES (k_csum weights, word index within the group)
__global__ void k_gsum(const uint32_t* __restrict__ g, unsigned long long* __restrict__ out) {
    const uint32_t* p = g + (size_t)blockIdx.x * (GRP_BYTES / 4);
    unsigned long long s = 0;
    for (size_t i = threadIdx.x; i < GRP_BYTES / 4; i += blockDim.x) s += (unsigned long long)p[i] * (1 + (i & 255));
    __shared__ unsigned long long sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x == 0) out[blockIdx.x] = sh[0];
}
static unsigned long long gmix(unsigned long long h, unsigned long long id) {
    unsigned long long x = h ^ (id * 0x9E3779B97F4A7C15ull);
    x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
    return x;
}
void CardCore::gsum(int nw, unsigned long long* experts, unsigned long long* other) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long ex = 0;
    std::vector<Layer*> ls;
    for (auto& L : L_) ls.push_back(&L);
    if (has_mtp_) ls.push_back(&mtp_);
    std::vector<const void*> gbase;
    for (size_t k = 0; k < ls.size(); k++) {
        Layer& L = *ls[k];
        if (!L.gmap) continue;
        std::vector<int> gm((NE + 1) * NGRP);
        CUDA_CHECK(cudaMemcpy(gm.data(), L.gmap, gm.size() * 4, cudaMemcpyDeviceToHost));
        const int nd = std::min(L.ndev, 1 << 20);
        // shared groups with an INT8 record (no slot): the record's bytes, not a slot
        std::vector<unsigned long long> rsum(NGRP, 0);
        std::vector<char> isrec(gm.size(), 0);
        {
            const char* rp[NGRP] = {};
            CUDA_CHECK(cudaMemcpy(rp, L.gmap + kSh8Off, sizeof rp, cudaMemcpyDeviceToHost));
            std::vector<char> hb(SH8_BYTES);
            for (int g = 0; g < NGRP; g++)
                if (rp[g] && gm[NE * NGRP + g] >= 0) {
                    CUDA_CHECK(cudaMemcpy(hb.data(), rp[g], SH8_BYTES, cudaMemcpyDeviceToHost));
                    rsum[g] = host_csum(hb.data(), SH8_BYTES);
                    isrec[NE * NGRP + g] = 1;
                }
        }
        int maxdev = 0;
        for (size_t i = 0; i < gm.size(); i++) if (!isrec[i] && gm[i] >= 0 && gm[i] < nd) maxdev = std::max(maxdev, gm[i] + 1);
        std::vector<unsigned long long> dsum(maxdev);
        if (maxdev) {
            unsigned long long* d;
            CUDA_CHECK(cudaMalloc(&d, (size_t)maxdev * 8));
            k_gsum<<<maxdev, 256, 0, st_>>>(reinterpret_cast<const uint32_t*>(L.groups), d);
            CUDA_CHECK(cudaMemcpyAsync(dsum.data(), d, (size_t)maxdev * 8, cudaMemcpyDeviceToHost, st_));
            CUDA_CHECK(cudaStreamSynchronize(st_));
            CUDA_CHECK(cudaFree(d));
            gbase.push_back(L.groups);
        }
        std::vector<int> cold;
        for (int i = 0; i < (int)gm.size(); i++) if (!isrec[i] && gm[i] >= nd) cold.push_back(i);
        std::vector<unsigned long long> hs(cold.size());
        std::vector<std::thread> th;
        for (int t = 0; t < 8; t++)
            th.emplace_back([&, t] {
                for (size_t q = t; q < cold.size(); q += 8)
                    hs[q] = !L.cdev.empty() && L.cdev[gm[cold[q]] - nd] ? 0ull
                            : dt_ && &L != &mtp_ ? dt_group_csum((int)k, cold[q])  // (review L4: from the group file)
                                                 : host_csum(cold_h(L, gm[cold[q]] - nd), GRP_BYTES);
            });
        for (auto& x : th) x.join();
        size_t ci = 0;
        for (int i = 0; i < (int)gm.size(); i++) {
            if (gm[i] < 0) continue;
            const unsigned long long h = isrec[i] ? rsum[i - NE * NGRP] : gm[i] < nd ? dsum[gm[i]] : hs[ci++];
            ex += gmix(h, ((unsigned long long)k << 20) | (unsigned)i);
        }
    }
    unsigned long long ot = 0;
    {
        unsigned long long* d;
        CUDA_CHECK(cudaMalloc(&d, 8));
        CUDA_CHECK(cudaMemsetAsync(d, 0, 8, st_));
        static const int gs2 = env_int("SPEEDY_FC_GSUM", 0);
        FILE* fa = nullptr;
        if (gs2 >= 2) { char fn[256]; snprintf(fn, sizeof(fn), "%s.rank%d", env_str("SPEEDY_FC_GSUM_OUT") ? env_str("SPEEDY_FC_GSUM_OUT") : "gsum", p_.rank); fa = fopen(fn, "w"); }
        for (int i = 0; i < nw && i < (int)allocs_.size(); i++) {
            if (std::find(gbase.begin(), gbase.end(), allocs_[i].first) != gbase.end()) continue;  // the expert group arrays
            if (fa) {  // per allocation (index, bytes, sum) for a diff between processes
                unsigned long long* d1;
                CUDA_CHECK(cudaMalloc(&d1, 8));
                CUDA_CHECK(cudaMemsetAsync(d1, 0, 8, st_));
                k_csum<<<256, 256, 0, st_>>>((const uint32_t*)allocs_[i].first, allocs_[i].second / 4, d1);
                unsigned long long v;
                CUDA_CHECK(cudaMemcpyAsync(&v, d1, 8, cudaMemcpyDeviceToHost, st_));
                CUDA_CHECK(cudaStreamSynchronize(st_));
                CUDA_CHECK(cudaFree(d1));
                fprintf(fa, "%d %zu %016llx\n", i, allocs_[i].second, v);
            }
            k_csum<<<256, 256, 0, st_>>>((const uint32_t*)allocs_[i].first, allocs_[i].second / 4, d);
        }
        if (fa) fclose(fa);
        CUDA_CHECK(cudaMemcpyAsync(&ot, d, 8, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        CUDA_CHECK(cudaFree(d));
    }
    *experts = ex;
    *other = ot;
}
void CardCore::ec_reset_stats() {
    ec_collect();
    EcStats z;
    z.ncold = ec_st_.ncold;
    z.slots = ec_st_.slots;
    z.bt_slots = ec_st_.bt_slots;
    z.seed_gbs = ec_st_.seed_gbs;
    ec_st_ = z;
    host_stats_reset();
}

void CardCore::get_stats(std::vector<int>& out) {
    CUDA_CHECK(cudaSetDevice(dev_));
    out.assign((size_t)(LAYERS + 1) * NE, 0);
    for (int l = 0; l <= LAYERS; l++) {
        const Layer& L = l < LAYERS ? L_[l] : mtp_;
        if (L.stats) CUDA_CHECK(cudaMemcpy(out.data() + (size_t)l * NE, L.stats, NE * 4, cudaMemcpyDeviceToHost));
    }
}

// debug: the pooled indexer keys of the first nb blocks of every QSA layer (+ MTP) of this card -> file
void CardCore::dump_ikb(const char* path, int nb) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    nb = std::min(nb, rows_ / IDX_R);
    FILE* f = fopen(path, "wb");
    std::vector<bf16> h((size_t)nb * IDX_HD);
    for (int l = 0; l <= LAYERS; l++) {
        const Layer& L = l < LAYERS ? L_[l] : mtp_;
        if (!L.ikb) continue;
        CUDA_CHECK(cudaMemcpy(h.data(), L.ikb, h.size() * 2, cudaMemcpyDeviceToHost));
        fwrite(h.data(), 2, h.size(), f);
    }
    fclose(f);
}

