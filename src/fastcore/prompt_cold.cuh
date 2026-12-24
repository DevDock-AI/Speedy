// src/fastcore/prompt_cold.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
unsigned CardCore::cold_hits() {
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned h;
    CUDA_CHECK(cudaMemcpy(&h, coldcnt_, 4, cudaMemcpyDeviceToHost));
    return h;
}

// ---------------------------------------------------------------- dynamic expert cache
// The cold expert groups (static set, --cold) always have their full copy in mapped pinned host memory. Device copies
// live in slots carved from the unused tail of the KV pool: every QSA layer's (trunk + MTP) K and V arrays hold rows
// [0, rows_) and the positions of the context so far use rows [0, rows(ctx)) of each, so the slots are taken from the
// end of each array backward. Before every launch (ec_tick) slots that the coming forward's KV rows (+ margin) would
// overlap are given back to the KV pool (table entry -> host, slot zeroed); slots freed by a shorter context come back.
// A launch that routes to a cold group without a live device copy reads it zero-copy (as the static offload) and the
// group becomes a copy candidate: an async H2D copy on ec_cs_ into a free slot or the slot of the resident group with
// the lowest decayed access count (frequency-aware, LFU with exponential aging, + hysteresis), at most ec_maxcopy_
// per launch; the table entry switches at the first tick after the copy lands. The table is device memory read by the
// job-building kernels, updated only between launches (never inside a running graph).
void CardCore::pfs_init() {
    if (!ec_n_ || !pfs_ring_) return;
    std::vector<char*> ring;  // ring position -> device address ([0, cap): half 0, [cap, 2 cap): half 1)
    for (int h = 0; h < 2; h++)
        for (int p = 0; p < pfs_cap_; p++) ring.push_back(pfs_addr(h, p));
    // the extension is lent to the cache when the cache made bt slots of it (SPEEDY_FC_PFB_LEND, ec_init)
    if (pfs_ext_) {
        pfs_ext_lent_ = false;
        for (const auto& sl : ec_slots_)
            if (sl.bt && sl.addr >= pfs_ext_ && sl.addr < pfs_ext_ + (size_t)2 * (pfs_cap_ - pfs_cap0_) * GRP_BYTES) { pfs_ext_lent_ = true; break; }
    }
    for (int h = 0; h < 2; h++) {
        pfs_runs_[h].clear();
        for (int p = 0; p < pfs_cap_; p++) {
            char* a = ring[(size_t)h * pfs_cap_ + p];
            auto& rs = pfs_runs_[h];
            if (!rs.empty() && rs.back().addr + (size_t)rs.back().n * GRP_BYTES == a) rs.back().n++;
            else rs.push_back({p, 1, a});
        }
    }
    auto table = [&](int cap) {
        std::vector<uintptr_t> t(ec_n_, 0);
        for (int li = 0; li < LAYERS; li++) {
            const Layer& L = L_[li];
            for (int j = 0; j < L.ncold; j++)
                t[L.coff + j] = j < cap ? (uintptr_t)ring[(size_t)(li & 1) * pfs_cap_ + j]
                              : dt_ ? dt_absent(j)  // (no host copy: the gate; disk mode stages only by pfs_plan)
                                    : ((uintptr_t)cold_d(L, j) | (!L.cdev.empty() && L.cdev[j] == 2 ? 0 : 1));
        }
        uintptr_t* d = (uintptr_t*)dalloc((size_t)ec_n_ * sizeof(uintptr_t));
        CUDA_CHECK(cudaMemcpy(d, t.data(), t.size() * sizeof(uintptr_t), cudaMemcpyHostToDevice));
        return d;
    };
    pfs_tab_d_ = table(pfs_cap_);
    pfs_tab0_d_ = pfs_cap0_ < pfs_cap_ ? table(pfs_cap0_) : pfs_tab_d_;
    pfs_touch_d_ = (unsigned char*)dalloc(ec_n_);
    if (!views()) {  // staging skip: this batch's table (SPEEDY_FC_PF_STAGE_SKIP)
        pfs_tabv_d_ = (uintptr_t*)dalloc((size_t)ec_n_ * sizeof(uintptr_t));
        CUDA_CHECK(cudaHostAlloc((void**)&pfs_tabv_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaHostAllocDefault));
        pfs_res_.assign(ec_n_, 0);
        pfs_plan_.assign(LAYERS, {});
        // SPEEDY_FC_PF_STAGE_RUNS (default 0 = no limit): at most this many copies per layer, merged over the smallest holes
        // (fewer, larger copies, more bytes: 32 per layer = +1.7 GB on GPU1 per 4096-row pass)
        pfs_k_ = options().stage_copies > 0 ? options().stage_copies : 1 << 30;
    }
    mkstream(&dst_, cudaStreamNonBlocking, 0);
    for (int i = 0; i < 2; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&pfs_cp_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&pfs_used_[i], cudaEventDisableTiming));
    }
    if (p_.rank == 0 || options().log_expert_staging.set)
        fprintf(stderr, "[fastcore] GPU%d prefill staging ring: 2 x %d groups (%.0f MB, %s, %zu + %zu copies per layer pair; %d of them per half %s)\n", dev_,
                pfs_cap_, 2.0 * pfs_cap_ * GRP_BYTES / 1e6, "own memory",
                pfs_runs_[0].size(), pfs_runs_[1].size(), pfs_cap_ - pfs_cap0_,
                pfs_ext_lent_ ? "in the extension, cache slots outside big batches" : "in the extension (own memory)");
}

// staging skip (SPEEDY_FC_PF_STAGE_SKIP, default on): before a staged batch, after its ec_tick. A host-backed group whose
// expert-cache copy is live (table entry = its slot, no copy in flight) is read from that slot; the ring takes only the
// others. The slots named here keep their groups until the next ec_tick (victims of this tick's copies already point
// to the host, so they are staged). Same weights, other address: bit-identical. Off: views (stage expert views),
// SPEEDY_FC_PF_STAGE_SKIP=0.
bool CardCore::pfs_plan() {
    const bool on = options().stage_only_missing != 0;
    pfs_skip_ = false;
    if (!on || !pfs_now_ || !pfs_tabv_h_ || !ec_tab_h_) return false;
    const int capn = pfs_capn();
    auto dl = dt_lock();  // (the mirror is the service thread's too)
    for (int li = 0; li < LAYERS; li++) {
        const Layer& L = L_[li];
        if (!L.here || !L.ncold) continue;
        for (int j = 0; j < L.ncold; j++) {
            const int ci = L.coff + j;
            const uintptr_t t = ec_tab_h_[ci];
            const bool res = !(t & 1) && !ec_pend_[ci] && !dt_is_absent(t);
            pfs_res_[ci] = res && j < capn;
            // (disk mode: a RAM-tier address may change under the batch (the gates evict): the groups not staged
            // and not in the expert cache go through the gate, absent)
            pfs_tabv_h_[ci] = j < capn && !res ? (uintptr_t)pfs_addr(li & 1, j) : dt_ && !res ? dt_absent(j) : t;
        }
        // runs of groups to copy within each contiguous ring segment, then the smallest holes merged down to pfs_k_ runs
        auto& pl = pfs_plan_[li];
        pl.clear();
        const char* rs = pfs_res_.data() + L.coff;
        const int n = std::min(L.ncold, capn);
        std::vector<char> seg_start;  // (a run never crosses a segment boundary of the ring)
        for (const PfsRun& r : pfs_runs_[li & 1]) {
            const int e = std::min(r.p0 + r.n, n);
            bool first = true;
            for (int a = r.p0; a < e;) {
                if (rs[a]) { a++; continue; }
                int b = a + 1;
                while (b < e && !rs[b]) b++;
                pl.push_back({a, b - a});
                seg_start.push_back(first);
                first = false;
                a = b;
            }
        }
        while ((int)pl.size() > pfs_k_) {  // merge the smallest hole (between two runs of one segment)
            int best = -1, bh = 1 << 30;
            for (size_t k = 1; k < pl.size(); k++) {
                if (seg_start[k]) continue;
                const int h = pl[k].a - (pl[k - 1].a + pl[k - 1].n);
                if (h < bh) { bh = h; best = (int)k; }
            }
            if (best < 0) break;  // (more segments than runs allowed: cannot happen with 1-2 segments per half)
            pfs_cp_extra_ += (long long)bh * GRP_BYTES;
            pl[best - 1].n = pl[best].a + pl[best].n - pl[best - 1].a;
            pl.erase(pl.begin() + best);
            seg_start.erase(seg_start.begin() + best);
        }
    }
    dl = {};
    if (dt_) dt_stage_plan();  // the positions to stage, for the service thread
    CUDA_CHECK(cudaMemcpyAsync(pfs_tabv_d_, pfs_tabv_h_, (size_t)ec_n_ * sizeof(uintptr_t), cudaMemcpyHostToDevice, st_));
    pfs_skip_ = true;
    return true;
}

// SPEEDY_FC_PF_PASS_LOG=1 (debug): per card and prefill batch, the host-backed groups the batch's rows routed to (touched)
// against those staged, bytes copied / read from cache slots, copies issued; 2: per layer too
void CardCore::pfs_kv_read(std::vector<unsigned>& v) {
    v.clear();
    for (int li = 0; li <= LAYERS; li++) {
        if (li == LAYERS && !has_mtp_) break;
        Layer& L = li < LAYERS ? L_[li] : mtp_;
        if (!L.here || !L.kvp.ctl) continue;
        unsigned c[8];
        CUDA_CHECK(cudaMemcpy(c, L.kvp.ctl, sizeof c, cudaMemcpyDeviceToHost));
        v.push_back(c[3]);
        v.push_back(c[4]);
    }
}
// SPEEDY_FC_PF_PASS_LOG: the KV block-cache counters at the start of a prefill batch (the log prints this batch's deltas)
void CardCore::pfs_kv_snap() {
    const int lg = options().log_prompt_passes;
    if (lg && kvs_) pfs_kv_read(kvbc_last_);
}
void CardCore::pfs_log() {
    const int lg = options().log_prompt_passes;
    if (lg && kvs_) {  // KV in RAM: block-cache loads from host (ctl[3]) and failed claims (ctl[4]) of this batch, all layers
        std::vector<unsigned> c;
        pfs_kv_read(c);
        unsigned ld = 0, fl = 0;
        if (c.size() == kvbc_last_.size())
            for (size_t k = 0; k < c.size(); k += 2) { ld += c[k] - kvbc_last_[k]; fl += c[k + 1] - kvbc_last_[k + 1]; }
        fprintf(stderr, "[pfpass] GPU%d KV block cache: %u blocks loaded from host (%.1f MB), %u claims failed\n", dev_, ld,
                ld * (double)IDX_R * kv_ram_tok_bytes() / KV_LAYERS / 1e6, fl);
    }
    if (lg && ec_n_ && ec_touch_h_) {
        const bool staged = pfs_cp_bytes_ || pfs_cp_skip_;
        std::vector<unsigned char> t(ec_n_);
        if (staged) CUDA_CHECK(cudaMemcpy(t.data(), pfs_touch_d_, ec_n_, cudaMemcpyDeviceToHost));
        else memcpy(t.data(), ec_touch_h_, ec_n_);
        long long ncold = 0, touched = 0, tres = 0, res = 0;
        std::string per;
        for (int li = 0; li < LAYERS; li++) {
            const Layer& L = L_[li];
            if (!L.here || !L.ncold) continue;
            int lt = 0;
            for (int j = 0; j < L.ncold; j++) {
                const int ci = L.coff + j;
                const bool r = !(ec_tab_h_[ci] & 1);
                res += r;
                if (t[ci]) { lt++; tres += r; }
            }
            ncold += L.ncold;
            touched += lt;
            if (lg >= 2) per += " " + std::to_string(lt) + "/" + std::to_string(L.ncold);
        }
        fprintf(stderr, "[pfpass] GPU%d %s: host-backed groups %lld (%.2f GB), %lld in cache slots; touched %lld (%.2f GB, %lld of "
                "them in cache slots); staged %.2f GB in %lld copies (%.2f GB of it cached, merged holes), %.2f GB read from cache slots instead%s%s\n", dev_,
                staged ? "staged" : "zero-copy", ncold, ncold * (double)GRP_BYTES / 1e9, res, touched, touched * (double)GRP_BYTES / 1e9,
                tres, pfs_cp_bytes_ / 1e9, pfs_cp_n_, pfs_cp_extra_ / 1e9, pfs_cp_skip_ / 1e9, lg >= 2 ? "; per layer touched/cold:" : "", per.c_str());
        if (staged) CUDA_CHECK(cudaMemset(pfs_touch_d_, 0, ec_n_));
    }
    pfs_cp_bytes_ = pfs_cp_skip_ = pfs_cp_n_ = pfs_cp_extra_ = 0;
}

// SPEEDY_FC_PF_STAGE_MIN, else kPfStageMin with peer access when the ring (without its extension, which short
// batches do not get) holds every layer's host-backed groups on this card, kPfStageMinPart when not: a ring short of a
// layer's groups stages part of them and reads the rest zero-copy anyway (2 cards, 1024 rows: 398 ms zero-copy vs 502
// staged); without peer access a staged batch runs eagerly over host-staged exchanges (3 cards FC_P2P=0, 16K + 1024:
// pass 200 -> 255 ms staged)
int CardCore::pfs_min_rows() const {
    const int e = options().stage_experts_from.set ? options().stage_experts_from.or_(kPfStageMin) : -1;
    if (e >= 0) return e;
    if (!comm_.p2p) return kPfStageMinPart;
    const int cap = pfs_ext_ ? pfs_cap0_ : pfs_cap_;
    for (const Layer& L : L_)
        if (L.here && L.ncold > cap) return kPfStageMinPart;
    return kPfStageMin;
}

// staging copies by SM loads from the mapped host groups (SPEEDY_FC_PFS_SMCOPY): under WDDM every copy of a card, both
// directions and every stream, goes through one queue, so a layer pair's staging burst (~2-3 ms) held up the prefill
// exchange copies queued after it (nsys, 3 cards 10K). Same bytes into the same ring slots: bit-identical. 10K prefill
// 2 cards 3,512 -> 3,897 tok/s, 3 cards 5,472 -> 5,658 (8 blocks; 48: no gain, 128: slower, it takes SMs from the pass)
struct PfsSmCp {
    int n;
    char* d[32];
    const char* s[32];
    unsigned long long b[32];
};
__global__ void k_pfs_smcopy(const __grid_constant__ PfsSmCp a) {
    for (int r = 0; r < a.n; r++) {
        int4* __restrict__ d = (int4*)a.d[r];
        const int4* __restrict__ s = (const int4*)a.s[r];
        const size_t n = a.b[r] / 16, stride = (size_t)gridDim.x * blockDim.x * 4;
        size_t i = (size_t)blockIdx.x * blockDim.x * 4 + threadIdx.x;
        for (; i + 3 * blockDim.x < n; i += stride) {
            const int4 v0 = __ldcs(s + i), v1 = __ldcs(s + i + blockDim.x), v2 = __ldcs(s + i + 2 * blockDim.x), v3 = __ldcs(s + i + 3 * blockDim.x);
            d[i] = v0; d[i + blockDim.x] = v1; d[i + 2 * blockDim.x] = v2; d[i + 3 * blockDim.x] = v3;
        }
        for (; i < n; i += blockDim.x) d[i] = __ldcs(s + i);
    }
}
// the prefill exchanges without the copy engine (SPEEDY_FC_XZC): up to 16 runs (device <-> host-mapped) by SM loads
// and stores; loads bypass the caches (host rows a peer rewrote), a system fence after the stores (the flag kernel
// after this raises the peers' flags)
struct ZcCp {
    int n;
    char* d[16];
    const char* s[16];
    unsigned b[16];
};
__global__ void k_zc_copy(const __grid_constant__ ZcCp a) {
    const size_t t0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nt = (size_t)gridDim.x * blockDim.x;
    for (int r = 0; r < a.n; r++) {
        if ((((uintptr_t)a.d[r] | (uintptr_t)a.s[r] | a.b[r]) & 15) == 0) {
            int4* __restrict__ d = (int4*)a.d[r];
            const int4* __restrict__ s = (const int4*)a.s[r];
            const size_t n = a.b[r] / 16;
            size_t i = t0;
            for (; i + 3 * nt < n; i += 4 * nt) {
                const int4 v0 = __ldcv(s + i), v1 = __ldcv(s + i + nt), v2 = __ldcv(s + i + 2 * nt), v3 = __ldcv(s + i + 3 * nt);
                d[i] = v0; d[i + nt] = v1; d[i + 2 * nt] = v2; d[i + 3 * nt] = v3;
            }
            for (; i < n; i += nt) d[i] = __ldcv(s + i);
        } else {  // (4-byte rows: the QSA exchanges' rows are QPC * 1032 bytes)
            unsigned* __restrict__ d = (unsigned*)a.d[r];
            const unsigned* __restrict__ s = (const unsigned*)a.s[r];
            for (size_t i = t0; i < a.b[r] / 4; i += nt) d[i] = __ldcv(s + i);
        }
    }
    __threadfence_system();
}
static int xzc_bits() {  // SPEEDY_FC_XZC: 1 HC all-reduce (comm), 2 row all-gather, 4 / 8 / 16 QSA q / partials / indexer keys; 0 = copies
    const int b = options().windows_direct_copies.or_(fc_os::windows_rules() ? 3 : 0);
    return b;
}
static int xzc_blocks() {  // blocks of 256 threads of k_zc_copy (SPEEDY_FC_XZC_CB, default 8: 16 and 32 slower)
    const int b = std::max(1, options().windows_copy_blocks);
    return b;
}
// runs of one k_zc_copy launch (a full batch launches and starts the next)
struct ZcBatch {
    ZcCp a{};
    cudaStream_t s;
    explicit ZcBatch(cudaStream_t st) : s(st) {}
    void add(void* d, const void* src, size_t bytes) {
        if (!bytes) return;
        a.d[a.n] = (char*)d; a.s[a.n] = (const char*)src; a.b[a.n] = (unsigned)bytes;
        if (++a.n == 16) go();
    }
    void go() {
        if (!a.n) return;
        k_zc_copy<<<xzc_blocks(), 256, 0, s>>>(a);
        CUDA_CHECK(cudaGetLastError());
        a.n = 0;
    }
};
static int pfs_smcopy_blocks() {  // blocks of 256 threads (default 8, without peer access); 0 = the copy engine
    const int b = options().stage_copy_blocks.or_(fc_os::windows_rules() ? 8 : 0);
    return b;
}

// copy engine: layer li's host-backed groups (up to pfs_cap_) into ring half li & 1 (on dst_)
void CardCore::pfs_copy(int li) {
    if (dt_) { dt_stage_copy(li); return; }  // from the RAM tier, at run time
    const Layer& L = L_[li];
    const int n = std::min(L.ncold, pfs_capn());
    PfsSmCp sm{};
    const int smb = !comm_.p2p && !link_host_emul() && L.hgroups ? pfs_smcopy_blocks() : 0;
    auto cp = [&](char* d, size_t off, size_t bytes) {  // one run: SM copy (batched per launch) or the copy engine
        if (smb <= 0) { CUDA_CHECK(cudaMemcpyAsync(d, L.hgroups_h + off, bytes, cudaMemcpyHostToDevice, dst_)); return; }
        sm.d[sm.n] = d; sm.s[sm.n] = L.hgroups + off; sm.b[sm.n] = bytes;
        if (++sm.n == 32) { k_pfs_smcopy<<<smb, 256, 0, dst_>>>(sm); CUDA_CHECK(cudaGetLastError()); sm.n = 0; }
    };
    auto cp_flush = [&]() { if (sm.n) { k_pfs_smcopy<<<smb, 256, 0, dst_>>>(sm); CUDA_CHECK(cudaGetLastError()); sm.n = 0; } };
    if (pfs_skip_ && L.csrc_h.empty()) {  // only the groups not read from their cache slot (pfs_plan's runs)
        const auto& pl = pfs_plan_[li];
        auto addr = [&](int pos) -> char* {  // ring address of position pos (contiguous within a run)
            for (const PfsRun& r : pfs_runs_[li & 1])
                if (pos >= r.p0 && pos < r.p0 + r.n) return r.addr + (size_t)(pos - r.p0) * GRP_BYTES;
            return nullptr;
        };
        for (const PfsCp& c : pl) {
            cp(addr(c.a), (size_t)c.a * GRP_BYTES, (size_t)c.n * GRP_BYTES);
            if (link_host_emul()) pp_link_emul((size_t)c.n * GRP_BYTES, dst_);
            pfs_cp_bytes_ += (long long)c.n * GRP_BYTES;
            pfs_cp_n_++;
        }
        cp_flush();
        for (int j = 0; j < n; j++) pfs_cp_skip_ += pfs_res_[L.coff + j] ? GRP_BYTES : 0;
        CUDA_CHECK(cudaEventRecord(pfs_cp_[li & 1], dst_));
        return;
    }
    for (const PfsRun& r : pfs_runs_[li & 1]) {
        const int k = std::min(r.n, n - r.p0);
        if (k <= 0) break;
        if (L.csrc_h.empty()) {
            pfs_cp_bytes_ += (long long)k * GRP_BYTES;
            pfs_cp_n_++;
            cp(r.addr, (size_t)r.p0 * GRP_BYTES, (size_t)k * GRP_BYTES);
            if (link_host_emul()) pp_link_emul((size_t)k * GRP_BYTES, dst_);
            continue;
        }
        cp_flush();
        // shared expert views: one copy per run of contiguous sources (host copies of a TP rank, a peer's resident groups)
        for (int a = 0; a < k;) {
            int e = a + 1;
            while (e < k && L.csrc_h[r.p0 + e] == L.csrc_h[r.p0 + e - 1] + GRP_BYTES && L.cdev[r.p0 + e] == L.cdev[r.p0 + a]) e++;
            CUDA_CHECK(cudaMemcpyAsync(r.addr + (size_t)a * GRP_BYTES, L.csrc_h[r.p0 + a], (size_t)(e - a) * GRP_BYTES, cudaMemcpyDefault, dst_));
            if (link_host_emul()) pp_link_emul((size_t)(e - a) * GRP_BYTES, dst_);
            a = e;
        }
    }
    cp_flush();
    CUDA_CHECK(cudaEventRecord(pfs_cp_[li & 1], dst_));
}

