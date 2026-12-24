// Which routed experts of the main layers lie in VRAM, by what the text routes to. Piece of engine.cu; load.cuh fills it, step() and run() drive it.
// Every card keeps its slices of all experts in host memory and a part of them in VRAM as well. Both are slots of one address range: VRAM slots 0 .. n - 1, then a host slot per expert
// (MoE layer * NEXP + place). The router writes slots instead of places (Gather::map, k_pf_plan), so no other kernel knows about it.
// Rules
// - A slot that a launched step may read is never written: a copy goes into a free slot; the table changes on the compute stream between two steps, once the copy is complete; the
//   slot that the table no longer names is free after the steps launched before that change.
// - An expert is counted once per step, older steps count less (DECAY). A missed one comes in if its count is above that of the coldest one in VRAM by MARGIN.
// - The cards decide alone, from the same log of the router; a result does not depend on where an expert lies.
// M5_EC=0: the fixed table (moe_heat.h). M5_EC_CHECK=1: the bytes behind every slot that a step used against the sums of the experts, after every step (test only, slow)
template <int = 0> __global__ void k_ec_sum(const char* w1, const char* w2, const unsigned char* lo1, const unsigned char* lo2, u64 b1, u64 b2, int r1, const int* slot, u64* out) {
    const char* const p[4] = {w1, w2, (const char*)lo1, (const char*)lo2};
    const u64 n[4] = {b1, b2, (u64)r1, LAT};
    u64 s = 0;
    for (int i = 0; i < 4; i++) {
        if (!p[i]) continue;
        const unsigned* q = (const unsigned*)(p[i] + (u64)slot[blockIdx.x] * n[i]);
        for (u64 k = threadIdx.x; k < n[i] / 4; k += blockDim.x) s += (u64)(q[k] ^ 0x9e3779b9u) * (2 * (k + ((u64)i << 40)) + 1);   // odd factors: every word and its place count
    }
    __shared__ u64 t;
    if (threadIdx.x == 0) t = 0;
    __syncthreads();
    atomicAdd(&t, s);
    __syncthreads();
    if (threadIdx.x == 0) out[blockIdx.x] = t;
}

struct Engine::Impl::ExpertCache {
    static constexpr double DECAY = 0.99, MARGIN = 2;
    static constexpr int VERS = 8, TABS = 16, WAIT = 4;                   // tables on their way; steps whose table is remembered
    const int SPARE = env_int("M5_EC_SPARE", 48), COPIES = env_int("M5_EC_COPIES", 32);   // free slots; copies started per step
    Card& k;
    const int nl, nx;                                          // MoE layers, experts of all of them
    int n = 0, n0 = 0, h0 = 0;                                 // VRAM slots; those from n0 on lie in the prefill's buffers; the first host slot (behind the last VRAM chunk)
    bool lent = false; int since = 0; std::vector<int> back;   // the prefill has its buffers; steps since then; the experts that left for it
    u64 b1 = 0, b2 = 0;                                        // bytes of a slice of w1, of w2
    int r1 = 0;
    char *w1 = nullptr, *w2 = nullptr; unsigned char *lo1 = nullptr, *lo2 = nullptr;
    int* map = nullptr;                                        // on the card: [nx] slot
    std::vector<int> at, own; std::vector<char> busy;          // slot of an expert; expert of a VRAM slot (-1: none); it is coming in or going out
    std::vector<double> cnt; double inc = 1;
    std::vector<int> spare;
    struct Move { int in, slot, out; };                        // expert, its new slot, the expert that leaves (-1: none)
    struct Batch { std::vector<Move> m; cudaEvent_t ev; };
    std::deque<Batch> coming;
    int* vers = nullptr; cudaEvent_t vev[VERS] = {}; std::vector<int> leaving[VERS]; int ver = 1, cur = 0, tabs[TABS] = {}; bool used[VERS] = {};   // the next row of vers, the one in force; by step tag: the one it read
    std::vector<cudaEvent_t> evs;
    cudaStream_t s = nullptr;                                  // of the copies
    const unsigned* log;                                       // host memory: the router's ids, see EcLog
    const std::vector<int>& mi;                                // MoE layer -> block
    long long looks = 0, misses = 0, copies = 0, steps = 0, checked = 0, lends = 0;
    std::vector<int> seen; std::vector<unsigned> mark; unsigned tick = 0;
    bool check = false; std::vector<u64> ref; unsigned last = 0; std::vector<int> lastr;

    ExpertCache(Card& c, int layers, const unsigned* l, const std::vector<int>& m) : k(c), nl(layers), nx(layers * NEXP), log(l), mi(m) {}
    ~ExpertCache() {
        if (s) cudaStreamSynchronize(s), cudaStreamDestroy(s);
        for (auto e : evs) cudaEventDestroy(e);
        for (auto& b : coming) cudaEventDestroy(b.ev);
        for (auto e : vev) if (e) cudaEventDestroy(e);
        if (vers) cudaFreeHost(vers);
        if (s) cudaStreamSynchronize(k.s);
        for (auto [a, b] : twice) cuMemUnmap(a, b);
        g1.free_all(), g2.free_all();
    }
    int home(int e) const { return h0 + e; }                    // its host slot
    void copy(int to, int from, cudaStream_t q) {
        CU(cudaMemcpyAsync(w1 + to * b1, w1 + from * b1, b1, cudaMemcpyDefault, q));
        CU(cudaMemcpyAsync(w2 + to * b2, w2 + from * b2, b2, cudaMemcpyDefault, q));
        if (!lo1) return;
        CU(cudaMemcpyAsync(lo1 + (u64)to * r1, lo1 + (u64)from * r1, r1, cudaMemcpyDeviceToDevice, q));
        CU(cudaMemcpyAsync(lo2 + (u64)to * LAT, lo2 + (u64)from * LAT, LAT, cudaMemcpyDeviceToDevice, q));
    }
    // address range: VRAM for `hot` experts per layer, then host memory for all of them
    fc_vmm::Range g1, g2; std::vector<std::pair<CUdeviceptr, size_t>> twice;
    void init(int hot, int numa, bool low, const fc_vmm::Range* pf) {
        r1 = ER[k.r];
        Mat a, b;
        a.rows = r1, a.nb = LAT / 32, b.rows = LAT, b.nb = r1 / 32, a.fmt = b.fmt = F4, a.tc = 1, b.tc = 2;
        b1 = a.bytes(), b2 = b.bytes(), n = hot * nl;
        constexpr size_t C = 2u << 20;
        MCHECK(b1 == b2, "slices of w1 and w2 of one size");
        const size_t d = (n * b1 + C - 1) / C;                 // chunks in VRAM for each of the two
        const size_t PC = pf ? pf->chunk : C, p = pf ? pf->ch.size() / 2 : 0;   // and those of the prefill's buffers behind them, mapped a second time
        n0 = (int)(d * C / b1), n = (int)((d * C + p * PC) / b1), h0 = (int)((d * C + p * PC + b1 - 1) / b1);
        MCHECK(n0 > 2 * SPARE && h0 + nx < 65536, "card %d: %d slots of the expert cache", k.r, n);   // UnionJ sorts slots of 16 bits
        auto range = [&](fc_vmm::Range& g, u64 by, size_t q0) {
            MCHECK(g.reserve(k.r, (h0 + nx) * by, C, "mistral5 experts"), "card %d: cannot reserve an address range for the experts", k.r);
            MCHECK(g.map_chunks(0, d, k.s, nullptr, false), "card %d: no VRAM for %d experts; set M5_COLD_KEEP_GB or M5_COLD_SPARE_GB higher", k.r, n);
            CUmemAccessDesc x = {};
            x.location.type = CU_MEM_LOCATION_TYPE_DEVICE, x.location.id = k.r, x.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            const CUdeviceptr va = (CUdeviceptr)(uintptr_t)g.base + d * C;
            for (size_t i = 0; i < p; i++) MCHECK(cuMemMap(va + i * PC, PC, 0, (CUmemGenericAllocationHandle)pf->ch[q0 + i], 0) == CUDA_SUCCESS, "card %d: the prefill's buffers cannot be mapped twice", k.r);
            if (p) { MCHECK(cuMemSetAccess(va, p * PC, &x, 1) == CUDA_SUCCESS, "card %d: no access to the second mapping", k.r); twice.push_back({va, p * PC}); }
            MCHECK(g.map_chunks(h0 * by / g.chunk, g.ch.size(), k.s, nullptr, false, numa), "card %d: no host memory (NUMA node %d) for the experts", k.r, numa);
            return g.base;
        };
        w1 = range(g1, b1, 0), w2 = range(g2, b2, p);
        if (low) lo1 = k.mal<unsigned char>((u64)(h0 + nx) * r1), lo2 = k.mal<unsigned char>((u64)(h0 + nx) * LAT);
        map = k.mal<int>(nx);
    }
    void place(Layer& l, int m, bool load) {                   // the addresses of a layer: its host slots while it is loaded, then slot 0 and its part of the table
        const u64 q = load ? home(m * NEXP) : 0;
        l.ew1.p = w1 + q * b1, l.ew2.p = w2 + q * b2;
        if (lo1) l.lo1 = lo1 + q * r1, l.lo2 = lo2 + q * LAT;
        l.map = load ? nullptr : map + m * NEXP;
    }
    // the host slots are filled: the first places of every layer (moe_heat.h) come in
    void start() {
        k.use();
        CU(cudaStreamCreate(&s));
        CU(cudaHostAlloc((void**)&vers, (size_t)VERS * nx * 4, 0));
        for (auto& e : vev) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        at.resize(nx), own.assign(n, -1), busy.assign(n, 0), cnt.assign(nx, 0.), mark.assign(nx, 0u);
        for (int e = 0; e < nx; e++) at[e] = home(e);
        int q = 0;
        for (int p = 0; p < NEXP; p++) for (int l = 0; l < nl; l++) if (q < n - SPARE) {
            const int e = l * NEXP + p;
            copy(q, home(e), k.s), at[e] = q, own[q] = e, q++;
        }
        for (; q < n; q++) spare.push_back(q);
        check = env_int("M5_EC_CHECK", 0) != 0;
        if (check) { std::vector<int> v(nx); for (int e = 0; e < nx; e++) v[e] = home(e); ref = sums(v); }
        for (int e = 0; e < nx; e++) vers[e] = at[e];
        CU(cudaMemcpy(map, vers, (size_t)nx * 4, cudaMemcpyHostToDevice));
        CU(cudaStreamSynchronize(k.s));
    }
    std::vector<u64> sums(const std::vector<int>& slots) {
        const int m = (int)slots.size();
        std::vector<u64> o(m);
        if (!m) return o;
        int* a = nullptr; u64* b = nullptr;
        CU(cudaMalloc((void**)&a, m * 4)); CU(cudaMalloc((void**)&b, m * 8));
        CU(cudaMemcpy(a, slots.data(), m * 4, cudaMemcpyHostToDevice));
        k_ec_sum<<<m, 256, 0, k.s>>>(w1, w2, lo1, lo2, b1, b2, r1, a, b);
        CU(cudaGetLastError());
        CU(cudaStreamSynchronize(k.s));
        CU(cudaMemcpy(o.data(), b, m * 8, cudaMemcpyDeviceToHost));
        cudaFree(a), cudaFree(b);
        return o;
    }
    // the experts that the router chose in the step with this tag, each once; false: the log is not there
    bool routed(unsigned tag, const std::vector<int>& rows, std::vector<int>& v) {
        v.clear(), tick++;
        long long look = 0, miss = 0;
        const int* t = vers + (size_t)tabs[tag % TABS] * nx;
        for (int l = 0; l < nl; l++) {
            for (int i = 0; i < (int)rows.size() * TOPK; i++) {
                const unsigned x = ((const volatile unsigned*)log)[EcLog::at(tag, mi[l], rows[i / TOPK]) + i % TOPK];
                if (x >> 9 != (tag & 0x7fffffu)) return false;
                const int e = l * NEXP + (int)(x & 511u);
                look++, miss += t[e] >= n;
                if (mark[e] != tick) mark[e] = tick, v.push_back(e);
            }
        }
        looks += look, misses += miss;
        return true;
    }
    // before a step is launched: the experts whose copies are complete take their places
    void flip() {
        if (check && !lastr.empty()) verify();
        if (lent && ++since > WAIT) reclaim();
        for (int i = 0; i < VERS; i++) if (used[i] && cudaEventQuery(vev[i]) == cudaSuccess) {
            for (int q : leaving[i]) spare.push_back(q);
            leaving[i].clear(), used[i] = false;
        }
        if (coming.empty() || used[ver]) return;
        bool any = false;
        while (!coming.empty()) {
            const cudaError_t q = cudaEventQuery(coming.front().ev);
            if (q == cudaErrorNotReady) break;
            MCHECK(q == cudaSuccess, "card %d: a copy into the expert cache failed: %s", k.r, cudaGetErrorString(q));
            land(), any = true;
        }
        if (any) publish();
    }
    void land() {                                              // the oldest batch, whose copies are complete
        for (const Move& m : coming.front().m) {
            if (m.out >= 0) { const int o = at[m.out]; leaving[ver].push_back(o), at[m.out] = home(m.out), own[o] = -1, busy[o] = 0; }
            at[m.in] = m.slot, own[m.slot] = m.in, busy[m.slot] = 0;
        }
        evs.push_back(coming.front().ev), coming.pop_front();
    }
    void publish() {
        int* v = vers + (size_t)ver * nx;
        memcpy(v, at.data(), (size_t)nx * 4);
        CU(cudaMemcpyAsync(map, v, (size_t)nx * 4, cudaMemcpyHostToDevice, k.s));
        CU(cudaEventRecord(vev[ver], k.s));                    // behind every step that may still read what leaves
        used[ver] = true, cur = ver, ver = (ver + 1) % VERS;
    }
    // before a prefill (nothing runs on the card): the slots in its buffers are given up; the coldest of the others make room for the free slots
    void lend() {
        since = 0;
        if (lent || n == n0) return;
        k.use();
        if (check && !lastr.empty()) verify();
        CU(cudaStreamSynchronize(s));
        CU(cudaStreamSynchronize(k.s));
        for (int i = 0; i < VERS; i++) { for (int q : leaving[i]) spare.push_back(q); leaving[i].clear(), used[i] = false; }
        while (!coming.empty()) land();
        for (int q : leaving[ver]) spare.push_back(q);
        leaving[ver].clear(), back.clear();
        auto leave = [&](int q) { back.push_back(own[q]), at[own[q]] = home(own[q]), own[q] = -1; };
        for (int q = n0; q < n; q++) if (own[q] >= 0) leave(q);
        spare.erase(std::remove_if(spare.begin(), spare.end(), [&](int q) { return q >= n0; }), spare.end());
        if ((int)spare.size() < SPARE) {
            std::vector<std::pair<double, int>> v;
            for (int q = 0; q < n0; q++) if (own[q] >= 0) v.push_back({cnt[own[q]], q});
            const size_t w = std::min(v.size(), SPARE - spare.size());
            std::partial_sort(v.begin(), v.begin() + w, v.end());
            for (size_t i = 0; i < w; i++) leave(v[i].second), spare.push_back(v[i].second);
        }
        lent = true, lends++;
        publish();
    }
    void reclaim() {                                           // some steps after it: they come back, the most routed first
        lent = false;
        for (int q = n - 1; q >= n0; q--) spare.push_back(q);
        std::vector<int> in;
        for (int e : back) if (at[e] >= n) { bool c = false; for (const auto& b : coming) for (const Move& m : b.m) c |= m.in == e; if (!c) in.push_back(e); }
        std::stable_sort(in.begin(), in.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        for (size_t i = 0; i < in.size() && (int)spare.size() > SPARE;) {
            Batch b;
            for (; b.m.size() < 32 && i < in.size() && (int)spare.size() > SPARE; i++) take(b, in[i], -1);
            send(b);
        }
    }
    void take(Batch& b, int e, int out) {                      // a copy of an expert into a free slot
        const int slot = spare.back();
        spare.pop_back();
        busy[slot] = 1;
        if (out >= 0) busy[at[out]] = 1;
        copy(slot, home(e), s);
        b.m.push_back({e, slot, out});
    }
    void send(Batch& b) {
        copies += (long long)b.m.size();
        if (evs.empty()) { evs.emplace_back(); CU(cudaEventCreateWithFlags(&evs.back(), cudaEventDisableTiming)); }
        b.ev = evs.back(), evs.pop_back();
        CU(cudaEventRecord(b.ev, s));
        coming.push_back(std::move(b));
    }
    // after a step is launched: what the one with this tag, complete by now, routed to
    void note(unsigned tag, const std::vector<int>& rows) {
        if (rows.empty() || !routed(tag, rows, seen)) return;
        steps++;
        if ((inc /= DECAY) > 1e200) { for (double& c : cnt) c /= inc; inc = 1; }
        for (int e : seen) cnt[e] += inc;
        std::vector<std::pair<double, int>> in, out;
        for (int e : seen) if (at[e] >= n) in.push_back({-cnt[e], e});
        for (const auto& b : coming) for (const Move& m : b.m) for (size_t i = 0; i < in.size(); i++) if (in[i].second == m.in) { in[i] = in.back(), in.pop_back(); break; }
        const size_t most = std::min({in.size(), spare.size(), (size_t)COPIES});
        if (!most) return;
        std::partial_sort(in.begin(), in.begin() + most, in.end());
        in.resize(most);
        const size_t extra = std::min(most, (size_t)std::max(0, (int)spare.size() - SPARE));   // free slots beyond those of the copies: nothing has to leave
        for (int q = 0; q < n; q++) {                          // the coldest ones, the hottest of them on top
            if (own[q] < 0 || busy[q]) continue;
            const double c = cnt[own[q]];
            if (out.size() < most) out.push_back({c, q}), std::push_heap(out.begin(), out.end());
            else if (c < out.front().first) std::pop_heap(out.begin(), out.end()), out.back() = {c, q}, std::push_heap(out.begin(), out.end());
        }
        std::sort_heap(out.begin(), out.end());
        Batch b;
        for (size_t i = 0; i < in.size() && i < out.size(); i++) {
            if (i >= extra && -in[i].first <= out[i - extra].first + MARGIN * inc) break;
            take(b, in[i].second, i < extra ? -1 : own[out[i - extra].second]);
        }
        if (!b.m.empty()) send(b);
    }
    void verify() {                                            // the last step, before the table changes
        CU(cudaStreamSynchronize(k.s));
        std::vector<int> v, q;
        const long long a = looks, b = misses;
        MCHECK(routed(last, lastr, v), "card %d: no routing log of step %u", k.r, last);
        looks = a, misses = b;
        std::vector<int> m(nx);
        CU(cudaMemcpy(m.data(), map, (size_t)nx * 4, cudaMemcpyDeviceToHost));
        for (int e : v) q.push_back(m[e]);
        const auto x = sums(q);
        for (size_t i = 0; i < v.size(); i++) MCHECK(x[i] == ref[v[i]], "card %d: step %u read slot %d for expert %d of MoE layer %d, and it holds something else", k.r, last, q[i], v[i] % NEXP, v[i] / NEXP);
        checked += (long long)v.size(), lastr.clear();
        if (steps % 64) return;                                // and now and then every slot that the table names
        v.clear(), q.clear();
        for (int e = 0; e < nx; e++) if (m[e] < n) v.push_back(e), q.push_back(m[e]);
        const auto y = sums(q);
        for (size_t i = 0; i < v.size(); i++) MCHECK(y[i] == ref[v[i]], "card %d: slot %d holds something else than expert %d of MoE layer %d", k.r, q[i], v[i] % NEXP, v[i] / NEXP);
        checked += (long long)v.size();
    }
    void launched(unsigned tag, const std::vector<int>& rows) { tabs[tag % TABS] = cur; if (check) last = tag, lastr = rows; }
};
void Engine::Impl::EcDel::operator()(ExpertCache* p) const { delete p; }

// around the launch of the step with this tag: flip before it, note after it, with the step before it (any step that is complete)
void Engine::Impl::ec_lend() { for (auto& x : ec) if (x) x->lend(); }
void Engine::Impl::ec_flip(Card& k) { if (ec[k.r]) ec[k.r]->flip(); }
void Engine::Impl::ec_launched(Card& k, unsigned tag, const std::vector<int>& rows) { if (ec[k.r]) ec[k.r]->launched(tag, rows); }
void Engine::Impl::ec_note(Card& k, unsigned tag, const std::vector<int>& rows) { if (ec[k.r]) ec[k.r]->note(tag, rows); }
Engine::Experts Engine::experts(int card) const {
    Experts o;
    if (card < (int)std::size(m->ec) && m->ec[card]) { const auto& x = *m->ec[card]; o = {x.looks, x.misses, x.copies, x.lends, x.lent ? x.n0 : x.n}; }
    return o;
}
std::string Engine::expert_cache_line() const {
    std::string s;
    for (const auto& x : m->ec) if (x) {
        char b[256];
        snprintf(b, sizeof b, "%scard %d: %d of %d experts in VRAM, %.1f %% of %lld lookups hit, %.1f copies per step", s.empty() ? "" : "; ", x->k.r, x->n, x->nx, 100. - 100. * x->misses / std::max(1ll, x->looks), x->looks, (double)x->copies / std::max(1ll, x->steps));
        s += b;
        if (x->check) snprintf(b, sizeof b, ", %lld slots checked", x->checked), s += b;
    }
    return s;
}
