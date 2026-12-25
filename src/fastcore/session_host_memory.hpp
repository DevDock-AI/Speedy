// Host memory of the conversations: page-locked blocks and the pieces given out from them. A part of the session:
// included once, by session_tmp.cpp.

// ---------------------------------------------------------------- host memory of the KV archive
// Windows with KV in host memory: the archive's blocks are page-locked before the model loads (SPEEDY_FC_ARCHIVE_EARLY).
// Done in the background after the load it failed in 5 of 8 starts at 17 to 32 GB, and the driver's next call failed as
// well, which ended the process. Not the cause: the mapping limit, free card memory, the working set or the commit
// limit. Locked before the load, 3 of 3 starts were clean.
static bool archive_early() { return options().archive_before_model.or_(fc_os::windows_rules() && kv_ram_mode() ? 1 : 0) != 0; }
// Page-locked blocks with 2 MB pages (4 KB pages slow every driver call), locked in the background after the start up to
// the archive's budget. Pieces are given out from the first gap that fits, neighbours join when freed. Without a gap a
// piece gets ordinary memory: slower copies, same result.
class HostPool {
public:
    ~HostPool() { stop(); }
    // stops the background work and waits for it. fc_destroy needs this: the engine object is never deleted, and a
    // thread that still locks memory while the process ends crashed once
    void stop() {
        { std::lock_guard<std::mutex> l(mu_); stop_ = true; }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    // locks blocks while less than `headroom` locked bytes are free, up to `budget` (on demand, because a whole budget
    // takes minutes), and only while the machine keeps its margin and two blocks more (host_mem.h); else it waits and
    // tries again
    void start(size_t budget, size_t slab, size_t headroom) {
        if (!budget || !slab) return;
        th_ = std::thread([this, budget, slab, headroom] {
            double secs = 0;
            bool held = false;
            int slow_n = 0;  // registrations in a row that took > 1 s (host memory pressure)
            while (!stop_) {
                {
                    std::unique_lock<std::mutex> l(mu_);
                    cv_.wait(l, [&] { return stop_ || (pinned_ < budget && pinned_ < used_ + headroom); });
                    if (stop_) return;
                }
                const size_t sz = std::min(slab, budget - pinned_);
                // the machine is short of memory, so not now: locking 1 GB then takes 6 to 16 s and not 0.3 s. Hence the
                // pool grows only with 8 blocks to spare, and never while host_pressure.h reports a shortage
                if (fc_memp::holding() || fc_hostmem::headroom(true) < sz + 8 * slab) {
                    if (!held)
                        fprintf(stderr, "[fastcore] archive pool: pinning held at %.1f GB (MemAvailable %.1f GB, margin %.1f GB%s)\n",
                                pinned_ / 1e9, fc_hostmem::available() / 1e9, fc_hostmem::margin() / 1e9,
                                fc_memp::holding() ? ", host memory pressure" : "");
                    if (!held)
                        if (const std::string h = fc_hostmem::page_file_hint(sz + 8 * slab); !h.empty()) fprintf(stderr, "[fastcore] archive pool: %s\n", h.c_str());
                    held = true;
                    std::unique_lock<std::mutex> l(mu_);
                    cv_.wait_for(l, std::chrono::seconds(2), [&] { return stop_.load(); });
                    continue;
                }
                if (held) fprintf(stderr, "[fastcore] archive pool: pinning resumed at %.1f GB\n", pinned_ / 1e9);
                held = false;
                const auto t0 = std::chrono::steady_clock::now();
                void* p = nullptr;
                if (!(p = fc_os::mem_aligned((size_t)1 << 21, sz))) break;
                if (options().archive_huge_pages) fc_os::mem_big_pages(p, sz, true);
                memset(p, 0, sz);  // fault the pages in without the driver
                // One registration per block: pieces may lie anywhere in it, and a copy across two registrations fails.
                // It runs between the engine's jobs (drv_gate.h), in a pause of the scheduler when one comes within 2 s.
                // It is not announced as slow work: at the start this takes minutes and would blind the watch for stuck
                // cards.
                bool reg_ok = false;
                cudaError_t reg_err = cudaSuccess;
                double reg_ms = 0, wait_ms = 0;
                if (!stop_) {
                    // only after 20 ms without a job, never by holding a step back: while the engine decodes, new pieces
                    // get ordinary memory. A step that arrives during a registration waits for it
                    const auto tw = std::chrono::steady_clock::now();
                    fc_drv::Reg g(&stop_, 20, INT_MAX);
                    if (!g.ok()) {
                        fc_os::mem_free(p);
                        break;
                    }
                    const auto tr = std::chrono::steady_clock::now();
                    reg_err = cudaHostRegister(p, sz, cudaHostRegisterPortable);
                    reg_ok = reg_err == cudaSuccess;
                    // (test: SPEEDY_FC_ARCHIVE_REG_DELAY_TEST_MS makes the first registration that long, the slow start-up case)
                    static int delay_ms = options().test_archive_pin_delay_ms;
                    if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(std::exchange(delay_ms, 0)));
                    wait_ms = std::chrono::duration<double, std::milli>(tr - tw).count();
                    reg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                }
                if (!reg_ok) {
                    cudaGetLastError();
                    fc_os::mem_free(p);
                    if (stop_) break;
                    fprintf(stderr, "[fastcore] archive pool: cudaHostRegister failed at %.1f GB pinned (%s), retrying in 10 s\n",
                            pinned_ / 1e9, cudaGetErrorString(reg_err));
                    if (const std::string m = fc_os::memory_report(); !m.empty()) fprintf(stderr, "[fastcore] archive pool: at the failure: %s\n", m.c_str());
                    std::unique_lock<std::mutex> l(mu_);
                    cv_.wait_for(l, std::chrono::seconds(10), [&] { return stop_.load(); });
                    continue;
                }
                secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                // a slow registration (over 1 s per GB and 100 ms) while memory is short: pause for 30 s, doubling to 8
                // min. With memory free it goes on, because a pause would only make new copies about ten times slower
                const bool slow = reg_ms > std::max(100.0, 1000.0 * sz / (1u << 30));
                if (slow && !fc_memp::slow_pin_is_pressure()) {
                    static bool said = false;
                    if (!said || options().log_slots)
                        fprintf(stderr, "[fastcore] archive pool: a %zu MB slab registration took %.2f s (MemAvailable %.1f GB, no host "
                                "memory pressure): pinning goes on\n", sz >> 20, reg_ms / 1e3, fc_hostmem::available() / 1e9);
                    said = true;
                } else if (slow) {
                    const int pause_s = 30 << std::min(slow_n++, 4);
                    fprintf(stderr, "[fastcore] archive pool: a %zu MB slab registration took %.2f s (host memory pressure; MemAvailable %.1f GB): "
                            "pinning paused for %d s, new archive copies use pageable memory meanwhile\n", sz >> 20, reg_ms / 1e3,
                            fc_hostmem::available() / 1e9, pause_s);
                    {
                        std::lock_guard<std::mutex> l(mu_);
                        slabs_.add((char*)p, sz);
                        pinned_ += sz;
                        fc_hostmem::charged() += sz;
                    }
                    std::unique_lock<std::mutex> l(mu_);
                    cv_.wait_for(l, std::chrono::seconds(pause_s), [&] { return stop_.load(); });
                    continue;
                }
                slow_n = 0;
                std::lock_guard<std::mutex> l(mu_);
                slabs_.add((char*)p, sz);
                pinned_ += sz;
                fc_hostmem::charged() += sz;
                if (options().log_slots)
                    fprintf(stderr, "[fastcore] archive pool: %.1f GB pinned (%.1f s; this slab: registration %.0f ms after %.0f ms for a gap), %.2f GB used\n",
                            pinned_ / 1e9, secs, reg_ms, wait_ms, used_ / 1e9);
            }
        });
    }
    // locks `bytes` of blocks now, before the model loads (SPEEDY_FC_ARCHIVE_EARLY=1); start() later locks only what is
    // missing. Returns the bytes locked
    size_t preload(size_t bytes, size_t slab) {
        size_t got = 0;
        while (got < bytes) {
            const size_t sz = std::min(slab, bytes - got);
            void* p = nullptr;
            if (!(p = fc_os::mem_aligned((size_t)1 << 21, sz))) break;
            memset(p, 0, sz);
            const cudaError_t er = cudaHostRegister(p, sz, cudaHostRegisterPortable);
            if (er != cudaSuccess) {
                cudaGetLastError();
                fc_os::mem_free(p);
                fprintf(stderr, "[fastcore] archive pool (early): cudaHostRegister failed at %.1f GB (%s): %s\n", got / 1e9,
                        cudaGetErrorString(er), fc_os::memory_report().c_str());
                break;
            }
            std::lock_guard<std::mutex> l(mu_);
            slabs_.add((char*)p, sz);
            pinned_ += sz;
            fc_hostmem::charged() += sz;
            got += sz;
        }
        return got;
    }
    char* alloc(size_t bytes, bool& pinned) {
        bytes = kve::SlabSet::round(bytes);
        {
            std::lock_guard<std::mutex> l(mu_);
            if (char* p = slabs_.carve(bytes)) {
                used_ += bytes;
                pused_ += bytes;
                pinned = true;
                cv_.notify_all();
                return p;
            }
            used_ += bytes;
        }
        cv_.notify_all();
        pinned = false;
        char* q = new (std::nothrow) char[bytes];
        if (q) fc_hostmem::charged() += bytes;
        else { std::lock_guard<std::mutex> l(mu_); used_ -= bytes; }  // (free(nullptr) returns early: the bytes would stay counted)
        return q;
    }
    void free(char* p, size_t bytes, bool pinned) {
        if (!p) return;
        bytes = kve::SlabSet::round(bytes);
        std::lock_guard<std::mutex> l(mu_);
        used_ -= bytes;
        if (!pinned) { delete[] p; fc_hostmem::charged() -= bytes; return; }
        pused_ -= bytes;
        slabs_.put_back(p, bytes);
    }
    // gives whole unused blocks back to the machine, up to `want` bytes; they are locked again once there is room
    size_t release(size_t want) {
        fc_drv::Reg g;  // (before mu_: the gate, then the pool lock, everywhere)
        std::lock_guard<std::mutex> l(mu_);
        return slabs_.drop_free(want, [&](char* base, size_t size) {
            cudaHostUnregister(base);
            cudaGetLastError();
            fc_os::mem_free(base);
            pinned_ -= size;
            fc_hostmem::charged() -= size;
        });
    }
    // for emptying blocks (FE::compact_archive): the partly used ones, least used first; a block's used bytes and size;
    // where its pieces would go (host_slabs.h); taking such a place. The caller copies outside the lock and then frees
    // the source
    std::vector<const char*> slabs_by_use() const { std::lock_guard<std::mutex> l(mu_); return slabs_.by_use(); }
    std::pair<size_t, size_t> slab_use(const char* base) const {
        std::lock_guard<std::mutex> l(mu_);
        const auto* sl = slabs_.find(base);
        return sl ? std::make_pair(kve::SlabSet::used_of(*sl), sl->size) : std::make_pair((size_t)0, (size_t)0);
    }
    const char* slab_of(const char* p) const {
        std::lock_guard<std::mutex> l(mu_);
        for (auto& sl : slabs_.slabs)
            if (p >= sl.base && p < sl.base + sl.size) return sl.base;
        return nullptr;
    }
    bool plan(const char* from, const std::vector<size_t>& sizes, const std::vector<const char*>& avoid, std::vector<char*>& dst) const {
        std::lock_guard<std::mutex> l(mu_);
        return slabs_.plan(from, sizes, avoid, dst);
    }
    bool claim(char* p, size_t bytes) {
        bytes = kve::SlabSet::round(bytes);
        std::lock_guard<std::mutex> l(mu_);
        if (!slabs_.claim(p, bytes)) return false;
        used_ += bytes;
        pused_ += bytes;
        return true;
    }
    size_t used() const { std::lock_guard<std::mutex> l(mu_); return used_; }
    size_t pinned() const { std::lock_guard<std::mutex> l(mu_); return pinned_; }
    size_t pinned_free() const { std::lock_guard<std::mutex> l(mu_); return pinned_ - pused_; }
private:
    kve::SlabSet slabs_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
    std::atomic<bool> stop_{false};
    size_t pinned_ = 0, used_ = 0, pused_ = 0;
};

// one host buffer per GPU: a KV segment or a recurrent state
struct HBlob {
    HostPool* pool = nullptr;
    int layout = 0;           // the engine layout its pieces belong to (FE::layout: TP or the pipeline stages); never mixed
    std::vector<char*> p;
    std::vector<size_t> n;
    std::vector<char> pinned;
    size_t bytes = 0;
    uint64_t sum = 0;         // SPEEDY_FC_ARCHIVE_CHECK=1: checksum of its bytes when they were written (sealed)
    bool sealed = false;
    HBlob() = default;
    HBlob(const HBlob&) = delete;
    ~HBlob() {
        for (size_t i = 0; i < p.size(); i++) pool->free(p[i], n[i], pinned[i]);
    }
    bool alloc(HostPool* pl, const std::vector<size_t>& sizes) {
        pool = pl;
        for (size_t s : sizes) {
            bool pin = false;
            char* q = pl->alloc(s, pin);
            p.push_back(q);
            n.push_back(s);
            pinned.push_back(pin);
            bytes += s;
            if (!q) return false;
        }
        return true;
    }
};
