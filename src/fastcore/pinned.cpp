// Large page-locked host buffers (pinned.hpp)
#include "speedy/fastcore/pinned.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

#include "speedy/fastcore/common.h"
#include "speedy/fastcore/drv_gate.h"
#include "speedy/fastcore/gpu_diag.h"
#include "speedy/fastcore/host_mem.h"
#include "speedy/fastcore/kernels/comm.cuh"
#include "speedy/fastcore/options.hpp"
#include "speedy/fastcore/os.hpp"

namespace speedy::fastcore {
namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr size_t kMB = (size_t)1 << 20;
constexpr size_t kGrain = 2 * kMB;   // buffers and threads' shares are multiples of this
constexpr size_t kSector = 4096;     // unbuffered reads start and end on it

// Under Windows and WSL2 the card does not reach registered memory at the host's address: every registration gets a range of
// its own, and neighbours in the host are no neighbours on the card. A buffer must be one registration there
bool same_address_on_card() {
    static const bool same = [] {
        int dev = 0, yes = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&yes, cudaDevAttrCanUseHostPointerForRegisteredMem, dev) == cudaSuccess && yes)
            return true;
        cudaGetLastError();
        fprintf(stderr, "[fastcore] registered host memory has another address on the card (WSL2 / WDDM): every pinned buffer is "
                        "one registration\n");
        return false;
    }();
    return same;
}

// After a crash the old process may hold its memory for a while (its core is being written): a refusal for want of memory is
// tried again every second before it counts
cudaError_t register_patiently(char* p, size_t n, const char* who) {
    const int patience = options().pin_wait_s;
    for (int tries = 0;; tries++) {
        const cudaError_t e = cudaHostRegister(p, n, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e != cudaErrorMemoryAllocation) return e;
        const bool give_up = tries >= patience;
        if (tries == 0 || give_up)
            fprintf(stderr, "[fastcore] %s: no memory to page-lock %.2f GB (%.1f GB available), %s %d s; largest processes: %s\n", who, n / 1e9,
                    fc_hostmem::available(true) / 1e9, give_up ? "given up after" : "trying again for up to", patience,
                    fc_hostmem::top_rss().c_str());
        if (give_up) return e;
        cudaGetLastError();
        fc_os::nap_ms(1000);
    }
}
void must_register(cudaError_t e, const char* who) {
    if (e == cudaSuccess) return;
    if (e != cudaErrorMemoryAllocation) fc_diag::explain_start_failure((std::string(who) + ": cudaHostRegister").c_str(), e);
    CHECK(false, "%s: cudaHostRegister: %s", who, cudaGetErrorString(e));
}

struct Span { char* at; size_t size; };

// What unpin_host needs to know. Never destroyed: threads may still give buffers back while the process ends
struct Given { const char* buffer; char* memory; size_t size; std::vector<Span> registered; };
struct Ledger { std::mutex mu; std::vector<Given> given; };
Ledger& ledger() { static Ledger* const l = new Ledger; return *l; }

// A buffer while it is made: memory, filled by threads, registered
class Filling {
public:
    Filling(const char* who, size_t need, int threads, bool parts, const std::vector<int>& nodes)
        : who_(who), size_((need + kGrain - 1) / kGrain * kGrain), left_(size_), parts_(parts && same_address_on_card()) {
        // The pages are touched at once. Where they do not fit the system would end some process; stop with a reason instead
        const size_t free = fc_hostmem::pin_available();
        static const bool pretend = env_int("SPEEDY_FC_TEST_TP_RAM_STOP", 0) != 0;  // a test of the other layout's start
        if (!fc_hostmem::pin_fits(free, size_, left_.others()) || (pretend && fc_load_oom_fallback_armed())) too_little(free);
        memory_ = (char*)fc_os::mem_aligned(kGrain, size_);
        CHECK(memory_, "%s: out of host memory (%.1f GB)", who_, size_ / 1e9);
        // (4 KB pages: finding large ones on a host full of page cache slowed the filling to 1 GB/s and less)
        numa_place(memory_, size_, nodes);
        const size_t grains = size_ / kGrain, n = std::clamp<size_t>((size_t)std::max(threads, 1), 1, std::max<size_t>(grains, 1));
        for (size_t t = 0; t < n; t++) {
            const size_t from = grains * t / n * kGrain, to = grains * (t + 1) / n * kGrain;
            shares_.push_back({memory_ + from, to - from});
        }
    }

    // fill(from, to, share) writes the buffer's bytes [from, to), at most `block` at a time, and returns when they are there
    char* run(size_t block, size_t lead, const std::function<void(size_t, size_t, size_t)>& fill) {
        std::vector<cudaError_t> result(shares_.size(), cudaSuccess);
        std::vector<std::thread> crew;
        for (size_t t = 0; t < shares_.size(); t++)
            crew.emplace_back([&, t] {
                const size_t from = shares_[t].at - memory_, end = from + shares_[t].size;
                for (size_t b = from; b < end; b += block) {
                    const size_t e = std::min(end, b + block);
                    fill(b, e, t);
                    left_.touched(e - b);
                }
                if (parts_) result[t] = register_patiently(shares_[t].at, shares_[t].size, who_);
            });
        for (std::thread& t : crew) t.join();
        if (!parts_) {
            shares_ = {{memory_, size_}};
            result[0] = register_patiently(memory_, size_, who_);
        }
        for (const cudaError_t e : result) must_register(e, who_);
        Ledger& l = ledger();
        std::lock_guard<std::mutex> hold(l.mu);
        l.given.push_back({memory_ + lead, memory_, size_, std::move(shares_)});
        return memory_ + lead;
    }
    char* memory() const { return memory_; }
    size_t shares() const { return shares_.size(); }

private:
    [[noreturn]] void too_little(size_t free) {
        fprintf(stderr, "fastcore: not enough host RAM: %.1f GB of pinned host memory needed now (+ %.1f GB still to come from other load "
                        "threads), %.1f GB available. Free host RAM, add RAM, or use more cards (they keep more experts in VRAM). "
                        "Largest processes: %s\n", size_ / 1e9, left_.others() / 1e9, free / 1e9, fc_hostmem::top_rss(4).c_str());
        fflush(stderr);
        if (!tl_load_throws) fc_load_oom_fallback();  // another layout of the cards, where one is prepared (does not return then)
        fc_load_oom_exit("not enough host RAM at load");
    }

    const char* who_;
    size_t size_;
    fc_hostmem::PinCharge left_;  // what other buffers being made must leave for this one
    bool parts_;
    char* memory_ = nullptr;
    std::vector<Span> shares_;
};

// [at, at + n) of an open file; what lies behind its `want` bytes may be missing and reads as zeros
void read_whole(int fd, const std::string& path, char* to, size_t at, size_t n, size_t want) {
    for (size_t done = 0; done < n;) {
        const int64_t got = fc_os::file_read_at(fd, to + done, n - done, (int64_t)(at + done));
        if (got < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        CHECK(got >= 0, "pin_host_file: read of %s at %zu failed: %s", path.c_str(), at + done, strerror(errno));
        if (got == 0) {
            CHECK(done >= want, "pin_host_file: %s ended at %zu, expected %zu bytes", path.c_str(), at + done, at + want);
            memset(to + done, 0, n - done);
            return;
        }
        done += (size_t)got;
    }
}

}  // namespace

char* pin_host(const void* src, size_t n, int threads, bool parts, const std::vector<int>& nodes) {
    Filling f("pin_host", n, threads, parts, nodes);
    const size_t given = src ? n : 0;
    return f.run(64 * kMB, 0, [&](size_t b, size_t e, size_t) {
        const size_t mid = std::clamp(given, b, e);
        if (mid > b) memcpy(f.memory() + b, (const char*)src + b, mid - b);
        if (e > mid) memset(f.memory() + mid, 0, e - mid);
    });
}

char* pin_host_file(const std::string& path, size_t at, size_t n, const void* src, int threads, const std::vector<int>& nodes) {
    const size_t lead = at % kSector, start = at - lead, want = lead + n;  // the buffer begins at a sector of the file
    const char* const mapped = (const char*)src - lead;
    Filling f("pin_host_file", want, threads, true, nodes);
    const int fd = fc_os::file_open(path, fc_os::kRead | fc_os::kUnbuffered);
    CHECK(fd >= 0, "pin_host_file: cannot open %s", path.c_str());
    struct Share { size_t copied = 0; std::vector<unsigned char> pages; };
    const size_t block = 8 * kMB;
    std::vector<Share> shares(f.shares());
    for (Share& s : shares) s.pages.resize(block / fc_os::mem_page() + 1);
    char* const buffer = f.run(block, lead, [&](size_t b, size_t e, size_t t) {
        char* const to = f.memory();
        const size_t end = std::clamp(want, b, e);
        if (end > b && fc_os::map_in_memory(mapped + b, end - b, shares[t].pages)) {
            memcpy(to + b, mapped + b, end - b);
            shares[t].copied += end - b;
        } else if (end > b) {
            read_whole(fd, path, to + b, start + b, (end - b + kSector - 1) / kSector * kSector, end - b);
        }
        if (e > end) memset(to + end, 0, e - end);
    });
    fc_os::file_forget(fd, (int64_t)start, (int64_t)want);
    fc_os::file_close(fd);
    size_t copied = 0;
    for (const Share& s : shares) copied += s.copied;
    fprintf(stderr, "[fastcore] pinned %.1f GB of %s: %.1f GB from the page cache, the rest read directly\n", n / 1e9, path.c_str(), copied / 1e9);
    return buffer;
}

bool unpin_host(const void* buffer, const std::atomic<bool>* stop, size_t* bytes, double* slowest_ms, int* failed) {
    Given g;
    {
        Ledger& l = ledger();
        std::lock_guard<std::mutex> hold(l.mu);
        const auto it = std::find_if(l.given.begin(), l.given.end(), [&](const Given& x) { return x.buffer == buffer; });
        if (it == l.given.end()) return false;
        g = std::move(*it);
        l.given.erase(it);
    }
    // Each call into the driver waits for a moment in which no step is being launched (a step that comes meanwhile waits for
    // that one call). The pages go back in small pieces: one free of everything would hold the process's memory map for
    // seconds, and every page fault of the engine waits for that
    double slowest = 0;
    int kept = 0;
    for (const Span& s : g.registered) {
        bool released;
        {
            fc_drv::Reg turn(stop, 20, 2000);
            if (!turn.ok()) return false;  // the process ends: its memory goes with it
            const Clock::time_point begin = Clock::now();
            released = cudaHostUnregister(s.at) == cudaSuccess;
            cudaGetLastError();
            slowest = std::max(slowest, seconds_since(begin) * 1e3);
        }
        if (!released) kept++;
        for (size_t done = 0; released && done < s.size; done += 256 * kMB) {
            fc_os::mem_drop(s.at + done, std::min(256 * kMB, s.size - done));
            std::this_thread::yield();
        }
    }
    if (slowest_ms) *slowest_ms = slowest;
    if (failed) *failed = kept;
    if (kept) return false;
    fc_os::mem_free(g.memory);
    if (bytes) *bytes = g.size;
    return true;
}

}  // namespace speedy::fastcore
