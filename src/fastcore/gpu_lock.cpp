// The cards' locks at an engine's start (include/speedy/fastcore/gpu_lock.h says the rule).
#include "speedy/fastcore/gpu_lock.h"

#include <chrono>
#include <thread>

#include "speedy/fastcore/gpu_guard.h"

namespace fc_gpu_guard {

constexpr size_t kRoom = (size_t)2 << 30;  // less free memory than any engine needs
constexpr int kStopWait = 20;              // seconds: a stopped server may write its conversations to the disk first (15 s at most)
constexpr int kEndWait = 60;               // seconds for a process that is ending (a core dump, a stuck driver), as acquire()

static bool has_room(int dev) {
    size_t f = 0, t = 0;
    bool ok = false;
    // (a thread of its own: the calling thread's current card stays what it is. No context fits: no room)
    std::thread([&] { ok = cudaSetDevice(dev) == cudaSuccess && cudaMemGetInfo(&f, &t) == cudaSuccess; if (!ok) (void)cudaGetLastError(); }).join();
    return ok && f >= kRoom;
}
static std::string lock_file(const std::string& uuid) {  // (as in acquire())
    const std::string home = fc_os::cache_home();
    return (home.empty() ? "/tmp" : home) + "/.cache/fastcore/locks/gpu-" + uuid + ".lock";
}
// beside the lock, the number of the process if it is a unit that shares
static bool holder_shares(const std::string& lock, const std::string& pid) {
    const int fd = fc_os::file_open(lock + ".unit", fc_os::kRead);
    if (fd < 0) return false;
    const std::string p = holder_pid(fd);
    fc_os::file_close(fd);
    return !p.empty() && p == pid;
}

// acquire() for the cards nobody shares
std::string take(const std::vector<int>& devs, bool shares) {
    if (env_int("FC_ALLOW_SHARED_GPU", 0)) return "";
    const std::string me = std::to_string(fc_os::process_number());
    const int most = std::max(0, env_int("FC_GPU_LOCK_WAIT_S", kEndWait));
    std::string busy;
    for (int tries = 0; tries < 2; tries++) {
        std::vector<int> mine;
        bool met = false;
        // for all cards together: their holder is stopped once. By the clock: a full card can take seconds to say what is free
        std::chrono::steady_clock::time_point since;
        auto waited = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count(); };
        for (int d : devs) {
            mine.push_back(d);
            const std::string id = uuid_of(d), path = lock_file(id);
            const int fd = id.empty() ? -1 : fc_os::file_open(path, fc_os::kRead | fc_os::kWrite);
            if (fd < 0) continue;  // (never locked, or no place for it: acquire() goes on)
            auto is_free = [&] { const bool f = fc_os::file_lock(fd, false); if (f) fc_os::file_unlock(fd); return f; };
            const std::string pid = holder_pid(fd);
            bool room = false;
            if (!is_free() && pid != me && (shares || holder_shares(path, pid))) {
                if (!met) since = std::chrono::steady_clock::now();
                met = true;
                bool open = false;
                for (bool told = false;;) {
                    const bool ends = dying_holder(fd) == 1;
                    room = !ends && has_room(d);
                    if (room || waited() >= std::min(most, ends ? kEndWait : kStopWait)) break;
                    if (!told) fprintf(stderr, "fastcore: GPU %d is full and used by pid %s; waiting in case it is being stopped\n", d, pid.c_str());
                    told = true;
                    fc_os::nap_ms(1000);
                    if ((open = is_free())) break;
                }
                if (!open && !room) room = has_room(d);
                if (!open && room) {  // as before there was a lock: whether it fits is seen at the start itself
                    fprintf(stderr, "fastcore: GPU %d is also used by fastcore pid %s: if there is not enough memory for both, stop it first\n", d, pid.c_str());
                    mine.pop_back();
                }
            }
            fc_os::file_close(fd);
        }
        busy = acquire(mine);
        if (busy.empty()) {
            if (shares)
                for (int d : mine) {
                    const int fd = fc_os::file_open(lock_file(uuid_of(d)) + ".unit", fc_os::kWrite | fc_os::kCreate | fc_os::kEmpty);
                    if (fd < 0) continue;
                    (void)fc_os::file_append(fd, (me + "\n").data(), me.size() + 1);
                    fc_os::file_close(fd);
                }
            return "";
        }
        if (met) break;  // else: another start took a card between the look and the lock
    }
    return busy;
}

}  // namespace fc_gpu_guard
