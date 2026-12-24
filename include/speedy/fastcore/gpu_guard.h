#pragma once
// One fastcore process per GPU (both engines, every tool that creates an engine): at fc_create the process takes an
// advisory lock per physical GPU, ~/.cache/fastcore/locks/gpu-<uuid>.lock, held until it exits (the kernel drops it
// then, also after a crash or SIGKILL). A second engine on a card that one already uses fails at once with the
// holder's pid and command line, instead of both running out of GPU / host memory later (10-27 evening: a steering
// tool's engine next to the llama-swap server, 15+ aborts of both and the global OOM killer).
// FC_ALLOW_SHARED_GPU=1 skips the check (experts: e.g. a small test engine next to a server on purpose).
// The bench lock (.gpu.lock) is a separate, coarse lock of the test scripts; this one is taken only by the engine
// process itself, so a script that holds .gpu.lock and starts a server is unaffected.
#include "speedy/fastcore/env.h"
#include "speedy/fastcore/os.hpp"
#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <algorithm>
#include <vector>

namespace fc_gpu_guard {

inline std::string uuid_of(int dev) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        cudaGetLastError();
        return "";
    }
    char b[64];
    const unsigned char* u = (const unsigned char*)p.uuid.bytes;
    snprintf(b, sizeof b, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1], u[2], u[3],
             u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    return b;
}

inline std::string self_cmdline() {
    std::string s = fc_os::command_line().substr(0, 400);
    std::replace(s.begin(), s.end(), '\0', ' ');
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}

// the processes that held this process's GPU locks before it (the previous fastcore server on these cards): pid and
// whether it was visible here at the time (another PID namespace, e.g. a container: not). The start-up waits keep
// waiting while such a holder is still tearing down (gpu_others.h big_holder, review R6-L5)
struct PrevHolder {
    unsigned pid = 0;
    bool visible = false;
};
inline std::vector<PrevHolder>& prev_holders() {
    static std::vector<PrevHolder> v;
    return v;
}
// this process's PID namespace ("pid:[inode]"; empty: unknown)
inline std::string self_pidns() {
    return fc_os::process_space();
}
// the PID namespace the lock holder recorded (second line "pidns pid:[inode]"; empty: an older lock file)
inline std::string holder_ns(int fd) {
    char buf[256] = {0};
    const int64_t n = fc_os::file_read_at(fd, buf, sizeof buf - 1, 0);
    const std::string s = n > 0 ? std::string(buf, n) : "";
    const size_t a = s.find("\npidns ");
    if (a == std::string::npos) return "";
    const size_t b = s.find('\n', a + 7);
    return s.substr(a + 7, b == std::string::npos ? std::string::npos : b - (a + 7));
}
inline std::string holder_pid(int fd) {
    char buf[64] = {0};
    const int64_t n = fc_os::file_read_at(fd, buf, sizeof buf - 1, 0);
    std::string s = n > 0 ? std::string(buf, n) : "";
    const size_t nl = s.find('\n');
    return nl == std::string::npos ? s : s.substr(0, nl);
}
// the lock holder is exiting: 1; 2 = not visible here: gone (the lock is about to be released), or a live holder in another
// PID namespace (a lock directory shared between containers / host), so only a short wait; 0 = alive
inline int dying_holder(int fd) {
    const std::string pid = holder_pid(fd);
    if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos) return 0;
    const fc_os::Other o = fc_os::process_state((unsigned)std::strtoul(pid.c_str(), nullptr, 10));
    return o == fc_os::Other::Runs ? 0 : o == fc_os::Other::Ends ? 1 : 2;
}

// Locks every CUDA device in `devs` (ordinals within CUDA_VISIBLE_DEVICES); "" when the process may use them, else the
// error message (nothing stays locked then). Locks this process already holds are kept (a second engine in-process).
inline std::string acquire(const std::vector<int>& devs) {
    if (env_int("FC_ALLOW_SHARED_GPU", 0)) return "";
    const std::string home = fc_os::cache_home(), dir = (home.empty() ? "/tmp" : home) + "/.cache/fastcore/locks";
    fc_os::dir_make(dir);
    static std::vector<std::pair<std::string, int>> held;  // uuid -> fd, for the process lifetime
    std::vector<int> mine;
    for (int d : devs) {
        const std::string id = uuid_of(d);
        if (id.empty()) continue;  // the engine reports a bad device itself
        bool have = false;
        for (auto& h : held) have |= h.first == id;
        if (have) continue;
        const std::string path = dir + "/gpu-" + id + ".lock";
        const int fd = fc_os::file_open(path, fc_os::kRead | fc_os::kWrite | fc_os::kCreate);
        if (fd < 0) continue;  // no lock directory: no guard (never stop a start for it)
        {  // (who held it before: recorded for the start-up waits)
            const std::string hp = holder_pid(fd);
            if (!hp.empty() && hp.find_first_not_of("0123456789") == std::string::npos && hp.size() < 10 &&
                (unsigned)std::stoul(hp) != fc_os::process_number()) {
                PrevHolder h;
                h.pid = (unsigned)std::stoul(hp);
                // (a holder that recorded our own PID namespace and has no /proc entry has exited: "visible", i.e. we
                // can tell; only one in another namespace is hidden, review R7-L9)
                const std::string ns = holder_ns(fd), me = self_pidns();
                h.visible = fc_os::process_state(h.pid) != fc_os::Other::Unseen || (!ns.empty() && ns == me);
                prev_holders().push_back(h);
            }
        }
        int dying = 0;
        if (!fc_os::file_lock(fd, false) && (dying = dying_holder(fd)) != 0) {
            // the previous engine is still ending (a core dump being written, stuck in the driver after a crash): wait
            // for it up to FC_GPU_LOCK_WAIT_S (60) seconds instead of failing at once (issue #3). The 1.3.3 name
            // SPEEDY_FC_PIN_WAIT_S is read when the new one is not set. A holder this process cannot see (another PID
            // namespace: a container restarted while the old one still writes its core dump) gets the same wait
            // (review comm F4: 5 s made the restart fail where 1.3.3 waited)
            const int w = std::max(0, env_set("FC_GPU_LOCK_WAIT_S") ? env_int("FC_GPU_LOCK_WAIT_S", 60)
                                                                    : env_int("SPEEDY_FC_PIN_WAIT_S", 60));
            const int wait_s = w;
            if (wait_s > 0)
                fprintf(stderr, "fastcore: GPU %d: the previous fastcore process (%s) %s; waiting up to %d s for it to release "
                        "the GPU\n", d, holder_pid(fd).c_str(), dying == 2 ? "is not visible from here (gone, or in another "
                        "PID namespace)" : "is still exiting (core dump or a stuck driver call?)", wait_s);
            for (int i = 0; i < wait_s && !fc_os::file_lock(fd, false); i++) {
                if (i > 0 && i % 10 == 0) fprintf(stderr, "fastcore: GPU %d: still waiting for the previous process (%d of %d s)\n", d, i, wait_s);
                fc_os::nap_ms(1000);
            }
        }
        if (!fc_os::file_lock(fd, false)) {
            char buf[512] = {0};
            const int64_t n = fc_os::file_read_at(fd, buf, sizeof buf - 1, 0);
            fc_os::file_close(fd);
            std::string who = n > 0 ? std::string(buf, n) : "pid ?";
            const size_t nl = who.find('\n');
            std::string pid = nl == std::string::npos ? who : who.substr(0, nl);
            std::string cmd = nl == std::string::npos ? "" : who.substr(nl + 1);
            if (cmd.compare(0, 6, "pidns ") == 0) {  // (the namespace line)
                const size_t n2 = cmd.find('\n');
                cmd = n2 == std::string::npos ? "" : cmd.substr(n2 + 1);
            }
            while (!cmd.empty() && (cmd.back() == '\n' || cmd.back() == ' ')) cmd.pop_back();
            for (int fd2 : mine) {  // give back what this call took
                for (size_t i = 0; i < held.size(); i++)
                    if (held[i].second == fd2) { fc_os::file_close(fd2); held.erase(held.begin() + i); break; }
            }
            return "GPU " + std::to_string(d) + " (" + id + ") is used by fastcore pid " + pid + " (" + cmd +
                   "); stop it first or pick other GPUs (FC_DEVICES / CUDA_VISIBLE_DEVICES); FC_ALLOW_SHARED_GPU=1 "
                   "skips this check";
        }
        const std::string me = std::to_string(fc_os::process_number()) + "\npidns " + self_pidns() + "\n" + self_cmdline() + "\n";
        if (fc_os::file_resize(fd, 0)) (void)fc_os::file_write_at(fd, me.data(), me.size(), 0);
        held.push_back({id, fd});
        mine.push_back(fd);
    }
    return "";
}

}  // namespace fc_gpu_guard
