#pragma once
// Start-up diagnostics when CUDA cannot be used (issue #3 D5): after a crash the previous process can keep the GPUs
// while its core is written or while it is stuck in the driver, and a restart then failed with a bare
// "pin_host: cudaHostRegister: initialization error". These helpers name the processes on the GPUs and the likely
// causes. Also the fatal-signal handler (issue #3 5.2.4): a native backtrace of the faulting thread on SIGSEGV /
// SIGBUS / SIGFPE / SIGILL / SIGABRT, then the previous handler runs (Python's faulthandler: every Python stack).
#include "speedy/fastcore/env.h"
#include "speedy/fastcore/os.hpp"
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>

namespace fc_diag {

// "pid name MiB; ..." of the compute processes on the GPUs (nvidia-smi, at most 10 s), "" when none or not available
inline std::string gpu_holders() {
    static const char* const argv[] = {"nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                       "--format=csv,noheader", nullptr};
    std::string out;
    const std::string raw = fc_os::output_of(argv, 10.0);
    size_t a = 0;
    while (a < raw.size()) {
        size_t b = raw.find('\n', a);
        if (b == std::string::npos) b = raw.size();
        std::string s = raw.substr(a, b - a);
        a = b + 1;
        while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (s.empty()) continue;
        if (!out.empty()) out += "; ";
        out += s;
    }
    return out;
}

// the message for a CUDA error at start-up that is not a plain out-of-memory
inline void explain_start_failure(const char* where, cudaError_t e) {
    const std::string h = gpu_holders();
    fprintf(stderr,
            "fastcore: %s: %s (%s). CUDA cannot be used on these GPUs. Likely causes: a previous engine process still holds "
            "them (it may be writing a core dump or be stuck in the driver after a crash)%s%s; or the driver is in an "
            "error state (check `dmesg | grep -iE 'xid|nvrm'`). Wait for that process to end (or stop it); if the GPUs "
            "stay busy or nvidia-smi hangs, a reboot is needed.\n",
            where, cudaGetErrorName(e), cudaGetErrorString(e), h.empty() ? "" : "; processes on the GPUs now: ",
            h.c_str());
    fflush(stderr);
}

// ---- fatal signals
inline std::atomic<const char*>& job_tag() {  // the engine job in progress (FE::run), for the report
    static std::atomic<const char*> t{nullptr};
    return t;
}
// once per process; SPEEDY_FC_FATAL_BT=0: off
inline void install_fatal_handler() {
    static bool done = false;
    if (done || !env_int("SPEEDY_FC_FATAL_BT", 1)) return;
    done = true;
    fc_os::report_crashes(&job_tag());
}

}  // namespace fc_diag
