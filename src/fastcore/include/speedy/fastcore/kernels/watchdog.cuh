#pragma once
// Collective watchdog: every device-side wait on a peer GPU (or on another kernel / stream) is
// bounded. A wait counts its polls; every kWdMask + 1 polls it reads %globaltimer (the first check
// starts the clock). Past the budget (FC_COLL_TIMEOUT_MS, default 20 s; 0 = off) the waiting thread
// writes a record (site, rank, peer, expected / seen value) to host-mapped memory, raises the shared
// abort word and traps. Every other wait checks the abort word at its next check and traps too, so
// one stuck GPU stops the whole process within milliseconds. The host's CUDA_CHECK (common.h,
// fc_fatal_cuda) turns the trap into "collective timeout: GPUx ... GPUy not responding" and exits.
// The fast path is an increment and a masked compare per poll (the polls wait on memory anyway);
// the budget lives in device memory, so it works the same inside captured CUDA graphs.
#include "speedy/fastcore/common.h"

enum WdSite : unsigned {
    kWdNone = 0,
    kWdArExchange,      // allreduce_kernel (<= 32 rows, LL off): exchange() flags
    kWdArRowsExchange,  // allreduce_rows_kernel / allreduce_rs_rows_kernel (prefill SM path)
    kWdAllgather,       // allgather_kernel (top-k / spec pairs): exchange() flags
    kWdLL,              // allreduce_ll_kernel (8-byte LL words)
    kWdLL16,            // allreduce_ll16_kernel: peer partials
    kWdLL16Sum,         // allreduce_ll16_kernel MODE 2: the owner's sum
    kWdLLC,             // allreduce_llc_kernel (lossless packed)
    kWdLLQ,             // allreduce_llq_kernel (FC_AR_Q)
    kWdArFused,         // GEMV-fused LL16 all-reduce (arf::ll16_chunk)
    kWdCeFlags,         // copy-engine AR: ce_wait_kernel
    kWdEarlyGemv,       // gemv_w4h_early: the all-reduce's ready tag (same GPU, other stream)
    kWdKvDecode,        // kv position split: decode softmax-stat exchange flag
    kWdKvPrefill,       // kv position split: prefill softmax-stat exchange flag
    kWdPkp,             // attn_pkp_kernel work-queue dependency (same GPU)
    kWdQsaX,            // Flash-Next QSA exchanges (q / partials / indexer keys) and the n-gram stage handoff
    kWdRowAg,           // Flash-Next prefill row all-gather (HC-SP) flags / acks
    kWdCpX,             // D3 C worker: the peer C worker's per-layer push flag (k_cp_wait)
    kWdHostExperts,     // the processor's part of a step's experts (k_host_join)
    kWdSites
};

struct WdRec {             // one per rank, written by the first thread of that GPU that trips
    unsigned kind;           // 0 none, 1 timeout, 2 stopped by another GPU's abort
    unsigned site;           // WdSite
    int peer;                // GPU rank waited for (-1: unknown / same GPU)
    unsigned want, seen;     // expected and last seen flag / tag
    unsigned waited;         // ticks (2^20 ns) since the wait's first check
    unsigned block, thread;  // blockIdx.x, threadIdx.x
};
struct WdHost {            // host-mapped, shared by all GPUs
    volatile unsigned abort; // 0, else 1 + rank of the GPU that timed out (0xFF: host error)
    // host threads inside a slow driver call (WdSlow: host-memory registration, VRAM moves, graph instantiation): it
    // can hold the driver lock, so a peer's host thread waits to launch its part. While non-zero a waiting GPU restarts
    // its clock instead of trapping: a slow peer, not a dead one (the host's run() monitor still ends a real hang)
    volatile unsigned slow;
    unsigned pad[6];
    WdRec rec[8];
};
struct WdDev {             // per device and translation unit (__device__ fc_wd_dev)
    WdHost* wd;            // device pointer of the host record (null: not initialized)
    unsigned budget;         // ticks; 0 = default, 0xFFFFFFFF = off
    int rank;
    unsigned claim;          // first tripping thread of this GPU writes the record
};
constexpr unsigned kWdMask = 0x3FFF;                 // check every 16K polls (>= 5 ms of polling)
constexpr unsigned kWdTickMask = (1u << 18) - 1u;  // 18-bit ticks: budgets up to 2^17 ticks (137 s)
constexpr unsigned kWdDefaultTicks = (unsigned)(20000000000ull >> 20);  // 20 s (kernels run without fc_wd_init)

// host (watchdog.cu)
void fc_wd_register(void (*set)(const WdDev&));  // each TU with device waits registers its symbol
void fc_wd_init(int rank, int device);              // current device: install the record, budget, rank
void fc_wd_cp_alias(int device);                    // a D3 C worker on this card: report its waits as rank 2 + the card's rank
int fc_wd_budget_ms();                              // 0 = off
bool fc_fault_skip(int rank, const char* kind);      // fault injection (FC_FAULT_SKIP_AR_RANK), off by default
[[noreturn]] void fc_wd_host_timeout(const char* what);  // a host-side wait ran past the budget
void fc_wd_slow(int delta);                          // WdHost::slow += delta (no-op before fc_wd_init)
struct WdSlow {                                    // scope of a slow driver call (see WdHost::slow)
    WdSlow() { fc_wd_slow(1); }
    ~WdSlow() { fc_wd_slow(-1); }
    WdSlow(const WdSlow&) = delete;
    WdSlow& operator=(const WdSlow&) = delete;
};
// breadcrumbs for hang reports (remote diagnosis): per worker id (the fc_wd_init rank), what its host thread launched
// last (op, two numbers, a launch count) and its streams; printed with the watchdog's timeout report: the host side
// and each stream's state (idle / busy / error) next to the device-side waits
void fc_wd_crumb(int id, int device, const char* what, long long a, long long b);
void fc_wd_stream(int id, int device, void* stream);  // (cudaStream_t)
void fc_wd_unstream(int id, void* stream);            // forget a stream registered by fc_wd_stream
void fc_wd_streams_dump();  // breadcrumbs + cudaStreamQuery of every registered stream, while running
constexpr int kWdCrumbCp = 8;  // breadcrumb slots 8 + card index: D3 C workers (the TP ranks / stages use 0..7)

#ifdef __CUDACC__
namespace {
__device__ WdDev fc_wd_dev;
inline void fc_wd_set_symbol(const WdDev& d) { CUDA_CHECK(cudaMemcpyToSymbol(fc_wd_dev, &d, sizeof d)); }
struct WdRegister {
    WdRegister() { fc_wd_register(fc_wd_set_symbol); }
};
WdRegister fc_wd_register_;

// noinline: inlined at every poll site its loops and stores bloated the LL kernels 1.7x and cost
// 1.5-2.5 us per collective at m >= 3 (ar_bench); the call sits only on the timeout branch
__device__ __noinline__ void fc_wd_trip(bool aborted, unsigned site, int peer, unsigned want, unsigned seen,
                                        unsigned waited) {
    WdHost* h = fc_wd_dev.wd;
    if (!h) return;
    // a D3 C worker's wait (k_cp_wait) is recorded as rank 2 + the card's TP rank, not over the TP rank's record
    const unsigned rk = site == kWdCpX ? 2u + ((unsigned)fc_wd_dev.rank & 1u) : (unsigned)fc_wd_dev.rank & 7u;
    volatile WdRec* r = &h->rec[rk];
    if (atomicCAS(&fc_wd_dev.claim, 0u, 1u) != 0u) {
        // another thread of this GPU writes the record: trapping now would kill its kernel first
        for (int i = 0; i < 100000 && r->kind == 0u; i++) __nanosleep(100);
        return;
    }
    r->site = site;
    r->peer = peer;
    r->want = want;
    r->seen = seen;
    r->waited = waited;
    r->block = blockIdx.x;
    r->thread = threadIdx.x;
    __threadfence_system();
    r->kind = aborted ? 2u : 1u;
    if (!aborted) h->abort = 1u + rk;
    __threadfence_system();
    // the trap discards stores still in flight: read back until they reached host memory (a read
    // over PCIe does not pass earlier posted writes)
    for (int i = 0; i < 100000 && (r->kind == 0u || h->abort == 0u); i++) __nanosleep(100);
}

// One register of state per wait: bits 0..13 count polls, bits 14..31 hold the tick (2^20 ns) of the
// wait's first check (0: not started). Called when the poll count wraps (the carry is undone here).
// inline (a noinline check put an ABI call in every poll loop: 40-register cap + stack, +2 us per collective)
__device__ __forceinline__ unsigned fc_wd_check(unsigned ws, unsigned site, int peer, unsigned want, unsigned seen) {
    ws -= kWdMask + 1u;
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    const unsigned now = (unsigned)(ns >> 20) & kWdTickMask;
    const unsigned t0 = ws >> 14;
    const unsigned budget = *reinterpret_cast<volatile unsigned*>(&fc_wd_dev.budget);
    if (t0 == 0u) return ws | ((now ? now : 1u) << 14);  // first check: the clock starts
    const unsigned waited = (now - t0) & kWdTickMask;
    WdHost* h = *reinterpret_cast<WdHost* volatile*>(&fc_wd_dev.wd);
    const bool ab = h && h->abort != 0u;
    if (!ab && h && h->slow != 0u && waited > (budget ? budget : kWdDefaultTicks) / 4u)
        return (ws & kWdMask) | ((now ? now : 1u) << 14);  // a host thread is in a slow driver call: the clock restarts
    if (ab || (budget != 0xFFFFFFFFu && waited > (budget ? budget : kWdDefaultTicks))) {
        fc_wd_trip(ab, site, peer, want, seen, waited);
        __trap();
    }
    return ws;
}
}  // namespace

// In a wait loop body: `unsigned ws = 0;` before the loop, FC_WD_POLL(ws, ...) per poll.
// `seen` is evaluated only at a check.
#define FC_WD_POLL(ws, site, peer, want, seen)                                              \
    do {                                                                                    \
        if (((++(ws)) & kWdMask) == 0u) (ws) = fc_wd_check((ws), (site), (peer), (want), (seen)); \
    } while (0)
#endif
