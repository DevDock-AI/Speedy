#pragma once
#include "speedy/fastcore/common.h"

// Cross-GPU reduction without P2P: every GPU writes its partial into pinned, host-mapped
// memory and raises a per-GPU flag; peers poll the flag over PCIe and read the data.
// Everything happens inside kernels (no host involvement), so it can live in CUDA graphs.
//
// The sequence counter lives in device memory and is advanced by the last block of every
// collective, so replays of a captured graph stay in lock-step across GPUs.
constexpr int kCommSlots = 4;
constexpr int kAgWords = 8192;  // P2P small all-gather: values per sender and slot (allgather_small n <= 8192)
constexpr int kCommBlocks = 8;  // more blocks polling host memory saturates PCIe reads

struct Comm {
    float* data = nullptr;      // host-mapped [ngpu][slots][max_elems]
    unsigned* flags = nullptr;  // host-mapped [ngpu][slots], one flag per GPU per slot
    int ngpu = 1;
    int max_elems = 0;
    // LL ("low latency") buffers for decode-sized all-reduces: every 8-byte word carries three
    // bf16 values plus a 16-bit tag of the collective, so a reader knows the data is there
    // without separate flags, fences or atomics. [ngpu][4 slots][kMaxBatchRows][hidden / 3]
    uint2* ll = nullptr;
    int ll_hidden = 0;
    // P2P (GPU peer access, e.g. a P2P-enabled driver): the LL16 words go straight into every peer's
    // receive buffer in its own memory, [4 slots][ngpu senders][kMaxBatchRows][hidden / 7] uint4,
    // and each GPU polls its local buffer; nullptr / p2p = false: the host-memory path above
    bool p2p = false;
    // P2P LL16 receive words are cleared after they are read, host words periodically (comm_bind_ll_scrub); FC_LL_NOCLEAR=1:
    // both off, for the alias test
    bool clear = true;
    // LL16 value mapping of the rounded-sum protocols: value e of word w is w + hw e (coalesced loads/stores)
    // instead of 7 w + e; changes the order of the norm's sum of squares (same for every m)
    bool coal = true;
    uint4* pll[4] = {nullptr, nullptr, nullptr, nullptr};
    // P2P small all-gather (allgather_small, FC_AG_LL): 8-byte words (value bits, 32-bit call tag) pushed into every
    // peer's [2 slots][ngpu senders][kAgWords] receive words, polled locally (no fence / flag round trip)
    // Invariant: the tag is the call's ctr.seq and the words are never cleared, so ctr.seq of the CommCounters used with
    // this Comm must never go back (a new CommCounters on an existing Comm needs pag zeroed first).
    uint2* pag[4] = {nullptr, nullptr, nullptr, nullptr};
    // prefill reduce-scatter over P2P: rows sent to their owner [ngpu senders][rs_own][h] bf16 and
    // the owners' sums [rs_rows][h] bf16, both in the receiving GPU's memory
    uint2* prs1[4] = {nullptr, nullptr, nullptr, nullptr};
    uint2* prs2[4] = {nullptr, nullptr, nullptr, nullptr};
    int rs_rows = 0, rs_own = 0;
    // barrier flags for collectives whose data go over P2P: [ngpu senders][kCommSlots] in each
    // receiving GPU's memory, written over the same P2P path as the data (ordered with it)
    unsigned* pflags[4] = {nullptr, nullptr, nullptr, nullptr};
    // owner-finished prefill all-reduce (OwnFin): every GPU's receive rows of the normed outputs,
    // [rs_rows][h] bf16, [rs_rows][h] int8 (W4A8 input layout) and [rs_rows][rec] scale records
    uint2* pxn[4] = {nullptr, nullptr, nullptr, nullptr};
    int8_t* pxq[4] = {nullptr, nullptr, nullptr, nullptr};
    float* pxsc[4] = {nullptr, nullptr, nullptr, nullptr};
    int pxsc_row = 0;  // floats per row of pxsc (the G = 32 record size, the largest)
    // copy-engine prefill all-reduce (CeAr): flags written by the peers' copy streams,
    // [2 kinds: RS, AG][ngpu senders][kCeSlots] in each receiving GPU's memory, and the local bf16
    // staging rows [rs_rows][h] of the packed partials
    unsigned* cfl[4] = {nullptr, nullptr, nullptr, nullptr};
    int dev[4] = {0, 0, 0, 0};  // CUDA device of each rank
    uint2* pstage[4] = {nullptr, nullptr, nullptr, nullptr};
    // prefill transfer path (comm_select_path: startup probe, SPEEDY_FC_COMM / FC_COMM): kXferP2P SM loads / stores between the peers
    // memory, kXferCE copy-engine peer copies, kXferHost copies staged through pinned host memory (D2H, flag, H2D)
    int xfer = 0;
    // P2P prefill collectives (xfer == kXferP2P), per directed pair: bit 4 i + j set = rank i READS rank j's rows from
    // j's memory (SM loads, "pull"), else j stores them into i's memory ("push"). Pull keeps the sender's memory system
    // free (SM stores over PCIe stall every kernel next to them); comm_select_path sets it from the probe.
    unsigned pullm = 0;
    // staged transfers (xfer != kXferP2P): flag words [2 kinds][ngpu senders] of each receiving rank (device memory of the
    // receiver for CE, host-mapped pinned memory for host staging), a device counter per rank, and for host staging
    // each rank's pinned send rows: [rs_rows][h] bf16 partials (hrs) and sums (hag), on the rank's NUMA node
    unsigned* xfl[4] = {nullptr, nullptr, nullptr, nullptr};
    unsigned* xcnt[4] = {nullptr, nullptr, nullptr, nullptr};
    // CE: a device word per rank holding the call's sequence number, copied by the copy engine into the peers' flag
    // words after the rows (same stream: the flag lands after the data it covers)
    unsigned* xsw[4] = {nullptr, nullptr, nullptr, nullptr};
    uint2* hrs[4] = {nullptr, nullptr, nullptr, nullptr};
    uint2* hag[4] = {nullptr, nullptr, nullptr, nullptr};
    // hrs / hag are identity-mapped on every card (cudaHostAlloc mapped + portable: the host pointers are device pointers
    // in every context), so the host-staged HC all-reduce may move its rows by SM loads / stores instead of copies
    // (allreduce_hc_staged, SPEEDY_FC_XZC bit 1). Set only by comm_select_path's staged host branch under _WIN32
    bool hzc = false;
    // test only (SPEEDY_FC_TEST_LINK_GBPS, CE path): slow-link emulation. Every staged peer copy is followed on its stream by
    // a spin until the card's egress "link" (one busy-until time per rank, shared by all its streams and peers) has
    // carried the copy's bytes at lemu ns per byte; the flag copy after it lands then. lreal: ns per byte of the real copy
    // (already elapsed when the spin starts). lemu 0: off.
    unsigned long long* lbusy[4] = {nullptr, nullptr, nullptr, nullptr};
    float lemu = 0.f, lreal = 0.f;
    // decode collectives' path (comm_select_path, FC_DECODE_COMM): kXferP2P = the LL16 / all-gather words are SM stores
    // into the peers' memory (pll / pag); kXferHost = the no-peer host path (the FC_P2P=0 kernels: each rank writes its
    // LL words once into pinned host memory, every peer reads them; all-gather through the host flag protocol) while
    // peer access stays on for prefill. Boards with a severe P2P co-run tax (club-3090 #1926 / #21: SM stores
    // 24-31x) decode faster through host memory. (1.3.5 - 1.3.5.6 ran the P2P kernels over per-receiver host words
    // instead: 3 cards 12.1 vs 8.3 ms per step; removed)
    int dxfer = 0;
    bool dhost = false;      // the host decode path is a candidate (forced, or auto with the calibration): scrub bound
    bool hview = false;      // this Comm is a comm_decode_view (p2p off: the host path's kernels)
    bool p2p_verified = false;  // comm_select_path: peer access on, the data check ran, nothing it found was left in use
    bool dcal_want = false;  // set by the engine before comm_select_path: it times real decode steps on both paths
    bool pp_stages = false;  // log text only (engine, before comm_select_path): SPEEDY_FC_PAR=pp, the stages do not use this path
    bool dcal = false;       // auto with both candidates allocated: the engine's start-up calibration picks (flash_capi)
    bool dcal_fresh = false; // FC_DECODE_COMM=remeasure: the calibration ignores its start-up cache (and rewrites it)
};
// test only: the slow-link emulation spin after `bytes` of peer copies on st (no-op unless SPEEDY_FC_TEST_LINK_GBPS)
void comm_link_emul(const Comm& c, int rank, size_t bytes, cudaStream_t st, int kind = 0);
constexpr int kCeSlots = 16;
constexpr int kXferP2P = 0, kXferCE = 1, kXferHost = 2;
// the Comm the decode collectives use: c itself, or (dxfer == kXferHost with peer access on) a copy with p2p off, so
// the decode all-reduce / all-gather run the no-peer host path (c.ll, c.data / c.flags: allocated in every Comm). Same
// arithmetic as the P2P all-to-all (MODE 1); the P2P reduce-scatter (MODE 2) is bit-identical to it (FC_AR_RSUM)
inline Comm comm_decode_view(const Comm& c) {
    if (c.dxfer != kXferHost || !c.p2p || !c.dhost) return c;
    Comm v = c;
    v.p2p = false;
    v.dxfer = kXferP2P;  // (a view is never viewed again)
    v.hview = true;
    return v;
}
// test only: FC_DECODE_TEST_STORE_US, a spin of that many us after every decode all-reduce that runs as SM stores into
// the peers (emulates the co-run stall of a board with a high P2P tax, so the start-up calibration can be checked)
float comm_test_store_us();
void comm_test_spin(cudaStream_t st);  // the FC_DECODE_TEST_STORE_US spin (no-op without it): callers on the P2P-store path
// pinned host memory on a NUMA node (the reader's), mapped on every card (unified addressing: host pointer = device
// pointer, checked); comm_host_free undoes it
void* comm_host_alloc(size_t bytes, int node);
void comm_host_free(void* p);
// drop the host decode candidate (after the calibration picked P2P for every mode); c.dxfer becomes P2P. Each worker
// unbinds its scrub (comm_unbind_ll_scrub) with its graphs dropped on every rank first
void comm_free_decode_host(Comm& c);

// Owner-finished deferred prefill all-reduce: the owner of a row (reduce-scatter) also adds the
// sum to ITS residual rows, applies the norm and writes the normed row - int8 for the W4A8 GEMM
// (group G > 0) and / or bf16 (wxn) - into the receive rows of every GPU (P2P), so no GPU runs a
// finishing kernel over all m rows. The residual is then valid only on the owner's rows: every
// collective of a chunk's micro-batch must use the same row count (owner ranges). G = 0: bf16 only.
struct OwnFin {
    int G = 0;
    bool wxn = false;
    bool v2 = false;  // gemm_i8v_kernel record layout (FC_PREFILL_INT8_KERNEL >= 2), else x_to_i8_kernel's
};

struct CommCounters {  // per GPU, device memory
    unsigned* seq = nullptr;
    unsigned* done = nullptr;    // [2] block arrival counters
    unsigned* go = nullptr;      // local broadcast: peers' data is ready for collective `go`
    unsigned* bar = nullptr;     // [2] grid barrier (arrive counter, release flag)
    float* ss = nullptr;         // [kCommBlocks][kMaxBatchRows] partial sums of squares
    unsigned* epoch = nullptr;   // LL: bumped once per launch unit (graph / eager forward)
    // early consumer (FC_EARLY_GEMV): when set, the LL16 all-reduce publishes
    // ready[idx] = epoch * 1024 + idx + 1 after all its rows are written ([1024..2047]: arrival counters)
    unsigned* ready = nullptr;
    // no peer access (comm_bind_ll_scrub): the host LL words, which comm_begin_unit clears every kLLScrubUnits units
    uint2* ll_host = nullptr;
    int ll_rank = 0, ll_ngpu = 0, ll_hidden = 0;
    // one card: the norm's warp sums, [4 slots][kMaxBatchRows][24][2] words (value | idx tag, then the
    // epoch), zeroed when the CardCore is created (kAr1WsBytes)
    unsigned long long* ar1 = nullptr;
};

// The host path's LL words have up to 3 readers, so no reader can clear them as the P2P path does. A word left unwritten
// (m dropped) keeps its 16-bit tag, and the tag of a later collective equals it only if the two are >= 64 units apart.
// So every rank clears its own words every 32 units, at a unit start, after a barrier
// (no reader is left on any word). A peer that is ahead sees old words at most 32 units old, or zeros, or the new word.
constexpr unsigned kLLScrubUnits = 32;  // a power of 2, < 64
// Only on the host path (no peer access, or the host decode candidate c.dhost) and with FC_LL_NOCLEAR unset; a no-op
// otherwise. Call once per rank, before the first unit.
void comm_bind_ll_scrub(CommCounters& ctr, const Comm& c, int rank);
// the host decode candidate dropped (P2P everywhere): no scrub from the next unit on. Every rank's cached graphs must be
// dropped before (a graph captured with the scrub barrier would wait for ranks that no longer run it)
inline void comm_unbind_ll_scrub(CommCounters& ctr) { ctr.ll_host = nullptr; }

Comm comm_create(int ngpu, int max_elems, int ll_hidden);
// Enable peer access between all GPUs and allocate the P2P receive buffers (FC_P2P=0 or no peer
// access: stays on the host path). Returns c.p2p.
bool comm_enable_p2p(Comm& c, const int* devices);
void comm_free_p2p(Comm& c, const int* devices);
// Starts a launch unit for the LL protocol: LL collectives inside it are numbered 0, 1, ...
void comm_begin_unit(const CommCounters& ctr, cudaStream_t st);

// (review L1) a stream made in a green context: its SM count, so the grid-barrier all-reduce cap uses the
// partition, not the whole card
void comm_stream_sms(cudaStream_t st, int sms);
void allreduce_add(float* resid, const float* partial, int m, int h, const Comm& c, int rank,
                   const CommCounters& ctr, cudaStream_t st, const bf16* norm_w = nullptr,
                   float eps = 0.f, bf16* xn = nullptr, int ll_idx = -1, bool overlapped = false,
                   __half* xh = nullptr, bool defer = false, int rs_off = 0, bool part_bf16 = false,
                   const OwnFin* of = nullptr);
bool allreduce_ownfin_ok(const Comm& c, int h);
bool allreduce_add_hc(float* R, const float* inj, const float* partial, int m, int h, const Comm& c, int rank,
                      const CommCounters& ctr, cudaStream_t st, int blocks, bool own_rows = false);
// own_rows (sequence-parallel HC): R += inj * sum only on the rows this rank owns (rows [m * rank / ngpu,
// m * (rank + 1) / ngpu)), nothing published; allreduce_hc_ok tells whether this path applies to m rows
bool allreduce_hc_ok(const Comm& c, int m, int h);

// 27B without peer access: card counts that take the host-staged copy-engine prefill all-reduce (FC_HOST_CE).
// 3 cards always; 2 cards with FC_HOST_CE_2C (default 1; the SM path's loads / stores on mapped host memory are the
// slowest part of prefill: Linux 2 cards no P2P 10K +15 %, 90K +12 %, decode flat, +63 MB per card;
// FC_HOST_CE_2C=0: the old SM path)
inline bool ce_host_ngpu_ok(int ng) {
    return ng == 3 || (ng == 2 && env_int("FC_HOST_CE_2C", 1) != 0);
}
// part_bf16 (deferred prefill rows only): partial holds bf16 rows [m][h] (GEMM output mode bf16)
bool allreduce_deferrable(const Comm& c, int m, int h, int rs_off);
// (wxn = false with xq: the bf16 xn rows are not written, only the int8 copy for the next GEMM)

// out[g][0..n) = src of GPU g, n <= 4096 floats
void allgather_small(const float* src, int n, float* out, const Comm& c, int rank,
                     const CommCounters& ctr, cudaStream_t st);

// ---------------------------------------------------------------- topology, startup probe, transfer path
#include <vector>
// NUMA node of a GPU (sysfs of its PCI device; -1: unknown / no NUMA)
int gpu_numa_node(int device);
// NUMA nodes of the machine (1 on a single-node machine)
int numa_nodes();
// memory policy of [p, p + n) (page aligned, before the first touch): one node preferred, several interleaved; no-op on
// a single-node machine or with an empty list
void numa_place(void* p, size_t n, const std::vector<int>& nodes);
// Probes every GPU pair (SM stores into peer memory, copy-engine peer copies, copies staged through pinned host memory;
// a few ms each), reads the topology (P2P performance rank, NUMA nodes), logs them and picks the prefill transfer path:
// env (SPEEDY_FC_COMM / FC_COMM) = auto | p2p | ce | host. staged: the engine has the CE / host-staged prefill collectives
// (else the choice is reported only: kXferCE keeps the engine's default, kXferHost turns peer access off). Allocates the
// staged path's flags and buffers. Returns c.xfer.
int comm_select_path(Comm& c, const int* devices, const char* env, bool staged);
const char* comm_path_name(int xfer);
