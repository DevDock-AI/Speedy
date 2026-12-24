// The part of CUDA that the Muse engine uses, on the processor (x86-64 Linux): its kernels are compiled as C++ and run thread by thread, so indices, strides, borders, the order of launches and the
// numbers are checked without a card. Not a model of speed, and not of what a card may reorder.
//   A block runs on one thread of the processor, its CUDA threads are fibers; __syncthreads, shuffles and tensor-core products switch between them and check that all lanes come. Streams are threads with
//   a queue: two "cards" really run beside each other. Device memory ends at a page nobody may touch and starts as NaN.
//   MUSE_CPU_THREADS: threads per stream (4). MUSE_CPU_CARDS: "GB,GB" of the two cards (20.2,9.6). MUSE_CPU_PEER=0: no peer access.
#pragma once
#include <emmintrin.h>
#include <sched.h>
#include <sys/mman.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define __global__ inline
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __shared__ static thread_local
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

struct uint2 { unsigned x, y; };
struct float2 { float x, y; };
inline float2 make_float2(float x, float y) { return {x, y}; }
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
struct int2 { int x, y; };
inline int2 make_int2(int x, int y) { return {x, y}; }
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
inline int max(int a, int b) { return a > b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
inline float __int_as_float(int i) { float f; memcpy(&f, &i, 4); return f; }

namespace muse_cpu {
[[noreturn]] inline void fail(const char* what);
struct Idx { int x; };
struct Warp { int arrived = 0, op = 0; unsigned gen = 0; unsigned buf[2][32]; float ca[32][4]; int ci[32][4]; unsigned a[32][4], b[32][2]; };
struct Block {
    static constexpr int MAX = 1024;
    static constexpr size_t STACK = 128 << 10;
    char* stacks = nullptr;
    void *sp[MAX], *home = nullptr;
    int next[MAX], prev[MAX], n = 0, live = 0, cur = 0, arrived = 0;
    unsigned gen = 0;
    int warp_live[MAX / 32];
    Warp warp[MAX / 32];
    Idx tid{0}, bid{0}, bdim{0}, gdim{0};
    const std::function<void()>* body = nullptr;
    const char* name = "";
};
inline Block& me() { static thread_local Block* b = nullptr; if (!b) b = new Block; return *b; }
extern "C" void muse_cpu_switch(void** from, void* to);
__asm__(".text\n.weak muse_cpu_switch\n.type muse_cpu_switch,@function\nmuse_cpu_switch:\n push %rbp\n push %rbx\n push %r12\n push %r13\n push %r14\n push %r15\n mov %rsp,(%rdi)\n mov %rsi,%rsp\n pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbx\n pop %rbp\n ret\n");
inline void go(Block& b, int to) { const int f = b.cur; if (to == f) return; b.cur = to, b.tid.x = to; muse_cpu_switch(&b.sp[f], b.sp[to]); }
inline void turn() { Block& b = me(); go(b, b.next[b.cur]); }
inline void enter() {
    Block& b = me();
    (*b.body)();
    Block& e = me();
    const int i = e.cur;
    e.next[e.prev[i]] = e.next[i], e.prev[e.next[i]] = e.prev[i], e.warp_live[i / 32]--;
    if (e.arrived || e.warp[i / 32].arrived) fail("a thread ends while others wait for it");
    void* dead;
    if (!--e.live) { muse_cpu_switch(&dead, e.home); }
    const int to = e.next[i];
    e.cur = to, e.tid.x = to;
    muse_cpu_switch(&dead, e.sp[to]);
    __builtin_unreachable();
}
[[noreturn]] inline void fail(const char* what) {
    Block& b = me();
    std::fprintf(stderr, "muse_cpu: %s: kernel %s block %d of %d thread %d of %d\n", what, b.name, b.bid.x, b.gdim.x, b.tid.x, b.bdim.x);
    std::fflush(stderr), std::abort();
}
inline void run_block(int blk, int grid, int threads, const std::function<void()>& f, const char* name) {
    Block& b = me();
    if (!b.stacks) b.stacks = (char*) mmap(nullptr, Block::MAX * Block::STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (threads > Block::MAX || threads % 32) fail("bad block size");
    b.body = &f, b.n = b.live = threads, b.bid.x = blk, b.gdim.x = grid, b.bdim.x = threads, b.arrived = 0, b.name = name;
    for (int i = 0; i < threads; i++) {
        void** s = (void**) (b.stacks + (size_t) (i + 1) * Block::STACK - 64);
        *--s = nullptr, *--s = (void*) enter;
        for (int k = 0; k < 6; k++) *--s = nullptr;
        b.sp[i] = s, b.next[i] = (i + 1) % threads, b.prev[i] = (i + threads - 1) % threads;
    }
    for (int w = 0; w < threads / 32; w++) b.warp_live[w] = 32, b.warp[w].arrived = 0;
    b.cur = 0, b.tid.x = 0;
    muse_cpu_switch(&b.home, b.sp[0]);
}
inline void sync_block() {
    Block& b = me();
    if (b.live != b.n) fail("__syncthreads after a thread has ended");
    const unsigned g = b.gen;
    if (++b.arrived == b.n) { b.arrived = 0, b.gen++; return; }
    while (b.gen == g) turn();
}
template <class F> inline Warp& meet(int op, const F& last) {          // all 32 lanes; the last one computes
    Block& b = me();
    Warp& w = b.warp[b.cur / 32];
    if (b.warp_live[b.cur / 32] != 32) fail("a warp operation after a lane has ended");
    if (w.arrived && w.op != op) fail("lanes of a warp do different things");
    w.op = op;
    const unsigned g = w.gen;
    if (++w.arrived == 32) { w.arrived = 0; last(w); w.gen++; return w; }
    while (w.gen == g) turn();
    return w;
}
inline unsigned shuffle(unsigned v, int o) {
    Block& b = me();
    const int l = b.cur % 32;
    Warp& w = b.warp[b.cur / 32];
    const unsigned g = w.gen & 1;
    w.buf[g][l] = v;
    meet(100 + o, [](Warp&) {});
    return w.buf[g][l ^ o];
}
inline float half_to(unsigned h) {
    const unsigned s = (h & 0x8000u) << 16, e = h >> 10 & 31, m = h & 0x3ff;
    float f;
    unsigned u;
    if (e == 31) u = s | 0x7f800000u | m << 13; else if (e) u = s | (e + 112) << 23 | m << 13; else { f = (float) m * 5.9604644775390625e-8f; return s ? -f : f; }
    memcpy(&f, &u, 4);
    return f;
}
inline void mma_i8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    Block& b = me();
    const int l = b.cur % 32;
    Warp& w = b.warp[b.cur / 32];
    memcpy(w.ci[l], c, 16), memcpy(w.a[l], a, 16), w.b[l][0] = b0, w.b[l][1] = b1;
    meet(1, [](Warp& w) {
        int16_t x[16][32], y[8][32];
        for (int l = 0; l < 32; l++) for (int j = 0; j < 4; j++) {
            const int r = l / 4, q = l % 4;
            x[r][q * 4 + j] = (int8_t) (w.a[l][0] >> 8 * j), x[r + 8][q * 4 + j] = (int8_t) (w.a[l][1] >> 8 * j), x[r][16 + q * 4 + j] = (int8_t) (w.a[l][2] >> 8 * j), x[r + 8][16 + q * 4 + j] = (int8_t) (w.a[l][3] >> 8 * j);
            y[r][q * 4 + j] = (int8_t) (w.b[l][0] >> 8 * j), y[r][16 + q * 4 + j] = (int8_t) (w.b[l][1] >> 8 * j);
        }
        int z[16][8];
        bool on[8], ox[16];
        for (int i = 0; i < 16; i++) { int o = 0; for (int k = 0; k < 32; k++) o |= x[i][k]; ox[i] = o != 0; }                    // rows that are all 0 cost nothing: a step has few rows
        for (int n = 0; n < 8; n++) { int o = 0; for (int k = 0; k < 32; k++) o |= y[n][k]; on[n] = o != 0; }
        for (int i = 0; i < 16; i++) for (int n = 0; n < 8; n++) { int s = 0; if (on[n] && ox[i]) for (int k = 0; k < 32; k++) s += x[i][k] * y[n][k]; z[i][n] = s; }
        for (int l = 0; l < 32; l++) { const int r = l / 4, q = l % 4 * 2; w.ci[l][0] += z[r][q], w.ci[l][1] += z[r][q + 1], w.ci[l][2] += z[r + 8][q], w.ci[l][3] += z[r + 8][q + 1]; }
    });
    memcpy(c, w.ci[l], 16);
}
template <bool BF> void mma_16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    Block& b = me();
    const int l = b.cur % 32;
    Warp& w = b.warp[b.cur / 32];
    memcpy(w.ca[l], c, 16), memcpy(w.a[l], a, 16), w.b[l][0] = b0, w.b[l][1] = b1;
    meet(2, [](Warp& w) {
        const auto num = [](unsigned h) { if (!BF) return half_to(h); const uint32_t u = h << 16; float f; memcpy(&f, &u, 4); return f; };
        float x[16][16], y[8][16];
        for (int l = 0; l < 32; l++) for (int j = 0; j < 2; j++) {
            const int r = l / 4, k = l % 4 * 2 + j;
            x[r][k] = num(w.a[l][0] >> 16 * j & 0xffff), x[r + 8][k] = num(w.a[l][1] >> 16 * j & 0xffff), x[r][k + 8] = num(w.a[l][2] >> 16 * j & 0xffff), x[r + 8][k + 8] = num(w.a[l][3] >> 16 * j & 0xffff);
            y[r][k] = num(w.b[l][0] >> 16 * j & 0xffff), y[r][k + 8] = num(w.b[l][1] >> 16 * j & 0xffff);
        }
        float z[16][8];
        for (int i = 0; i < 16; i++) for (int n = 0; n < 8; n++) { float s = 0; for (int k = 0; k < 16; k++) s += x[i][k] * y[n][k]; z[i][n] = s; }
        for (int l = 0; l < 32; l++) { const int r = l / 4, q = l % 4 * 2; w.ca[l][0] += z[r][q], w.ca[l][1] += z[r][q + 1], w.ca[l][2] += z[r + 8][q], w.ca[l][3] += z[r + 8][q + 1]; }
    });
    memcpy(c, w.ca[l], 16);
}
inline void mma_h(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) { mma_16<false>(c, a, b0, b1); }
inline void mma_b(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) { mma_16<true>(c, a, b0, b1); }
inline void word_put(void* p, unsigned a, unsigned b, unsigned c, unsigned d) { if ((uintptr_t) p & 15) fail("a word that is not aligned"); _mm_store_si128((__m128i*) p, _mm_set_epi32((int) d, (int) c, (int) b, (int) a)); }
inline uint4 word_get(const void* p) { if ((uintptr_t) p & 15) fail("a word that is not aligned"); uint4 x; _mm_store_si128((__m128i*) &x, _mm_load_si128((const __m128i*) p)); std::atomic_signal_fence(std::memory_order_seq_cst); return x; }
inline unsigned long long nanos() { return (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count() / 100; }      // (slower here: 100 times the patience)
inline void breathe() { static thread_local unsigned n = 0; turn(); if (++n % 512 == 0) sched_yield(); }
}  // namespace muse_cpu
#define threadIdx (muse_cpu::me().tid)
#define blockIdx (muse_cpu::me().bid)
#define blockDim (muse_cpu::me().bdim)
#define gridDim (muse_cpu::me().gdim)
#define __syncthreads() muse_cpu::sync_block()
#define __trap() muse_cpu::fail("__trap")
inline float __shfl_xor_sync(unsigned, float v, int o) { unsigned u; memcpy(&u, &v, 4); u = muse_cpu::shuffle(u, o); memcpy(&v, &u, 4); return v; }
inline int __shfl_xor_sync(unsigned, int v, int o) { return (int) muse_cpu::shuffle((unsigned) v, o); }
inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }

// ---- the host's side
enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaErrorNotReady = 600, cudaErrorPeerAccessAlreadyEnabled = 704 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
constexpr unsigned cudaHostAllocPortable = 1, cudaHostAllocMapped = 2;
namespace muse_cpu {
struct Event { std::atomic<long> want{0}, done{0}; std::chrono::steady_clock::time_point t; };
struct Stream {
    int dev;
    std::mutex m;
    std::condition_variable cv, idle;
    std::deque<std::function<void()>> q;
    bool busy = false, stop = false;
    std::vector<std::thread> pool;
    // blocks of the kernel that runs
    std::mutex pm;
    std::condition_variable pc, pd;
    const std::function<void()>* body = nullptr;
    const char* name = "";
    int grid = 0, threads = 0, at_work = 0;
    std::atomic<int> next{0};
    unsigned round = 0;
    std::thread th;
    explicit Stream(int d) : dev(d) {
        const char* e = getenv("MUSE_CPU_THREADS");
        const int n = e ? atoi(e) : 4;
        for (int i = 1; i < n; i++) pool.emplace_back([this] {
            unsigned seen = 0;
            for (;;) {
                std::unique_lock<std::mutex> l(pm);
                pc.wait(l, [&] { return round != seen; });
                seen = round;
                if (!body) return;
                l.unlock(), blocks(), l.lock();
                if (!--at_work) pd.notify_one();
            }
        });
        th = std::thread([this] {
            for (;;) {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [&] { return stop || !q.empty(); });
                if (q.empty()) return;
                auto f = std::move(q.front());
                q.pop_front(), busy = true, l.unlock(), f(), l.lock(), busy = false;
                if (q.empty()) idle.notify_all();
            }
        });
    }
    ~Stream() {
        { std::lock_guard<std::mutex> l(m); stop = true; }
        cv.notify_all(), th.join();
        { std::lock_guard<std::mutex> l(pm); body = nullptr, round++; }
        pc.notify_all();
        for (auto& t : pool) t.join();
    }
    void blocks() { for (int b; (b = next++) < grid;) run_block(b, grid, threads, *body, name); }
    void kernel(int g, int t, const std::function<void()>& f, const char* n) {
        { std::lock_guard<std::mutex> l(pm); body = &f, grid = g, threads = t, next = 0, at_work = (int) pool.size(), name = n, round++; }
        pc.notify_all(), blocks();
        std::unique_lock<std::mutex> l(pm);
        pd.wait(l, [&] { return !at_work; });
    }
    void put(std::function<void()> f) { { std::lock_guard<std::mutex> l(m); q.push_back(std::move(f)); } cv.notify_one(); }
    bool empty() { std::lock_guard<std::mutex> l(m); return q.empty() && !busy; }
    void wait() { std::unique_lock<std::mutex> l(m); idle.wait(l, [&] { return q.empty() && !busy; }); }
};
struct World {
    std::mutex m;
    std::map<void*, std::pair<size_t, int>> mem;
    long long total[2] = {20200000000ll, 9600000000ll}, used[2] = {0, 0};
    long launches = 0;
    World() { if (const char* e = getenv("MUSE_CPU_CARDS")) { double a = 0, b = 0; if (sscanf(e, "%lf,%lf", &a, &b) == 2) total[0] = (long long) (a * 1e9), total[1] = (long long) (b * 1e9); } }
};
inline World& world() { static World w; return w; }
inline int& device() { static thread_local int d = 0; return d; }
template <class F, class... X> void launch(Stream* s, int grid, int threads, F f, X... x) {
    if (grid < 1) { std::fprintf(stderr, "muse_cpu: a grid of %d blocks\n", grid); std::abort(); }
    if (device() != s->dev) { std::fprintf(stderr, "muse_cpu: launch on a stream of another card\n"); std::abort(); }
    world().launches++;
    const char* n = __PRETTY_FUNCTION__;
    s->put([=] { const std::function<void()> body = [&] { f(x...); }; s->kernel(grid, threads, body, n); });
}
}  // namespace muse_cpu
using cudaStream_t = muse_cpu::Stream*;
using cudaEvent_t = muse_cpu::Event*;
struct cudaDeviceProp { char name[256]; size_t totalGlobalMem; };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaErrorMemoryAllocation ? "out of memory" : "error"; }
inline cudaError_t cudaSetDevice(int d) { muse_cpu::device() = d; return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 2; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) { snprintf(p->name, sizeof p->name, "processor %d", d), p->totalGlobalMem = (size_t) muse_cpu::world().total[d]; return cudaSuccess; }
inline cudaError_t cudaDeviceCanAccessPeer(int* c, int, int) { const char* e = getenv("MUSE_CPU_PEER"); *c = !e || atoi(e); return cudaSuccess; }
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) {
    auto& w = muse_cpu::world();
    std::lock_guard<std::mutex> l(w.m);
    const int d = muse_cpu::device();
    if (w.used[d] + (long long) n > w.total[d]) return cudaErrorMemoryAllocation;
    const size_t whole = (n + 4095) / 4096 * 4096;
    char* b = (char*) mmap(nullptr, whole + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (b == MAP_FAILED) return cudaErrorMemoryAllocation;
    mprotect(b + whole, 4096, PROT_NONE);
    char* q = b + (whole - n) / 16 * 16;
    if (n < (size_t) 200 << 20) memset(q, 0xff, n);
    w.mem[q] = {n, d}, w.used[d] += (long long) n, *p = q;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    auto& w = muse_cpu::world();
    std::lock_guard<std::mutex> l(w.m);
    auto i = w.mem.find(p);
    if (i == w.mem.end()) { std::fprintf(stderr, "muse_cpu: free of something else\n"); std::abort(); }
    const size_t n = i->second.first, whole = (n + 4095) / 4096 * 4096;
    w.used[i->second.second] -= (long long) n, munmap((char*) p - (whole - n) / 16 * 16, whole + 4096), w.mem.erase(i);
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { auto& w = muse_cpu::world(); const int d = muse_cpu::device(); *t = (size_t) w.total[d], *f = (size_t) (w.total[d] - w.used[d]); return cudaSuccess; }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { *p = aligned_alloc(4096, (n + 4095) / 4096 * 4096); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
inline cudaError_t cudaFreeHost(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* a, const void* b, size_t n, cudaMemcpyKind) { memcpy(a, b, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* a, int v, size_t n) { memset(a, v, n); return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = new muse_cpu::Stream(muse_cpu::device()); return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
inline cudaError_t cudaStreamQuery(cudaStream_t s) { if (s->empty()) return cudaSuccess; sched_yield(); return cudaErrorNotReady; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { s->wait(); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* a, const void* b, size_t n, cudaMemcpyKind, cudaStream_t s) { s->put([=] { memcpy(a, b, n); }); return cudaSuccess; }
inline cudaError_t cudaMemcpyPeerAsync(void* a, int, const void* b, int, size_t n, cudaStream_t s) { s->put([=] { memcpy(a, b, n); }); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* a, int v, size_t n, cudaStream_t s) { s->put([=] { memset(a, v, n); }); return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new muse_cpu::Event; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { const long n = ++e->want; s->put([=] { e->t = std::chrono::steady_clock::now(), e->done.store(n, std::memory_order_release); }); return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t e) { if (e->done.load(std::memory_order_acquire) >= e->want) return cudaSuccess; sched_yield(); return cudaErrorNotReady; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) { const long n = e->want; s->put([=] { while (e->done.load(std::memory_order_acquire) < n) sched_yield(); }); return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) { *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count(); return cudaSuccess; }
