// The data check of peer access between two cards (link_check.h): stores and loads by kernels, and a copy by the copy engine, 32 MB each
#include "speedy/fastcore/link_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "speedy/fastcore/env.h"

namespace speedy::fastcore {
namespace {
constexpr size_t kWords = (32u << 20) / 16;

__device__ __forceinline__ uint4 pattern(size_t i, unsigned salt) {
    const unsigned a = (unsigned) i * 2654435761u ^ salt;
    return make_uint4(a, a ^ 0x5bd1e995u, ~a, a * 31u + salt);
}
__global__ void k_link_put(uint4* p, size_t n, unsigned salt) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) p[i] = pattern(i, salt);
}
__global__ void k_link_look(const uint4* p, size_t n, unsigned salt, unsigned* bad) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcv(p + i), w = pattern(i, salt);
        if (v.x != w.x || v.y != w.y || v.z != w.z || v.w != w.w) atomicAdd(bad, 1u);
    }
}

struct Cards {
    struct Side { int dev = 0; uint4* p = nullptr; unsigned* bad = nullptr; cudaStream_t s = nullptr; } c[2];
    bool stuck = false;
    unsigned wrong = 0;
    Cards(int a, int b) { c[0].dev = a, c[1].dev = b; }
    ~Cards() {
        if (!stuck) for (Side& x : c) {                    // (freeing would wait for a transfer that does not end)
            cudaSetDevice(x.dev);
            if (x.p) cudaFree(x.p);
            if (x.bad) cudaFree(x.bad);
            if (x.s) cudaStreamDestroy(x.s);
        }
        cudaGetLastError();
    }
    bool memory() {
        for (Side& x : c)
            if (cudaSetDevice(x.dev) != cudaSuccess || cudaStreamCreate(&x.s) != cudaSuccess || cudaMalloc((void**) &x.p, kWords * 16) != cudaSuccess ||
                cudaMalloc((void**) &x.bad, 4) != cudaSuccess) return false;
        return true;
    }
    bool done(int r) {                                     // all of that card's stream, within 5 s
        const auto t = std::chrono::steady_clock::now();
        cudaError_t e;
        while ((e = cudaStreamQuery(c[r].s)) == cudaErrorNotReady)
            if (std::chrono::steady_clock::now() - t > std::chrono::seconds(5)) { stuck = true; return false; }
        return e == cudaSuccess;
    }
    bool put(int on, int of, unsigned salt) {
        cudaSetDevice(c[on].dev);
        k_link_put<<<256, 256, 0, c[on].s>>>(c[of].p, kWords, salt);
        return cudaGetLastError() == cudaSuccess && done(on);
    }
    bool copy(int from, int to) {
        cudaSetDevice(c[from].dev);
        return cudaMemcpyPeerAsync(c[to].p, c[to].dev, c[from].p, c[from].dev, kWords * 16, c[from].s) == cudaSuccess && done(from);
    }
    bool look(int on, int of, unsigned salt) {
        unsigned n = 0;
        cudaSetDevice(c[on].dev);
        if (cudaMemsetAsync(c[on].bad, 0, 4, c[on].s) != cudaSuccess) return false;
        k_link_look<<<256, 256, 0, c[on].s>>>(c[of].p, kWords, salt, c[on].bad);
        if (cudaGetLastError() != cudaSuccess || !done(on) || cudaMemcpy(&n, c[on].bad, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        wrong += n;
        return n == 0;
    }
};

// 1: the two cards may use each other's memory and the check's memory is there; 0: the driver says no; -1: not now (a full card cannot even be opened)
int prepare(Cards& c, int a, int b) {
    for (int k = 0; k < 2; k++) {
        const int d = k ? b : a, o = k ? a : b;
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, d, o) != cudaSuccess) return cudaGetLastError(), -1;
        if (!can) return 0;
        if (cudaSetDevice(d) != cudaSuccess) return cudaGetLastError(), -1;
        const cudaError_t e = cudaDeviceEnablePeerAccess(o, 0);
        cudaGetLastError();
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return e == cudaErrorMemoryAllocation ? -1 : 0;
    }
    return c.memory() ? 1 : -1;
}

bool check(int a, int b) {
    // This runs before the wait for the cards' lock: an engine that is just ending may still fill a card. The answer is kept for the whole run, so wait for the memory, as the lock does
    std::unique_ptr<Cards> room;
    int ready = -1;
    for (int i = 0; i < 80 && ready < 0; i++) {
        if (i) std::this_thread::sleep_for(std::chrono::milliseconds(250));
        room.reset();                                      // (gives back the half of a failed try first)
        room.reset(new Cards(a, b));
        ready = prepare(*room, a, b);
    }
    Cards& c = *room;
    if (ready < 0) fprintf(stderr, "[fastcore] peer access between GPU%d and GPU%d could not be checked (no memory for it): host memory there\n", a, b);
    if (ready <= 0) return false;
    if (link_carries(c) && !env_int("SPEEDY_FC_LINK_BAD", 0)) return true;
    fprintf(stderr, "[fastcore] WARNING peer access between GPU%d and GPU%d does not carry data correctly (%u wrong words%s): host memory there\n", a, b, c.wrong,
            c.stuck ? ", a transfer did not end" : "");
    return false;
}
}  // namespace

bool peer_link_ok(int a, int b) {
    if (a == b) return true;
    static std::mutex m;
    static std::map<std::pair<int, int>, bool> known;
    std::lock_guard<std::mutex> l(m);
    const std::pair<int, int> k(std::min(a, b), std::max(a, b));
    const auto it = known.find(k);
    if (it != known.end()) return it->second;
    int cur = 0;
    cudaGetDevice(&cur);
    const bool ok = check(k.first, k.second);
    cudaSetDevice(cur);
    return known[k] = ok;
}
}  // namespace speedy::fastcore
