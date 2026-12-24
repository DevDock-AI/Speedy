// How the cards reach each other: peer access where the driver offers it and data has gone through it both ways (the driver's yes is no proof), else host memory that both cards map. Piece of engine.cu.
DI uint4 probe_word(u64 i, unsigned salt) { const unsigned a = (unsigned) i * 2654435761u ^ salt; return make_uint4(a, a ^ 0x5bd1e995u, ~a, a * 31u + salt); }
__global__ void k_probe_put(uint4* p, u64 n, unsigned salt) {
    for (u64 i = blockIdx.x * (u64) blockDim.x + threadIdx.x; i < n; i += (u64) gridDim.x * blockDim.x) { const uint4 v = probe_word(i, salt); word_put(p + i, v.x, v.y, v.z, v.w); }
}
__global__ void k_probe_look(const uint4* p, u64 n, unsigned salt, int* bad) {
    for (u64 i = blockIdx.x * (u64) blockDim.x + threadIdx.x; i < n; i += (u64) gridDim.x * blockDim.x) {
        const uint4 v = word_get(p + i), w = probe_word(i, salt);
        if (v.x != w.x || v.y != w.y || v.z != w.z || v.w != w.w) atomicAdd(bad, 1);
    }
}
static bool link_ok(const int (&dev)[2]) {
    if (!env_int("SPEEDY_FC_P2P", 1)) return false;             // 0: peer access is not even enabled
    for (int a = 0; a < 2; a++) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, dev[a], dev[1 - a]) != cudaSuccess || !can) return cudaGetLastError(), false;
        cudaSetDevice(dev[a]);
        const cudaError_t e = cudaDeviceEnablePeerAccess(dev[1 - a], 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return cudaGetLastError(), false;
    }
    constexpr u64 N = (32u << 20) / 16;
    struct Side { uint4* p = nullptr; int* bad = nullptr; cudaStream_t s = nullptr; } c[2];
    bool ok = true, stuck = false;
    int wrong = 0;
    auto done = [&](int r) {                   // everything on that card's stream, within 5 s
        const auto t = std::chrono::steady_clock::now();
        cudaError_t e;
        while ((e = cudaStreamQuery(c[r].s)) == cudaErrorNotReady) if (std::chrono::steady_clock::now() - t > std::chrono::seconds(5)) { stuck = true; return false; }
        return e == cudaSuccess;
    };
    struct Go { cudaStream_t s; void before(const char*) {} void after() {} };
    auto look = [&](int on, int of, unsigned salt) {             // card `on` looks at the memory of card `of`
        int n = 0;
        cudaSetDevice(dev[on]);
        if (cudaMemsetAsync(c[on].bad, 0, 4, c[on].s) != cudaSuccess) return false;
        Go g{c[on].s};
        RUN(g, 256, 256, k_probe_look, c[of].p, N, salt, c[on].bad);
        if (cudaGetLastError() != cudaSuccess || !done(on) || cudaMemcpy(&n, c[on].bad, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        wrong += n;
        return n == 0;
    };
    for (int r = 0; r < 2 && ok; r++) {
        cudaSetDevice(dev[r]);
        ok = cudaStreamCreate(&c[r].s) == cudaSuccess && cudaMalloc((void**) &c[r].p, N * 16) == cudaSuccess && cudaMalloc((void**) &c[r].bad, 4) == cudaSuccess;
    }
    for (int a = 0; a < 2 && ok; a++) {
        const int b = 1 - a;
        const unsigned salt = 0x1234567u * (unsigned) (a + 1);
        cudaSetDevice(dev[a]);
        Go g{c[a].s};
        RUN(g, 256, 256, k_probe_put, c[b].p, N, salt);          // stores into the other card
        ok = cudaGetLastError() == cudaSuccess && done(a) && look(b, b, salt) && look(a, b, salt);
        if (!ok) break;
        cudaSetDevice(dev[a]);
        RUN(g, 256, 256, k_probe_put, c[a].p, N, salt + 1);
        ok = cudaGetLastError() == cudaSuccess && cudaMemcpyPeerAsync(c[b].p, dev[b], c[a].p, dev[a], N * 16, c[a].s) == cudaSuccess && done(a) && look(b, b, salt + 1);
    }
    if (!stuck) for (int r = 0; r < 2; r++) { cudaSetDevice(dev[r]); if (c[r].p) cudaFree(c[r].p); if (c[r].bad) cudaFree(c[r].bad); if (c[r].s) cudaStreamDestroy(c[r].s); }
    cudaGetLastError();
    if (!ok) std::fprintf(stderr, "[fastcore] Muse: WARNING peer access does not carry data correctly (%d wrong words%s)\n", wrong, stuck ? ", a transfer did not end" : "");
    return ok;
}
