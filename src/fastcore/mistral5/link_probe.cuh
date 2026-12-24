// Peer access is used only after data has gone through it: the driver's yes is no proof (some boards and IOMMU settings lose or misplace writes). Piece of engine.cu.
// Every ordered pair of cards: words of 16 bytes stored by a kernel into the peer's memory (the decode exchanges), read back by a kernel from the peer, and a copy by the copy
// engine (the prompt exchanges), each looked at by the card that owns the memory. M5_P2P_BAD=1: the check fails (test of the way back)
DI uint4 probe_word(u64 i, unsigned salt) { const unsigned a = (unsigned)i * 2654435761u ^ salt; return make_uint4(a, a ^ 0x5bd1e995u, ~a, a * 31u + salt); }
template <int = 0> __global__ void k_probe_put(uint4* p, u64 n, unsigned salt) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) { const uint4 v = probe_word(i, salt); stw((char*)(p + i), v.x, v.y, v.z, v.w); }
}
template <int = 0> __global__ void k_probe_look(const uint4* p, u64 n, unsigned salt, unsigned* bad) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const uint4 v = ldw((const char*)(p + i)), w = probe_word(i, salt);
        if (v.x != w.x || v.y != w.y || v.z != w.z || v.w != w.w) atomicAdd(bad, 1u);
    }
}
static bool link_probe() {
    constexpr u64 N = (32u << 20) / 16;
    const double t0 = now_s();
    struct Side { uint4* p = nullptr; unsigned* bad = nullptr; cudaStream_t s = nullptr; } c[NG];
    bool ok = true, stuck = false;
    unsigned wrong = 0;
    auto done = [&](int r) {                                   // everything on that card's stream, within 5 s
        const double t = now_s();
        cudaError_t e;
        while ((e = cudaStreamQuery(c[r].s)) == cudaErrorNotReady) if (now_s() - t > 5) { stuck = true; return false; }
        return e == cudaSuccess;
    };
    auto look = [&](int on, int of, unsigned salt) {           // card `on` looks at the memory of card `of`
        unsigned n = 0;
        cudaSetDevice(on);
        if (cudaMemsetAsync(c[on].bad, 0, 4, c[on].s) != cudaSuccess) return false;
        k_probe_look<<<256, 256, 0, c[on].s>>>(c[of].p, N, salt, c[on].bad);
        if (cudaGetLastError() != cudaSuccess || !done(on) || cudaMemcpy(&n, c[on].bad, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        wrong += n;
        return n == 0;
    };
    for (int r = 0; r < NG && ok; r++) {
        cudaSetDevice(r);
        ok = cudaStreamCreate(&c[r].s) == cudaSuccess && cudaMalloc((void**)&c[r].p, N * 16) == cudaSuccess && cudaMalloc((void**)&c[r].bad, 4) == cudaSuccess;
    }
    for (int a = 0; a < NG && ok; a++) for (int b = 0; b < NG && ok; b++) {
        if (a == b) continue;
        const unsigned salt = 0x1234567u * (unsigned)(a * NG + b + 1);
        cudaSetDevice(a);
        k_probe_put<<<256, 256, 0, c[a].s>>>(c[b].p, N, salt); // stores into the peer
        ok = cudaGetLastError() == cudaSuccess && done(a) && look(b, b, salt) && look(a, b, salt);
        if (!ok) break;
        cudaSetDevice(a);
        k_probe_put<<<256, 256, 0, c[a].s>>>(c[a].p, N, salt + 1);
        ok = cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(c[b].p, c[a].p, N * 16, cudaMemcpyDeviceToDevice, c[a].s) == cudaSuccess && done(a) && look(b, b, salt + 1);
    }
    if (!stuck) for (int r = 0; r < NG; r++) { cudaSetDevice(r); if (c[r].p) cudaFree(c[r].p); if (c[r].bad) cudaFree(c[r].bad); if (c[r].s) cudaStreamDestroy(c[r].s); }
    cudaGetLastError();
    if (env_int("M5_P2P_BAD", 0)) ok = false;
    if (ok) fprintf(stderr, "mistral5: peer access checked: 32 MB each way by kernels and copies, %.0f ms\n", (now_s() - t0) * 1e3);
    else fprintf(stderr, "mistral5: WARNING peer access does not carry data correctly (%u wrong words%s): the cards exchange through pinned host memory\n", wrong, stuck ? ", a transfer did not end" : "");
    return ok;
}
