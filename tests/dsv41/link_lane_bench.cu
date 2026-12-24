// The DeepSeek experts of one layer read by a card from pinned host memory while the CPU reads its own share: how many GB/s of
// expert weights each card can add beside the CPU lane.  No model: random blocks in the real shapes (5120 x 2304).
//   ds4_link_bench [--gib 6] [--experts 6] [--rows 4] [--cpu-threads 32]
// Modes: "in place" - the kernels read the mapped host memory themselves; "copied" - two staging sets, a set copied on a stream
// of its own while the other is computed.  A layer = `experts` cold experts, `rows` token rows each, gate / up then down.
#include "../../src/dsv41/ds4_iq.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace iq = speedy::ds4::gguf::iq;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static T* up(const std::vector<T>& v) {
    T* d;
    CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) {
    int gib = 6, NE = 6, rows = 4, nth = 32;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const int v = std::atoi(argv[i + 1]);
        if (a == "--gib") gib = v;
        else if (a == "--experts") NE = v;
        else if (a == "--rows") rows = v;
        else if (a == "--cpu-threads") nth = v;
    }
    const int E = 5120, FF = 2304;
    int nd = 0;
    CK(cudaGetDeviceCount(&nd));
    const size_t bytes = (size_t) gib << 30;
    uint8_t* host = nullptr;
    CK(cudaHostAlloc((void**) &host, bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    {
        std::vector<std::thread> th;
        for (int t = 0; t < 16; ++t)
            th.emplace_back([&, t] {
                std::mt19937_64 r(t);
                uint64_t* p = (uint64_t*) host;
                for (size_t i = bytes / 8 / 16 * t, e = bytes / 8 / 16 * (t + 1); i < e; ++i) p[i] = r();
            });
        for (auto& t : th) t.join();
    }
    std::vector<uint8_t> cpu_mem((size_t) 8 << 30, 1);   // the CPU's own experts: other pages than the cards read
    for (int type : {29, 16}) {                          // IQ1_M, IQ2_XXS
        auto al = [](size_t n) { return (n + 255) / 256 * 256; };
        const size_t g = al(FF * iq::row_bytes(type, E)), blob = 2 * g + al((size_t) E * iq::row_bytes(type, FF));
        const int M = (int) (bytes / blob);
        for (int cpu = 0; cpu < 2; ++cpu)
            for (int mode = 0; mode < 2; ++mode)
                for (int which = 1; which < (1 << nd); ++which) {   // each card alone, then all
                    std::atomic<bool> go{false}, stop{false};
                    std::atomic<long long> cpu_bytes{0};
                    std::atomic<int> ready{0};
                    std::vector<double> rate(nd, 0.0), layer_us(nd, 0.0);
                    std::vector<std::thread> th, ct;
                    int active = 0;
                    for (int d = 0; d < nd; ++d) {
                        if (!(which >> d & 1)) continue;
                        ++active;
                        th.emplace_back([&, d] {
                            CK(cudaSetDevice(d));
                            cudaStream_t s, cs;
                            CK(cudaStreamCreate(&s));
                            CK(cudaStreamCreate(&cs));
                            const int NEnt = NE * rows;
                            std::vector<int8_t> xq((size_t) 8 * E, 3), hq((size_t) NEnt * FF, 3);
                            std::vector<float> xd((size_t) 8 * E / 32, 0.01f), hd((size_t) NEnt * FF / 32, 0.01f);
                            std::vector<int> gs(NE + 1), ge(NEnt), ng(1, NE);
                            for (int i = 0; i <= NE; ++i) gs[i] = i * rows;
                            for (int i = 0; i < NEnt; ++i) ge[i] = i;
                            iq::Args a{};
                            a.n_embd = E;
                            a.n_ff = FF;
                            a.limit = 10.0f;
                            a.xq = up(xq), a.xd = up(xd), a.hq = up(hq), a.hd = up(hd);
                            a.tg = a.td = type;
                            a.tr[0] = 0, a.tr[1] = g, a.tr[2] = 2 * g;
                            float *h, *p;
                            CK(cudaMalloc(&h, (size_t) NEnt * FF * 4));
                            CK(cudaMalloc(&p, (size_t) NEnt * E * 4));
                            a.h = h, a.part = p;
                            a.grp_start = up(gs), a.grp_ent = up(ge), a.n_groups = up(ng);
                            uint8_t *dhost = nullptr, *stage[2] = {};
                            CK(cudaHostGetDevicePointer((void**) &dhost, host, 0));
                            std::vector<unsigned long long> sp[2];
                            unsigned long long* gp[2];
                            for (int k = 0; k < 2; ++k) {
                                CK(cudaMalloc(&stage[k], blob * NE));
                                for (int e = 0; e < NE; ++e) sp[k].push_back((unsigned long long) (stage[k] + e * blob));
                                gp[k] = up(sp[k]);
                            }
                            std::mt19937 rng(77 + d);
                            const int L = 512;
                            std::vector<unsigned long long> tab((size_t) L * NE);
                            std::vector<int> pick((size_t) L * NE);
                            for (size_t i = 0; i < tab.size(); ++i) {
                                pick[i] = (int) (rng() % (unsigned) M);
                                tab[i] = (unsigned long long) (dhost + (size_t) pick[i] * blob);
                            }
                            unsigned long long* dtab = up(tab);
                            cudaEvent_t cp[2], done[2];
                            for (int k = 0; k < 2; ++k) {
                                CK(cudaEventCreate(&cp[k]));
                                CK(cudaEventCreate(&done[k]));
                            }
                            auto layer = [&](int i) {
                                if (mode == 0) a.grp_ptr = dtab + (size_t) (i % L) * NE;
                                else {
                                    const int k = i & 1;
                                    CK(cudaStreamWaitEvent(cs, done[k], 0));
                                    for (int e = 0; e < NE; ++e)
                                        CK(cudaMemcpyAsync(stage[k] + e * blob, host + (size_t) pick[(size_t) (i % L) * NE + e] * blob, blob,
                                                           cudaMemcpyHostToDevice, cs));
                                    CK(cudaEventRecord(cp[k], cs));
                                    CK(cudaStreamWaitEvent(s, cp[k], 0));
                                    a.grp_ptr = gp[k];
                                }
                                if (!iq::gate_up(a, NE, rows, s) || !iq::down(a, NE, rows, s)) std::exit(3);
                                if (mode == 1) CK(cudaEventRecord(done[i & 1], s));
                            };
                            for (int i = 0; i < 20; ++i) layer(i);
                            CK(cudaStreamSynchronize(s));
                            ++ready;
                            while (!go.load()) std::this_thread::yield();
                            const double t0 = now();
                            int n = 0;
                            while (now() - t0 < 1.5) {
                                for (int i = 0; i < 16; ++i) layer(20 + n++);
                                CK(cudaStreamSynchronize(s));
                            }
                            const double el = now() - t0;
                            rate[d] = (double) n * NE * blob / el / 1e9;
                            layer_us[d] = el / n * 1e6;
                            CK(cudaStreamSynchronize(cs));
                            for (const void* q : {(const void*) a.xq, (const void*) a.xd, (const void*) a.hq, (const void*) a.hd, (const void*) h,
                                                  (const void*) p, (const void*) a.grp_start, (const void*) a.grp_ent, (const void*) a.n_groups,
                                                  (const void*) stage[0], (const void*) stage[1], (const void*) gp[0], (const void*) gp[1], (const void*) dtab})
                                CK(cudaFree((void*) q));
                            cudaStreamDestroy(s);
                            cudaStreamDestroy(cs);
                        });
                    }
                    while (ready.load() < active) std::this_thread::yield();
                    if (cpu)
                        for (int t = 0; t < nth; ++t)
                            ct.emplace_back([&, t] {   // reads as the lane does: an expert's rows in turn, some arithmetic a word
                                const size_t part = cpu_mem.size() / (size_t) nth;
                                const uint64_t* p = (const uint64_t*) (cpu_mem.data() + part * (size_t) t);
                                uint64_t acc = 0;
                                size_t i = 0;
                                while (!stop.load(std::memory_order_relaxed)) {
                                    for (int k = 0; k < (1 << 17); ++k) acc = acc * 3 + p[i + (size_t) k];
                                    i = (i + (1 << 17)) % (part / 8 - (1 << 17));
                                    cpu_bytes += 1 << 20;
                                }
                                if (acc == 42) std::printf(" ");
                            });
                    const double t0 = now();
                    go = true;
                    for (auto& t : th) t.join();
                    stop = true;
                    const double el = now() - t0;
                    for (auto& t : ct) t.join();
                    std::printf("%-8s %-8s cards %d%s: ", iq::name(type), mode ? "copied" : "in place", which, cpu ? " + CPU" : "      ");
                    double sum = 0;
                    for (int d = 0; d < nd; ++d)
                        if (which >> d & 1) std::printf("card %d %5.1f GB/s (%5.0f us a layer)  ", d, rate[d], layer_us[d]), sum += rate[d];
                    std::printf("cards %5.1f GB/s", sum);
                    if (cpu) std::printf("  CPU %5.1f GB/s", (double) cpu_bytes.load() / el / 1e9);
                    std::printf("\n");
                    std::fflush(stdout);
                }
    }
    CK(cudaFreeHost(host));
    return 0;
}
