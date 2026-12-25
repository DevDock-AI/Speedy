// The card's side of the experts on the processor (kernels_host.cuh), compiled as C++ and run thread by thread (muse_cpu/cuda_runtime.h), with
// the real workers behind it: which jobs leave the list, the rows and weights the host gets, the sums added afterwards, and forty
// layers queued at once as in a step. No card, no model.
#include <cuda_runtime.h>

#include "../../src/fastcore/host_experts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

constexpr int H = 2048, MAXM = 32, NE = 256, NGRP = 4, RROWS = 272, HC = 4;
struct __half { uint16_t bits; };
struct MoeJob { const uint4* gq; const __half* gs; const uint4* dq; const __half* ds; };
inline unsigned __ballot_sync(unsigned, bool on) {
    unsigned all = 0, bit = on ? 1u << (threadIdx.x & 31) : 0u;
    for (int o = 1; o < 32; o <<= 1) bit |= muse_cpu::shuffle(bit, o);
    all = bit;
    return all;
}
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void fc_st_release_sys(unsigned* p, unsigned v) { std::atomic_ref<unsigned>(*p).store(v, std::memory_order_release); }
inline unsigned fc_ld_acquire_sys(unsigned* p) { return std::atomic_ref<unsigned>(*p).load(std::memory_order_acquire); }
inline float4 __ldcg(const float4* p) { return *p; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
#define FC_WD_POLL(ws, site, peer, want, seen) ((void)(ws), (void)(want), muse_cpu::breathe())
inline unsigned long long host_clock() { return (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count(); }
#include "../../src/fastcore/kernels_host.cuh"

static int bad = 0;
#define EXPECT(c) do { if (!(c)) { if (bad++ < 20) printf("line %d: %s\n", __LINE__, #c); } } while (0)

static std::mt19937 rng(3);
static const size_t kBytes = fc_host::kForm6Reference.bytes(H);
constexpr int kCold = 10;  // groups of a layer in host memory

struct Step {  // one layer's buffers on the card
    int m, n;
    std::vector<MoeJob> jobs, jobs0;
    std::vector<float> jw, jw0;
    std::vector<uint16_t> xh;
    std::vector<float4> part;
    int njobs;
    std::vector<int> host;  // jobs that read host memory, in order
    float base(int r, int c) const { return (float)(r * 100 + c % 7); }
    Step(int m_, int n_, const char* cold) : m(m_), n(n_), jobs(n_), jw((size_t)n_ * MAXM, -5.f), xh((size_t)m_ * H), part((size_t)m_ * H / 4), njobs(n_) {
        static uint4 elsewhere[64];
        for (int j = 0; j < n; j++) {
            const bool is_cold = rng() % 3 != 0;
            jobs[j].gq = is_cold ? (const uint4*)(cold + rng() % kCold * kBytes) : &elsewhere[rng() % 64];
            // an INT8 record carries bit 0; the first bytes past the layer's groups belong to another layer
            if (!is_cold && rng() % 4 == 0) jobs[j].gq = (const uint4*)((uintptr_t)jobs[j].gq | 1);
            if (!is_cold && rng() % 4 == 0) jobs[j].gq = (const uint4*)(cold + kCold * kBytes);
            jobs[j].gs = (const __half*)(uintptr_t)(j + 1);
            jobs[j].dq = nullptr, jobs[j].ds = nullptr;
            if (is_cold) host.push_back(j);
            for (int r = 0; r < m; r++) jw[(size_t)j * MAXM + r] = rng() % 2 ? 0.f : (float)(1 + rng() % 50) / 100;
        }
        for (auto& h : xh) h = (uint16_t)((rng() & 0x83ff) | (8 + rng() % 8) << 10);
        if (rng() % 3 == 0) std::fill_n(xh.begin() + 128, 64, (uint16_t)0);  // 64 columns of nothing
        for (int r = 0; r < m; r++) for (int c = 0; c < H; c++) ((float*)part.data())[(size_t)r * H + c] = base(r, c);
        jobs0 = jobs, jw0 = jw;
    }
};
static void post(cudaStream_t st, Step& s, const char* cold, int layer, HostWords* w, fc_host::HostExchange* e) {
    muse_cpu::launch(st, 1, kHostPostThreads, k_host_post, s.jobs.data(), &s.njobs, s.jw.data(), (const __half*)s.xh.data(), s.m, cold, kCold, kBytes, layer, w, e);
}
static void join(cudaStream_t st, Step& s, int layer, HostWords* w, fc_host::HostExchange* e) {
    muse_cpu::launch(st, s.m, kHostJoinThreads, k_host_join, (float*)s.part.data(), w, layer, e);
}
static int expected(const Step& s, const HostWords& w) {
    const int all = (int)s.host.size(), t = std::min(all, (int)(w.rule.base + w.rule.slope * (float)all));
    return t < w.rule.at_least || !(w.rule.layers >> 5 & 1) ? 0 : t;
}
// the host's jobs: the last ones
static std::vector<int> for_host(const Step& s, int take) { return {s.host.end() - take, s.host.end()}; }
static void list_is_right(const Step& s, const std::vector<int>& taken) {
    std::vector<int> left;
    for (int j = 0; j < s.n; j++) if (std::find(taken.begin(), taken.end(), j) == taken.end()) left.push_back(j);
    EXPECT(s.njobs == s.n - (int)taken.size() && (int)left.size() == s.njobs);
    for (size_t j = 0; j < left.size(); j++) {
        EXPECT(s.jobs[j].gq == s.jobs0[left[j]].gq && s.jobs[j].gs == s.jobs0[left[j]].gs);
        EXPECT(!memcmp(&s.jw[j * MAXM], &s.jw0[(size_t)left[j] * MAXM], MAXM * 4));
    }
}
int main() {
    std::vector<uint32_t> memory((kCold + 1) * kBytes / 4);
    for (auto& v : memory) v = rng();
    const auto scales = [&](size_t at, size_t n) { for (size_t i = 0; i < n; i++) ((uint16_t*)((char*)memory.data() + at))[i] = (uint16_t)(7 << 10 | (rng() & 1023)); };
    const size_t gate = (size_t)256 * H / 2, down = (size_t)128 * H / 2;
    for (int g = 0; g <= kCold; g++) scales(g * kBytes + gate, 256 * H / 128), scales(g * kBytes + gate + 512 * (H / 128) + down, H);
    const char* cold = (const char*)memory.data();

    auto e = std::make_unique<fc_host::HostExchange>();
    memset((void*)e.get(), 0, sizeof *e);
    std::atomic<int> layers{0};
    fc_host::Pool pool(*fc_host::form_for(4), H, e.get(), 4, [&](int layer, int n) { layers |= 1 << layer % 31; return cold + (size_t)n * kBytes; });
    EXPECT(pool.measure(0, {0, 1}, 2, 1) > 0);
    HostWords w{};
    w.post = e->posted;
    cudaStream_t st;
    cudaStreamCreate(&st);

    // one layer at a time, looked at in between
    for (int round = 0; round < 60; round++) {
        Step s(1 + round % 8, round % 10 == 9 ? 260 : (int)(rng() % 30), cold);
        if (s.n > 200) for (size_t j = 12; j < s.host.size(); j++) s.jobs[s.host[j]].gq = s.jobs0[s.host[j]].gq = nullptr;
        if (s.n > 200) s.host.resize(std::min<size_t>(s.host.size(), 12));
        w.rule = {(float)(round % 5), round % 4 == 0 ? 1.f : (float)(rng() % 257) / 256, 1 + round % 3, (unsigned)round, round % 7 == 6 ? ~(1ull << 5) : ~0ull};
        const int take = expected(s, w);
        const std::vector<int> taken = for_host(s, take);
        const unsigned before = e->posted;
        post(st, s, cold, 5, &w, e.get());
        cudaStreamSynchronize(st);
        EXPECT(w.taken == take && e->posted == before + (take > 0) && w.post == e->posted);
        list_is_right(s, taken);
        join(st, s, 5, &w, e.get());
        cudaStreamSynchronize(st);
        const fc_host::Report seen = fc_host::Report::of(e->report[5]);
        EXPECT(seen.stamp == (unsigned)round && seen.missed == (int)s.host.size() && seen.taken == take && seen.all_us >= seen.card_us && seen.all_us < 1e4);
        const float* part = (const float*)s.part.data();
        if (take) {
            EXPECT(e->groups == take && e->rows == s.m && e->layer == 5 && e->done == e->posted);
            for (int k = 0; k < take; k++) {
                const int j = taken[k];
                EXPECT((const char*)s.jobs0[j].gq == cold + e->group[k] * kBytes);
                for (int r = 0; r < 8; r++) EXPECT(e->weight[k][r] == (r < s.m ? s.jw0[(size_t)j * MAXM + r] : 0.f));
            }
            for (int r = 0; r < s.m; r++) EXPECT(!memcmp(e->x[r], &s.xh[(size_t)r * H], H * 2));
        }
        for (int r = 0; r < s.m; r++)
            for (int c = 0; c < H; c++) EXPECT(part[(size_t)r * H + c] == (take ? s.base(r, c) + e->sum[r][c] : s.base(r, c)));
    }

    // forty layers in the queue, nobody looks in between; then the same layers one by one must give the same
    w.rule = {0.5f, 0.6f, 2, 9, ~0ull};
    std::vector<Step> all;
    for (int l = 0; l < 40; l++) all.emplace_back(3, (int)(rng() % 24), cold);
    std::vector<Step> again = all;
    const long long before = pool.stats().layers;
    int posts = 0;
    for (int l = 0; l < 40; l++) post(st, all[l], cold, l, &w, e.get()), join(st, all[l], l, &w, e.get());
    cudaStreamSynchronize(st);
    for (int l = 0; l < 40; l++) {
        const int take = expected(all[l], w);
        posts += take > 0;
        list_is_right(all[l], for_host(all[l], take));
        post(st, again[l], cold, l, &w, e.get()), join(st, again[l], l, &w, e.get());
        cudaStreamSynchronize(st);
        EXPECT(!memcmp(all[l].part.data(), again[l].part.data(), all[l].part.size() * sizeof(float4)));
    }
    EXPECT(posts > 10 && pool.stats().layers == before + 2 * posts);
    cudaStreamDestroy(st);
    printf(bad ? "%d errors\n" : "ok, %d posts in the queue\n", bad ? bad : posts);
    return bad ? 1 : 0;
}
