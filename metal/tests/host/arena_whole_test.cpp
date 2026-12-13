// metal/tests/host/arena_whole_test.cpp - the real expert arena (src/engine/stream.cpp) on Linux, without a GPU: a small
// made-up model, random routing, prompts in between, with STRATA_METAL_FULL_LAYERS off and on.  Plain memory stands in
// for Metal buffers.  At every place where the GPU would read an expert, its bytes are compared with the file.
// Exit 0 = every check passed.  Built by the root CMakeLists (STRATA_BUILD_TESTS, Linux).
#include "engine/full_layers.h"
#include "engine/stream.h"
#include "gguf_geometry.h"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <sys/sysctl.h>   // shim/: slow reads
#include <unistd.h>

namespace gguf { bool type_geometry(int, uint64_t&, uint64_t&) { return false; } }
namespace mtl {   // the parts of the runtime stream.cpp calls
Context::Context() : impl_(nullptr) {}
Context::~Context() {}
uint64_t Context::max_buffer_length() const { return 16ull << 30; }
uint64_t Context::recommended_working_set() const { return 25ull << 30; }
Buffer Context::alloc(size_t n) { Buffer b; b.ptr = std::aligned_alloc(16384, (n + 16383) / 16384 * 16384); b.bytes = n; return b; }
Buffer Context::wrap(void* p, size_t n) { Buffer b; b.ptr = p; b.bytes = n; return b; }
}  // namespace mtl

using namespace strata::metal_engine;

static constexpr int NL = 12, NE = 256, TOPK = 8;
static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; }
}
static uint32_t word(int l, int e, int k, uint64_t i) { return (uint32_t) (l * 2654435761u) ^ (uint32_t) (e * 40503u + k * 977u) ^ (uint32_t) (i * 16777619u); }
// 6 and 7 pages an expert: one size class with the default waste rule, two with whole layers on
static uint64_t slice(int l) { return (l < 7 ? 6 : 7) * 16384 / 3 / 16 * 16; }

struct Result { uint64_t hash = 1469598103934665603ull; uint64_t stops = 0, windows = 0, late_stops = 0; int targets = 0; };

static Result run(const gguf::File& f, bool on, double share, uint32_t seed) {
    setenv("STRATA_METAL_FULL_LAYERS", on ? "1" : "0", 1);
    Result r;
    mtl::Context cx;
    ExpertStream st;
    std::string err;
    g_slow_reads = false;
    std::vector<std::string> pre;
    uint64_t all = 0;
    for (int l = 0; l < NL; ++l) {
        pre.push_back("blk." + std::to_string(l) + ".");
        all += (uint64_t) NE * (on ? (l < 7 ? 6 : 7) : 7) * 16384;
    }
    if (!st.open(f, pre, err) || !st.make_arena(cx, (uint64_t) (share * (double) all), "/nonexistent", 576, err)) {
        check(false, "arena: " + err);
        return r;
    }
    r.targets = st.full_targets_n();
    g_slow_reads = true;
    const size_t region_n = 20u << 20;
    uint8_t* region = st.region(region_n);
    check(region != nullptr, "prompt region");
    std::mt19937 rng(seed);
    auto expert = [&] { const double u = std::uniform_real_distribution<>(0, 1)(rng); return (int) (NE * u * u * 0.9999); };
    auto gpu_reads = [&](int l, const std::vector<int32_t>& ids) {
        for (int e : ids) {
            const uint32_t c = st.smap_of(l, e);
            if (c == 0xFFFFFFFFu) { check(false, "layer " + std::to_string(l) + ": the GPU would read a missing expert"); continue; }
            const uint8_t* p = st.chunk((int) (c >> 28)).as<uint8_t>() + (uint64_t) (c & 0x0FFFFFFF) * 16384;
            const uint64_t n = slice(l);
            for (int k = 0; k < 3; ++k)
                for (const uint64_t i : {(uint64_t) 0, n / 8, n / 4 - 1}) {
                    uint32_t v;
                    std::memcpy(&v, p + k * n + i * 4, 4);
                    if (v != word(l, e, k, i)) check(false, "layer " + std::to_string(l) + " expert " + std::to_string(e) + ": wrong bytes");
                    r.hash = (r.hash ^ v) * 1099511628211ull;
                }
        }
    };
    std::vector<int> cuts(NL), oc, ol;
    for (int l = 0; l < NL; ++l) cuts[(size_t) l] = l;
    const int W = 600;
    for (int w = 0; w < W && failures < 10; ++w) {
        const bool prompt = w % 200 == 100;
        const int T = prompt ? 64 : 1 + w % 8;
        std::vector<std::vector<int32_t>> ids(NL);
        for (auto& x : ids) for (int i = 0; i < T * TOPK; ++i) x.push_back(expert());
        std::vector<float> pred((size_t) NL * 8 * 512);
        for (float& x : pred) x = (float) (rng() % 1000);
        oc = cuts;
        ol = cuts;
        if (prompt) {
            st.hold_region(true);
            std::memset(region, 0xEE, region_n);   // the prompt's own buffers
        }
        else if (st.full_on()) {
            needed_cuts(cuts, {}, st.begin_window(), st.ahead1() > 0, oc, ol);
            st.count_turns(oc.size());
        }
        // between two stops the GPU reads its layers while the background reads go on
        size_t s = 0;
        int from = 0;
        auto segment = [&](int to) { for (int l = from; l < to; ++l) gpu_reads(l, ids[(size_t) l]); from = to; };
        for (; s < ol.size(); ++s) {
            segment(ol[s]);
            st.at_layer(ol[s], T, TOPK, ids[(size_t) ol[s]].data(), prompt ? nullptr : pred.data() + (size_t) ol[s] * 8 * 512);
        }
        segment(NL);
        if (prompt) {
            st.hold_region(false);
        } else {
            ++r.windows;
            r.stops += oc.size();
            if (w >= W - 50) r.late_stops += oc.size();
        }
        if (w % 25 == 0) {
            st.quiesce();
            const std::string bad = st.check_invariants();
            check(bad.empty(), "arena after window " + std::to_string(w) + ": " + bad);
        }
    }
    st.quiesce();
    st.report(stderr);
    std::printf("  whole layers %s, arena %.1f%%: %d wanted, %.2f stops a window (last 50: %.2f)\n", on ? "on " : "off", 100 * share,
                r.targets, (double) r.stops / (double) r.windows, (double) r.late_stops / 50);
    return r;
}

int main() {
    char path[] = "/tmp/arena-whole-XXXXXX";
    const int fd = mkstemp(path);
    gguf::File f;
    f.path = path;
    uint64_t off = 0;
    std::vector<uint32_t> buf;
    const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    for (int l = 0; l < NL; ++l)
        for (int k = 0; k < 3; ++k) {
            gguf::Tensor t;
            t.name = "blk." + std::to_string(l) + "." + names[k];
            t.shape = {slice(l) / 4, 1, NE};
            t.offset = off;
            t.bytes = slice(l) * NE;
            for (int e = 0; e < NE; ++e) {
                buf.resize(slice(l) / 4);
                for (uint64_t i = 0; i < buf.size(); ++i) buf[i] = word(l, e, k, i);
                if (::write(fd, buf.data(), buf.size() * 4) != (ssize_t) (buf.size() * 4)) { std::puts("cannot write the test file"); return 1; }
            }
            off += t.bytes;
            f.tensors[t.name] = t;
        }
    ::close(fd);
    for (const uint32_t seed : {1u, 2u}) {
        const Result a = run(f, false, 0.99, seed), b = run(f, true, 0.99, seed), c = run(f, true, 1.001, seed), d = run(f, true, 0.90, seed);
        check(a.hash == b.hash && a.hash == c.hash && a.hash == d.hash, "the GPU reads the same bytes in every arm");
        check(a.targets == 0 && a.stops == a.windows * NL, "off: every layer stops");
        check(b.targets == NL - 2 && b.stops < a.stops / 2, "99%: two layers give way, fewer stops");
        check(c.targets == NL && c.late_stops == 0, "everything fits: no stop in the last 50 windows");
        check(d.targets == 0 && d.stops == a.stops, "90%: off, as without the switch");
    }
    ::unlink(path);
    std::printf("%s\n", failures ? "FAILED" : "all checks passed");
    return failures != 0;
}
