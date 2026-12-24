// A part of a card's processors for one worker (card_share.hpp)
#include "speedy/fastcore/card_share.hpp"

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

#include "speedy/fastcore/options.hpp"
#include "speedy/fastcore/os.hpp"

namespace speedy::fastcore {
namespace {

template <class F>
bool look_up(const char* name, int version, F* f, std::string* why = nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, version, cudaEnableDefault, &found);
    const bool ok = e == cudaSuccess && found == cudaDriverEntryPointSuccess && p;
    if (!ok) {
        if (why) *why = std::string(name) + " not available (" + cudaGetErrorString(e) + ", query " + std::to_string((int)found) + ")";
        (void)cudaGetLastError();
        p = nullptr;
    }
    *f = reinterpret_cast<F>(p);
    return ok;
}

struct Driver {
    PFN_cuDeviceGetDevResource_v12040 of_device;
    PFN_cuDevSmResourceSplitByCount_v12040 split;
    PFN_cuDevResourceGenerateDesc_v12040 describe;
    PFN_cuGreenCtxCreate_v12040 create;
    PFN_cuGreenCtxStreamCreate_v12050 stream;
    std::string missing;  // "" when all are there
};
const Driver& driver() {
    static const Driver d = [] {
        constexpr int v = 12050;
        Driver x{};
        (void)(look_up("cuDeviceGetDevResource", v, &x.of_device, &x.missing) && look_up("cuDevSmResourceSplitByCount", v, &x.split, &x.missing) &&
               look_up("cuDevResourceGenerateDesc", v, &x.describe, &x.missing) && look_up("cuGreenCtxCreate", v, &x.create, &x.missing) &&
               look_up("cuGreenCtxStreamCreate", v, &x.stream, &x.missing));
        return x;
    }();
    return d;
}

void must(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    static const PFN_cuGetErrorName_v6000 name_of = [] { PFN_cuGetErrorName_v6000 f; look_up("cuGetErrorName", 6000, &f); return f; }();
    const char* name = nullptr;
    if (name_of) name_of(r, &name);
    throw std::runtime_error(std::string("fastcore: green contexts: ") + what + ": " + (name ? name : std::to_string((int)r)));
}

// `parts` contexts of `each` processors; *all: how many the card has
std::vector<CardShare> cut(int device, unsigned parts, unsigned (*each)(unsigned all, int arg), int arg, unsigned* all) {
    const Driver& d = driver();
    CUdevice dev;
    must(cuDeviceGet(&dev, device), "device");
    CUdevResource whole{}, rest{};
    must(d.of_device(dev, &whole, CU_DEV_RESOURCE_TYPE_SM), "processors of the device");
    *all = whole.sm.smCount;
    std::vector<CUdevResource> piece(parts);
    unsigned got = parts;
    must(d.split(piece.data(), &got, &whole, &rest, 0, each(*all, arg)), "split");
    if (got != parts) throw std::runtime_error("fastcore: green contexts: " + std::to_string(got) + " of " + std::to_string(parts) + " partitions");
    std::vector<CardShare> out;
    for (CUdevResource& r : piece) {
        CUdevResourceDesc desc;
        CUgreenCtx ctx;
        must(d.describe(&desc, &r, 1), "description");
        must(d.create(&ctx, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM), "create");
        out.push_back({ctx, (int)r.sm.smCount});
    }
    return out;
}

// Contexts live as long as the process, a worker loaded again gets the same ones
struct Cards {
    std::mutex mu;
    std::map<int, int> ranks;                             // workers of the split per card
    std::map<int, std::vector<CardShare>> shares;         // theirs, given out in turn
    std::map<int, size_t> turn;
    std::map<int, CardShare> for_tests;
    std::map<std::pair<int, int>, CardShare> for_prompts;  // {card, processors left}
};
Cards& cards() { static Cards* const c = new Cards; return *c; }

}  // namespace

cudaStream_t CardShare::stream(unsigned flags, int priority) const {
    CUstream s;
    must(driver().stream(&s, static_cast<CUgreenCtx>(context), flags, priority), "stream");
    return s;
}

void set_card_ranks(const std::vector<int>& devices) {
    Cards& c = cards();
    std::lock_guard<std::mutex> hold(c.mu);
    c.ranks.clear();
    for (const int d : devices) c.ranks[d]++;
}

CardShare share_for_rank(int device) {
    Cards& c = cards();
    std::lock_guard<std::mutex> hold(c.mu);
    const auto known = c.ranks.find(device);
    const int ranks = known == c.ranks.end() ? 1 : known->second;
    if (ranks < 2) {  // a card with fewer processors, for tests: kernels pick their shapes by this number
        static const int fewer = env_int("SPEEDY_FC_TEST_GREEN_SMS", 0);
        if (fewer <= 0) return {};
        if (!driver().missing.empty()) throw std::runtime_error("fastcore: SPEEDY_FC_TEST_GREEN_SMS needs green contexts: " + driver().missing);
        const auto [at, first] = c.for_tests.try_emplace(device);
        unsigned all;
        if (first) at->second = cut(device, 1, [](unsigned, int n) { return (unsigned)n; }, fewer, &all)[0];
        return at->second;
    }
    const std::string who = "fastcore: GPU" + std::to_string(device) + " holds " + std::to_string(ranks) + " TP ranks (a card listed twice)";
    if (fc_os::windows_rules() && !options().shared_card_on_windows)
        throw std::runtime_error(who + ": on Windows (WDDM) such ranks stall in their first step, with green contexts or without. List each "
                                       "card once (SPEEDY_FC_WIN_SHARED_CARD=1 tries it anyway)");
    if (!options().split_shared_card) return {};
    if (!driver().missing.empty())
        throw std::runtime_error(who + ", which needs green contexts (driver >= 12.5): " + driver().missing +
                                 ". List each card once, or set SPEEDY_FC_GREEN_SPLIT=0 to run without them (may deadlock).");
    std::vector<CardShare>& shares = c.shares[device];
    if (shares.empty()) {
        unsigned all;
        shares = cut(device, (unsigned)ranks, [](unsigned n, int k) { return (n / (unsigned)k) & ~1u; }, ranks, &all);
        fprintf(stderr, "[fastcore] GPU%d holds %d TP ranks: green contexts of %d SMs each (SPEEDY_FC_GREEN_SPLIT=0: off)\n", device, ranks,
                shares[0].processors);
    }
    return shares[c.turn[device]++ % shares.size()];
}

CardShare share_for_prompts(int device, int leave) {
    Cards& c = cards();
    std::lock_guard<std::mutex> hold(c.mu);
    const auto [at, first] = c.for_prompts.try_emplace({device, leave});
    if (!first) return at->second;
    try {
        if (!driver().missing.empty()) throw std::runtime_error(driver().missing);
        unsigned all;
        at->second = cut(device, 1, [](unsigned n, int k) { return (n - std::min((unsigned)k, n / 2)) & ~1u; }, leave, &all)[0];
        fprintf(stderr, "[fastcore] D3: the C worker on GPU%d runs on %d of %u SMs while TP ranks decode, %u kept for them (SPEEDY_FC_CP_SMRES=%d)\n",
                device, at->second.processors, all, all - at->second.processors, leave);
    } catch (const std::exception& e) {
        fprintf(stderr, "[fastcore] D3: SPEEDY_FC_CP_SMRES=%d ignored on GPU%d: %s\n", leave, device, e.what());
    }
    return at->second;
}

}  // namespace speedy::fastcore
