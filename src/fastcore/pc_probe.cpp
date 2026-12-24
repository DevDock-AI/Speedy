// This PC as fc_pc::Pc (pc.h): the cards from NVML, which every driver brings along on Linux and Windows, the rest from the system (os.hpp).
#include "speedy/fastcore/pc.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "speedy/fastcore/host_mem.h"
#include "speedy/fastcore/os.hpp"

namespace fc_pc {
namespace {
struct Nvml {
    using Dev = void*;
    struct Memory { unsigned long long total, free, used; };
    void* lib = nullptr;
    int (*init)() = nullptr;
    int (*count)(unsigned*) = nullptr;
    int (*at)(unsigned, Dev*) = nullptr;
    int (*name)(Dev, char*, unsigned) = nullptr;
    int (*uuid)(Dev, char*, unsigned) = nullptr;
    int (*memory)(Dev, Memory*) = nullptr;
    int (*capability)(Dev, int*, int*) = nullptr;
    int (*slot)(Dev, unsigned*) = nullptr;
    int (*lanes)(Dev, unsigned*) = nullptr;
    int (*display)(Dev, int*) = nullptr;
    int (*mode)(Dev, int*) = nullptr;
    int (*peer)(Dev, Dev, int, int*) = nullptr;
    template <class F> void get(F& f, const char* s) { f = (F)fc_os::library_symbol(lib, s); }
    Nvml() {
        lib = fc_os::library_open(fc_os::kNvmlFile);
        if (!lib) return;
        get(init, "nvmlInit_v2"), get(count, "nvmlDeviceGetCount_v2"), get(at, "nvmlDeviceGetHandleByIndex_v2"), get(name, "nvmlDeviceGetName"), get(uuid, "nvmlDeviceGetUUID");
        get(memory, "nvmlDeviceGetMemoryInfo"), get(capability, "nvmlDeviceGetCudaComputeCapability"), get(slot, "nvmlDeviceGetMaxPcieLinkGeneration");
        get(lanes, "nvmlDeviceGetCurrPcieLinkWidth"), get(display, "nvmlDeviceGetDisplayActive"), get(mode, "nvmlDeviceGetDisplayMode"), get(peer, "nvmlDeviceGetP2PStatus");
    }
};
// CUDA_VISIBLE_DEVICES: the places of its cards in NVML's list. Numbers are taken as nvidia-smi's (CUDA_DEVICE_ORDER=PCI_BUS_ID, which Speedy's configs set); CUDA stops at the
// first entry it cannot find
std::vector<int> seen_by_cuda(const char* list, const std::vector<std::string>& uuid) {
    std::vector<int> v;
    if (!list) {
        for (int i = 0; i < (int)uuid.size(); i++) v.push_back(i);
        return v;
    }
    const std::string s = list;
    for (size_t a = 0; a < s.size();) {
        const size_t e = std::min(s.find(',', a), s.size());
        const std::string w = s.substr(a, e - a);
        int k = -1;
        if (w.rfind("GPU-", 0) == 0) { for (int i = 0; i < (int)uuid.size() && k < 0; i++) if (uuid[i].rfind(w, 0) == 0) k = i; }
        else if (!w.empty() && w.find_first_not_of("0123456789") == std::string::npos) k = std::atoi(w.c_str());
        if (k < 0 || k >= (int)uuid.size() || std::find(v.begin(), v.end(), k) != v.end()) break;
        v.push_back(k);
        a = e + 1;
    }
    return v;
}
}  // namespace

Pc read(const std::string& disk) {
    Pc p;
    p.system = fc_os::windows_rules() ? "windows" : "linux";
    const Nvml n;
    std::vector<Nvml::Dev> dev;
    unsigned cards = 0;
    if (n.init && n.count && n.at && n.memory && n.init() == 0 && n.count(&cards) == 0) {
        std::vector<Card> all;
        std::vector<std::string> uuid;
        std::vector<Nvml::Dev> raw;
        for (unsigned i = 0; i < cards; i++) {
            Nvml::Dev d = nullptr;
            Nvml::Memory m{};
            if (n.at(i, &d) != 0) continue;
            Card c;
            char t[128] = "";
            if (n.name && n.name(d, t, sizeof t) == 0) c.name = t;
            char u[96] = "";
            if (n.uuid) (void)n.uuid(d, u, sizeof u);
            if (n.memory(d, &m) == 0) c.total = (double)m.total, c.free = (double)m.free;
            int a = 0, b = 0;
            if (n.capability && n.capability(d, &a, &b) == 0) c.generation = (a * 10 + b) / 10.0;
            unsigned g = 0, w = 0;
            if (n.slot && n.lanes && n.slot(d, &g) == 0 && n.lanes(d, &w) == 0) c.link_gbps = slot_gbps((int)g, (int)w);
            int on = 0;
            c.display = (n.display && n.display(d, &on) == 0 && on) || (n.mode && n.mode(d, &on) == 0 && on);
            all.push_back(c), uuid.push_back(u), raw.push_back(d);
        }
        std::vector<int> order = seen_by_cuda(std::getenv("CUDA_VISIBLE_DEVICES"), uuid);
        const size_t shown = order.size();
        for (int i = 0; i < (int)all.size(); i++) if (std::find(order.begin(), order.end(), i) == order.end()) order.push_back(i);
        for (size_t k = 0; k < order.size(); k++) {
            p.cards.push_back(all[order[k]]), dev.push_back(raw[order[k]]);
            p.cards.back().number = k < shown ? (int)k : -1;
        }
    }
    for (size_t a = 0; a < dev.size(); a++) {
        p.direct.emplace_back();
        for (size_t b = 0; b < dev.size(); b++) {
            int reads = -1, writes = -1;          // 0: can, another number: why not
            const bool known = a != b && n.peer && n.peer(dev[a], dev[b], 0, &reads) == 0 && n.peer(dev[a], dev[b], 1, &writes) == 0;
            p.direct.back().push_back(!known ? -1 : reads == 0 && writes == 0);
        }
    }
    p.ram_total = (double)fc_hostmem::total(), p.ram_free = (double)fc_os::meminfo_kb("MemAvailable") * 1024;
    if (const double c = (double)fc_os::meminfo_kb("CommitLeft") * 1024; c > 0) p.commit_left = c, p.ram_free = (double)fc_os::meminfo_kb("MemFree") * 1024;
    const fc_hostmem::CgroupMem g = fc_hostmem::cgroup_mem();
    p.ram_limit = g.limit, p.ram_limit_used = g.anon;
    if (!disk.empty()) p.disk_free = fc_os::disk_free(disk);
    return p;
}
}  // namespace fc_pc
