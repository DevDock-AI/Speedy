// src/fastcore/mistral5_serve/main.cpp - the fast Mistral 5 engine behind Speedy's engine protocol (--serve), for two cards.
// It takes the start line of the model's other engine (engines/mistral5) as it is.  Where the fast one cannot run (one card, too
// little memory, a setting), the program starts again as that engine, with the same line:
//   SPEEDY_MISTRAL5_FAST=0 (never) | 1 (only the fast one: an error instead) | unset: the fast one where it fits
#include <cuda.h>

#define FC_MODEL Qwen4_35B                     // (sizes the shared loop asks for and this model does not use)
#define FC_PICTURES "mistral5_serve/pictures.hpp"
#include "other_engine_line.h"
#define FC_INFO " model=mistral5 shortest_first=1"
#include "../serve_loop_tmp.cpp"

#ifndef _WIN32
#include <unistd.h>
#endif

#ifndef SPEEDY_ENTRY
#define SPEEDY_ENTRY main
#else
extern "C" int SPEEDY_ENTRY(int argc, char** argv);
#endif

namespace {
int g_real_out = -1;
bool only_fast() { const char* v = std::getenv("SPEEDY_MISTRAL5_FAST"); return v && !std::strcmp(v, "1"); }

// this program again: `engine` names the part
[[noreturn]] void again(const char* engine, char** argv) {
#ifndef _WIN32
    std::vector<char*> keep;
    if (!std::strcmp(engine, "mistral5_nc")) keep = m5::other_engine_line(argv), argv = keep.data();
    fc_os::env_put("SPEEDY_ENGINE", engine);
    ::unsetenv("SPEEDY_FC_PROTO_FD");
    if (g_real_out >= 0) ::dup2(g_real_out, 1);
    std::fflush(nullptr);
    ::execv("/proc/self/exe", argv);
    std::fprintf(stderr, "[speedy] the program cannot start again: %s\n", std::strerror(errno));
#endif
    fc_os::leave(3);
}
int other(const std::string& why, char** argv) {
#if defined(_WIN32) || !defined(SPEEDY_ONE)
    std::fprintf(stderr, "[speedy] Mistral 5: the fast engine does not run here: %s\n", why.c_str());
    (void) argv;
    return 3;
#else
    if (only_fast()) {
        std::fprintf(stderr, "[speedy] Mistral 5: the fast engine does not run here (SPEEDY_MISTRAL5_FAST=1 allows no other): %s\n", why.c_str());
        return 3;
    }
    std::fprintf(stderr, "[speedy] Mistral 5: %s; the engine for one card and helper cards runs instead\n", why.c_str());
    again("mistral5_nc", argv);
#endif
}
std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> v;
    for (size_t a = 0; a < s.size();) {
        const size_t c = std::min(s.find(',', a), s.size());
        if (c > a) v.push_back(s.substr(a, c - a));
        a = c + 1;
    }
    return v;
}
}  // namespace

int SPEEDY_ENTRY(int argc, char** argv) {
    fc_os::process_begin();
#ifndef _WIN32
    g_real_out = ::dup(1);
#endif
    std::string model, cards, helper, why;
    int ctx = 131072, batch = 0, chat = 0, gpu_count = 0;
    bool serve = false, mtp = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") { serve = true; continue; }
        if (a.rfind("--", 0) != 0 || i + 1 >= argc || !std::strncmp(argv[i + 1], "--", 2)) continue;
        const std::string v = argv[++i];
        if (a == "--native" || a == "--model") model = v;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(v.c_str());
        else if (a == "--mtp-gguf") g_m5.mtp_model = v;
        else if (a == "--mtp") mtp = v != "0";
        else if (a == "--mtp-depth") mtp = v != "0";
        else if (a == "--mmproj") g_m5.mmproj = v;
        else if (a == "--gpu-ids") cards = v;
        else if (a == "--gpus") gpu_count = std::atoi(v.c_str());
        else if (a == "--peer-device") helper = v;
        else if (a == "--batch") batch = std::atoi(v.c_str());
        else if (a == "--chat-context") chat = std::atoi(v.c_str());
        else if (a == "--fast-drafts") g_m5.drafts = std::max(1, std::min(7, std::atoi(v.c_str())));
        else if (a == "--fast-lookup") g_m5.lookup = v != "0";
        else if (a == "--conversation-ram-gb") g_m5.archive_gb = std::atof(v.c_str());
        else if (a == "--conversation-disk") fc_os::env_put("SPEEDY_FC_DISK_CACHE", v);
        else if (a == "--conversation-disk-gb") fc_os::env_put("SPEEDY_FC_DISK_CACHE_GB", v);
        else if (a == "--conversation-disk-free-gb") fc_os::env_put("SPEEDY_FC_DISK_RESERVE_GB", v);
        // every other option is the other engine's
    }
    const char* sw = std::getenv("SPEEDY_MISTRAL5_FAST");
    if (sw && !std::strcmp(sw, "0")) return other("the fast engine is switched off (SPEEDY_MISTRAL5_FAST=0)", argv);
    if (!serve) return other("only --serve runs on the fast engine", argv);
    if (model.empty()) return other("no model file", argv);
    if (!mtp || g_m5.mtp_model.empty()) return other("the fast engine needs the draft model (--mtp-gguf)", argv);
    ctx = std::max(ctx, 4096);

    // ---- the two cards: those the line names, else the two largest; the larger one has to be the first
    int n = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&n) != CUDA_SUCCESS || n < 1) return other("no CUDA card", argv);
    std::vector<int> want;
    const bool set = std::getenv("SPEEDY_M5_CARDS_SET") != nullptr;   // the line's numbers are from before the change below
    if (!set) for (auto& w : words(cards + "," + helper)) { const int c = std::atoi(w.c_str()); if (c >= 0 && c < n && std::find(want.begin(), want.end(), c) == want.end()) want.push_back(c); }
    if (want.empty()) for (int i = 0; i < n && (gpu_count <= 0 || i < gpu_count); ++i) want.push_back(i);
    struct Card { int id; double gb; std::string uuid; };
    std::vector<Card> k;
    for (int c : want) {
        CUdevice d;
        size_t b = 0;
        CUuuid u;
        if (cuDeviceGet(&d, c) != CUDA_SUCCESS || cuDeviceTotalMem(&b, d) != CUDA_SUCCESS || cuDeviceGetUuid(&u, d) != CUDA_SUCCESS) continue;
        char t[48];
        const unsigned char* x = (const unsigned char*) u.bytes;
        std::snprintf(t, sizeof t, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15]);
        k.push_back({c, (double) b / 1073741824., t});
    }
    std::stable_sort(k.begin(), k.end(), [](const Card& a, const Card& b) { return a.gb > b.gb + 0.5; });
    if (k.size() < 2) return other("it needs two cards", argv);
    k.resize(2);
    char t[256];
    // measured on 20 + 10 GB: 12.5 GiB of dense weights and buffers and 15 KB a token; 44.6 GiB of routed experts, of which host memory holds what the cards have no room for
    const double vram = k[0].gb + k[1].gb - 2.0, ram = 44.6 + 12.5 + ctx * 15e3 / 1073741824. - vram, have = (double) fc_os::meminfo_kb("MemAvailable") / 1048576.;
    if (k[1].gb < 7.5) { std::snprintf(t, sizeof t, "the smaller card has %.1f GiB, the fast engine needs 8", k[1].gb); return other(t, argv); }
    if (have > 0 && have < std::max(ram, 0.0) + 6) { std::snprintf(t, sizeof t, "%.0f GiB of host memory are free, the fast engine needs %.0f", have, std::max(ram, 0.0) + 6); return other(t, argv); }
    if ((k[0].id != 0 || k[1].id != 1) && !set) {
#ifndef _WIN32
        fc_os::env_put("SPEEDY_M5_CARDS_SET", "1");
        fc_os::env_put("SPEEDY_M5_CARDS_WERE", std::getenv("CUDA_VISIBLE_DEVICES") ? std::getenv("CUDA_VISIBLE_DEVICES") : "");
        fc_os::env_put("CUDA_VISIBLE_DEVICES", k[0].uuid + "," + k[1].uuid);
        // the cards' numbers in the line mean the old order: this start takes the first two
        again("mistral5", argv);
#endif
    }
    if (g_m5.mmproj.size()) {                  // pictures work in what the experts leave free
        if (!std::getenv("M5_COLD_SPARE_GB")) fc_os::env_put("M5_COLD_SPARE_GB", "0.9");
    }
    g_m5.seats = std::max(1, batch), g_m5.chat = chat;
    // a pass over the prompt costs about 0.4 s however short it is (the experts come from host memory), so pieces of 2,048 would nearly double a read beside running replies
    const char* busy = std::getenv("SPEEDY_M5_BUSY_PREFILL");
    std::vector<std::string> line{"speedy", "--serve", "--model", model, "--devices", "0,1", "--max-context", std::to_string(ctx), "--prefill", "8192", "--busy-prefill", busy ? busy : "8192", "--eos", "2", "--turn-user", "3,-1"};
    if (batch > 1) for (const std::string& s : {std::string("--batch"), std::to_string(batch)}) line.push_back(s);
    if (chat > 0) for (const std::string& s : {std::string("--chat-context"), std::to_string(chat)}) line.push_back(s);
    if (!g_m5.mmproj.empty()) line.push_back("--vision");
    std::vector<char*> v;
    for (auto& s : line) v.push_back(s.data());
    std::fprintf(stderr, "[speedy] Mistral 5: the fast engine, on %s (%.0f GiB) and %s (%.0f GiB)\n", k[0].uuid.substr(0, 12).c_str(), k[0].gb, k[1].uuid.substr(0, 12).c_str(), k[1].gb);
    const int rc = serve_main((int) v.size(), v.data());
    if (const char* was = std::getenv("SPEEDY_M5_CARDS_WERE")) {
#ifndef _WIN32
        if (*was) fc_os::env_put("CUDA_VISIBLE_DEVICES", was); else ::unsetenv("CUDA_VISIBLE_DEVICES");
#endif
    }
    return other(rc == 3 ? "the fast engine did not start (the lines above say why)" : "the fast engine's start line was refused", argv);
}
