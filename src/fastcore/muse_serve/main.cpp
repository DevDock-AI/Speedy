// src/fastcore/muse_serve/main.cpp - Muse Glimmer 1.5 (30B, dense) behind Speedy's engine protocol (--serve), for two cards.
//   --model DIR (the INT4 folder) [--drafter DIR] --max-context N [--chat-context N] [--batch SEATS] [--pool-tokens N | auto] [--kv-heads-b 0|1|-1 (what fits)] [--drafts N] [--draft-trees 0|1] [--draft-repeats 0|1 (trees also take what the chat says again; no gain so far)] [--gpu-ids 0,1]
//   [--conversation-ram-gb N] [--conversation-disk DIR] [--conversation-disk-gb N] [--conversation-disk-free-gb N]
#define FC_PICTURES "muse_serve/pictures.hpp"
#define FC_INFO " model=muse shortest_first=1"
#include "../serve_loop_tmp.cpp"

#include "../muse/engine.h"
#include "setup.h"

#ifndef SPEEDY_ENTRY
#define SPEEDY_ENTRY main
#else
extern "C" int SPEEDY_ENTRY(int argc, char** argv);
#endif

int SPEEDY_ENTRY(int argc, char** argv) {
    fc_os::process_begin();
    std::string model, cards;
    int ctx = 200000;
    bool serve = false, chat = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") { serve = true; continue; }
        if (i + 1 >= argc) { std::fprintf(stderr, "[speedy] Muse: %s needs a value\n", a.c_str()); return 2; }
        const std::string v = argv[++i];
        if (a == "--model" || a == "--native") model = v;
        else if (a == "--drafter") g_muse.drafter = v;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(v.c_str());
        else if (a == "--chat-context") g_muse.chat = std::atoi(v.c_str()), chat = true;
        else if (a == "--batch") {
            g_muse.seats = std::atoi(v.c_str());
            if (g_muse.seats < 1 || g_muse.seats > muse::MAX_ROWS) { std::fprintf(stderr, "[speedy] Muse: --batch takes 1 to %d chats at once, not %s\n", muse::MAX_ROWS, v.c_str()); return 2; }
        }
        else if (a == "--pool-tokens") g_muse.pool = v == "auto" ? -1 : std::atoll(v.c_str());
        else if (a == "--kv-heads-b") g_muse.kv_b = std::atoi(v.c_str());
        else if (a == "--drafts") g_muse.drafts = std::max(0, std::min(muse::MAX_DRAFTS, std::atoi(v.c_str())));
        else if (a == "--draft-trees") g_muse.trees = std::atoi(v.c_str()) != 0;
        else if (a == "--draft-repeats") g_muse.repeats = std::atoi(v.c_str()) != 0;
        else if (a == "--gpu-ids") cards = v;
        else if (a == "--conversation-ram-gb") g_muse.ram_gb = std::atof(v.c_str());
        else if (a == "--conversation-disk") fc_os::env_put("SPEEDY_FC_DISK_CACHE", v);
        else if (a == "--conversation-disk-gb") fc_os::env_put("SPEEDY_FC_DISK_CACHE_GB", v);
        else if (a == "--conversation-disk-free-gb") fc_os::env_put("SPEEDY_FC_DISK_RESERVE_GB", v);   // what stays free on that disk
        else { std::fprintf(stderr, "[speedy] Muse: unknown option %s\n", a.c_str()); return 2; }
    }
    if (!serve || model.empty()) { std::fprintf(stderr, "[speedy] Muse: --serve --model DIR are needed\n"); return 2; }
    const std::vector<muse::Card> c = muse::cards(cards);
    if (c.size() < 2) { std::fprintf(stderr, "[speedy] Muse: it needs two cards\n"); return 3; }
    g_muse.chat = std::min(chat ? g_muse.chat : 1048576, ctx);      // the model knows no more positions
    std::vector<std::string> line{"speedy", "--serve", "--vision", "--model", model, "--devices", std::to_string(c[0].id) + "," + std::to_string(c[1].id), "--max-context", std::to_string(g_muse.chat), "--prefill", "8192",
                                  "--eos", "200001,200008", "--turn-user", "200022,1556", "--batch", std::to_string(g_muse.seats)};
    std::vector<char*> v;
    for (auto& s : line) v.push_back(s.data());
    std::fprintf(stderr, "[speedy] Muse: on %s (%.0f GiB) and %s (%.0f GiB)\n", c[0].name.c_str(), c[0].gb, c[1].name.c_str(), c[1].gb);
    return serve_main((int) v.size(), v.data());
}
