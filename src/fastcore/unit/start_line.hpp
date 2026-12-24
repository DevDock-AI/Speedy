// The start line of a unit's program: the options that mean the same for every unit, and the way to the server's loop. What only one model has stays in its main.cpp.
#pragma once
#include <cstdlib>
#include <string>
#include <vector>

#include "speedy/fastcore/os.hpp"

int serve_main(int argc, char** argv);           // serve_loop_tmp.cpp

// --conversation-disk DIR, -gb N (its size at most, 32), -free-gb N (what stays free on that disk); true: a was one of them
inline bool disk_option(const std::string& a, const std::string& v) {
    if (a == "--conversation-disk") fc_os::env_put("SPEEDY_FC_DISK_CACHE", v);
    else if (a == "--conversation-disk-gb") fc_os::env_put("SPEEDY_FC_DISK_CACHE_GB", v);
    else if (a == "--conversation-disk-free-gb") fc_os::env_put("SPEEDY_FC_DISK_RESERVE_GB", v);
    else return false;
    return true;
}

struct StartLine {
    std::string model, cards;                    // the model's file or folder; card numbers "0,1", empty: the unit chooses
    int ctx = 0, seats = 0, chat = 0;            // tokens of context; replies at once and the longest one chat may get, as given
    bool has_chat = false;
    double ram_gb = -1;                          // host memory for chats that wait; -1: from what is free

    bool take(const std::string& a, const std::string& v) {      // true: a was one of these
        if (a == "--model" || a == "--native") model = v;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(v.c_str());
        else if (a == "--gpu-ids") cards = v;
        else if (a == "--batch") seats = std::atoi(v.c_str());
        else if (a == "--chat-context") chat = std::atoi(v.c_str()), has_chat = true;
        else if (a == "--conversation-ram-gb") ram_gb = std::atof(v.c_str());
        else return disk_option(a, v);
        return true;
    }
};
inline int serve_line(std::vector<std::string> line) {
    std::vector<char*> v;
    for (auto& s : line) v.push_back(s.data());
    return serve_main((int) v.size(), v.data());
}
