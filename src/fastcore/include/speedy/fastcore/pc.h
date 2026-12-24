#pragma once
// One description of a PC: what every unit plans from. No CUDA here. pc_probe.cpp fills it from the driver and the system; the text form (JSON,
// one line) is for tests and for reports of faults, so it holds nothing that names a person or a computer: no serial numbers, no paths, no user.
//   {"system": "linux", "cards": [{"name": "...", "total": bytes, "free": bytes, "generation": 8.6, "link_gbps": 24.8, "display": false}, ...],
//    "direct": [[-1, 1], [1, -1]], "ram": {"total": bytes, "free": bytes, "commit_left": bytes, "limit": bytes, "limit_used": bytes}, "disk_free": bytes}
// What a text leaves out is not known (-1), and a plan then says so or takes the usual value.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "speedy/fastcore/json.h"

namespace fc_pc {

struct Card {
    int number = 0;            // in the order the program sees them (CUDA's); -1: hidden from it by CUDA_VISIBLE_DEVICES
    std::string name;
    double total = 0, free = -1;    // bytes
    double generation = 0;     // compute capability: 7.5 = RTX 20, 8.6 = RTX 30, 8.9 = RTX 40, 12.0 = RTX 50; 0: not known
    double link_gbps = 0;      // host memory to the card at most, GB/s by the slot's generation and lanes; 0: not known
    bool display = false;      // drives a monitor
    double left() const { return free >= 0 ? free : total; }
};
struct Pc {
    std::string system = "linux";                // "linux", "windows"; another word: a system without this engine
    std::vector<Card> cards;
    std::vector<std::vector<int>> direct;        // [a][b]: card a reads card b's memory: 1 yes, 0 no, -1 not known (the driver's word; the engine checks the data itself)
    double ram_total = 0, ram_free = 0;          // bytes; 0: not known. free: what programs can still get (Linux: MemAvailable)
    double commit_left = -1;                     // Windows: what programs may still ask for (RAM + page file); -1: no such limit
    double ram_limit = 0, ram_limit_used = 0;    // of a container or service; 0: none
    double disk_free = -1;                       // where the model or the stored chats lie; -1: not known
    // bytes programs can still get: within the commit limit and a container's
    double ram_usable() const {
        const double v = commit_left >= 0 ? std::min(ram_free, commit_left) : ram_free;
        return ram_limit > 0 ? std::min(v, std::max(0.0, ram_limit - ram_limit_used)) : v;
    }
    bool windows() const { return system == "windows"; }
    std::vector<Card> visible() const {
        std::vector<Card> v;
        for (const Card& c : cards) if (c.number >= 0) v.push_back(c);
        return v;
    }
    // do all of these cards (positions in `cards`) reach each other? 1, 0, -1 not known
    int all_direct(const std::vector<int>& at) const {
        int r = 1;
        for (int a : at) for (int b : at) if (a != b) {
            const int x = a < (int)direct.size() && b < (int)direct[a].size() ? direct[a][b] : -1;
            if (x == 0) return 0;
            if (x < 0) r = -1;
        }
        return r;
    }
};

// ---- text
inline std::string text_of(double v) {           // the shortest text that reads back as the same number
    if (!std::isfinite(v)) return "null";
    char b[40];
    for (int digits : {15, 17}) {
        snprintf(b, sizeof b, "%.*g", digits, v);
        if (strtod(b, nullptr) == v) break;
    }
    return b;
}
inline std::string text_of(const std::string& s) {
    std::string t = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') t += '\\', t += c;
        else if (c == '\n') t += "\\n";
        else t += (unsigned char)c < 0x20 ? ' ' : c;
    }
    return t + "\"";
}
inline std::string to_json(const Pc& p) {
    std::string s = "{\"system\": " + text_of(p.system) + ", \"cards\": [";
    for (size_t i = 0; i < p.cards.size(); i++) {
        const Card& c = p.cards[i];
        s += std::string(i ? ", " : "") + "{\"name\": " + text_of(c.name) + ", \"total\": " + text_of(c.total) + ", \"free\": " + text_of(c.free) + ", \"generation\": " + text_of(c.generation) +
             ", \"link_gbps\": " + text_of(c.link_gbps) + ", \"display\": " + (c.display ? "true" : "false") + (c.number < 0 ? ", \"hidden\": true" : "") + "}";
    }
    s += "], \"direct\": [";
    for (size_t a = 0; a < p.direct.size(); a++) {
        s += a ? ", [" : "[";
        for (size_t b = 0; b < p.direct[a].size(); b++) s += (b ? ", " : "") + std::to_string(p.direct[a][b]);
        s += "]";
    }
    return s + "], \"ram\": {\"total\": " + text_of(p.ram_total) + ", \"free\": " + text_of(p.ram_free) + ", \"commit_left\": " + text_of(p.commit_left) + ", \"limit\": " + text_of(p.ram_limit) +
           ", \"limit_used\": " + text_of(p.ram_limit_used) + "}, \"disk_free\": " + text_of(p.disk_free) + "}";
}
namespace detail {
inline double number(const Json& o, const char* key, double none) { return o.has(key) && o[key].type == Json::Num ? o[key].f() : none; }
inline bool yes(const Json& o, const char* key) { return o.has(key) && o[key].type == Json::Bool && o[key].b; }
}
// throws std::runtime_error with the reason
inline Pc from_json(const Json& j) {
    using detail::number;
    if (j.type != Json::Obj) throw std::runtime_error("a description of a PC is a JSON object");
    Pc p;
    if (j.has("system")) p.system = j["system"].str;
    if (j.has("cards")) for (const Json& c : j["cards"].arr) {
        Card k;
        if (c.type != Json::Obj) throw std::runtime_error("cards: a list of objects");
        k.number = detail::yes(c, "hidden") ? -1 : (int)p.visible().size();
        if (c.has("name")) k.name = c["name"].str;
        k.total = number(c, "total", 0), k.free = number(c, "free", -1), k.generation = number(c, "generation", 0), k.link_gbps = number(c, "link_gbps", 0), k.display = detail::yes(c, "display");
        if (!(k.total > 0)) throw std::runtime_error("card " + std::to_string(p.cards.size() + 1) + ": \"total\", its memory in bytes, is needed");
        p.cards.push_back(k);
    }
    if (j.has("direct")) for (const Json& row : j["direct"].arr) {
        p.direct.emplace_back();
        for (const Json& x : row.arr) p.direct.back().push_back((int)x.num);
    }
    if (j.has("ram")) {
        const Json& r = j["ram"];
        p.ram_total = number(r, "total", 0), p.ram_free = number(r, "free", p.ram_total), p.commit_left = number(r, "commit_left", -1);
        p.ram_limit = number(r, "limit", 0), p.ram_limit_used = number(r, "limit_used", 0);
    }
    p.disk_free = number(j, "disk_free", -1);
    return p;
}

// GB/s that a card gets from host memory through a slot of this generation and so many lanes (generation 4 x 16: 24.8, measured; the others by their rate)
inline double slot_gbps(int generation, int lanes) {
    const double lane[] = {0, 0.19, 0.39, 0.78, 1.55, 3.1, 6.2};
    return generation < 1 || lanes < 1 ? 0 : lane[std::min(generation, 6)] * lanes;
}

// This PC. It asks the driver's monitoring library and the system only: no context on a card, no memory of it. disk: a path on the disk that counts ("": left out)
Pc read(const std::string& disk = "");
}  // namespace fc_pc
