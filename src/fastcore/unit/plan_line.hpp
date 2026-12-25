// `speedy --plan [--json]`: what a unit would do on this PC, or on one that a file describes, without a model and without a card in use.
//   --pc FILE     a description of a PC (include/speedy/fastcore/pc.h; `speedy --pc-info` prints this one's); -: one per line from standard input, one answer a line
//   --max-context N, --batch N (chats at once), --chat-context N, --pool-tokens N|auto, --gpu-ids 0,1, --split 0.7,0.3, --bits 4|6 (per expert weight), --kv ram|card, --quant NAME
// A description may bring its own wishes: {"system": ..., "wishes": {"max-context": 262144, "bits": 6}}. Ends with 0: it runs, 1: it cannot, 2: the question is wrong.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "speedy/fastcore/pc.h"

namespace plan_line {
struct Asked : std::map<std::string, std::string> {      // the wishes by the option's name without its dashes
    bool has(const char* k) const { return count(k) != 0; }
    std::string text(const char* k, const std::string& none = "") const { const auto i = find(k); return i == end() ? none : i->second; }
    long long number(const char* k, long long none) const { return has(k) ? std::atoll(at(k).c_str()) : none; }
    std::vector<double> list(const char* k) const {
        std::vector<double> v;
        const std::string s = text(k);
        for (size_t a = 0; a < s.size();) { const size_t e = std::min(s.find(',', a), s.size()); v.push_back(std::atof(s.substr(a, e - a).c_str())), a = e + 1; }
        return v;
    }
    std::vector<int> cards() const { const std::vector<double> v = list("gpu-ids"); return {v.begin(), v.end()}; }
};
struct Answer {                                          // a JSON object in the making
    std::string s = "{";
    bool ok = false;
    Answer& raw(const char* k, const std::string& v) { s += std::string(s.size() > 1 ? ", " : "") + "\"" + k + "\": " + v; return *this; }
    Answer& put(const char* k, const std::string& v) { return raw(k, fc_pc::text_of(v)); }
    Answer& put(const char* k, const char* v) { return put(k, std::string(v)); }
    Answer& put(const char* k, bool v) { return raw(k, v ? "true" : "false"); }
    Answer& put(const char* k, double v) { return raw(k, fc_pc::text_of(v)); }
    Answer& put(const char* k, int v) { return raw(k, std::to_string(v)); }
    Answer& put(const char* k, long long v) { return raw(k, std::to_string(v)); }
    template <class T> Answer& put(const char* k, const std::vector<T>& v) {
        std::string t = "[";
        for (const T& x : v) { if (t.size() > 1) t += ", "; if constexpr (std::is_same_v<T, int>) t += std::to_string(x); else t += fc_pc::text_of(x); }
        return raw(k, t + "]");
    }
    std::string done() const { return s + "}"; }
};
using Unit = Answer (*)(const fc_pc::Pc&, const Asked&);

inline bool asked(int argc, char** argv) {
    for (int i = 1; i < argc; i++) if (!std::strcmp(argv[i], "--plan") || !std::strcmp(argv[i], "--pc-info")) return true;
    return false;
}
inline void take_wishes(const Json& j, Asked& w) {
    if (!j.has("wishes")) return;
    for (const auto& [k, v] : j["wishes"].obj) {
        std::string t = v.type == Json::Str ? v.str : v.type == Json::Bool ? (v.b ? "1" : "0") : "";
        if (v.type == Json::Num) t = fc_pc::text_of(v.num);
        for (const Json& x : v.arr) t += (t.empty() ? "" : ",") + fc_pc::text_of(x.num);
        w[k] = t;
    }
}
inline void show(const Json& j, const std::string& before) {      // the answer for people
    for (const auto& [k, v] : j.obj) {
        if (v.type == Json::Obj) { std::printf("%s%s:\n", before.c_str(), k.c_str()), show(v, before + "  "); continue; }
        std::string t = v.type == Json::Str ? v.str : v.type == Json::Bool ? (v.b ? "yes" : "no") : v.type == Json::Num ? fc_pc::text_of(v.num) : "";
        if (v.type == Json::Num && std::fabs(v.num) >= 1e8) { char b[40]; std::snprintf(b, sizeof b, "%.1f GB", v.num / 1e9), t = b; }
        for (const Json& x : v.arr) t += (t.empty() ? "" : ", ") + (x.type == Json::Str ? x.str : fc_pc::text_of(x.num));
        if (!t.empty()) std::printf("%s%s: %s\n", before.c_str(), k.c_str(), t.c_str());
    }
}
inline int answer(int argc, char** argv, Unit unit) {
    Asked base;
    bool json = false, only_pc = false;
    std::string pc;
    static const char* const known[] = {"max-context", "batch", "chat-context", "pool-tokens", "gpu-ids", "split", "bits", "kv", "quant", "kv-heads-b", "drafts", "pictures", "model", "family", "native", "ctx"};
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--plan") continue;
        if (a == "--json") { json = true; continue; }
        if (a == "--pc-info") { only_pc = true; continue; }
        if (i + 1 >= argc) { std::fprintf(stderr, "--plan: %s needs a value\n", a.c_str()); return 2; }
        const std::string v = argv[++i];
        if (a == "--pc") { pc = v; continue; }
        bool ok = false;
        for (const char* k : known) ok = ok || a == std::string("--") + k;
        if (!ok) { std::fprintf(stderr, "--plan does not know %s\n", a.c_str()); return 2; }
        base[a == "--ctx" ? "max-context" : a.substr(2)] = v;
    }
    const auto one = [&](const std::string& text) {
        Asked w = base;
        fc_pc::Pc p;
        try {
            if (text.empty()) p = fc_pc::read(base.has("model") ? base.at("model") : ".");
            else { const Json j = Json::parse(text); p = fc_pc::from_json(j), take_wishes(j, w); }
            if (only_pc) { std::printf("%s\n", fc_pc::to_json(p).c_str()); return 0; }
            Answer r = unit(p, w);
            if (text.empty()) r.raw("pc", fc_pc::to_json(p));
            if (json) std::printf("%s\n", r.done().c_str());
            else show(Json::parse(r.done()), "");
            return r.ok ? 0 : 1;
        } catch (const std::exception& x) {
            if (json) std::printf("%s\n", Answer{}.put("ok", false).put("wrong", x.what()).done().c_str());
            std::fprintf(stderr, "--plan: %s\n", x.what());
            return 2;
        }
    };
    if (pc == "-") {
        int rc = 0;
        for (std::string line; std::getline(std::cin, line);) if (!line.empty()) rc = std::max(rc, one(line)), std::fflush(stdout);
        return rc;
    }
    if (pc.empty()) return one("");
    std::ifstream f(pc, std::ios::binary);
    if (!f) { std::fprintf(stderr, "--plan: cannot read %s\n", pc.c_str()); return 2; }
    const std::string text{std::istreambuf_iterator<char>(f), {}};
    return one(text.empty() ? "{" : text);
}
}  // namespace plan_line
