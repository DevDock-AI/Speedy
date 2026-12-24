// What a chat repeats of itself: code that is edited, a file that goes into a tool call, names. No CUDA: tests/fastcore/muse_tree_test.cpp.
// The idea, all places with the same last two tokens vote for what came after them there, the longer the same text before the more, follows Sneo (MIT, Copyright (c) 2026 Oscar Santana, NOTICE).
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace muse {
struct Repeat {
    static constexpr int REACH = 32, PLACES = 24;         // tokens compared; places looked at, the latest first
    std::vector<int> text, last, before;       // last: by hash of a pair, where it is; before: the place of that hash before this one, -1: none
    static uint32_t hash(int a, int b) { return (uint32_t) ((((uint64_t) (uint32_t) a << 32 | (uint32_t) b) * 0x9e3779b97f4a7c15ull) >> 32); }
    void add(int t) {
        text.push_back(t);
        const int i = (int) text.size() - 1;
        if ((size_t) i >= last.size()) {       // twice as large
            last.assign(std::max<size_t>(1024, last.size() * 2), -1), before.clear();
            for (int k = 0; k <= i; k++) link(k);
        } else link(i);
    }
    void add(const std::vector<int>& v) { for (int t : v) add(t); }
    struct Vote { int id = -1, len = 0; float share = 0; };       // the token, the longest same text before it, its part of the votes
    // what comes after the text and the n tokens of `way` behind it
    Vote ask(const int* way, int n) const {
        const int m = (int) text.size(), size = m + n;
        auto at = [&](int i) { return i < m ? text[(size_t) i] : way[i - m]; };
        Vote r;
        if (size < 2 || last.empty()) return r;
        struct { int id, len; float w; } v[PLACES];
        int k = 0, seen = 0;
        float all = 0;
        const int a = at(size - 2), b = at(size - 1);
        for (int p = last[hash(a, b) & (last.size() - 1)]; p >= 0 && seen < PLACES; p = before[(size_t) p]) {
            if (p + 1 >= m || text[(size_t) p] != b || text[(size_t) p - 1] != a) continue;
            int len = 2;
            while (len < REACH && p >= len && text[(size_t) (p - len)] == at(size - 1 - len)) len++;
            int j = 0;
            while (j < k && v[j].id != text[(size_t) p + 1]) j++;
            if (j == k) v[k++] = {text[(size_t) p + 1], 0, 0.f};
            const float w = (float) (len * len);
            v[j].w += w, v[j].len = std::max(v[j].len, len), all += w, seen++;
        }
        for (int j = 0; j < k; j++) if (v[j].w > r.share * all) r = {v[j].id, v[j].len, v[j].w / all};
        return r;
    }
    // how often a vote is right, by the length of the same text, over about the last 32 votes of the class: 2 and 3 tokens, up to 7, up to 15, more
    float rate[4] = {.15f, .35f, .7f, .96f};
    static int kind(int len) { return len < 4 ? 0 : len < 8 ? 1 : len < 16 ? 2 : 3; }
    float chance(const Vote& v) const { return v.id < 0 ? 0.f : v.share * rate[kind(v.len)]; }
    bool sure(const Vote& v) const { return v.len >= 8 && chance(v) >= .8f; }
    void saw(int t) { if (const Vote v = ask(nullptr, 0); v.id >= 0) { float& r = rate[kind(v.len)]; r += ((float) (v.id == t) - r) / 32.f; } add(t); }      // a new token of the reply
private:
    void link(int i) { if (i < 1) { before.push_back(-1); return; } int& l = last[hash(text[(size_t) i - 1], text[(size_t) i]) & (last.size() - 1)]; before.push_back(l), l = i; }
};
}  // namespace muse
