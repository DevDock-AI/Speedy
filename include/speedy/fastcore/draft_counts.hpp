// What a reply's steps offered and took, as named fields behind the DONE and BDONE lines (docs/BATCHING.md).
#pragma once
#include <algorithm>
#include <string>

namespace speedy::fastcore {
constexpr int DRAFT_PLACES = 64;

struct DraftCounts {
    long long sum[5] = {0};                                  // steps, drafts of the draft layer, accepted, lookup drafts, accepted
    long long offered[DRAFT_PLACES] = {0}, taken[DRAFT_PLACES] = {0};      // steps by their number of drafts / of accepted drafts
    bool places = false;                                     // the engine counts the two above

    void add(bool lookup, int drafted, int emitted) {
        const int acc = std::max(0, emitted - 1), off = std::max(drafted, acc);
        sum[0]++;
        sum[lookup ? 3 : 1] += off;
        sum[lookup ? 4 : 2] += acc;
        offered[std::min(off, DRAFT_PLACES - 1)]++;
        taken[std::min(acc, DRAFT_PLACES - 1)]++;
    }
    // " steps=N drafts=OFFERED:TAKEN lookup=OFFERED:TAKEN", and with places " rows=N offered_at=A,B,.. taken_at=A,B,..":
    // number i counts the steps whose draft i + 1 was offered / taken
    std::string since(const DraftCounts& a) const {
        auto d = [&](int i) { return sum[i] - a.sum[i]; };
        auto two = [](long long x, long long y) { return std::to_string(x) + ":" + std::to_string(y); };
        std::string s = " steps=" + std::to_string(d(0)) + " drafts=" + two(d(1) + d(3), d(2) + d(4)) + " lookup=" + two(d(3), d(4));
        if (!places) return s;
        s += " rows=" + std::to_string(d(0) + d(1) + d(3));
        int top = DRAFT_PLACES - 1;
        while (top > 0 && offered[top] == a.offered[top]) top--;
        if (!top) return s;
        std::string of, ta;
        long long o = 0, t = 0;
        for (int i = DRAFT_PLACES - 1; i > 0; i--) {
            o += offered[i] - a.offered[i], t += taken[i] - a.taken[i];
            if (i > top) continue;
            of = std::to_string(o) + (i < top ? "," : "") + of;
            ta = std::to_string(t) + (i < top ? "," : "") + ta;
        }
        return s + " offered_at=" + of + " taken_at=" + ta;
    }
};
}  // namespace speedy::fastcore
