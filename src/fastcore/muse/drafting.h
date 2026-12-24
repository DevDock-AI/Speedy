// What a seat drafts and what a step gets: the same for the server (../muse_serve/engine_api.cpp) and for the checks on the cards (muse_check.cpp), so that they measure what the server does. No CUDA.
#pragma once
#include <vector>

#include "draft_rule.h"
#include "engine.h"

namespace muse {
struct Hand {                                  // of a seat
    std::vector<int> drafts, parent, plain;    // of its next step; parent, plain, hope: of a tree (Out)
    float hope = 0;
    DraftSeat rate;                            // how often its drafts are right
    TreeSaw tree;
    Repeat rep;                                // what the chat has said before
    void none() { drafts.clear(), parent.clear(), plain.clear(), hope = 0; }
    // the tokens that a step gave, and its drafts for the next one
    void saw(const Out& o) {
        const int ok = (int) o.toks.size() - 1;
        if (parent.empty()) rate.saw((int) drafts.size(), ok);
        else {
            int l = 0;
            while (l < (int) plain.size() && l < ok && plain[(size_t) l] == o.toks[(size_t) l]) l++;
            saw_line(rate, (int) plain.size(), l), tree.saw(hope, ok);
        }
        drafts = o.drafts, parent = o.parent, plain = o.plain, hope = o.hope;
    }
};
enum Trees { NO_TREES = 0, TREES = 1, ALL_TREES = 2 };     // never, where drafts pay, always (checks)
struct Drafting {                              // of all seats
    StepTime time;
    TreeRule tree;
    WayRule ways;
    WayRule::Cell *cell = nullptr, *cell_was = nullptr;       // of the step that plan() was for, of the one that runs; and what lines were hoped to give in it
    float line_rate = 0, line_was = 0;
    int mode = NO_TREES;
    bool pick = true;                          // trees or lines, what is faster (WayRule); false: trees wherever drafts pay (checks)
    bool split = false;                        // a chat that needs a line leaves the others their trees: four chats 456 tokens/s, all with lines 468
    bool trees = false;                        // of the step after the one that plan() was for
    // drafts that each seat of this step wants for the one after it; cap: at most; behind: tokens of the longest chat; line: seats that need a line (their server checks a grammar along it)
    std::vector<int> plan(Engine& e, const std::vector<Hand*>& h, const std::vector<int>& cap, int behind, const std::vector<char>& line) {
        time.behind = behind, trees = false;
        const int n = (int) h.size(), lines = (int) std::count(line.begin(), line.end(), 1);
        cell_was = cell, line_was = line_rate, cell = nullptr, line_rate = 0;
        auto lines_of = [&](bool all, int most, float* gives = nullptr) {
            std::vector<const DraftSeat*> r;
            std::vector<int> c;
            for (int i = 0; i < n; i++) if (all || line[(size_t) i]) r.push_back(&h[(size_t) i]->rate), c.push_back(cap[(size_t) i]);
            return choose_drafts(r, c, time, most, 64, gives);
        };
        if (!mode || (lines && !split) || lines == n) return lines_of(true, MAX_ROWS);
        if (pick && n > 1 && mode != ALL_TREES) {      // (one chat: trees were 11 to 17 % faster on every mix, and trying lines cost 1 to 4 %)
            const auto l = lines_of(true, MAX_ROWS, &line_rate);
            cell = &ways.at(n, behind);
            if (!ways.choose(*cell)) return l;
        }
        std::vector<int> next((size_t) n, 0);
        const auto l = lines_of(false, MAX_ROWS * lines / n);
        for (int i = 0, k = 0; i < n; i++) if (line[(size_t) i]) next[(size_t) i] = l[(size_t) k++];
        if (*std::max_element(cap.begin(), cap.end()) < 1 || !(tree.choose() || mode == ALL_TREES)) return next;
        trees = true;
        for (int i = 0; i < n; i++) if (!line[(size_t) i]) next[(size_t) i] = TreeRule::places(n, cap[(size_t) i]);
        Pace p;
        for (int r = 1; r <= MAX_ROWS; r++) p.with[(size_t) r] = time.of(r, 1), p.without[(size_t) r] = time.of(r, 0);
        e.pace(p);
        return next;
    }
    // a step is over; pass: the drafter ran in it
    void took(int seats, int drafted, bool pass, bool was_tree, int toks, float ms) { time.took(seats + drafted, pass, ms); if (was_tree) tree.took(toks, ms, (float) seats / time.of(seats, 0)); if (cell_was && drafted) WayRule::saw(*cell_was, was_tree, (float) toks / ms, line_was); }
};
}  // namespace muse
