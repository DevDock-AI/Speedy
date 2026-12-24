// How many drafts each seat gets in the next step. No CUDA: tests/fastcore/muse_draft_test.cpp. The text never depends on it, only the speed.
// Every seat keeps how often its k-th draft was right, over about the last 32 steps; the time of a step is a line in its rows, corrected by what the steps take. Chosen is what gives all seats together
// the most tokens per second; drafts are worth it only with 3 % more than none. A seat without drafts tries 3 again now and then.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace muse {
constexpr int LEVELS[] = {0, 1, 2, 3, 5, 7, 11, 15}, NLEVELS = 8;       // where the search for all seats begins; every seat then takes any number
struct StepTime {                              // milliseconds of a step, a table measured on 20 + 10 GB (speedy-muse-check steptime), and how much slower or faster the steps here are. It has a jump: from 17
    // rows on the products take another form
    static constexpr int ROWS[] = {1, 2, 4, 8, 9, 12, 16, 17, 24, 32}, BEHIND[] = {1000, 30000, 100000}, NR = 10, NB = 3;
    float ms[NB][2][NR] = {                    // [tokens behind][with the drafter's pass][rows]
        {{15.1f, 15.4f, 16.4f, 16.9f, 17.6f, 18.7f, 18.7f, 21.2f, 21.3f, 22.3f}, {18.7f, 19.0f, 20.0f, 20.5f, 21.4f, 22.5f, 22.5f, 25.1f, 25.3f, 26.2f}},
        {{15.3f, 15.7f, 16.8f, 17.3f, 18.1f, 19.2f, 19.2f, 22.0f, 22.8f, 24.2f}, {19.0f, 19.4f, 20.4f, 21.0f, 21.9f, 23.1f, 23.1f, 26.0f, 26.7f, 28.1f}},
        {{15.8f, 16.4f, 18.0f, 18.5f, 19.8f, 21.1f, 21.4f, 24.8f, 26.4f, 28.7f}, {19.5f, 20.1f, 21.6f, 22.2f, 23.5f, 24.9f, 25.3f, 28.7f, 30.3f, 32.7f}}};
    float fit[2] = {1.f, 1.f};                 // without and with the drafter
    int behind = 1000;                         // tokens of the longest chat in the step
    float table(int rows, bool pass) const {
        int r = 0, b = 0;
        while (r + 2 < NR && ROWS[r + 1] < rows) r++;
        while (b + 2 < NB && BEHIND[b + 1] < behind) b++;
        const float x = (float) (rows - ROWS[r]) / (float) (ROWS[r + 1] - ROWS[r]), y = std::max(0.f, (float) (behind - BEHIND[b]) / (float) (BEHIND[b + 1] - BEHIND[b]));
        auto at = [&](int c) { return ms[c][pass][r] + (ms[c][pass][r + 1] - ms[c][pass][r]) * x; };
        return at(b) + (at(b + 1) - at(b)) * y;
    }
    float of(int rows, int drafts) const { return table(rows, drafts > 0) * fit[drafts > 0]; }
    void took(int rows, int drafts, float t) {
        float& f = fit[drafts > 0];
        const float r = std::clamp(t / table(rows, drafts > 0), 0.2f, 20.f);
        f += (std::min(r, 2.f * f) - f) * 0.05f;                                             // (one slow step, a page fault, does not count in full)
    }
    // lines "rows behind pass tree ms"; false: not the whole table, nothing is changed. Of steps with trees the times are used if they are there
    bool load(const char* file) {
        std::ifstream in(file);
        StepTime n = *this;
        int seen = 0;
        for (std::string l; std::getline(in, l);) {
            std::istringstream s(l);
            int r, b, p, t;
            float v;
            if (!(s >> r >> b >> p >> t >> v) || p < 0 || p > 1 || !(v > 0)) continue;
            for (int i = 0; i < NB; i++) for (int k = 0; k < NR; k++) if (BEHIND[i] == b && ROWS[k] == r) n.ms[i][p][k] = v, seen += t == 0;
        }
        if (seen < 2 * NB * NR) return false;
        for (auto& b : n.ms) for (auto& p : b) for (int k = 1; k < NR; k++) p[k] = std::max(p[k], p[k - 1]);
        *this = n;
        return true;
    }
};
struct DraftSeat {
    // A k-th draft is right this often if those before it were: measured on agent turns, thinking and code, 1.0 (what follows many right ones is easy). A seat's text is easier or harder than that by one
    // number, so that what 3 drafts teach also says what 7 would give
    static constexpr float KNOWN[15] = {.88f, .84f, .82f, .81f, .86f, .86f, .87f, .91f, .92f, .92f, .92f, .92f, .92f, .92f, .92f};
    std::array<float, 15> right;               // the first k + 1 drafts are all right this often
    float ease = 0;                            // added to the log odds of KNOWN; follows the text over about 25 steps
    int without = 0;                           // steps since it had drafts
    DraftSeat() { set(); }
    float one(int k) const { return 1 / (1 + (1 / KNOWN[k] - 1) * std::exp(-ease)); }
    void set() { float p = 1; for (int k = 0; k < 15; k++) right[(size_t) k] = p *= one(k); }
    float tokens(int n) const { float t = 1; for (int k = 0; k < n; k++) t += right[(size_t) k]; return t; }
    void saw(int drafts, int ok) {
        if (!drafts) { without++; return; }
        without = 0;
        float d = 0;
        for (int k = 0; k < std::min(drafts, 15) && k <= ok; k++) d += (float) (ok > k) - one(k);
        ease = std::clamp(ease + .1f * d, -6.f, 4.f), set();
    }
};
// ---- trees of drafts (tree.h). A step with a tree tells about both: the line that the drafter would have given is a part of it
struct TreeSaw {                               // of a seat
    float hoped = 8, got = 8;                  // drafts hoped for and right, over about the last 32 steps
    float trust() const { return std::clamp(got / std::max(hoped, 0.1f), 0.6f, 1.1f); }
    void saw(float hope, int ok) { hoped += (hope - hoped) / 32.f, got += ((float) ok - got) / 32.f; }
};
// line: drafts of the plain line in the tree; ok: how many of them were right
inline void saw_line(DraftSeat& s, int line, int ok) { if (line) s.saw(line, ok); else s.without = 0; }
struct TreeRule {                              // steps with trees of drafts, or none at all: a tree holds the line of drafts wherever that is the best use of the rows (tree.h)
    float rate = 0;                            // steps with trees give so many times the tokens per millisecond of steps without drafts, over about the last 32
    int since = 0, tries = 24;                 // steps without; steps of a try that are left
    static int places(int seats, int cap) { return std::min({15, cap, 32 / std::max(seats, 1) - 1}); }       // what the drafter fills for each seat
    void took(int toks, float ms, float none) { rate += ((float) toks / ms / none - rate) / (rate > 0 ? 32.f : 1.f); }      // none: tokens per millisecond of so many chats without drafts
    bool choose() {
        if (tries > 0) return tries--, true;
        if (rate > 1.03f) return since = 0, true;
        if (++since % 64 == 0) tries = 8;
        return false;
    }
};
// Trees or lines? What was measured says where to begin (speedy-muse-check mix on 20 + 10 GB: tokens per second with trees / with lines), the steps themselves say how it goes on. Texts differ far more than
// the two ways do, so a step counts by what lines were hoped to give just then: that follows the text
struct WayRule {
    static constexpr int CHATS[] = {2, 3, 4, 6, 8}, NC = 5, NB = StepTime::NB, TRY = 12, EVERY = 256;
    static constexpr float TRUST = 64;         // steps that what was measured is worth
    struct Cell { float got[2], hoped[2]; bool trees; int since = 0, tries = 0; };                // [lines, trees]
    Cell cell[NC][NB];
    WayRule() {
        constexpr float MEASURED[NC][NB] = {{1.07f, 1.07f, 1.08f}, {1.f, 1.f, 1.f}, {1.f, 1.f, 1.f}, {.9f, .9f, .9f}, {.9f, .9f, .9f}};
        for (int c = 0; c < NC; c++) for (int b = 0; b < NB; b++) cell[c][b] = {{TRUST, TRUST * MEASURED[c][b]}, {TRUST, TRUST}, MEASURED[c][b] > 1.02f};
    }
    Cell& at(int chats, int behind) {
        int c = 0, b = 0;
        while (c + 1 < NC && CHATS[c] < chats) c++;
        while (b + 1 < NB && behind > (StepTime::BEHIND[b] + StepTime::BEHIND[b + 1]) / 2) b++;
        return cell[c][b];
    }
    static float gain(const Cell& c) { return c.got[1] / c.hoped[1] * c.hoped[0] / c.got[0]; }
    bool choose(Cell& c) {
        if (c.tries > 0) return c.tries--, !c.trees;
        if (++c.since >= EVERY) return c.since = 0, c.tries = TRY - 1, !c.trees;
        if (const float g = gain(c); c.trees ? g < .98f : g > 1.02f) c.trees = !c.trees, c.since = 0;
        return c.trees;
    }
    // a step gave so many tokens per millisecond, lines were hoped to give `line`
    static void saw(Cell& c, bool tree, float gave, float line) {
        if (!(line > 0)) return;
        c.got[tree] += gave / line - c.got[tree] / TRUST, c.hoped[tree] += 1 - c.hoped[tree] / TRUST;
    }
};
// gives: tokens per millisecond hoped for
// drafts of every seat; most: rows of a step; cap: drafts of a seat at most (a mask, the end of the reply)
inline std::vector<int> choose_drafts(const std::vector<const DraftSeat*>& s, const std::vector<int>& cap, const StepTime& t, int most, int every = 64, float* gives = nullptr) {
    const int n = (int) s.size();
    std::vector<int> best((size_t) n, 0);
    if (gives) *gives = 0;
    if (!n) return best;
    auto rate = [&](const std::vector<int>& v) {
        int d = 0;
        float k = 0;
        for (int i = 0; i < n; i++) d += v[(size_t) i], k += s[(size_t) i]->tokens(v[(size_t) i]);
        return n + d > most ? 0.f : k / t.of(n + d, d);
    };
    const float none = rate(best);
    float top = none;
    for (int l = 1; l < NLEVELS; l++) {        // from the same number for all, each seat on its own up or down as long as it helps
        std::vector<int> v((size_t) n);
        for (int i = 0; i < n; i++) v[(size_t) i] = std::min(LEVELS[l], cap[(size_t) i]);
        while (n + [&] { int d = 0; for (int x : v) d += x; return d; }() > most) {            // over the rows of a step: the seat with the least hope goes down
            int w = -1;
            for (int i = 0; i < n; i++) if (v[(size_t) i] && (w < 0 || s[(size_t) i]->right[(size_t) v[(size_t) i] - 1] < s[(size_t) w]->right[(size_t) v[(size_t) w] - 1])) w = i;
            int k = 0;
            while (k + 1 < NLEVELS && LEVELS[k + 1] < v[(size_t) w]) k++;
            v[(size_t) w] = LEVELS[k];
        }
        float r = rate(v);
        for (bool on = true; on;) {
            on = false;
            for (int i = 0; i < n; i++) for (int x = 0; x <= LEVELS[NLEVELS - 1]; x++) {
                const int was = v[(size_t) i];
                if ((v[(size_t) i] = std::min(x, cap[(size_t) i])) == was) continue;
                if (const float q = rate(v); q > r * 1.0001f) r = q, on = true; else v[(size_t) i] = was;
            }
        }
        if (r > top) top = r, best = v;
    }
    if (top < none * 1.03f) std::fill(best.begin(), best.end(), 0);
    if (gives) *gives = std::max(top, none);
    int rows = n;
    for (int x : best) rows += x;
    for (int i = 0; i < n; i++) if (const int k = std::min(3, cap[(size_t) i]); !best[(size_t) i] && s[(size_t) i]->without >= every && k && rows + k <= most) best[(size_t) i] = k, rows += k;
    return best;
}
}  // namespace muse
