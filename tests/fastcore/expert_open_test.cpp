// One card without room for every expert, SPEEDY_FC_EC_OPEN: how much is opened, and which groups may leave the card.
#include "speedy/fastcore/expert_open.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <set>

static int bad = 0;
#define EXPECT(c) do { if (!(c)) { printf("line %d: %s\n", __LINE__, #c); bad++; } } while (0)

static void how_much() {
    using fc_open::groups;
    using fc_open::room;
    const double g6 = 602112;
    EXPECT(groups(0, 17040, 23920, g6, 1e12) == 0);   // off
    EXPECT(groups(-1, 17040, 23920, g6, 1e12) == 0);
    EXPECT(groups(NAN, 17040, 23920, g6, 1e12) == 0);
    EXPECT(groups(0.75, 17040, 23920, g6, 1e12) == 12780);
    EXPECT(groups(1, 17040, 23920, g6, 1e12) == 17040);
    EXPECT(groups(5, 17040, 23920, g6, 1e12) == 17040);
    EXPECT(groups(0.75, 17040, 23920, g6, 0) == 0);    // no plan for host memory: nothing
    EXPECT(groups(0.75, 17040, 23920, g6, 14e9) == 0);  // the experts there now fill it
    const long long some = groups(0.75, 17040, 23920, g6, 16e9);
    EXPECT(some > 0 && some < 12780 && (23920 + some) * g6 <= 16e9);
    EXPECT(groups(1, 0, 40960, g6, 1e12) == 0);
    // from 48 GB up the n-gram table is not in the plan's number yet, below it is
    EXPECT(room(50e9, true, 1e12, 11.5e9, 0) == 50e9 - 11.5e9 - fc_open::kArchiveKeep);
    EXPECT(room(20e9, false, 1e12, 0, 0) == 20e9 - fc_open::kArchiveKeep);
    EXPECT(room(50e9, true, 25e9, 11.5e9, 0) == 25e9 - 11.5e9 - fc_open::kArchiveKeep);  // little free now
    EXPECT(room(50e9, true, 5e9, 11.5e9, 2e9) == 0);
}

struct Slot { bool live; int group; };

// against the plain way: sort everything
static void same_as_sorting() {
    std::mt19937 rng(7);
    for (int round = 0; round < 400; round++) {
        const int ng = 60, ns = 1 + rng() % 50;
        std::vector<double> use(ng);
        for (double& u : use) u = rng() % 1000 + rng() % 1000 / 1e3;
        std::vector<int> order(ng);
        for (int i = 0; i < ng; i++) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<Slot> sl(ns);
        const int empty = rng() % 3 ? 0 : 20;
        for (int s = 0; s < ns; s++) sl[s] = {rng() % 8 != 0, (int)(rng() % 100) < empty ? -1 : order[s]};
        fc_open::InUse in;
        in.start(ng);
        std::vector<unsigned char> marks(ng);
        in.step++;
        for (int i = 0; i < ng; i++) if (rng() % 4 == 0) in.note(i);
        const bool old_step = rng() % 5 == 0;
        if (old_step) in.step++;  // what the step before the last one used may go
        for (int i = 0; i < ng; i++) marks[i] = rng() % 6 == 0;
        const size_t need = rng() % 20;
        std::vector<int> fr;
        std::vector<std::pair<double, int>> cold;
        fc_open::pick_slots(ns, need, [&](int s) { return std::pair<bool, int>(sl[s].live, sl[s].group); },
                            [&](int g) { return !in.busy(g, marks.data()); }, use, fr, cold);
        std::vector<int> wfr;
        std::vector<std::pair<double, int>> wc;
        for (int s = 0; s < ns; s++) {
            if (!sl[s].live) continue;
            if (sl[s].group < 0) { if (wfr.size() < need) wfr.push_back(s); }
            else if (!in.busy(sl[s].group, marks.data())) wc.push_back({use[sl[s].group], s});
        }
        std::sort(wc.begin(), wc.end());
        wc.resize(std::min(wc.size(), need));
        EXPECT(fr == wfr);
        if (wfr.size() < need || !need) EXPECT(cold == wc);  // (enough free slots: nothing else is looked at to the end)
        for (auto& [u, s] : cold) EXPECT(!marks[sl[s].group] && (old_step || in.at[sl[s].group] != in.step));
    }
}

// a cache run the way the engine does: note what a step used, let new groups in, start the next step
static void never_what_the_step_uses() {
    const int ng = 400, ns = 90;
    std::mt19937 rng(3);
    std::vector<double> use(ng, 0.0);
    std::vector<Slot> sl(ns);
    std::vector<int> at(ng, -1);
    for (int s = 0; s < ns; s++) sl[s] = {true, s}, at[s] = s;
    fc_open::InUse in;
    in.start(ng);
    std::vector<unsigned char> marks(ng, 0);
    long long moved = 0, held_back = 0;
    for (int step = 0; step < 3000; step++) {
        in.step++;
        std::set<int> last;
        for (int i = 0; i < 80; i++) last.insert((step / 100 * 37 + rng() % 120) % ng);
        for (int g : last) in.note(g);
        for (double& u : use) u *= 0.99;
        for (int g : last) use[g] += rng() % 2;  // (the count alone would let some of them go)
        std::set<int> running;  // the next step has begun
        for (int i = 0; i < 10; i++) running.insert(rng() % ng);
        for (int g : running) marks[g] = 1;
        std::vector<int> want;
        for (int g : last) if (at[g] < 0) want.push_back(g);
        std::vector<int> fr;
        std::vector<std::pair<double, int>> cold, any;
        auto slot = [&](int s) { return std::pair<bool, int>(sl[s].live, sl[s].group); };
        fc_open::pick_slots(ns, want.size(), slot, [&](int g) { return !in.busy(g, marks.data()); }, use, fr, cold);
        fc_open::pick_slots(ns, want.size(), slot, [&](int) { return true; }, use, fr, any);
        held_back += any != cold;
        EXPECT(cold.size() <= want.size());
        for (size_t i = 0; i < cold.size(); i++) {
            const int s = cold[i].second, v = sl[s].group;
            EXPECT(!last.count(v) && !running.count(v));
            at[v] = -1;
            sl[s].group = want[i];
            at[want[i]] = s;
            moved++;
        }
        for (int g : running) marks[g] = 0;
    }
    EXPECT(moved > 1000 && held_back > 100);  // (the rule was needed)
    fc_open::InUse off;  // setting off: holds nothing back
    EXPECT(!off.busy(3, marks.data()));
}

int main() {
    how_much();
    same_as_sorting();
    never_what_the_step_uses();
    printf(bad ? "%d wrong\n" : "all as expected\n", bad);
    return bad != 0;
}
