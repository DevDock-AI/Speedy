// The named draft counts of DONE and BDONE (src/fastcore/include/speedy/fastcore/draft_counts.hpp).
#include <cstdio>
#include "speedy/fastcore/draft_counts.hpp"

using speedy::fastcore::DraftCounts;
static int bad = 0;
static void same(const std::string& a, const std::string& b) { if (a != b) bad++, std::printf("FAILED\n  %s\n  %s\n", a.c_str(), b.c_str()); }

int main() {
    DraftCounts a, z;
    a.places = true;
    same(a.since(z), " steps=0 drafts=0:0 lookup=0:0 rows=0");
    a.add(false, 0, 1);
    same(a.since(z), " steps=1 drafts=0:0 lookup=0:0 rows=1");
    a.add(false, 3, 3), a.add(false, 2, 1), a.add(true, 4, 5);
    same(a.since(z), " steps=4 drafts=9:6 lookup=4:4 rows=13 offered_at=3,3,2,1 taken_at=2,2,1,1");
    const DraftCounts b = a;                             // a second reply in the same seat
    a.add(false, 1, 1);
    same(a.since(b), " steps=1 drafts=1:0 lookup=0:0 rows=2 offered_at=1 taken_at=0");
    a.add(false, 0, 4);                                  // tokens given without a draft count as offered
    same(a.since(b), " steps=2 drafts=4:3 lookup=0:0 rows=6 offered_at=2,1,1 taken_at=1,1,1");
    a.places = false;
    same(a.since(b), " steps=2 drafts=4:3 lookup=0:0");
    DraftCounts w;
    w.places = true, w.add(true, 200, 201);              // more than there are places: the last one holds them
    const std::string s = w.since(z);
    same(s.substr(0, s.find(" offered_at")), " steps=1 drafts=200:200 lookup=200:200 rows=201");
    std::printf("draft_counts_test: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
