// Which kernels an attention step uses and how the cards exchange their parts, for the row and card counts we support, also those no test computer has. No card needed.
#include <cstdio>

#include "speedy/fastcore/attention_choice.hpp"

using namespace speedy::fastcore::attention;

static int bad = 0;
static void want(const char* what, const SelectionCase& c, Score s, Best b, KeySend k, List l) {
    const SelectionPlan p = plan_selection(c);
    if (p.score == s && p.best == b && p.send == k && p.list == l) return;
    printf("%s: got %d %d %d %d, want %d %d %d %d\n", what, (int)p.score, (int)p.best, (int)p.send, (int)p.list, (int)s, (int)b, (int)k, (int)l);
    ++bad;
}

static void want(const char* what, const ExchangeCase& c, Route queries, Route partials) {
    if (query_route(c) == queries && partial_route(c) == partials) return;
    printf("%s: got %d %d, want %d %d\n", what, (int)query_route(c), (int)partial_route(c), (int)queries, (int)partials);
    ++bad;
}
static void want(const char* what, const AttendCase& c, Attend k, int splits, bool dense, Merge m) {
    const AttendPlan p = plan_attention(c);
    if (p.kernel == k && p.splits == splits && p.dense_layout == dense && p.merge == m) return;
    printf("%s: got %d %d %d %d, want %d %d %d %d\n", what, (int)p.kernel, p.splits, p.dense_layout, (int)p.merge, (int)k, splits, dense, (int)m);
    ++bad;
}

static void exchanges() {
    using R = Route;
    const auto way = [](int rows, int cards, bool prompt) {
        ExchangeCase c;
        c.rows = rows, c.cards = cards, c.prompt = prompt, c.peer_access = c.tags = true, c.tagged_cards = cards == 2;
        return c;
    };
    want("one card", way(3, 1, false), R::kNone, R::kNone);
    want("one card, prompt", way(512, 1, true), R::kNone, R::kNone);
    want("step, two cards", way(3, 2, false), R::kTagged, R::kTagged);
    want("step of 20 rows", way(20, 2, false), R::kFlags, R::kFlags);
    want("step, three cards this model was not run on", way(3, 3, false), R::kFlags, R::kTagged);
    want("prompt, two cards", way(512, 2, true), R::kFlags, R::kFlags);
    want("prompt rest of 3 rows", way(3, 2, true), R::kFlags, R::kTagged);
    for (int cards = 2; cards <= 4; cards++) {
        auto c = way(3, cards, false);
        c.peer_access = false;
        want("step without peer access", c, R::kFlags, R::kFlags);
        c.host_slots = true;
        want("step through host memory", c, R::kHost, R::kHost);
        c = way(512, cards, true);
        c.host_slots = true;  // holds for steps only
        want("prompt while steps go through host memory", c, R::kFlags, R::kFlags);
        c.staging = true;
        want("prompt through the outbox", c, R::kStaged, R::kStaged);
        c.own_rows = true;
        want("prompt, the peers' queries computed here", c, R::kOwnRows, R::kStaged);
        c.rows = 5;
        want("... a rest of 5 rows goes directly", c, R::kFlags, R::kTagged);
        c.peer_access = false;
        want("... or through pinned slots", c, R::kFlags, R::kFlags);
    }
    if (!half_queries(false, 8) || half_queries(false, 9) || !half_queries(true, 9) || half_partials(true, 8) || !half_partials(true, 9) || half_partials(false, 9)) {
        printf("word size on the way wrong\n");
        ++bad;
    }
}

static void attention_kernels() {
    using A = Attend;
    const auto rows = [](int n, int cards, bool prompt, bool listed) {
        AttendCase c;
        c.rows = n, c.cards = cards, c.prompt = prompt, c.listed = listed, c.one_by_one = c.two_per_processor = true;
        c.tagged_queries = cards == 2 && !prompt && n <= 8;
        return c;
    };
    want("step, 1 card", rows(3, 1, false, true), A::kPerRow, 8, false, Merge::kInCombine);
    want("step, 2 cards", rows(3, 2, false, true), A::kPerRow, 8, false, Merge::kAndSend);
    want("step, 3 cards with flags", rows(3, 3, false, true), A::kPerRow, 8, false, Merge::kAlone);
    want("step, 16 rows", rows(16, 2, false, true), A::kPerRow, 8, false, Merge::kAlone);
    want("step, 17 rows", rows(17, 2, false, true), A::kPerRow, 8, true, Merge::kAlone);
    want("short prompt", rows(512, 2, true, false), A::kDense, 1, false, Merge::kNone);
    want("short prompt, 8 rows", rows(8, 1, true, false), A::kPerRow, 8, false, Merge::kAlone);
    want("long prompt", rows(512, 2, true, true), A::kRowPairs, 1, true, Merge::kNone);
    want("long prompt, 32 rows", rows(32, 1, true, true), A::kPerRow, 8, true, Merge::kAlone);
    auto c = rows(512, 1, true, true);
    c.paired_heads = false;
    want("long prompt, 12 query heads per key head", c, A::kPerRow, 1, true, Merge::kNone);
    c = rows(512, 1, true, true);
    c.keys_4bit = true;
    want("long prompt, 4-bit keys", c, A::kPerRow, 1, true, Merge::kNone);
    c = rows(512, 1, true, true);
    c.keys_streamed = true;
    want("long prompt, keys in host memory", c, A::kPerRow, 1, true, Merge::kNone);
    c = rows(512, 2, true, true);
    c.two_per_processor = false;
    want("long prompt, two workers on one card", c, A::kPerRow, 1, false, Merge::kNone);
    c = rows(512, 2, true, true);
    c.one_by_one = false;
    want("long prompt, 8 rows at a time", c, A::kRowGroups, 2, false, Merge::kAlone);
}

int main() {
    exchanges();
    attention_kernels();
    const auto step = [](int rows, int cards) { SelectionCase c; c.rows = rows; c.cards = cards; c.segments = 32; c.resident = 136; return c; };
    const auto prompt = [](int rows, int cards) { SelectionCase c; c.rows = rows; c.cards = cards; c.segments = 32; c.resident = 136; c.prompt = true; return c; };
    using S = Score; using B = Best; using K = KeySend; using L = List;

    want("step, 1 row, 1 card", step(1, 1), S::kEachRow, B::kSegments, K::kNone, L::kSegments);
    want("step, 2 rows, 1 card", step(2, 1), S::kTiles4, B::kSegments, K::kNone, L::kSegments);
    want("step, 4 rows, 1 card", step(4, 1), S::kTiles4, B::kSegments, K::kNone, L::kSegments);
    want("step, 5 rows: more blocks than fit at once", step(5, 1), S::kTiles8, B::kSegments, K::kNone, L::kRow);
    want("step, 9 rows", step(9, 1), S::kTiles16, B::kSegments, K::kNone, L::kRow);
    want("step, 40 rows: beyond the per-row buffers", step(40, 1), S::kTiles16, B::kRowShared, K::kNone, L::kRow);
    for (int cards = 2; cards <= 4; cards++) {
        want("step, several cards", step(3, cards), S::kTiles4, B::kSegments, K::kPieces, L::kThresholdThenSegments);
        want("prompt, several cards", prompt(512, cards), S::kMatrix, B::kRowShared, K::kPieces, L::kRow);
        want("prompt rest of 3 rows", prompt(3, cards), S::kMatrix, B::kRowShared, K::kPieces, L::kRow);
        auto c = step(3, cards);
        c.staged = c.by_copies = true;
        want("step, keys by the copy engine", c, S::kTiles4, B::kSegments, K::kCopies, L::kRow);
        c = prompt(512, cards);
        c.staged = c.paced = true;
        want("prompt, slow link", c, S::kMatrix, B::kRowShared, K::kOneBlock, L::kRow);
        c = step(3, cards);
        c.slots = true;
        want("several conversations, several cards", c, S::kEachRow, B::kRowShared, K::kOneBlock, L::kRow);
    }
    want("prompt, 1 card", prompt(512, 1), S::kMatrix, B::kWithList, K::kNone, L::kDone);
    want("prompt, 1 card, 32 rows", prompt(32, 1), S::kMatrix, B::kRowShared, K::kNone, L::kRow);
    auto c = prompt(512, 1);
    c.keys_streamed = true;
    want("prompt, keys in host memory", c, S::kMatrix, B::kRowShared, K::kNone, L::kRow);
    c = step(2, 1);
    c.keys_streamed = true;
    want("step, keys in host memory", c, S::kTiles4, B::kSegments, K::kNone, L::kRow);
    c.slots = true;
    want("several conversations, keys in host memory", c, S::kEachRow, B::kRowShared, K::kNone, L::kRow);
    c = step(4, 1);
    c.slots = true;
    want("several conversations, 1 card", c, S::kEachRow, B::kSegments, K::kNone, L::kSegments);
    c = step(2, 2);
    c.segments = 0;
    c.many_blocks = true;
    want("keys beyond shared memory", c, S::kTiles4, B::kRowGlobal, K::kPieces, L::kRow);
    if (!plan_selection(c).keys_replaced || plan_selection(step(2, 2)).keys_replaced) { printf("keys_replaced wrong\n"); ++bad; }
    if (plan_selection(prompt(512, 2)).threads != 512 || plan_selection(prompt(32, 2)).threads != 1024) { printf("threads wrong\n"); ++bad; }
    printf("attention_choice_test: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
