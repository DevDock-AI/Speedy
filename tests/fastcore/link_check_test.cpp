// The data check of peer access (link_check.h) on two faked cards: a sound link passes, and every way a link can be broken is found
#include "speedy/fastcore/link_check.h"

#include <cstdio>
#include <vector>

static int fails = 0;
static void check(bool ok, const char* what) { if (!ok) fails++, std::printf("FAIL %s\n", what); }

enum Fault { NONE, LOST, SHIFTED, ONE_WORD, OTHER_READ, COPY_LOST, COPY_LATE, ERROR_PUT, ERROR_COPY };
struct Fake {
    static constexpr size_t N = 4096;
    Fault f;
    int from;                                              // the direction that is broken: what card `from` does to the other one
    std::vector<unsigned> m[2] = {std::vector<unsigned>(N, 0), std::vector<unsigned>(N, 0)};
    static unsigned word(size_t i, unsigned salt) { return (unsigned) i * 2654435761u ^ salt; }
    bool put(int on, int of, unsigned salt) {
        const bool bad = on != of && on == from;
        if (bad && f == ERROR_PUT) return false;
        if (bad && f == LOST) return true;
        for (size_t i = 0; i < N; i++) m[of][bad && f == SHIFTED ? (i + 16) % N : i] = word(i, salt);
        if (bad && f == ONE_WORD) m[of][N - 1] ^= 1;
        return true;
    }
    bool copy(int a, int b) {
        const bool bad = a == from;
        if (bad && f == ERROR_COPY) return false;
        if (bad && f == COPY_LOST) return true;
        for (size_t i = 0; i < (bad && f == COPY_LATE ? N / 2 : N); i++) m[b][i] = m[a][i];
        return true;
    }
    bool look(int on, int of, unsigned salt) {
        const int see = on != of && on == from && f == OTHER_READ ? on : of;   // the read lands in the reader's own memory
        for (size_t i = 0; i < N; i++) if (m[see][i] != word(i, salt)) return false;
        return true;
    }
};

int main() {
    const char* const name[] = {"a sound link", "stores get lost", "stores land elsewhere", "one wrong word", "reads see other memory", "a copy gets lost", "a copy ends early", "an error of a store", "an error of a copy"};
    for (int f = NONE; f <= ERROR_COPY; f++) for (int from : {0, 1}) {
        Fake c{(Fault) f, from};
        check(speedy::fastcore::link_carries(c) == (f == NONE), name[f]);
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
