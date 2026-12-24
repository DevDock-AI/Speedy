// The cards of Muse in plain memory: a row's K/V is a hash of all text before it, so a wrong page, ring or position is seen at the next token. For tests/fastcore/muse_seats_test.cpp and
// muse_fake_engine.cpp.
#pragma once
#include <cstdlib>
#include <cstring>

#include "seats.h"

namespace muse {
template <class Base> struct FakeCards : Base {
    using Move = typename Machine::Move;
    using U = uint64_t;
    struct St { std::vector<int> t; std::vector<U> ring = std::vector<U>(RING), dring = std::vector<U>(DRING); int pos = 0, dfrom = 0; U h = 1; };
    std::vector<std::vector<U>> pg;
    std::vector<St> st;
    long long most = 0, now = 0, cap = 1ll << 60, copied = 0;
    FakeCards(int pages, int seats) : pg((size_t) pages, std::vector<U>(PAGE)), st((size_t) seats) {}
    size_t page_size() const override { return PAGE * sizeof(U); }
    size_t ring_size(bool d) const override { return (RING + 1) * sizeof(U) + (d ? (DRING + 1) * sizeof(U) : 0); }
    void* host(size_t n) override { if (now + (long long) n > cap) return nullptr; now += (long long) n, most = std::max(most, now); return std::malloc(n); }
    void host_free(void* p, size_t n) override { now -= (long long) n; std::free(p); }
    void table(int s, const std::vector<int>& p) override { st[(size_t) s].t = p; }
    void begin(int s, int pos) override { St& q = st[(size_t) s]; q.pos = pos; if (!pos) q.h = 1, q.dfrom = 0; }
    void page_copy(int a, int b) override { pg[(size_t) b] = pg[(size_t) a]; }
    void pages(const std::vector<Move>& v, bool out) override { for (auto& m : v) { auto& p = pg[(size_t) m.page]; out ? std::memcpy(m.host, p.data(), page_size()) : std::memcpy(p.data(), m.host, page_size()); copied += (long long) page_size(); } }
    void ring(int s, void* h, bool d, bool out) override {
        St& q = st[(size_t) s]; U* u = (U*) h;
        if (out) { std::copy(q.ring.begin(), q.ring.end(), u), u[RING] = q.h; if (d) std::copy(q.dring.begin(), q.dring.end(), u + RING + 1), u[RING + 1 + DRING] = (U) std::max(q.dfrom, 0); }
        else { std::copy(u, u + RING, q.ring.begin()), q.h = u[RING]; if (d) std::copy(u + RING + 1, u + RING + 1 + DRING, q.dring.begin()), q.dfrom = (int) u[RING + 1 + DRING]; else q.dfrom = -1; }
    }
    // reads tokens, each after a look at what the model would read; false: something there is not this text's
    bool rows(int s, const std::vector<int>& all, int n) {
        St& q = st[(size_t) s];
        if (q.dfrom < 0) q.dfrom = q.pos;
        std::vector<U> h{1};
        for (int i = 0; i < q.pos + n; i++) h.push_back(h.back() * 1099511628211ull + (U) all[(size_t) i] + 1);
        if (h[(size_t) q.pos] != q.h) return false;
        for (int i = 0; i < q.pos; i++) if (pg[(size_t) q.t.at((size_t) i / PAGE)][(size_t) i % PAGE] != h[(size_t) i + 1]) return false;
        for (int i = std::max(0, q.pos - WIN + 1); i < q.pos; i++) if (q.ring[(size_t) i % RING] != h[(size_t) i + 1]) return false;
        for (int i = std::max(q.dfrom, q.pos - WIN + 1); i < q.pos; i++) if (q.dring[(size_t) i % DRING] != h[(size_t) i + 1]) return false;
        for (int k = 0; k < n; k++, q.pos++) pg[(size_t) q.t.at((size_t) q.pos / PAGE)][(size_t) q.pos % PAGE] = q.ring[(size_t) q.pos % RING] = q.dring[(size_t) q.pos % DRING] = h[(size_t) q.pos + 1];
        q.h = h.back();
        return true;
    }
};
}  // namespace muse
