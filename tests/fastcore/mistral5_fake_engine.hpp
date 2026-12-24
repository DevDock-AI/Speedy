// The engine of Mistral 5 without a model and without cards, for the tests of its server part. Included behind mistral5_serve/engine_api.cpp and a chk(bool, const char*).
// The token after position p of a text that began with t is a function of (t, p); the "cards" keep the token of every position in the seat's pages
#pragma once
#include "unit_fake.h"

namespace m5 {
constexpr int CTX = 4 * KVPG;
static int word(int first, int pos) { return 1000 + (first * 7919 + pos * 31) % 50000; }
struct Engine::Mark {};
struct Engine::Impl {
    int pages = 0;
    std::vector<std::vector<int>> mem;         // [page][position in it]
    struct Seq { PageSet p; int pos = 0, first = 0; Sampling s; std::unique_ptr<BatchSeq> b; };
    std::vector<Seq> q;
    void put(Seq& x, int tok) {
        const size_t pg = (size_t) (x.pos / KVPG);
        if (!x.p.on || pg >= x.p.kv.size()) throw std::runtime_error("a row without a page");
        mem[(size_t) x.p.kv[pg]][(size_t) (x.pos % KVPG)] = tok, x.pos++;
    }
    int next(Seq& x) {                         // reads the text's beginning and its last token from the pages, as attention would
        const int t0 = mem[(size_t) x.p.kv[0]][0], l = mem[(size_t) x.p.kv[(size_t) ((x.pos - 1) / KVPG)]][(size_t) ((x.pos - 1) % KVPG)];
        chk(x.pos < 700 || l == word(t0, x.pos - 1), "the pages hold the reply's own rows");
        return word(t0, x.pos);
    }
};
Engine::Engine(const Config& c) : m(new Impl) { if (fake.no_start) throw std::runtime_error("no card in this test"); m->pages = c.pool, m->mem.assign((size_t) c.pool, std::vector<int>((size_t) KVPG, -1)), m->q.resize((size_t) c.seqs); }
Engine::~Engine() = default;
int Engine::context() const { return CTX; }
int Engine::pool_pages() const { return m->pages; }
int Engine::state_span() const { return 1; }
size_t Engine::kv_bytes() const { return (size_t) KVPG * 4; }
size_t Engine::state_bytes() const { return (size_t) SPG * 4096; }
void Engine::begin(int s, int pos) { m->q[(size_t) s].pos = pos, m->q[(size_t) s].b.reset(); }
void Engine::give(int s, const PageSet& p) { m->q[(size_t) s].p = p; }
std::shared_ptr<Engine::Mark> Engine::mark() { return std::make_shared<Mark>(); }
void Engine::move(const std::vector<Move>& v, bool out, const Mark*) {
    for (auto& x : v) if (x.rows) { int* d = m->mem[(size_t) x.page].data(); out ? std::memcpy(x.host, d, (size_t) x.rows * 4) : std::memcpy(d, x.host, (size_t) x.rows * 4); }
}
double Engine::prefill_more(int s, const int* t, int n, int) { if (fake.prompt_breaks) fake.prompt_breaks = false, throw std::runtime_error("the prompt broke"); for (int i = 0; i < n; i++) m->put(m->q[(size_t) s], t[i]); return 0; }
void Engine::feed(int s, const std::vector<int>& t, int) { for (int x : t) m->put(m->q[(size_t) s], x); }
std::vector<unsigned> Engine::feed_multi(const std::vector<Feed>& v) { for (auto& f : v) feed(f.seq, f.toks, f.next); return std::vector<unsigned>(v.size(), 0); }
bool Engine::round(Gen& g) {
    auto& x = m->q[(size_t) g.seq];
    if (fake.bad_seat == g.seq) fake.bad_seat = -1, throw std::runtime_error("a number overflowed");
    m->put(x, g.tok), g.tok = m->next(x);
    if (g.masks) for (int t = g.tok, i = 0; i <= VOCAB; ++i, t = (t + 1) % VOCAB) if (g.masks[t / 32] >> (t % 32) & 1) { g.tok = t; break; }
    g.out = {g.tok}, g.left--, g.st.steps++, g.st.rows++, g.st.tokens++;
    return g.left > 0;
}
void Engine::batch_add(const Gen& g) { m->q[(size_t) g.seq].b.reset(new BatchSeq{g.seq, g.tok, g.left, g.o.eos, {}, {}, {}}); }
BatchSeq* Engine::batch_at(int s) { return m->q[(size_t) s].b.get(); }
void Engine::batch_drop(int s) { m->q[(size_t) s].b.reset(); }
std::vector<BatchOut> Engine::batch_step(int, const std::function<void(const std::vector<BatchOut>&)>&) {
    std::vector<BatchOut> v;
    for (auto& x : m->q) if (x.b && !x.b->hold) {
        BatchOut o;
        m->put(x, x.b->tok), x.b->tok = m->next(x), o.seq = x.b->id, o.toks = {x.b->tok}, o.rows = 1, o.bad = fake.bad_seat == o.seq, v.push_back(o);
        if (o.bad) fake.bad_seat = -1;
        if (--x.b->left <= 0) x.b.reset();
    }
    return v;
}
void Engine::lookup(int, const int*, int, bool) {}
void Engine::sampling(int s, const Sampling& x, bool) { m->q[(size_t) s].s = x; }
Sampling Engine::sampling_of(int s) const { return m->q[(size_t) s].s; }
float Engine::logits(int, std::vector<float>&) { return 1; }
void Engine::warm(int, bool) {}
long long Engine::free_bytes(int) const { return 0; }
void Engine::image_rows(int, const void*, int) {}
Engine::Experts Engine::experts(int) const { return {}; }
int Engine::next_pos(int s) const { return m->q[(size_t) s].pos; }
int Engine::room(int s) const { return CTX - m->q[(size_t) s].pos; }
bool Engine::broken() const { return false; }
bool Engine::alive(int) const { return true; }
std::string Engine::vram() const { return ""; }
}  // namespace m5
bool m5_vision_open(const std::string&, int, std::string&) { return false; }
FAKE_CARDS
