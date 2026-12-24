// Replies that share a pool too small for all of them, through the functions the server calls (mistral5_serve/engine_api.cpp) over an engine without cards that keeps every seat's text in
// its pages: the newest reply waits, also when each one steps by itself; without host memory for a copy one reply ends and the others go on; every other reply ends with its own text.
#include "speedy/fastcore/os.hpp"

static long long blocks_left = -1;             // host memory: so many more blocks, -1: no limit
namespace fc_os {
static void* few_aligned(size_t a, size_t n) {
    if (!blocks_left) return nullptr;
    if (blocks_left > 0) blocks_left--;
    return mem_aligned(a, n);
}
}
#define mem_aligned few_aligned
#include "../../src/fastcore/mistral5_serve/engine_api.cpp"
#undef mem_aligned

static int bad = 0, seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) std::printf("FAILED %s\n", what); }

// ---- the engine: the token after position p of a text that began with t is a function of (t, p); the "cards" keep the token of every position in the seat's pages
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
Engine::Engine(const Config& c) : m(new Impl) { m->pages = c.pool, m->mem.assign((size_t) c.pool, std::vector<int>((size_t) KVPG, -1)), m->q.resize((size_t) c.seqs); }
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
double Engine::prefill_more(int s, const int* t, int n, int) { for (int i = 0; i < n; i++) m->put(m->q[(size_t) s], t[i]); return 0; }
void Engine::feed(int s, const std::vector<int>& t, int) { for (int x : t) m->put(m->q[(size_t) s], x); }
std::vector<unsigned> Engine::feed_multi(const std::vector<Feed>& v) { for (auto& f : v) feed(f.seq, f.toks, f.next); return std::vector<unsigned>(v.size(), 0); }
bool Engine::round(Gen& g) {
    auto& x = m->q[(size_t) g.seq];
    m->put(x, g.tok), g.tok = m->next(x), g.out = {g.tok}, g.left--, g.st.steps++, g.st.rows++, g.st.tokens++;
    return g.left > 0;
}
void Engine::batch_add(const Gen& g) { m->q[(size_t) g.seq].b.reset(new BatchSeq{g.seq, g.tok, g.left, g.o.eos, {}, {}, {}}); }
BatchSeq* Engine::batch_at(int s) { return m->q[(size_t) s].b.get(); }
void Engine::batch_drop(int s) { m->q[(size_t) s].b.reset(); }
std::vector<BatchOut> Engine::batch_step(int, const std::function<void(const std::vector<BatchOut>&)>&) {
    std::vector<BatchOut> v;
    for (auto& x : m->q) if (x.b && !x.b->hold) {
        BatchOut o;
        m->put(x, x.b->tok), x.b->tok = m->next(x), o.seq = x.b->id, o.toks = {x.b->tok}, o.rows = 1, v.push_back(o);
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

// how: 0 all in one batch, 1 every reply in a step of its own, 2 the first two alone and the others together. memory: blocks of host memory once the replies run, -1: enough
static void run(const char* name, int S, int chats, int how, long long memory, bool idle_first = false) {
    constexpr int REPLY = 3 * m5::KVPG + 300;
    blocks_left = -1;
    g_m5 = M5Setup{}, g_m5.seats = S, g_m5.archive_gb = 1;
    void* e = fc_create("x", "", chats * m5::CTX - S * (m5::SPG + 1) * m5::KVPG + S * m5::SPG * m5::KVPG, "");
    chk(e, "the engine starts");
    if (!e) return;
    auto prompt = [](int i) { std::vector<int> p{70 + i}; while ((int) p.size() < 700 + 40 * i) p.push_back(m5::word(70 + i, (int) p.size())); return p; };
    auto begin = [&](int i) {
        const auto p = prompt(i);
        const int k = fc_start_begin(e, p.data(), (int) p.size(), 0, 0, 0, nullptr, 0, nullptr, 0);
        chk(k >= 0, "a prompt has room");
        while (!fc_prefill_more_slot(e, k, 2048)) {}
        fc_set_sampling(e, 0.f, 1.f, 0, 0.f, 1);
        return k;
    };
    std::vector<int> slot, was((size_t) S, 1);
    std::vector<std::vector<int>> text((size_t) S);
    const int n = idle_first ? S - 1 : S;
    if (idle_first) {                          // a chat that waits for its next turn has the first seat
        const int k = begin(S - 1);
        fc_start_finish_slot(e, k), fc_release(e, k);
    }
    for (int i = 0; i < n; i++) slot.push_back(begin(i)), text[(size_t) i].push_back(fc_start_finish_slot(e, slot.back()));
    blocks_left = memory;
    int left = n, waited = 0, faults = 0, idle = 0;
    std::vector<char> over((size_t) S, 0);
    for (int step = 0; left && step < 100000; step++) {
        std::vector<int> run, who, out(64 * 64), cnt((size_t) S);
        bool any = false;
        auto took = [&](int i, const int* t, int c) {
            char why[256] = "";
            text[(size_t) i].insert(text[(size_t) i].end(), t, t + c);
            if (c) any = true;
            else if (fc_slot_fault(e, slot[(size_t) i], why, sizeof why)) { faults++, over[(size_t) i] = 2; if (memory < 0) std::printf("%s: %s\n", name, why); }
            else if (was[(size_t) i]) waited++;
            was[(size_t) i] = c > 0;
            if ((int) text[(size_t) i].size() >= REPLY) over[(size_t) i] = 1;
        };
        for (int i = 0; i < n; i++) if (!over[(size_t) i]) {
            if (how == 1 || (how == 2 && i < 2)) { fc_resume(e, slot[(size_t) i]); took(i, out.data(), fc_spec_step(e, out.data())); }
            else run.push_back(slot[(size_t) i]), who.push_back(i);
        }
        if (!run.empty()) {
            fc_step_batch(e, run.data(), (int) run.size(), out.data(), cnt.data());
            for (size_t j = 0; j < who.size(); j++) took(who[j], out.data() + j * 64, cnt[j]);
        }
        for (int i = 0; i < n; i++) if (over[(size_t) i] && slot[(size_t) i] >= 0) fc_release(e, slot[(size_t) i]), slot[(size_t) i] = -1, left--, any = true;
        idle = any ? 0 : idle + 1;
        if (idle > 3) break;
    }
    chk(!left, "all replies end: nobody waits for ever");
    for (int i = 0; i < n; i++) {
        const auto& t = text[(size_t) i];
        const int p = 700 + 40 * i;
        bool same = true;
        for (int j = 0; j < (int) t.size(); j++) same &= t[(size_t) j] == m5::word(70 + i, p + j);
        chk(same, "a reply is the one of a chat alone");
        chk(over[(size_t) i] == 2 || (int) t.size() >= REPLY, "a reply is whole unless it ended with a fault");
    }
    chk(over[0] != 2, "the oldest reply is not the one that ends");
    if (memory < 0) chk(!faults, "no fault while there is host memory"), chk(waited > 0, "somebody had to wait");
    else if (!idle_first) chk(faults > 0 && faults < n, "without host memory some end, not all");
    else chk(!faults, "a chat that waits for its next turn goes without a copy, no reply ends");
    std::printf("%s: waited %d times, %d ended without memory\n", name, waited, faults);
}
int main() {
    run("in one batch", 4, 2, 0, -1), run("each alone", 4, 2, 1, -1), run("two alone, two together", 4, 2, 2, -1), run("two, each alone", 2, 1, 1, -1);
    run("in one batch, no memory", 4, 2, 0, 0), run("each alone, no memory", 4, 2, 1, 0), run("in one batch, memory for a part of a copy", 4, 2, 0, 1);
    run("an idle chat in the way, no memory", 2, 1, 0, 0, true);
    std::printf("mistral5_full_pool_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
