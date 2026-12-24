// The functions the server's loop calls (include/speedy/fastcore/session_tmp.h) over the Muse engine (../muse/engine.h) and its chats (../muse/seats.h). One thread calls everything.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../muse/draft_rule.h"
#include "../muse/engine.h"
#include "../muse/drafting.h"
#include "../muse/layout.h"
#include "../muse/pair_plan.h"
#include "../muse/tree.h"
#include "../muse/vision.h"
#include "../unit/unit.hpp"
#include "setup.h"
#include "speedy/fastcore/draft_counts.hpp"
#include "speedy/fastcore/host_mem.h"

MuseSetup g_muse;

namespace {
using namespace muse;
constexpr int kWords = (VOCAB + 31) / 32, kRows = 8;
constexpr int kStart = 200022, kMessage = 200023, kTo = 328, kUser = 76976, kEnd = 200008, kEndOfText = 200001;   // <|start|>, <|message|>, " to", "=user", <|eot|>

struct Reply {
    bool busy = false, con = false, keep = true;
    std::vector<int> ids;                      // prompt and reply
    std::vector<uint16_t> pics;                // the prompt's picture rows
    int n = 0, left = 0, cut = -1, row0 = 0;
    Hand h;                                    // its drafts
    Sampling smp;
    std::string fault;
    std::chrono::steady_clock::time_point gone;      // since when it waits in host memory
    long long stat[5] = {0};
    int io[32] = {0};
    std::vector<unsigned> mask;
};
struct Core {
    Setting set;
    std::unique_ptr<Engine> e;
    std::unique_ptr<Seats> s;
    std::vector<Reply> r;
    Drafting rule;
    int cur = 0, last = -1;
    bool keep = true;

    [[noreturn]] void dead_end(const std::exception& x) {   // a stopped card: only a new process helps; the server starts one
        std::fprintf(stderr, "[fastcore] the engine cannot go on: %s\n", x.what());
        std::fflush(stderr);
        fc_os::leave(4);
    }
    // a line when a running reply leaves the cards and one when it is back
    void left(int k, int by) {
        r[(size_t) k].gone = std::chrono::steady_clock::now();
        if (by >= 0) std::fprintf(stderr, "[fastcore] slot %d waits in host memory, %d tokens: the cards are full and the older reply in slot %d grows\n", k, pos(k), by);
        else std::fprintf(stderr, "[fastcore] slot %d waits in host memory, %d tokens: the cards are full and no newer reply can make room\n", k, pos(k));
    }
    void back(int k) const { std::fprintf(stderr, "[fastcore] slot %d is back on the cards after %.2f s, %d tokens\n", k, std::chrono::duration<double>(std::chrono::steady_clock::now() - r[(size_t) k].gone).count(), pos(k)); }
    int pos(int k) const { return (int) s->ids(k).size(); }
    int start(const int* ids, int n, int mark, const uint16_t* pics, int rows) {
        if (std::count_if(ids, ids + n, [](int t) { return t >= PICTURE; }) != rows || ids[n - 1] >= PICTURE) return -2;
        const auto st = s->start(ids, n, mark);
        if (st.seat < 0) { if (st.seat == -2) std::fprintf(stderr, "[fastcore] %s\n", st.why.c_str()); return st.seat == -2 ? -3 : -1; }
        Reply& q = r[(size_t) st.seat];
        q.busy = true, q.con = false, q.keep = keep, q.ids.assign(ids, ids + n), q.n = n, q.left = set.chat - n, q.cut = -1, q.row0 = 0, q.h = Hand{}, q.smp = Sampling{}, q.fault.clear();
        if (rows) q.pics.assign(pics, pics + (size_t) rows * H); else q.pics = {};
        if (g_muse.repeats) for (int t : q.ids) q.h.rep.add(t < PICTURE ? t : 200092);      // <|patch|>: what comes back from there may become a draft
        std::fill(q.stat, q.stat + 5, 0ll), q.io[0] = q.io[16] = 0;
        return cur = last = st.seat;
    }
    bool prefill(int k, int budget) {          // the next piece of the prompt (its last token goes through a step); true: read
        Reply& q = r[(size_t) k];
        const int p = pos(k), end = q.n - 1;
        if (p < end) {
            const int e1 = s->stop(k, std::min(end, p + std::clamp(budget, 1, PIECE)));
            const auto before = std::count_if(q.ids.begin(), q.ids.begin() + p, [](int t) { return t >= PICTURE; });
            e->read(k, q.ids.data() + p, e1 - p, q.pics.empty() ? nullptr : q.pics.data() + (size_t) before * H);
            s->done(k, q.ids.data() + p, e1 - p);
        }
        return pos(k) >= end;
    }
    void plan(Reply& q) {                      // drafts of the next step
        Hand& h = q.h;
        if (!h.parent.empty() && q.con) h.none();
        if (q.con) h.drafts.assign(q.io + 17, q.io + 17 + std::clamp(q.io[16], 0, kRows - 1));
        // the reply ends at these, so nothing behind them may be read into the chat; the token itself can still come, as the one the step draws
        if (!h.parent.empty()) { prune(h.drafts, h.parent, std::max(q.left - 1, 0), [&](int t) { return t == kEnd || t == kEndOfText || t == q.cut; }); return; }
        h.drafts.erase(std::find_if(h.drafts.begin(), h.drafts.end(), [&](int t) { return t == kEnd || t == kEndOfText || t == q.cut; }), h.drafts.end());
        if ((int) h.drafts.size() >= q.left) h.drafts.resize((size_t) std::max(q.left - 1, 0));
    }
    void steps(const int* slots, int n, int* out, int* cnt) {
        std::vector<int> run, order(slots, slots + n);
        std::fill(cnt, cnt + n, 0);
        int rows_left = MAX_ROWS - n;          // a row of every seat, then drafts (they were made for the step before: more seats may be here now)
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s->age(a) < s->age(b); });      // the oldest first: the newest is the one that waits
        bool waits = false;                    // an older reply waits for room: a newer one does not come back before it
        for (int k : order) {
            Reply& q = r[(size_t) k];
            if (!q.busy || !q.fault.empty() || q.left <= 0) continue;
            if (s->parked(k)) {
                if (waits || !s->unpark(k)) {
                    waits = true;
                    if (run.empty() && s->youngest(k) < 0) q.fault = "no room for the reply";
                    continue;
                }
                e->sampling(k, q.smp), back(k);
            }
            plan(q);
            if ((int) q.h.drafts.size() > rows_left) q.h.drafts.resize((size_t) std::max(rows_left, 0));
            if (q.h.parent.size() > q.h.drafts.size()) q.h.parent.resize(q.h.drafts.size());        // (a node lies behind the one that it follows)
            rows_left -= (int) q.h.drafts.size();
            const int rows = std::min(pos(k) + (q.h.parent.empty() ? (int) q.h.drafts.size() : depth_of(q.h.parent)) + 2, set.chat);
            bool ok = s->grow(k, rows);
            while (!ok) {                      // a newer reply waits; one that already is in this step does not
                int y = -1;
                for (auto it = order.rbegin(); it != order.rend() && *it != k; ++it) if (!s->parked(*it) && r[(size_t) *it].busy) { y = *it; break; }
                if (y < 0 || !s->park(y)) break;
                r[(size_t) y].h.none(), left(y, k);
                ok = s->grow(k, rows);
            }
            if (!ok) {
                q.h.none(), waits = true;
                if (run.empty() && s->youngest(k) < 0) q.fault = "no room for the reply";
                else if (!s->park(k)) q.fault = "no host memory for the reply while it waits";
                else left(k, -1);
                continue;
            }
            run.push_back(k);
        }
        if (run.empty()) return;
        std::vector<Job> in;
        std::vector<Out> got;
        std::vector<Hand*> hands;
        std::vector<int> cap;
        int behind = 0;
        std::vector<char> line;                // a seat whose server checks a grammar needs a line
        bool was_tree = false;
        for (int k : run) { Reply& q = r[(size_t) k]; hands.push_back(&q.h), behind = std::max(behind, pos(k)), line.push_back(q.con), cap.push_back(std::min(q.con ? kRows - 1 : MAX_DRAFTS, g_muse.drafts)); }
        const std::vector<int> next = rule.plan(*e, hands, cap, behind, line);
        int drafted = 0;
        for (size_t j = 0; j < run.size(); ++j) {
            Reply& q = r[(size_t) run[j]];
            in.push_back({run[j], q.ids.back(), q.h.drafts, q.h.parent, q.con ? q.mask.data() : nullptr, next[j], rule.trees && !q.con ? q.h.tree.trust() : 0.f, g_muse.trees && g_muse.repeats ? &q.h.rep : nullptr});
            was_tree = was_tree || !q.h.parent.empty();
            drafted += (int) q.h.drafts.size();
        }
        const auto t0 = std::chrono::steady_clock::now();
        e->step(in, got);
        const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            int toks = 0;
            for (const Out& o : got) toks += (int) o.toks.size();
            rule.took((int) run.size(), drafted, got[0].pass, was_tree, toks, ms);
        }
        for (size_t j = 0; j < run.size(); ++j) {
            const int k = run[j], i = (int) (std::find(slots, slots + n, k) - slots);
            Reply& q = r[(size_t) k];
            std::vector<int>& t = got[j].toks;
            if (got[j].bad) q.fault = "a number overflowed in the reply";
            if (t.empty()) continue;
            const int tok = q.ids.back();
            std::vector<int> rows{tok};
            rows.insert(rows.end(), t.begin(), t.end() - 1);
            s->done(k, rows.data(), (int) rows.size());
            q.ids.insert(q.ids.end(), t.begin(), t.end());
            if (q.smp.presence != 0 || q.smp.frequency != 0) for (int x : t) q.smp.seen[x]++;         // (the engine counts for itself; this copy is for a reply that was parked)
            q.left -= (int) t.size();
            q.stat[0]++, q.stat[1] += (long long) q.h.drafts.size(), q.stat[2] += (long long) t.size() - 1;
            q.h.saw(got[j]);
            const std::vector<int>& next_line = q.h.parent.empty() ? q.h.drafts : q.h.plain;      // (the server's masks go along one line)
            q.io[0] = (int) std::min<size_t>(next_line.size(), kRows - 1), std::copy(next_line.begin(), next_line.begin() + q.io[0], q.io + 1), q.io[16] = 0;
            std::copy(t.begin(), t.end(), out + (size_t) i * 64), cnt[i] = (int) t.size();
        }
    }
    int first(int k) {
        Reply& q = r[(size_t) k];
        e->sampling(k, q.smp);
        q.left = set.chat - q.n;
        int out[64], c = 0;
        steps(&k, 1, out, &c);
        return c > 0 ? out[0] : -1;
    }
    static bool ends_in_call(const std::vector<int>& t) {   // its last message goes to a tool: the client comes back with the result
        size_t i = t.size();
        while (i > 0 && t[i - 1] != kMessage) --i;
        size_t a = i;
        while (a > 0 && t[a - 1] != kStart) --a;
        for (; a + 1 < i; ++a) if (t[a] == kTo) return t[a + 1] != kUser;
        return false;
    }
    void release(int k) {
        Reply& q = r[(size_t) k];
        if (!q.busy) return;
        q.busy = false;
        s->release(k, q.keep && q.fault.empty(), ends_in_call(q.ids));
    }
};
Core* C(void* e) { return (Core*) e; }
Reply* R(void* e, int k) { return k >= 0 && k < (int) C(e)->r.size() ? &C(e)->r[(size_t) k] : nullptr; }
int say(char* b, int n, const std::string& s) { if (n > 0) std::snprintf(b, (size_t) n, "%s", s.c_str()); return 1; }
template <class F> int guarded(void* e, int k, int otherwise, const F& f) {       // a fault belongs to the reply, a stopped card to all
    try { return f(); }
    catch (const std::exception& x) {
        if (C(e)->e->broken()) C(e)->dead_end(x);
        if (Reply* q = R(e, k)) q->fault = x.what(); else std::fprintf(stderr, "[fastcore] %s\n", x.what());
        return otherwise;
    }
}
}  // namespace

// its weights (1.7 GB) go into host memory beside the start: the first picture waited 1.1 s for them
static std::future<std::unique_ptr<Vision>> ahead;
bool muse_vision(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& rows, std::string& err) try {
    static std::unique_ptr<Vision> v;
    if (!v) v = ahead.valid() ? ahead.get() : open_vision(g_muse.model, g_muse.card);
    v->encode(rgb, w, h, rows);
    if (v->seconds > 0) std::fprintf(stderr, "[fastcore] Muse: a picture of %d x %d in %.0f ms, %.0f MB on the card, %.0f MB still free\n", w, h, v->seconds * 1e3, (double) v->most_bytes / 1e6, (double) v->least_free / 1e6);
    return true;
} catch (const std::exception& x) { err = x.what(); return false; }

namespace unit {                               // the names of session_tmp.h; ../unit/calls.hpp gives them to the server
void* fc_create(const char* model, const char* devices, int max_t, const char*) try {
    auto c = std::make_unique<Core>();
    Config g;
    g.model = model, g.drafter = g_muse.drafter, g.devices = devices ? devices : "", g_muse.model = g.model, g_muse.card = std::atoi(g.devices.c_str());
    g.set.seats = g_muse.seats, g.set.chat = std::min(g_muse.chat, max_t), g.set.pool = g_muse.pool, g.set.drafts = !g.drafter.empty() && g_muse.drafts > 0, g.trees = g_muse.trees = g_muse.trees && g.set.drafts;
    if (!g.set.drafts) g_muse.drafts = 0;
    // the cuts of the model in their order (../muse/pair_plan.h); the engine measures and refuses before it loads
    const std::vector<Split> usual = usual_splits(g_muse.kv_b, g.set.chat);
    for (size_t i = 0; !c->e; ++i) {
        g.set.split = usual[i];
        try { c->e = muse::open(g); } catch (const NoRoom& x) {
            if (i + 1 < usual.size()) { std::fprintf(stderr, "[fastcore] Muse: no K/V head on the second card (%s): the first one takes both\n", x.what()); continue; }
            if (!uneven_split(x.set, g_muse.kv_b, &g.set.split)) throw;
            std::fprintf(stderr, "[fastcore] Muse: %s; the MLPs are cut unevenly instead: %d %% on the first card, %d K/V head%s on the second (never timed on such a pair)\n", x.what(),
                         (int) (g.set.split.ff_a * 100.0 / FF + 0.5), g.set.split.kv_b, g.set.split.kv_b == 1 ? "" : "s");
            c->e = muse::open(g);
        } catch (const std::exception& x) {
            if (i + 1 >= usual.size()) throw;
            std::fprintf(stderr, "[fastcore] Muse: no K/V head on the second card (%s): the first one takes both\n", x.what());
        }
    }
    c->set = g.set;
    if (g.trees) c->rule.mode = TREES;
    if (const char* t = std::getenv("SPEEDY_MUSE_STEPTIME")) if (!c->rule.time.load(t)) std::fprintf(stderr, "[fastcore] Muse: %s has no whole table of step times\n", t);
    Limits l;
    l.seats = g.set.seats, l.chat = g.set.chat, l.pages = c->e->pool_pages();
    const double left = (double) fc_hostmem::headroom(true) - 1.7e9;       // (less the picture encoder's weights)
    if (l.chat > 262144) l.every = 32768;      // a ring is 83 MB: 128 of them would be more than the text's pages
    l.ram = (long long) (g_muse.ram_gb >= 0 ? g_muse.ram_gb * 1e9 : std::min(40e9, std::max(0.0, left * 0.5)));
    if (const char* d = std::getenv("SPEEDY_FC_DISK_CACHE"); d && *d && std::strcmp(d, "0")) {
        const char* b = std::getenv("SPEEDY_FC_DISK_CACHE_GB");
        l.dir = d, l.disk = (long long) ((b && *b ? std::atof(b) : 32) * 1e9);
        const char* f = std::getenv("SPEEDY_FC_DISK_RESERVE_GB");
        l.keep_free = std::max(2.0, f && *f ? std::atof(f) : 20) * 1e9;
        if (const double left = fc_os::disk_free(l.dir); left >= 0 && left < l.keep_free)
            std::fprintf(stderr, "[fastcore] Muse: %.0f GB free on the disk of the waiting chats, %.0f GB stay free: none is written there now\n", left / 1e9, l.keep_free / 1e9);
    }
    uint64_t h = 1469598103934665603ull;       // what a stored chat depends on
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    for (const std::string& p : {g.model + "/model.safetensors.index.json", g.drafter + "/model.safetensors"}) { fc_os::FileInfo i; if (fc_os::file_info(p, &i)) mix((uint64_t) i.size), mix((uint64_t) i.changed); }
    mix(c->e->page_size()), mix(c->e->ring_size(true)), mix((uint64_t) g.set.split.kv_b), mix(CHAT_LAYOUT);
    l.print = h;
    c->s = std::make_unique<Seats>(*c->e, l);
    c->r.resize((size_t) l.seats);
    for (Reply& q : c->r) q.mask.assign((size_t) kRows * kWords, ~0u);
    std::fprintf(stderr, "[fastcore] Muse: %d seats, %d tokens a chat, %lld tokens for all chats on the cards, %.1f GB of host memory for those that wait\n", l.seats, l.chat, (long long) l.pages * PAGE, l.ram / 1e9);
    ahead = std::async(std::launch::async, [] { return open_vision(g_muse.model, g_muse.card); });
    return c.release();
} catch (const std::exception& x) {
    std::fprintf(stderr, "[fastcore] the Muse engine does not start: %s\n", x.what());
    return nullptr;
}
int fc_max_context(void* e) { return C(e)->set.chat; }
int fc_vocab(void*) { return VOCAB; }
int fc_num_slots(void* e) { return (int) C(e)->r.size(); }
long long fc_pool_tokens(void* e) { return (long long) C(e)->e->pool_pages() * PAGE; }
void fc_set_keep(void* e, int keep) { C(e)->keep = keep != 0; }

int fc_start_begin(void* e, const int* ids, int n, int, unsigned long long, int hint, const void* img, int img_rows, const int*, int) {
    return guarded(e, -1, -2, [&] { return C(e)->start(ids, n, hint, (const uint16_t*) img, img_rows); });
}
int fc_prefill_pos(void* e, int k) { return R(e, k) && R(e, k)->busy ? C(e)->pos(k) : -1; }
int fc_prefill_more_slot(void* e, int k, int budget) { return !R(e, k) || !R(e, k)->fault.empty() ? 1 : guarded(e, k, 1, [&] { return (int) C(e)->prefill(k, budget); }); }
int fc_start_finish_slot(void* e, int k) { return !R(e, k) || !R(e, k)->fault.empty() ? -1 : guarded(e, k, -1, [&] { return C(e)->first(k); }); }
int fc_slot_fault(void* e, int k, char* b, int n) { return R(e, k) && !R(e, k)->fault.empty() ? say(b, n, R(e, k)->fault) : 0; }

void fc_set_sampling(void* e, float t, float top_p, int top_k, float min_p, unsigned long long seed) {
    Sampling& s = C(e)->r[(size_t) C(e)->cur].smp;
    s = Sampling{};
    s.temp = t, s.top_p = top_p, s.top_k = top_k, s.min_p = min_p, s.seed = seed;
}
int fc_set_rules(void* e, int k, int, float repeat, float freq, float present, const float* bias, int from) {
    Reply* q = R(e, k);
    if (!q || repeat != 1.f) return 0;
    q->smp.presence = present, q->smp.frequency = freq;
    if (bias) for (int i = 0; i < VOCAB; ++i) if (bias[i] != 0.f) q->smp.bias[i] = std::max(bias[i], -100.f);
    if (present != 0.f || freq != 0.f) for (int i = std::max(from, 0); i + 1 < q->n; ++i) if (q->ids[(size_t) i] < PICTURE) q->smp.seen[q->ids[(size_t) i]]++;
    return 1;
}
void fc_set_limit(void* e, int k, int tokens) { if (Reply* q = R(e, k)) q->left = std::max(tokens, 0); }
void fc_draft_stats(void* e, int k, long long* o) { if (Reply* q = R(e, k)) std::copy(q->stat, q->stat + 5, o); }
void fc_draft_counts(void* e, int k, speedy::fastcore::DraftCounts* o) { if (Reply* q = R(e, k)) std::copy(q->stat, q->stat + 5, o->sum); }

void fc_step_batch(void* e, const int* slots, int n, int* out, int* cnt) {
    try { C(e)->steps(slots, n, out, cnt); }
    catch (const std::exception& x) {
        if (C(e)->e->broken()) C(e)->dead_end(x);
        for (int i = 0; i < n; ++i) if (!cnt[i]) C(e)->r[(size_t) slots[i]].fault = x.what();
    }
}
int fc_spec_step(void* e, int* out) { int c = 0; fc_step_batch(e, &C(e)->cur, 1, out, &c); return c; }
void fc_resume(void* e, int k) { if (R(e, k)) C(e)->cur = k; }
void fc_release(void* e, int k) { if (R(e, k)) guarded(e, -1, 0, [&] { C(e)->release(k); return 0; }); }

unsigned* fc_mask_buffer(void* e, int k) { return R(e, k)->mask.data(); }
int* fc_spec_io(void* e, int k) { return R(e, k)->io; }
void fc_constrain(void* e, int k, int on) { if (Reply* q = R(e, k)) q->con = on != 0; }
int fc_cut_after(void* e, int k, int tok) { if (Reply* q = R(e, k)) q->cut = tok; return 1; }
int fc_logits_read(void* e, int k, int row, float* out) { return guarded(e, -1, 0, [&] { return C(e)->e->logits(k, row, out) ? VOCAB : 0; }); }

int fc_archive_more(void* e, long long budget) { return guarded(e, -1, 1, [&] { return (int) C(e)->s->archive(budget); }); }
void fc_mem_guard(void* e) { if (fc_hostmem::available() < (4ull << 30) && C(e)->s->shrink()) std::fprintf(stderr, "[fastcore] host memory is short: a waiting chat left it\n"), fc_os::heap_trim(); }
void fc_persist(void* e) { guarded(e, -1, 0, [&] { return C(e)->s->persist(); }); }      // (the server calls it when nothing runs)
int fc_session_save(void* e, const char* path, long long* bytes, char* why, int n) {
    std::string w = "the engine cannot go on";
    const int k = guarded(e, -1, -1, [&] { return C(e)->s->save_to(path, *bytes, w); });
    return say(why, n, w), k;
}
int fc_session_restore(void* e, const char* path, long long* bytes, char* why, int n) {
    std::string w = "the engine cannot go on";
    const int k = guarded(e, -1, -1, [&] { return C(e)->s->restore_from(path, *bytes, w); });
    return say(why, n, w), k;
}
void fc_vram_hold(void* e, long long, long long* o) { o[0] = std::min(C(e)->e->free_bytes(0), C(e)->e->free_bytes(1)), o[1] = o[2] = 0; }
}  // namespace unit
constexpr speedy::fastcore::Unit kUnit{
    .create = unit::fc_create, .max_context = unit::fc_max_context, .vocab = unit::fc_vocab, .num_slots = unit::fc_num_slots, .pool_tokens = unit::fc_pool_tokens,
    .start_begin = unit::fc_start_begin, .prefill_pos = unit::fc_prefill_pos, .prefill_more_slot = unit::fc_prefill_more_slot, .start_finish_slot = unit::fc_start_finish_slot,
    .slot_fault = unit::fc_slot_fault, .set_sampling = unit::fc_set_sampling, .spec_step = unit::fc_spec_step, .step_batch = unit::fc_step_batch, .resume = unit::fc_resume,
    .release = unit::fc_release, .mask_buffer = unit::fc_mask_buffer, .spec_io = unit::fc_spec_io, .constrain = unit::fc_constrain, .cut_after = unit::fc_cut_after,
    .set_rules = unit::fc_set_rules, .set_limit = unit::fc_set_limit, .set_keep = unit::fc_set_keep, .archive_more = unit::fc_archive_more, .mem_guard = unit::fc_mem_guard,
    .persist = unit::fc_persist, .session_save = unit::fc_session_save, .session_restore = unit::fc_session_restore, .vram_hold = unit::fc_vram_hold, .logits_read = unit::fc_logits_read,
    .draft_stats = unit::fc_draft_stats, .draft_counts = unit::fc_draft_counts
};
#include "../unit/calls.hpp"
