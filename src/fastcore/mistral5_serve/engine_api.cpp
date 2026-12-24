// The functions the server's loop calls (include/speedy/fastcore/session_tmp.h) over the Mistral 5 engine (../mistral5/engine.h, used
// as it is).  Here: which seat a request gets, the pages of the pool, what is reused of earlier conversations, their copies in host
// memory and on disk.  One thread calls everything; only the disk writer runs beside it.
//
// Reuse: K/V rows can be cut anywhere, the recurrent state cannot.  So a conversation goes on from a position whose state was kept:
// the end of its reply (still on the cards while the seat is idle), the end of its prompt, the end of the system part, every 16K tokens.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../mistral5/engine.h"
#include "../mistral5/img_place.h"
#include "../unit/unit.hpp"
#include "setup.hpp"
#include "speedy/fastcore/draft_counts.hpp"
#include "speedy/fastcore/host_mem.h"
#include "speedy/fastcore/os.hpp"

M5Setup g_m5;

namespace {
using Clock = std::chrono::steady_clock;
constexpr int kRow = 1 << 30, kImg = 10;       // ids from kRow on are picture rows; the vocabulary's picture token
constexpr int kWords = (m5::VOCAB + 31) / 32, kRows = 8;
constexpr int kMarkRead = 4096;                // see seen_head
constexpr int kEvery = 16384, kLeast = 256;    // tokens between two states of a long prompt; shorter beginnings are not copied to host memory
constexpr int kShort = 32, kSteps = 48;        // the least that a seat goes on from; so many tokens or fewer are read faster by steps than by a prompt piece
constexpr int kTile = 32;                      // a prompt piece starts at a multiple of this

double seconds() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

// a piece of host memory; `bytes` of all of them together
std::atomic<long long> g_held{0};
struct Blob {
    char* p;
    size_t n;
    explicit Blob(size_t k) : p((char*) fc_os::mem_aligned(4096, (k + 4095) / 4096 * 4096)), n(k) {
        if (!p) throw std::runtime_error("no host memory for a conversation's copy");
        g_held += (long long) n;
    }
    ~Blob() { fc_os::mem_free(p); g_held -= (long long) n; }
    Blob(const Blob&) = delete;
};
using BlobP = std::shared_ptr<Blob>;
struct Page { BlobP b; int rows = 0; };        // rows: positions of the page that are in the copy

struct Conv {                                  // a conversation in host memory, on disk or both
    uint64_t id = 0;
    std::vector<int> ids;                      // the tokens whose rows it has
    std::vector<Page> kv;
    std::map<int, BlobP> st;                   // states by position
    std::vector<int> at;                       // their positions (kept when only the file has the data)
    double used = 0;
    std::string file;                          // where it is on disk, empty: nowhere
    bool in_ram = true, filed = false, pinned = false;   // pinned: a request is being started from it
    size_t file_bytes = 0;
};
using ConvP = std::shared_ptr<Conv>;

struct Seat {
    bool busy = false, warm = false;           // a request has it; idle, with a conversation that can go on
    m5::PageSet p;
    std::vector<int> ids, dev;                 // the prompt and the reply; the prompt as the cards read it
    int n = 0, pos = 0, resume = 0, mark = 0;  // prompt length; rows done; of them reused; end of the shared part
    bool keep = true, archived = true, placed = false, joined = false, parked = false;
    std::vector<Page> kv;                      // copies made so far
    std::map<int, BlobP> st;
    uint64_t id = 0;
    double used = 0;
    int img_at = 0, img_n = 0;
    m5::Gen g;
    m5::Sampling smp;
    long long stat[5] = {0};
    std::string fault;
    bool con = false;                          // steps follow the masks
    int cut = -1;
    int io[32] = {0};
    std::vector<unsigned> mask;
    int row0 = 0;                              // the last step's first row (log-probabilities)
};

int common(const std::vector<int>& a, const int* b, int n) {
    const int m = std::min((int) a.size(), n);
    int i = 0;
    while (i < m && a[(size_t) i] == b[i]) ++i;
    return i;
}
template <class M> int best_state(const M& st, int most) {   // the last state at or before `most`, 0: none
    auto it = st.upper_bound(most);
    return it == st.begin() ? 0 : std::prev(it)->first;
}

struct Core {
    m5::Config cfg;
    std::unique_ptr<m5::Engine> e;
    m5::KvPool pool;
    std::vector<Seat> seat;
    std::list<ConvP> conv;                     // the one used last in front
    int cur = 0, last = -1;
    bool keep_next = true;
    long long ram_limit = 0;
    long long total_tokens = 0;

    // SPEEDY_M5_STATS=N: a line every N steps: times, tokens, chats, the expert cache's misses (counts only)
    struct Watch {
        int every = 0, steps = 0, rows = 0, toks = 0, reads = 0, read_toks = 0;
        double ms = 0, worst = 0, read_ms = 0;
        m5::Engine::Experts was[2];
    } w;
    void watch(double ms, int rows, int toks) {
        if (!w.every) return;
        w.steps++, w.rows += rows, w.toks += toks, w.ms += ms, w.worst = std::max(w.worst, ms);
        if (w.steps < w.every) return;
        char b[2][96];
        for (int i = 0; i < 2; ++i) {
            const m5::Engine::Experts x = e->experts(i), &y = w.was[i];
            std::snprintf(b[i], sizeof b[i], "card %d misses %.2f %% = %.0f a step, copies %.1f, slots %d", i, 100. * (double) (x.misses - y.misses) / (double) std::max(1ll, x.looks - y.looks),
                          (double) (x.misses - y.misses) / w.steps, (double) (x.copies - y.copies) / w.steps, x.slots);
            w.was[i] = x;
        }
        std::fprintf(stderr, "[m5 stats] steps %d, %.2f ms a step (worst %.1f), chats %.2f, tokens %.2f a chat and step; %s; %s; prompt pieces %d, %d tokens, %.0f ms\n", w.steps, w.ms / w.steps, w.worst,
                     (double) w.rows / w.steps, (double) w.toks / std::max(1, w.rows), b[0], b[1], w.reads, w.read_toks, w.read_ms);
        const m5::Engine::Experts a = w.was[0], c = w.was[1];
        const int n = w.every;
        w = Watch{}, w.every = n, w.was[0] = a, w.was[1] = c;
    }

    // ---- disk
    std::string dir;
    uint64_t print = 0, disk_limit = 0, disk_free = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<ConvP> todo;
    bool writing = false;
    std::thread writer;

    void dead_end(const std::exception& x) {   // a stopped card: only a new process helps; the server starts one
        std::fprintf(stderr, "[fastcore] the engine cannot go on: %s\n", x.what());
        std::fflush(stderr);
        fc_os::leave(4);
    }

    // ---------------------------------------------------------------- copies
    void copy_state(int s, int at) {
        Seat& q = seat[(size_t) s];
        if (q.st.count(at)) return;
        auto b = std::make_shared<Blob>(e->state_bytes());
        const size_t each = e->state_bytes() / m5::SPG;
        std::vector<m5::Engine::Move> v;
        for (int g = 0; g < m5::SPG; ++g) v.push_back({q.p.st[(size_t) g], 0, at, b->p + (size_t) g * each});
        auto k = e->mark();
        e->move(v, true, k.get());
        q.st[at] = b;
        // kept: the shared part's, the newest three, and the 16K steps
        if (q.st.size() > 5) {
            std::vector<int> old;
            for (auto& x : q.st) if (x.first != q.mark && x.first % kEvery) old.push_back(x.first);
            for (size_t i = 0; i + 3 < old.size(); ++i) q.st.erase(old[i]);
        }
    }
    // copies the seat's rows that have no copy yet, about `budget` bytes; true: all of the conversation is in host memory
    bool archive(int s, long long budget, bool always = false) {
        Seat& q = seat[(size_t) s];
        if (q.archived) return true;
        const int n = q.pos;
        const long long whole = (long long) m5::kv_pages(n) * (long long) e->kv_bytes();
        if (!always && (n < kLeast || whole > ram_limit)) { q.archived = true; q.kv.clear(); return true; }
        room(whole);
        q.kv.resize((size_t) m5::kv_pages(n));
        std::vector<m5::Engine::Move> v;
        std::vector<std::pair<int, Page>> made;
        for (int i = 0; i < (int) q.kv.size(); ++i) {
            const int rows = std::min(m5::KVPG, n - i * m5::KVPG);
            if (q.kv[(size_t) i].rows >= rows) continue;
            if (!v.empty() && budget <= 0) break;
            Page x{std::make_shared<Blob>(e->kv_bytes()), rows};
            v.push_back({q.p.kv[(size_t) i], rows, 0, x.b->p});
            made.push_back({i, x});
            budget -= (long long) e->kv_bytes();
        }
        if (!v.empty()) {
            auto k = e->mark();
            e->move(v, true, k.get());
            for (auto& x : made) q.kv[(size_t) x.first] = x.second;
            for (int i = 0; i < (int) q.kv.size(); ++i) if (q.kv[(size_t) i].rows < std::min(m5::KVPG, n - i * m5::KVPG)) return false;
        }
        copy_state(s, n);
        auto c = std::make_shared<Conv>();
        c->id = q.id, c->ids.assign(q.ids.begin(), q.ids.begin() + n), c->kv = q.kv, c->st = q.st, c->used = q.used;
        for (auto& x : c->st) c->at.push_back(x.first);
        for (auto it = conv.begin(); it != conv.end();) {
            if ((*it)->id == q.id) { c->file = (*it)->file; it = conv.erase(it); } else ++it;
        }
        conv.push_front(c);
        q.archived = true;
        return true;
    }
    // the same for a conversation that leaves the cards whether there is memory for its copy or not: then it is only read again
    void archive_all(int s) {
        try { archive(s, 1ll << 60); }
        catch (const std::exception& x) {
            if (e->broken()) dead_end(x);
            std::fprintf(stderr, "[fastcore] no copy of a conversation of %d tokens: %s\n", seat[(size_t) s].pos, x.what());
        }
    }
    // host memory for `more` bytes: the conversations unused for longest leave it (their files stay)
    void room(long long more) {
        while (g_held + more > ram_limit) {
            ConvP old;
            for (auto& c : conv) if (c->in_ram && !c->pinned) old = c;
            if (!old) return;
            forget(old);
        }
    }
    void forget(const ConvP& c) {
        for (Seat& q : seat) if (q.id == c->id && !q.busy) q.kv.clear();
        c->kv.clear(), c->st.clear(), c->in_ram = false;
        if (c->filed && !c->file.empty()) return;
        conv.remove(c);
    }

    // ---------------------------------------------------------------- files: "M5CV1", the print, id, tokens, states, pages, then the data
    struct Head { char magic[8]; uint64_t print, id; int32_t n, states, pages, zero; };
    std::string file_of(uint64_t id) const {
        char b[40];
        std::snprintf(b, sizeof b, "/m5-%016llx.conv", (unsigned long long) id);
        return dir + b;
    }
    long long write(const Conv& c, const std::string& path, std::string& why) const {
        const std::string part = path + ".part";
        std::FILE* f = std::fopen(part.c_str(), "wb");
        if (!f) { why = std::strerror(errno); return -1; }
        Head h{"M5CV1", print, c.id, (int32_t) c.ids.size(), (int32_t) c.st.size(), (int32_t) c.kv.size(), 0};
        bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(c.ids.data(), 4, c.ids.size(), f) == c.ids.size();
        long long bytes = (long long) (sizeof h + c.ids.size() * 4);
        for (auto& x : c.st) { const int32_t at = x.first; ok = ok && std::fwrite(&at, 4, 1, f) == 1; bytes += 4; }
        for (auto& x : c.st) { ok = ok && std::fwrite(x.second->p, 1, x.second->n, f) == x.second->n; bytes += (long long) x.second->n; }
        for (auto& x : c.kv) { ok = ok && std::fwrite(x.b->p, 1, x.b->n, f) == x.b->n; bytes += (long long) x.b->n; }
        ok = ok && fc_os::file_flush(f);
        if (!ok) why = std::strerror(errno);
        ok = std::fclose(f) == 0 && ok;
        if (ok && !fc_os::file_replace(part, path)) ok = false, why = std::strerror(errno);
        if (!ok) { fc_os::file_remove(part); return -1; }
        return bytes;
    }
    // data: the rows and states too, else only what a search needs
    ConvP read(const std::string& path, bool data, std::string& why) const {
        fc_os::FileInfo fi;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { why = std::strerror(errno); return nullptr; }
        auto c = std::make_shared<Conv>();
        Head h{};
        const size_t sb = e->state_bytes(), kb = e->kv_bytes();
        bool ok = std::fread(&h, sizeof h, 1, f) == 1 && !std::memcmp(h.magic, "M5CV1", 6) && h.print == print && h.n > 0 && h.n <= (1 << 24) && h.states >= 0 && h.states < 4096 &&
                  h.pages == m5::kv_pages(h.n) && fc_os::file_info(path, &fi) &&
                  (uint64_t) fi.size == sizeof h + (uint64_t) h.n * 4 + (uint64_t) h.states * (4 + sb) + (uint64_t) h.pages * kb;
        if (!ok) why = "not a conversation of this model and these cards";
        if (ok) {
            c->ids.resize((size_t) h.n), c->at.resize((size_t) h.states);
            ok = std::fread(c->ids.data(), 4, c->ids.size(), f) == c->ids.size() && std::fread(c->at.data(), 4, c->at.size(), f) == c->at.size();
            for (int a : c->at) ok = ok && a > 0 && a <= h.n;
            for (int t : c->ids) ok = ok && t >= 0;
            if (!ok) why = "the file is damaged";
        }
        if (ok && data) {
            for (int a : c->at) { auto b = std::make_shared<Blob>(sb); ok = ok && std::fread(b->p, 1, sb, f) == sb; c->st[a] = b; }
            for (int i = 0; i < h.pages && ok; ++i) {
                auto b = std::make_shared<Blob>(kb);
                ok = std::fread(b->p, 1, kb, f) == kb;
                c->kv.push_back({b, std::min(m5::KVPG, h.n - i * m5::KVPG)});
            }
            if (!ok) why = "the file ends early";
        }
        std::fclose(f);
        if (!ok) return nullptr;
        c->id = h.id, c->in_ram = data, c->file_bytes = (size_t) fi.size, c->used = (double) fi.changed;
        return c;
    }
    void disk_open() {
        const char* d = std::getenv("SPEEDY_FC_DISK_CACHE");
        if (!d || !*d || !std::strcmp(d, "0")) return;
        auto gb = [](const char* k, double def) { const char* v = std::getenv(k); return (uint64_t) ((v && *v ? std::atof(v) : def) * 1e9); };
        dir = d, disk_limit = gb("SPEEDY_FC_DISK_CACHE_GB", 32), disk_free = gb("SPEEDY_FC_DISK_RESERVE_GB", 20);
        if (!fc_os::dir_make(dir)) { std::fprintf(stderr, "[fastcore] disk cache: %s cannot be made\n", d); dir.clear(); return; }
        std::vector<std::string> names;
        fc_os::dir_list(dir, names);
        int n = 0;
        for (auto& x : names) {
            if (x.rfind("m5-", 0) != 0 || x.size() < 6 || x.substr(x.size() - 5) != ".conv") continue;
            std::string why;
            ConvP c = read(dir + "/" + x, false, why);
            if (!c) continue;                  // (another model's or another split's: it goes when the space is needed)
            c->file = dir + "/" + x, c->filed = true;
            conv.push_back(c), ++n;
        }
        conv.sort([](const ConvP& a, const ConvP& b) { return a->used > b->used; });
        const double now = seconds();          // (dates of files -> an order on this process's clock)
        int k = 0;
        for (auto& c : conv) c->used = now - 1 - k++;
        std::fprintf(stderr, "[fastcore] disk cache: %s, %d conversations, at most %.0f GB\n", d, n, disk_limit / 1e9);
        writer = std::thread([this] { write_all(); });
        writer.detach();
    }
    bool disk_room(uint64_t need) {
        for (;;) {
            std::vector<std::string> names;
            std::string oldest;
            int64_t when = 0;
            uint64_t sum = 0;
            fc_os::dir_list(dir, names);
            for (auto& x : names) {
                fc_os::FileInfo fi;
                if (x.rfind("m5-", 0) != 0 || !fc_os::file_info(dir + "/" + x, &fi)) continue;
                sum += (uint64_t) fi.size;
                if (oldest.empty() || fi.changed < when) oldest = dir + "/" + x, when = fi.changed;
            }
            const double left = fc_os::disk_free(dir);
            if (sum + need <= disk_limit && (left < 0 || left >= (double) (need + disk_free))) return true;
            if (oldest.empty() || need > disk_limit) return false;
            fc_os::file_remove(oldest);
        }
    }
    void write_all() {
        for (;;) {
            ConvP c;
            {
                std::unique_lock<std::mutex> l(mu);
                writing = false;
                cv.notify_all();
                cv.wait(l, [&] { return !todo.empty(); });
                c = todo.front(), todo.pop_front(), writing = true;
            }
            const uint64_t need = (uint64_t) c->kv.size() * e->kv_bytes() + c->st.size() * e->state_bytes() + c->ids.size() * 4 + 65536;
            std::string why = "no room on the disk";
            const auto t0 = Clock::now();
            const long long b = disk_room(need) ? write(*c, file_of(c->id), why) : -1;
            if (b < 0) std::fprintf(stderr, "[fastcore] disk cache: a conversation of %zu tokens was not written: %s\n", c->ids.size(), why.c_str());
            else std::fprintf(stderr, "[fastcore] disk cache: wrote %zu tokens, %.2f GB in %.1f s\n", c->ids.size(), b / 1e9, std::chrono::duration<double>(Clock::now() - t0).count());
        }
    }
    void persist() {
        if (dir.empty()) return;
        for (int s = 0; s < (int) seat.size(); ++s) if (!seat[(size_t) s].busy && seat[(size_t) s].warm) archive(s, 1ll << 60);
        std::lock_guard<std::mutex> l(mu);
        for (auto it = conv.rbegin(); it != conv.rend(); ++it) {
            Conv& c = **it;
            if (!c.in_ram || c.filed || c.kv.empty()) continue;
            c.filed = true, c.file = file_of(c.id);
            auto x = std::make_shared<Conv>(c);   // (what the writer reads does not change under it)
            todo.push_back(x);
        }
        cv.notify_all();
    }
    bool flush(double most) {
        if (dir.empty()) return true;
        std::unique_lock<std::mutex> l(mu);
        return cv.wait_for(l, std::chrono::milliseconds((long long) (most * 1000)), [&] { return todo.empty() && !writing; });
    }

    // ---------------------------------------------------------------- pages
    void drop(int s) {                         // an idle seat's conversation leaves the cards
        Seat& q = seat[(size_t) s];
        e->batch_drop(s);
        if (q.p.on) { pool.give(q.p); e->give(s, m5::PageSet{}); }
        q.p = m5::PageSet{};
        q.warm = false, q.kv.clear(), q.st.clear(), q.ids.clear(), q.pos = 0, q.archived = true;
    }
    int oldest_idle(int but) const {
        int o = -1;
        for (int s = 0; s < (int) seat.size(); ++s)
            if (s != but && !seat[(size_t) s].busy && seat[(size_t) s].warm && (o < 0 || seat[(size_t) s].used < seat[(size_t) o].used)) o = s;
        return o;
    }
    bool evict(int but) {
        const int o = oldest_idle(but);
        if (o < 0) return false;
        archive_all(o);
        drop(o);
        return true;
    }
    // pages for the seat's next step; false: none left now
    bool grow(int s, int rows) {
        Seat& q = seat[(size_t) s];
        rows = std::min(rows, cfg.ctx);
        const size_t had = q.p.kv.size();
        while (!pool.grow(q.p, rows)) if (!evict(s)) return false;
        if (q.p.kv.size() != had) e->give(s, q.p);
        return true;
    }

    // ---------------------------------------------------------------- a request
    int start(const int* ids, int n, int mark, const void* img, int img_rows) {
        if (n < 1) return -2;
        if (n + 8 > cfg.ctx) return -3;
        // where it can go on from
        int from_seat = -1, best = 0;
        ConvP from;
        for (int s = 0; s < (int) seat.size(); ++s) {
            Seat& q = seat[(size_t) s];
            if (q.busy || !q.warm) continue;
            const int l = common(q.ids, ids, std::min(n - 1, q.pos));
            const int at = l >= q.pos ? q.pos : best_state(q.st, l);
            if (at > best) best = at, from_seat = s;
        }
        for (auto& c : conv) {
            int at = 0;
            const int l = common(c->ids, ids, n - 1);
            for (int a : c->at) if (a <= l) at = std::max(at, a);
            if (at > best) best = at, from = c, from_seat = -1;
        }
        if (best < (from_seat >= 0 ? kShort : kLeast)) best = 0, from = nullptr, from_seat = -1;
        int s = from_seat;
        if (s < 0) {
            for (int i = 0; i < (int) seat.size() && s < 0; ++i) if (!seat[(size_t) i].busy && !seat[(size_t) i].warm) s = i;
            if (s < 0 && (s = oldest_idle(-1)) < 0) return -4;
        }
        if (from && !from->in_ram) {           // its data is on disk
            std::string why;
            const auto t0 = Clock::now();
            room((long long) from->file_bytes);
            ConvP c = read(from->file, true, why);
            if (c) {
                from->kv = c->kv, from->st = c->st, from->in_ram = true;
                std::fprintf(stderr, "[fastcore] disk cache: read %zu tokens, %.2f GB in %.2f s\n", c->ids.size(), c->file_bytes / 1e9, std::chrono::duration<double>(Clock::now() - t0).count());
                fc_os::file_used(from->file);
            } else {
                std::fprintf(stderr, "[fastcore] disk cache: %s: %s\n", from->file.c_str(), why.c_str());
                conv.remove(from);
                from = nullptr, best = 0;
            }
        }
        struct Pin { ConvP c; Pin(ConvP x) : c(x) { if (c) c->pinned = true; } ~Pin() { if (c) c->pinned = false; } } pin(from);
        Seat& q = seat[(size_t) s];
        bool others = false;
        for (Seat& x : seat) others |= x.busy;
        if (from_seat >= 0) {
            const bool whole = best == q.pos;
            const BlobP b = whole ? nullptr : q.st.at(best);
            if (!whole) {                      // it leaves what the seat holds: that conversation stays in host memory
                archive_all(s);
                if (q.pos - best > 64) q.id = fresh();
            }
            if (!make_room(s, n, others, true)) return -1;
            if (!whole) {
                pool.shrink(q.p, (size_t) std::max(m5::kv_pages(n + m5::START_ROWS), 1));
                e->give(s, q.p);
                e->begin(s, best);
                put(s, best, {}, b);
                q.kv.resize(std::min(q.kv.size(), (size_t) m5::kv_pages(best)));
                if (!q.kv.empty()) q.kv.back().rows = std::min(q.kv.back().rows, best - ((int) q.kv.size() - 1) * m5::KVPG);
                q.st.erase(q.st.upper_bound(best), q.st.end());
                q.st[best] = b;
            } else e->begin(s, best);
        } else {
            if (q.warm) { archive_all(s); drop(s); }
            if (!make_room(s, n, others, false)) return -1;
            e->give(s, q.p);
            e->begin(s, best);
            q.id = from ? from->id : fresh();
            if (from) {
                q.kv.assign(from->kv.begin(), from->kv.begin() + m5::kv_pages(best));
                if (!q.kv.empty()) q.kv.back().rows = std::min(q.kv.back().rows, best - ((int) q.kv.size() - 1) * m5::KVPG);
                for (auto& x : from->st) if (x.first <= best) q.st.insert(x);
                put(s, best, q.kv, q.st.at(best));
                if ((int) from->ids.size() - best > 64) q.id = fresh();
                from->used = seconds();
                conv.remove(from), conv.push_front(from);
            }
        }
        q.busy = true, q.warm = false, q.archived = false, q.parked = q.joined = false;
        q.ids.assign(ids, ids + n), q.n = n, q.pos = q.resume = best, q.keep = keep_next;
        q.mark = mark / kTile * kTile;
        if (q.mark < kLeast) q.mark = 0;
        if (q.mark > best && q.mark < kMarkRead && !seen_head(ids, q.mark)) q.mark = 0;
        q.dev = q.ids, q.img_n = 0;
        if (img_rows > 0) {
            std::vector<std::pair<int, int>> used;
            for (Seat& x : seat) if (&x != &q && x.busy && x.img_n) used.push_back({x.img_at, x.img_n});
            q.img_at = fc_img::first_gap(used, img_rows), q.img_n = img_rows;
            e->image_rows(q.img_at, img, img_rows);
            int j = 0;
            for (int& t : q.dev) if (t >= kRow) t = kRow + q.img_at + j++;
        }
        q.g = m5::Gen{}, q.g.seq = s, q.g.o.eos = g_m5.eos;
        std::fill(q.stat, q.stat + 5, 0ll);
        q.fault.clear(), q.con = false, q.cut = -1, q.io[0] = q.io[16] = 0, q.used = seconds();
        cur = last = s;
        return s;
    }
    // A state at the end of a short shared part costs a pass of its own, about as long as reading all of a short prompt again: only for a beginning that an earlier request had too
    std::deque<uint64_t> heads;
    bool seen_head(const int* ids, int n) {
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < n; ++i) h = (h ^ (uint64_t) (uint32_t) ids[i]) * 1099511628211ull;
        if (std::find(heads.begin(), heads.end(), h) != heads.end()) return true;
        heads.push_back(h);
        if (heads.size() > 256) heads.pop_front();
        return false;
    }
    static uint64_t fresh() { static std::mt19937_64 r{std::random_device{}()}; return r() | 1; }
    bool make_room(int s, int n, bool others, bool has) {
        Seat& q = seat[(size_t) s];
        const int rows = std::min(n + m5::START_ROWS, cfg.ctx);
        for (;;) {
            if (has) {
                const int extra = others ? 2048 : 0;
                if (m5::kv_pages(std::min(rows + extra, cfg.ctx)) - (int) q.p.kv.size() <= pool.left() && pool.grow(q.p, rows)) { e->give(s, q.p); return true; }
            } else if (pool.admits(n, cfg.ctx, !others) && pool.start(q.p, rows)) return true;
            if (!evict(s)) return false;
        }
    }
    void put(int s, int at, const std::vector<Page>& kv, const BlobP& st) {
        Seat& q = seat[(size_t) s];
        std::vector<m5::Engine::Move> v;
        for (int i = 0; i < (int) kv.size(); ++i) v.push_back({q.p.kv[(size_t) i], std::min(m5::KVPG, at - i * m5::KVPG), 0, kv[(size_t) i].b->p});
        const size_t each = e->state_bytes() / m5::SPG;
        for (int g = 0; g < m5::SPG; ++g) v.push_back({q.p.st[(size_t) g], 0, at, st->p + (size_t) g * each});
        auto k = e->mark();
        e->move(v, false, k.get());
    }

    // the next piece of the prompt (its last token goes through a step); true: read
    bool prefill(int s, int budget) {
        Seat& q = seat[(size_t) s];
        const int end = q.n - 1;
        if (q.pos >= end) return true;
        if (q.pos % kTile || (q.pos && end - q.pos <= kSteps)) {
            const int k = end - q.pos <= kSteps ? end - q.pos : kTile - q.pos % kTile;
            std::vector<int> t(q.dev.begin() + q.pos, q.dev.begin() + q.pos + k);
            if (cfg.seqs > 1) { if (e->feed_multi({{s, t, q.dev[(size_t) (q.pos + k)]}})[0]) throw std::runtime_error("a number overflowed in the prompt"); }
            else e->feed(s, t, q.dev[(size_t) (q.pos + k)]);
            q.pos += k;
        } else {
            int k = std::min({std::max(budget, kTile) / kTile * kTile, end - q.pos, kEvery - q.pos % kEvery});
            if (q.mark > q.pos) k = std::min(k, q.mark - q.pos);
            e->prefill_more(s, q.dev.data() + q.pos, k, q.dev[(size_t) (q.pos + k)]);
            q.pos += k;
        }
        if (q.keep && q.pos >= kLeast && (q.pos == q.mark || q.pos == end || q.pos % kEvery == 0)) copy_state(s, q.pos);
        return q.pos >= end;
    }
    int first(int s) {
        Seat& q = seat[(size_t) s];
        e->sampling(s, q.smp);
        std::vector<int> h(q.ids);
        for (int& t : h) if (t >= kRow) t = kImg;
        e->lookup(s, h.data(), (int) h.size(), g_m5.lookup);
        q.g.tok = q.ids.back(), q.g.left = cfg.ctx - q.pos, q.g.o.depth = cfg.mtp;
        int out[64];
        const int c = step(s, out);
        return c > 0 ? out[0] : -1;
    }

    // ---------------------------------------------------------------- steps
    void plan(Seat& q) {                       // the masks and drafts of the next step
        m5::Gen& g = q.g;
        if (q.con) {
            const int k = std::min(std::max(q.io[16], 0), kRows - 1);
            g.conf.resize((size_t) k, 0.96f);
            g.drafts.assign(q.io + 17, q.io + 17 + k);
            g.masks = q.mask.data();
            return;
        }
        g.masks = nullptr;
        if (q.cut >= 0)
            for (size_t i = 0; i < g.drafts.size(); ++i)
                if (g.drafts[i] == q.cut) { g.drafts.resize(i); g.conf.resize(std::min(g.conf.size(), i)); break; }
    }
    void after(Seat& q, int s, const std::vector<int>& t) {
        q.ids.insert(q.ids.end(), t.begin(), t.end());
        q.pos = e->next_pos(s);
        q.io[0] = (int) std::min<size_t>(q.g.drafts.size(), kRows - 1);
        for (int i = 0; i < q.io[0]; ++i) q.io[1 + i] = q.g.drafts[(size_t) i];
        q.io[16] = 0;
    }
    void leave_batch(int s) {                  // back to steps of its own, with its drafts
        Seat& q = seat[(size_t) s];
        if (!q.joined) return;
        if (m5::BatchSeq* b = e->batch_at(s)) q.g.tok = b->tok, q.g.drafts = b->dr, q.g.conf = b->conf;
        e->batch_drop(s);
        q.joined = false;
    }
    int step(int s, int* out) {                // one seat alone
        Seat& q = seat[(size_t) s];
        if (!q.fault.empty() || q.g.left <= 0) return 0;
        if (!grow(s, q.pos + kRows + 1)) return 0;
        leave_batch(s);
        plan(q);
        q.g.out.clear();
        const m5::SpecStats was = q.g.st;
        const auto t0 = Clock::now();
        try { e->round(q.g); }
        catch (const std::exception& x) {
            if (e->broken()) dead_end(x);
            q.fault = x.what();
        }
        const m5::SpecStats& st = q.g.st;
        const long long dr = (st.rows - was.rows) - (st.steps - was.steps), ok = (st.tokens - was.tokens) - (st.steps - was.steps), ld = st.lk_drafts - was.lk_drafts, lh = st.lk_held - was.lk_held;
        q.stat[0] += st.steps - was.steps, q.stat[1] += dr - ld, q.stat[2] += std::max(ok - lh, 0ll), q.stat[3] += ld, q.stat[4] += lh;
        q.row0 = 0;
        const std::vector<int> t = q.g.out;
        watch(std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), 1, (int) t.size());
        after(q, s, t);
        std::copy(t.begin(), t.end(), out);
        return (int) t.size();
    }
    // A reply that finds no room gives its pages to the others and waits. Without host memory for its copy it ends, it alone, and its pages are free all the same
    void park(int s) {
        Seat& q = seat[(size_t) s];
        leave_batch(s);
        q.smp = e->sampling_of(s);
        q.archived = false;
        try {
            if (!archive(s, 1ll << 60, true) || q.kv.empty() || !q.st.count(q.pos)) q.fault = "no room for the reply";
        } catch (const std::exception& x) {
            if (e->broken()) dead_end(x);
            q.fault = std::string("no room for the reply on the cards, and ") + x.what();
        }
        pool.give(q.p), e->give(s, m5::PageSet{});
        q.p = m5::PageSet{}, q.parked = q.fault.empty(), q.g.drafts.clear(), q.g.conf.clear();
    }
    bool unpark(int s, bool alone) {
        Seat& q = seat[(size_t) s];
        const int rows = std::min(q.pos + m5::START_ROWS + kRows, cfg.ctx);
        while (!(pool.admits(q.pos, cfg.ctx, alone) && pool.start(q.p, rows))) if (!evict(s)) return false;
        e->give(s, q.p), e->begin(s, q.pos);
        put(s, q.pos, q.kv, q.st.at(q.pos));
        e->sampling(s, q.smp);
        q.parked = false;
        return true;
    }
    // pages for the next step of s, if need be those of the newest others in `order` (the oldest first); false: s waits itself, or has ended
    bool make_way(int s, const std::vector<int>& order) {
        const int rows = seat[(size_t) s].pos + kRows + 1;
        if (grow(s, rows)) return true;
        for (auto it = order.rbegin(); it != order.rend() && *it != s; ++it) {
            const Seat& y = seat[(size_t) *it];
            if (y.parked || !y.p.on || !y.fault.empty()) continue;
            park(*it);
            if (grow(s, rows)) return true;
        }
        park(s);
        return false;
    }
    int lone(int s, int* out) {                // a step of one reply, beside others or not
        Seat& q = seat[(size_t) s];
        if (!q.fault.empty() || q.g.left <= 0) return 0;
        std::vector<int> order;                // the replies under way; a prompt that is being read keeps its pages
        bool alone = true;
        for (int i = 0; i < (int) seat.size(); ++i) {
            const Seat& x = seat[(size_t) i];
            if (i != s && x.busy && x.p.on) alone = false;
            if (i == s || (x.busy && (int) x.ids.size() > x.n)) order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return seat[(size_t) a].used < seat[(size_t) b].used; });
        if (q.parked && !unpark(s, alone)) return 0;
        return make_way(s, order) ? step(s, out) : 0;
    }
    void steps(const int* slots, int n, int* out, int* cnt) {
        std::vector<int> run;
        std::vector<int> order(slots, slots + n);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return seat[(size_t) a].used < seat[(size_t) b].used; });
        for (int s : order) {                  // the oldest first: the newest is the one that waits
            Seat& q = seat[(size_t) s];
            if (!q.fault.empty() || q.g.left <= 0) continue;
            if (q.parked && !unpark(s, run.empty())) continue;
            if (make_way(s, order)) run.push_back(s);
        }
        if (run.empty()) return;
        auto place = [&](int s) { return (int) (std::find(slots, slots + n, s) - slots); };
        if (run.size() == 1) { const int i = place(run[0]); cnt[i] = step(run[0], out + (size_t) i * 64); return; }
        for (int s = 0; s < (int) seat.size(); ++s) if (m5::BatchSeq* b = e->batch_at(s)) b->hold = std::find(run.begin(), run.end(), s) == run.end();
        for (int s : run) {
            Seat& q = seat[(size_t) s];
            if (q.joined && !q.con && q.cut < 0) if (m5::BatchSeq* b = e->batch_at(s)) { b->left = std::min(q.g.left, e->room(s)); continue; }
            leave_batch(s);
            plan(q);
            q.g.left = std::min(q.g.left, e->room(s));
            if (q.g.left <= 0) continue;
            e->batch_add(q.g);
            q.joined = true;
        }
        std::vector<m5::BatchOut> v;
        const auto t0 = Clock::now();
        try { v = e->batch_step(cfg.mtp); }
        catch (const std::exception& x) {
            if (e->broken()) dead_end(x);
            for (int s : run) seat[(size_t) s].fault = x.what();
            return;
        }
        int all = 0;
        for (auto& x : v) all += (int) x.toks.size();
        watch(std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (int) v.size(), all);
        for (auto& w : v) {
            Seat& q = seat[(size_t) w.seq];
            const int i = place(w.seq);
            if (i >= n) continue;
            const int got = (int) w.toks.size();
            q.stat[0]++, q.stat[w.lk ? 3 : 1] += w.rows - 1, q.stat[w.lk ? 4 : 2] += std::max(got - 1, 0);
            q.row0 = w.first, q.g.left -= got;
            if (m5::BatchSeq* b = e->batch_at(w.seq)) q.g.tok = b->tok, q.g.drafts = b->dr, q.g.conf = b->conf;
            else q.joined = false, q.g.tok = got ? w.toks.back() : q.g.tok, q.g.drafts.clear(), q.g.conf.clear();
            if (w.bad) q.fault = "a number overflowed in the reply";
            after(q, w.seq, w.toks);
            std::copy(w.toks.begin(), w.toks.end(), out + (size_t) i * 64);
            cnt[i] = got;
        }
    }
    void release(int s) {
        Seat& q = seat[(size_t) s];
        if (!q.busy) return;
        leave_batch(s);
        q.busy = false, q.joined = false, q.img_n = 0, q.used = seconds();
        if (q.parked) { q.parked = false; q.ids.clear(); q.kv.clear(); q.st.clear(); q.pos = 0; q.archived = true; return; }   // (its copy is in the store)
        q.pos = e->next_pos(s);
        const bool good = q.keep && q.fault.empty() && e->alive(s) && q.pos >= kShort && q.pos <= (int) q.ids.size();
        if (!good) return drop(s);
        q.ids.resize((size_t) q.pos), q.dev.clear(), q.warm = true, q.archived = false;
    }
};
Core* C(void* e) { return (Core*) e; }
Seat* S(void* e, int s) { return s >= 0 && s < (int) C(e)->seat.size() ? &C(e)->seat[(size_t) s] : nullptr; }
int say(char* b, int n, const std::string& s) { if (n > 0) std::snprintf(b, (size_t) n, "%s", s.c_str()); return 1; }
}  // namespace

namespace unit {                               // the names of session_tmp.h; ../unit/calls.hpp gives them to the server
void* fc_create(const char* model, const char*, int max_t, const char*) try {
    auto c = std::make_unique<Core>();
    m5::Config& g = c->cfg;
    const int seats = std::max(1, g_m5.seats);
    g.model = model, g.mtp_model = g_m5.mtp_model, g.mtp = g_m5.drafts, g.lookup = g_m5.lookup;
    g.ctx = g_m5.chat > 0 ? std::min(g_m5.chat, max_t) : max_t;
    g.seqs = seats, g.rows = seats == 1 ? 8 : std::min(32, std::max(8, seats * 4));
    g.pool = m5::kv_pages(max_t) + seats * (m5::SPG + 1) + m5::POOL_FIXED;
    c->e = std::make_unique<m5::Engine>(g);
    g.ctx = c->e->context();
    c->pool = m5::KvPool(c->e->pool_pages(), c->e->state_span());
    c->total_tokens = max_t;
    if (const char* v = std::getenv("SPEEDY_M5_STATS")) c->w.every = std::max(0, std::atoi(v));
    c->seat.resize((size_t) seats);
    for (Seat& q : c->seat) q.mask.assign((size_t) kRows * kWords, ~0u);
    if (seats == 1) c->e->warm(8, false), c->e->warm(8, true);
    if (!g_m5.mmproj.empty()) {
        std::string err;
        if (!m5_vision_open(g_m5.mmproj, m5::H, err)) throw std::runtime_error("--mmproj: " + err);
    }
    const double left = (double) fc_hostmem::headroom(true);
    c->ram_limit = (long long) (g_m5.archive_gb >= 0 ? g_m5.archive_gb * 1e9 : std::min(40e9, std::max(0.0, left * 0.5)));
    uint64_t h = 1469598103934665603ull;       // what a stored conversation depends on
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    for (const std::string& p : {std::string(model), g_m5.mtp_model}) {
        fc_os::FileInfo fi;
        if (fc_os::file_info(p, &fi)) mix((uint64_t) fi.size), mix((uint64_t) fi.changed);
    }
    mix(c->e->kv_bytes()), mix(c->e->state_bytes()), mix(m5::KVPG), mix((uint64_t) g.gdp8), mix(1);
    c->print = h;
    c->disk_open();
    std::fprintf(stderr, "%s[fastcore] Mistral 5: %d seat(s), %d tokens a chat, %d pages; conversations: up to %.1f GB of host memory\n", c->e->vram().c_str(), seats, g.ctx, c->e->pool_pages(), c->ram_limit / 1e9);
    return c.release();
} catch (const std::exception& x) {
    std::fprintf(stderr, "[fastcore] the fast Mistral 5 engine does not start: %s\n", x.what());
    return nullptr;
}
int fc_max_context(void* e) { return C(e)->cfg.ctx; }
int fc_vocab(void*) { return m5::VOCAB; }
int fc_num_slots(void* e) { return (int) C(e)->seat.size(); }
long long fc_pool_tokens(void* e) { return C(e)->total_tokens; }
void fc_set_keep(void* e, int keep) { C(e)->keep_next = keep != 0; }

int fc_start_begin(void* e, const int* ids, int n, int, unsigned long long, int hint, const void* img, int img_rows, const int*, int) try {
    return C(e)->start(ids, n, hint, img, img_rows);
} catch (const std::exception& x) {
    if (C(e)->e->broken()) C(e)->dead_end(x);
    std::fprintf(stderr, "[fastcore] the request does not start: %s\n", x.what());
    return -2;
}
int fc_prefill_pos(void* e, int s) { return S(e, s) ? S(e, s)->pos : -1; }
int fc_prefill_more_slot(void* e, int s, int budget) {
    Seat* q = S(e, s);
    if (!q || !q->fault.empty()) return 1;
    try {
        const auto t0 = Clock::now();
        const int was = q->pos;
        const bool done = C(e)->prefill(s, budget);
        auto& w = C(e)->w;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        w.reads++, w.read_toks += q->pos - was, w.read_ms += ms;
        if (w.every) std::fprintf(stderr, "[m5 stats] prompt piece %d tokens at %d of %d, %.0f ms\n", q->pos - was, was, q->n, ms);
        return done;
    }
    catch (const std::exception& x) {
        if (C(e)->e->broken()) C(e)->dead_end(x);
        q->fault = x.what();
        return 1;
    }
}
int fc_start_finish_slot(void* e, int s) {
    Seat* q = S(e, s);
    if (!q || !q->fault.empty()) return -1;
    try { return C(e)->first(s); }
    catch (const std::exception& x) {
        if (C(e)->e->broken()) C(e)->dead_end(x);
        q->fault = x.what();
        return -1;
    }
}
int fc_slot_fault(void* e, int s, char* b, int n) { return S(e, s) && !S(e, s)->fault.empty() ? say(b, n, S(e, s)->fault) : 0; }

void fc_set_sampling(void* e, float t, float top_p, int top_k, float min_p, unsigned long long seed) {
    m5::Sampling& s = C(e)->seat[(size_t) C(e)->cur].smp;
    s = m5::Sampling{};
    s.temp = t, s.top_p = top_p, s.top_k = top_k, s.min_p = min_p, s.seed = seed;
}
int fc_set_rules(void* e, int s, int, float repeat, float freq, float present, const float* bias, int from) {
    Seat* q = S(e, s);
    if (!q || repeat != 1.f) return 0;
    q->smp.presence = present, q->smp.frequency = freq;
    if (bias) for (int i = 0; i < m5::VOCAB; ++i) if (bias[i] != 0.f) q->smp.bias[i] = std::max(bias[i], -100.f);
    if (present != 0.f || freq != 0.f) for (int i = std::max(from, 0); i + 1 < q->n; ++i) q->smp.seen[q->ids[(size_t) i] >= kRow ? kImg : q->ids[(size_t) i]]++;
    return 1;
}
void fc_set_limit(void* e, int s, int tokens) { if (Seat* q = S(e, s)) q->g.left = std::max(tokens, 0); }
void fc_draft_stats(void* e, int s, long long* o) { if (Seat* q = S(e, s)) std::copy(q->stat, q->stat + 5, o); }
void fc_draft_counts(void* e, int s, speedy::fastcore::DraftCounts* o) { if (Seat* q = S(e, s)) std::copy(q->stat, q->stat + 5, o->sum); }

int fc_spec_step(void* e, int* out) try {
    return C(e)->lone(C(e)->cur, out);
} catch (const std::exception& x) {
    if (C(e)->e->broken()) C(e)->dead_end(x);
    C(e)->seat[(size_t) C(e)->cur].fault = x.what();
    return 0;
}
void fc_step_batch(void* e, const int* slots, int n, int* out, int* cnt) try { C(e)->steps(slots, n, out, cnt); }
catch (const std::exception& x) {
    if (C(e)->e->broken()) C(e)->dead_end(x);
    for (int i = 0; i < n; ++i) if (!cnt[i]) C(e)->seat[(size_t) slots[i]].fault = x.what();
}
void fc_resume(void* e, int s) { if (S(e, s)) C(e)->cur = s; }
void fc_release(void* e, int s) {
    if (!S(e, s)) return;
    try { C(e)->release(s); }
    catch (const std::exception& x) { if (C(e)->e->broken()) C(e)->dead_end(x); std::fprintf(stderr, "[fastcore] release: %s\n", x.what()); C(e)->drop(s); }
}

unsigned* fc_mask_buffer(void* e, int s) { return S(e, s)->mask.data(); }
int* fc_spec_io(void* e, int s) { return S(e, s)->io; }
void fc_constrain(void* e, int s, int on) { if (Seat* q = S(e, s)) q->con = on != 0; }
int fc_cut_after(void* e, int s, int tok) { if (Seat* q = S(e, s)) q->cut = tok; return 1; }
int fc_logits_read(void* e, int s, int row, float* out) try {
    static std::vector<float> z;
    const float f = C(e)->e->logits(S(e, s)->row0 + row, z);
    for (size_t i = 0; i < z.size(); ++i) out[i] = z[i] * f;
    return m5::VOCAB;
} catch (const std::exception& x) { if (C(e)->e->broken()) C(e)->dead_end(x); return 0; }

int fc_archive_more(void* e, long long budget) try {
    Core& c = *C(e);
    for (int s = 0; s < (int) c.seat.size(); ++s) {
        Seat& q = c.seat[(size_t) s];
        if (!q.busy && q.warm && !q.archived) { c.archive(s, budget); return 0; }
    }
    return 1;
} catch (const std::exception& x) {
    if (C(e)->e->broken()) C(e)->dead_end(x);
    std::fprintf(stderr, "[fastcore] no copy of the conversation: %s\n", x.what());
    for (Seat& q : C(e)->seat) if (!q.busy) q.archived = true;
    return 1;
}
void fc_mem_guard(void* e) {                   // another program needs the memory: copies go, the oldest first
    Core& c = *C(e);
    if (fc_hostmem::available() > (4ull << 30)) return;
    ConvP old;
    for (auto& x : c.conv) if (x->in_ram && !x->pinned) old = x;
    if (old) { std::fprintf(stderr, "[fastcore] host memory is short: a conversation of %zu tokens leaves it\n", old->ids.size()); c.forget(old); fc_os::heap_trim(); }
}
void fc_persist(void* e) { try { C(e)->persist(); } catch (const std::exception& x) { std::fprintf(stderr, "[fastcore] disk cache: %s\n", x.what()); } }
int fc_disk_flush(void* e, double s) { return C(e)->flush(s); }
int fc_session_save(void* e, const char* path, long long* bytes, char* why, int nwhy) try {
    Core& c = *C(e);
    Seat* q = S(e, c.last);
    if (!q || q->busy || !q->warm) { say(why, nwhy, "no conversation to save"); return -3; }
    q->archived = false;
    c.archive(c.last, 1ll << 60);
    if (c.conv.empty() || c.conv.front()->id != q->id) { say(why, nwhy, "no host memory for its copy"); return -2; }
    std::string w;
    *bytes = c.write(*c.conv.front(), path, w);
    if (*bytes < 0) { say(why, nwhy, w); return -1; }
    return q->pos;
} catch (const std::exception& x) { if (C(e)->e->broken()) C(e)->dead_end(x); say(why, nwhy, x.what()); return -2; }
int fc_session_restore(void* e, const char* path, long long* bytes, char* why, int nwhy) try {
    Core& c = *C(e);
    std::string w;
    ConvP x = c.read(path, true, w);
    if (!x) { say(why, nwhy, w); return -3; }
    *bytes = (long long) x->file_bytes, x->used = seconds();
    for (auto it = c.conv.begin(); it != c.conv.end();) it = (*it)->id == x->id ? c.conv.erase(it) : std::next(it);
    c.conv.push_front(x);
    return (int) x->ids.size();
} catch (const std::exception& x) { say(why, nwhy, x.what()); return -2; }
void fc_vram_hold(void* e, long long, long long* o) { o[0] = std::min(C(e)->e->free_bytes(0), C(e)->e->free_bytes(1)); o[1] = o[2] = 0; }
}  // namespace unit
constexpr speedy::fastcore::Unit kUnit{
    .create = unit::fc_create, .max_context = unit::fc_max_context, .vocab = unit::fc_vocab, .num_slots = unit::fc_num_slots, .pool_tokens = unit::fc_pool_tokens,
    .start_begin = unit::fc_start_begin, .prefill_pos = unit::fc_prefill_pos, .prefill_more_slot = unit::fc_prefill_more_slot, .start_finish_slot = unit::fc_start_finish_slot,
    .slot_fault = unit::fc_slot_fault, .set_sampling = unit::fc_set_sampling, .spec_step = unit::fc_spec_step, .step_batch = unit::fc_step_batch, .resume = unit::fc_resume,
    .release = unit::fc_release, .mask_buffer = unit::fc_mask_buffer, .spec_io = unit::fc_spec_io, .constrain = unit::fc_constrain, .cut_after = unit::fc_cut_after,
    .set_rules = unit::fc_set_rules, .set_limit = unit::fc_set_limit, .set_keep = unit::fc_set_keep, .archive_more = unit::fc_archive_more, .mem_guard = unit::fc_mem_guard,
    .persist = unit::fc_persist, .disk_flush = unit::fc_disk_flush, .session_save = unit::fc_session_save, .session_restore = unit::fc_session_restore, .vram_hold = unit::fc_vram_hold,
    .logits_read = unit::fc_logits_read, .draft_stats = unit::fc_draft_stats, .draft_counts = unit::fc_draft_counts
};
#include "../unit/calls.hpp"
