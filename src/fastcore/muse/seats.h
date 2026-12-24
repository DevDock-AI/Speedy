// Chats of Muse: which seat a request gets, what it goes on from, where waiting chats are. No CUDA: the cards are a Machine; tests/fastcore/muse_seats_test.cpp has one in plain memory.
//
// A chat has pages (K/V of the global layers, 64 tokens each; whole pages are shared by chats with the same beginning) and a ring (the window layers' K/V of the last 2,048 tokens), which only
// a seat has on the cards. Pages can be cut anywhere. The ring cannot: a value in it depends, layer by layer, on up to 39 windows before it, so reading only the last 2,048 tokens again gives
// other numbers than the first reading did. So a chat goes on from a position whose ring was copied (end of a reply, end of the shared part, every 8,192 tokens of a prompt), and the
// tokens after it are read again: the result is that of a chat never interrupted.
// A chat that waits stays on the cards while nobody needs its pages, then goes to host memory, then to disk. It is forgotten only when neither has room.
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "kv_plan.h"
#include "speedy/fastcore/os.hpp"

namespace muse {
struct Machine {                               // the cards; calls are done when they return (the engine queues the copies and waits)
    virtual ~Machine() = default;
    virtual size_t page_size() const = 0;      // host bytes of a page, both cards
    virtual size_t ring_size(bool drafter) const = 0;   // of a seat's ring; with the drafter's ring behind it
    virtual void* host(size_t bytes) = 0;      // memory the cards copy to and from; nullptr: none left
    virtual void host_free(void* p, size_t bytes) = 0;
    virtual void table(int seat, const std::vector<int>& pages) = 0;   // the seat's pages in the order of the positions
    virtual void begin(int seat, int pos) = 0; // the seat goes on at pos
    virtual void page_copy(int from, int to) = 0;
    struct Move { int page; void* host; };
    virtual void pages(const std::vector<Move>& v, bool to_host) = 0;
    virtual void ring(int seat, void* host, bool drafter, bool to_host) = 0;    // drafter = false on the way back: the drafter starts
                                               // with no text before pos. The position its ring is valid from goes with the copy
};
struct Limits {
    int seats = 4, chat = 200000, pages = 15625;
    long long ram = 40ll << 30, disk = 0;      // bytes for waiting chats
    std::string dir;                           // of the files; empty: none
    double keep_free = 0;                      // bytes of that disk the files leave free
    double (*disk_left)(const std::string&) = fc_os::disk_free;
    uint64_t print = 0;                        // what a file depends on: model, layout
    int every = 8192, ends = 4;                // tokens between two rings of a prompt; ends of replies whose rings are kept
    int least = 32;                            // the least that is worth going on from
};
struct Counts { long long live = 0, pool = 0, ram = 0, disk = 0, fresh = 0, reread = 0, lost = 0, lost_with_ram = 0, to_ram = 0, to_disk = 0, parked = 0; };

// The checksum at the end of a chat's file, over everything before it, part by part as written. Each step can be undone, so a changed byte always changes the sum
struct Sum {
    uint64_t h = 1469598103934665603ull;
    static uint64_t mix(uint64_t a, uint64_t x) { a = (a ^ x) * 0x9E3779B97F4A7C15ull; return a ^ (a >> 32); }
    void add(const void* p, size_t n) {
        const char* c = (const char*) p;
        uint64_t l[4] = {h, 1, 2, 3}, x[4];
        size_t i = 0;
        for (; i + 32 <= n; i += 32) { std::memcpy(x, c + i, 32); for (int k = 0; k < 4; k++) l[k] = mix(l[k], x[k]); }
        if (i < n) { std::memset(x, 0, 32), std::memcpy(x, c + i, n - i); for (int k = 0; k < 4; k++) l[k] = mix(l[k], x[k]); }
        h = mix(l[0], n);
        for (int k = 1; k < 4; k++) h = mix(h, l[k]);
    }
};
class Seats {
    struct Blob {
        Machine& m; void* p; size_t n; long long& held; bool drafter;
        Blob(Machine& k, size_t b, long long& h, bool d = false) : m(k), p(k.host(b)), n(b), held(h), drafter(d) { if (p) held += (long long) n; }
        ~Blob() { if (p) m.host_free(p, n), held -= (long long) n; }
        Blob(const Blob&) = delete;
    };
    using BlobP = std::shared_ptr<Blob>;
    struct Page { int pool = -1; BlobP ram; };
    struct Chat {
        uint64_t id = 0;
        std::vector<int> ids;                  // tokens whose rows are there
        std::vector<Page> kv;                  // pages_of(ids); empty: only the file has them
        std::map<int, BlobP> rings;            // by position
        std::vector<int> at;                   // positions of the file's rings
        std::vector<int> ends;                 // of them the ends of replies, oldest first
        int seat = -1, mark = 0, asked = 0, hold = 0;     // asked: where the reply begins; hold: in use by a call that makes room, so it does not leave
        bool busy = false, tool = false, parked = false;    // tool: it waits for the result of a call, so it comes back soon
        long long used = 0;                    // order of use
        std::string file;
        int file_n = 0;                        // tokens in it
        bool goes = false;                     // persist() does not keep its file
    };
    using ChatP = std::shared_ptr<Chat>;
    struct Hold { ChatP c; explicit Hold(ChatP x) : c(std::move(x)) { if (c) c->hold++; } ~Hold() { if (c) c->hold--; } Hold(const Hold&) = delete; };
    struct File { char magic[8]; uint64_t print, id; int32_t n, rings, ends, order; };       // order: of use, from 1; 0: a file from before it was kept

    Machine& m_;
    Limits lim_;
    std::set<int> free_;
    std::vector<int> refs_;
    std::list<ChatP> chats_;
    std::vector<ChatP> seat_;
    long long held_ = 0, clock_ = 0;
    uint64_t next_ = 1;
    Counts n_;

    static int common(const std::vector<int>& a, const int* b, int n) { const int m = std::min((int) a.size(), n); int i = 0; while (i < m && a[(size_t) i] == b[i]) i++; return i; }
    // ---- pages
    int take() { const int p = *free_.begin(); free_.erase(free_.begin()); refs_[(size_t) p] = 1; return p; }
    void drop(int& p) { if (p >= 0 && !--refs_[(size_t) p]) free_.insert(p); p = -1; }
    static int rows(const Chat& c, int i) { return std::min(PAGE, (int) c.ids.size() - i * PAGE); }
    int own(const Chat& c) const { int k = 0; for (auto& p : c.kv) k += p.pool >= 0 && refs_[(size_t) p.pool] == 1; return k; }   // pages that come free when it leaves
    std::vector<int> pool_list(const Chat& c) const { std::vector<int> v; for (auto& p : c.kv) v.push_back(p.pool); return v; }
    // ---- host memory and disk
    BlobP blob(size_t bytes, bool drafter, const Chat* keep) {
        if (!room_ram((long long) bytes, keep)) return nullptr;
        for (;;) {
            auto b = std::make_shared<Blob>(m_, bytes, held_, drafter);
            if (b->p) return b;
            if (!ram_leaves(keep)) return nullptr;       // the machine has less than the limit says
        }
    }
    bool in_ram(const Chat& c) const { if (!c.rings.empty()) return true; for (auto& p : c.kv) if (p.ram) return true; return false; }
    bool on_cards(const Chat& c) const { if (c.kv.empty()) return false; for (auto& p : c.kv) if (p.pool < 0) return false; return true; }
    bool filed(const Chat& c) const { return !c.file.empty() && c.file_n == (int) c.ids.size(); }
    // The chat whose copies leave host memory next. First those that lose nothing by it (a file has them), then those that can go to disk, then the one unused for longest; one that waits for a tool last
    ChatP leaver(const Chat* keep) const {
        ChatP o;
        auto rank = [&](const Chat& c) { return std::array<long long, 3>{c.tool ? 1 : 0, filed(c) ? 0 : 1, c.used}; };
        for (auto& c : chats_) if (c.get() != keep && !c->busy && !c->hold && in_ram(*c) && (!o || rank(*c) < rank(*o))) o = c;
        return o;
    }
    bool ram_leaves(const Chat* keep) {
        ChatP c = leaver(keep);
        if (!c) return false;
        if (!filed(*c) && !save(*c)) {         // neither RAM nor disk: it is gone
            n_.lost++;
            if (held_ + (long long) (m_.page_size() + m_.ring_size(true)) <= lim_.ram) n_.lost_with_ram++;
            forget(c);
            return true;
        }
        shed(*c);
        return true;
    }
    void shed(Chat& c) {                       // the file is all that stays; a seat's chat on the cards keeps its pages and its live end
        c.rings.clear();
        if (c.seat >= 0) { for (auto& p : c.kv) p.ram = nullptr; return; }
        for (auto& p : c.kv) drop(p.pool);
        c.kv.clear();
    }
    bool room_ram(long long more, const Chat* keep) { while (held_ + more > lim_.ram) if (!ram_leaves(keep)) return false; return true; }
    void forget(const ChatP& c) {
        for (auto& p : c->kv) drop(p.pool);
        if (c->seat >= 0) seat_[(size_t) c->seat] = nullptr;
        if (!c->file.empty()) fc_os::file_remove(c->file);
        c->kv.clear(), c->rings.clear(), c->seat = -1;
        chats_.remove(c);
    }
    bool copy_pages(Chat& c, long long budget = 1ll << 60) {   // pages without a copy -> host memory; false: not all
        std::vector<Machine::Move> v;
        std::vector<std::pair<int, BlobP>> made;
        bool all = true;
        for (int i = 0; i < (int) c.kv.size(); i++) if (c.kv[(size_t) i].pool >= 0 && !c.kv[(size_t) i].ram) {
            if (budget <= 0) { all = false; break; }
            auto b = blob(m_.page_size(), false, &c);
            if (!b) { all = false; break; }
            v.push_back({c.kv[(size_t) i].pool, b->p}), made.push_back({i, b}), budget -= (long long) b->n;
        }
        if (!v.empty()) m_.pages(v, true);
        for (auto& x : made) c.kv[(size_t) x.first].ram = x.second;
        return all;
    }
    bool keep_ring(Chat& c, int pos, bool drafter) {
        if (auto it = c.rings.find(pos); it != c.rings.end() && it->second->drafter >= drafter) return true;
        auto b = blob(m_.ring_size(drafter), drafter, &c);
        if (!b) return false;
        m_.ring(c.seat, b->p, drafter, true);
        c.rings[pos] = b;
        return true;
    }
    // an idle or parked chat leaves the cards; its copies are made first
    bool leave(const ChatP& c) {
        const Hold h(c);
        if (c->seat >= 0 && !c->ids.empty() && !keep_ring(*c, (int) c->ids.size(), true)) return false;
        if (!copy_pages(*c)) return false;
        for (auto& p : c->kv) drop(p.pool);
        if (c->seat >= 0) seat_[(size_t) c->seat] = nullptr, c->seat = -1;
        n_.to_ram++;
        return true;
    }
    void unseat(const ChatP& c) {              // its pages stay on the cards, its seat goes to another one
        const Hold h(c);
        if (!keep_ring(*c, (int) c->ids.size(), true)) { n_.lost++; forget(c); return; }
        seat_[(size_t) c->seat] = nullptr, c->seat = -1;
    }
    bool room_pool(int pages, const Chat* keep) {      // the idle chats that give the cards something back, the longest unused first, those that wait for a tool last
        while ((int) free_.size() < pages) {
            ChatP o;
            for (auto& c : chats_) if (c.get() != keep && !c->busy && !c->hold && own(*c) && (!o || std::pair(c->tool, c->used) < std::pair(o->tool, o->used))) o = c;
            if (!o) return false;
            if (!leave(o)) { n_.lost++, forget(o); }
        }
        return true;
    }
    bool give(Chat& c, int tokens) {           // pages for so many tokens
        const int want = pages_of(std::min(tokens, lim_.chat)), more = want - (int) c.kv.size();
        if (more <= 0) return true;
        if (!room_pool(more, &c)) return false;
        for (int i = 0; i < more; i++) c.kv.push_back({take(), nullptr});
        return true;
    }
    bool back(Chat& c, int upto) {             // the pages of the first `upto` tokens on the cards again
        std::vector<int> need;
        for (int i = 0; i < pages_of(upto); i++) if (c.kv[(size_t) i].pool < 0) need.push_back(i);
        if (need.empty()) return true;
        if (!room_pool((int) need.size(), &c)) return false;
        std::vector<Machine::Move> v;
        for (int i : need) c.kv[(size_t) i].pool = take(), v.push_back({c.kv[(size_t) i].pool, c.kv[(size_t) i].ram->p});
        m_.pages(v, false);
        return true;
    }
    // ---- files: head, tokens, ends, ring positions with a flag for the drafter's part, rings, pages, checksum
    std::string name(uint64_t id) const { char b[48]; std::snprintf(b, sizeof b, "/muse-%016llx.conv", (unsigned long long) id); return lim_.dir + b; }
    long long file_size(const Chat& c) const { fc_os::FileInfo i; return !c.file.empty() && fc_os::file_info(c.file, &i) ? (long long) i.size : 0; }
    // everything of the older chat c can go on from o: o begins with its text and has a ring where it ends
    bool holds(const Chat& o, const Chat& c) const {
        const int n = (int) c.ids.size();
        return n && (int) o.ids.size() >= n && (filed(o) ? std::find(o.at.begin(), o.at.end(), n) != o.at.end() : o.rings.count(n) != 0) && std::equal(c.ids.begin(), c.ids.end(), o.ids.begin());
    }
    long long on_disk() const { long long n = 0; for (auto& c : chats_) if (fc_os::FileInfo i; !c->file.empty() && fc_os::file_info(c->file, &i)) n += (long long) i.size; return n; }
    bool room_disk(long long need, const Chat* stop = nullptr) {      // stop: persist() writes this one, only files of older chats and of those it leaves out may go
        if (lim_.dir.empty() || need > lim_.disk) return false;
        for (;;) {
            long long sum = 0, old = 0;        // old: what the files that may go would give back
            ChatP o;
            for (auto& c : chats_) if (!c->file.empty()) {
                fc_os::FileInfo i;
                const long long is = fc_os::file_info(c->file, &i) ? (long long) i.size : 0;
                if (c.get() != stop) sum += is;        // (its own older file is replaced)
                if (!c->hold && (!stop || c->goes || c->used < stop->used)) { old += is; if (!o || std::pair(!c->goes, c->used) < std::pair(!o->goes, o->used)) o = c; }
            }
            const double left = lim_.keep_free > 0 ? lim_.disk_left(lim_.dir) : -1, room = left < 0 ? 0 : left - lim_.keep_free - (double) need;     // -1: not known
            if (sum + need <= lim_.disk && room >= 0) return true;
            if (!o || room + (double) old < 0) return false;       // (another program fills the disk: the kept files stay)
            fc_os::file_remove(o->file), o->file.clear(), o->file_n = 0;
            if (o->kv.empty()) n_.lost++, forget(o);
        }
    }
    bool save(Chat& c, bool stop = false) {
        struct Pin { int& h; ~Pin() { h--; } } pin{c.hold}; c.hold++;
        if (lim_.dir.empty() || c.ids.empty() || c.busy) return false;
        if (c.seat >= 0 && !keep_ring(c, (int) c.ids.size(), true)) return false;
        for (auto& p : c.kv) if (!p.ram) { if (!copy_pages_direct(c)) return false; break; }
        if (c.rings.empty()) return false;
        const std::string to = name(c.id);
        if (!room_disk(size(c), stop ? &c : nullptr) || !write(c, to)) return false;
        c.file = to, c.file_n = (int) c.ids.size(), c.at.clear();
        for (auto& r : c.rings) c.at.push_back(r.first);
        n_.to_disk++;
        return true;
    }
    long long size(const Chat& c) const {      // of its file
        long long n = (long long) (sizeof(File) + sizeof(uint64_t) + (c.ids.size() + c.ends.size()) * 4 + (size_t) pages_of((long long) c.ids.size()) * m_.page_size());
        for (auto& r : c.rings) n += (long long) r.second->n + 8;
        return n;
    }
    bool write(const Chat& c, const std::string& to) const {     // every page and ring is in host memory
        const std::string part = to + ".part";
        std::FILE* f = std::fopen(part.c_str(), "wb");
        if (!f) return false;
        File h{"MUSECV2", lim_.print, c.id, (int32_t) c.ids.size(), (int32_t) c.rings.size(), (int32_t) c.ends.size(), (int32_t) std::clamp(c.used, 1ll, (long long) INT32_MAX)};
        Sum sum;
        auto put = [&](const void* p, size_t n) { sum.add(p, n); return !n || std::fwrite(p, 1, n, f) == n; };
        std::vector<int32_t> at;
        for (auto& r : c.rings) at.push_back(r.first), at.push_back(r.second->drafter);
        bool ok = put(&h, sizeof h) && put(c.ids.data(), c.ids.size() * 4) && put(c.ends.data(), c.ends.size() * 4);
        ok = ok && put(at.data(), at.size() * 4);
        for (auto& r : c.rings) ok = ok && put(r.second->p, r.second->n);
        for (int i = 0; i < pages_of(h.n); i++) ok = ok && put(c.kv[(size_t) i].ram->p, c.kv[(size_t) i].ram->n);
        ok = ok && std::fwrite(&sum.h, 8, 1, f) == 1 && fc_os::file_flush(f);
        ok = std::fclose(f) == 0 && ok;
        if (!ok || !fc_os::file_replace(part, to)) { fc_os::file_remove(part); return false; }
        return true;
    }
    bool copy_pages_direct(Chat& c) {          // for a file while host memory is full: copies beside the limit, gone with the chat's
        std::vector<Machine::Move> v;
        for (auto& p : c.kv) if (!p.ram) {
            if (p.pool < 0) return false;
            p.ram = std::make_shared<Blob>(m_, m_.page_size(), held_);
            if (!p.ram->p) { p.ram = nullptr; return false; }
            v.push_back({p.pool, p.ram->p});
        }
        if (!v.empty()) m_.pages(v, true);
        return true;
    }
    static bool head(std::FILE* f, const Limits& l, File& h, Chat& c, std::vector<int32_t>& r, Sum* sum = nullptr) {
        bool ok = std::fread(&h, sizeof h, 1, f) == 1 && !std::memcmp(h.magic, "MUSECV2", 8) && h.print == l.print && h.n > 0 && h.n <= l.chat && h.rings > 0 && h.rings < 4096 && h.ends >= 0 && h.ends < 4096;
        if (!ok) return false;
        c.id = h.id, c.ids.resize((size_t) h.n), c.ends.resize((size_t) h.ends), r.resize((size_t) h.rings * 2);
        ok = std::fread(c.ids.data(), 4, c.ids.size(), f) == c.ids.size() && std::fread(c.ends.data(), 4, c.ends.size(), f) == c.ends.size() && std::fread(r.data(), 4, r.size(), f) == r.size();
        if (ok && sum) sum->add(&h, sizeof h), sum->add(c.ids.data(), c.ids.size() * 4), sum->add(c.ends.data(), c.ends.size() * 4), sum->add(r.data(), r.size() * 4);
        c.at.clear();
        for (size_t i = 0; ok && i < r.size(); i += 2) ok = r[i] > 0 && r[i] <= h.n && (r[i + 1] | 1) == 1, c.at.push_back(r[i]);
        return ok;
    }
    bool load(Chat& c) {                       // the file's pages and rings -> host memory
        std::FILE* f = std::fopen(c.file.c_str(), "rb");
        if (!f) return false;
        File h{};
        Chat x;
        std::vector<int32_t> r;
        Sum sum;
        const bool ok = head(f, lim_, h, x, r, &sum) && x.id == c.id && x.ids == c.ids && body(f, x, r, &c, sum) == 1;
        std::fclose(f);
        if (ok) c.kv = std::move(x.kv), c.rings = std::move(x.rings);
        return ok;
    }
    int body(std::FILE* f, Chat& x, const std::vector<int32_t>& r, const Chat* keep, Sum sum) {       // what stands behind the head. 1: read, 0: not what was written, -2: no memory
        bool ok = true, room = true;
        auto get = [&](const BlobP& b) { if (!b) return room = false; if (std::fread(b->p, 1, b->n, f) != b->n) return false; sum.add(b->p, b->n); return true; };
        for (size_t i = 0; ok && i < r.size(); i += 2) { auto b = blob(m_.ring_size(r[i + 1] != 0), r[i + 1] != 0, keep); ok = get(b); x.rings[r[i]] = b; }
        for (int i = 0; ok && i < pages_of((long long) x.ids.size()); i++) { auto b = blob(m_.page_size(), false, keep); ok = get(b); x.kv.push_back({-1, b}); }
        uint64_t was = 0;
        return !room ? -2 : ok && std::fread(&was, 8, 1, f) == 1 && was == sum.h;
    }

public:
    Seats(Machine& m, const Limits& l) : m_(m), lim_(l), refs_((size_t) l.pages, 0), seat_((size_t) l.seats) {
        for (int i = 0; i < l.pages; i++) free_.insert(free_.end(), i);
        if (l.dir.empty()) return;
        fc_os::dir_make(l.dir);
        std::vector<std::string> v;
        fc_os::dir_list(l.dir, v);
        std::vector<std::tuple<int32_t, long long, ChatP>> found;     // by the order of use in the file; those without one are older, by the files' times
        for (const std::string& f : v) if (begins(f, "muse-") && ends(f, ".conv.part")) fc_os::file_remove(l.dir + "/" + f);      // an engine was stopped while it wrote
        for (const std::string& f : v) if (begins(f, "muse-") && ends(f, ".conv")) {
            auto c = std::make_shared<Chat>();
            File h{};
            std::vector<int32_t> r;
            fc_os::FileInfo i;
            std::FILE* fp = std::fopen((l.dir + "/" + f).c_str(), "rb");
            const bool ok = fp && head(fp, l, h, *c, r) && fc_os::file_info(l.dir + "/" + f, &i);
            if (fp) std::fclose(fp);
            if (ok) c->file = l.dir + "/" + f, c->file_n = h.n, found.emplace_back(std::max(h.order, 0), (long long) i.changed, c), next_ = std::max(next_, h.id + 1);
        }
        std::stable_sort(found.begin(), found.end(), [](auto& a, auto& b) { return std::pair(std::get<0>(a), std::get<1>(a)) < std::pair(std::get<0>(b), std::get<1>(b)); });
        long long before = -(long long) found.size();
        for (auto& [order, time, c] : found) c->used = order ? order : before++, clock_ = std::max(clock_, c->used), chats_.push_back(c);
    }
    struct Start { int seat = -1, from = 0; std::string why; };   // seat -1: not now (every seat or page is in use by a running reply), -2: never (why)
    // A request of n tokens; mark: end of the part that other requests share (system text and tools), 0: unknown
    Start start(const int* ids, int n, int mark = 0) {
        if (n < 1) return {-2, 0, "an empty prompt"};
        if (n + 8 > lim_.chat) return {-2, 0, "the prompt has " + std::to_string(n) + " tokens, a chat at most " + std::to_string(lim_.chat)};
        int at = 0;
        ChatP from;
        bool live = false;
        for (auto& c : chats_) {               // the last token always goes through a step
            const int l = common(c->ids, ids, n - 1), all = (int) c->ids.size();
            int a = 0;
            const bool lv = !c->busy && c->seat >= 0 && l == all;
            if (lv) a = all;
            else if (!c->kv.empty()) { auto it = c->rings.upper_bound(l); if (it != c->rings.begin()) a = std::prev(it)->first; }
            if (c->kv.empty()) for (int p : c->at) if (p <= l) a = std::max(a, p);
            if (a > at || (a == at && a && (lv > live || (lv == live && c->used > from->used)))) at = a, from = c, live = lv;
        }
        if (at < lim_.least) at = 0, from = nullptr, live = false;
        int s = live ? from->seat : -1;
        if (s < 0) for (int i = 0; i < lim_.seats && s < 0; i++) if (!seat_[(size_t) i]) s = i;
        ChatP out;                             // whose seat it takes
        if (s < 0) {
            for (auto& c : seat_) if (!c->busy && (!out || std::pair(c->tool, c->used) < std::pair(out->tool, out->used))) out = c;
            if (!out) return {-1, 0, "every seat has a running reply"};
            s = out->seat;
        }
        const bool goes_on = from && !from->busy && (int) from->ids.size() - at <= 64;     // the same chat; else a new one beside it that shares its beginning
        int others = 0, held = 0;
        for (auto& c : chats_) if (c->busy) others++, held += (int) c->kv.size();
        const int reply = others ? 2048 : 8, want = pages_of(std::min(n + reply, lim_.chat));
        if (want + held > lim_.pages) {        // (shared pages count twice here: rarely one waits that would just fit)
            int sh = 0;
            if (from) for (int i = 0; i < at / PAGE && i < (int) from->kv.size(); i++) sh += from->busy && from->kv[(size_t) i].pool >= 0;
            if (want - sh + held > lim_.pages) return {-1, 0, "no room beside the running replies"};
        }
        const Hold h1(from);
        if (from && from->kv.empty()) {
            if (load(*from)) n_.disk++;
            else { std::fprintf(stderr, "[fastcore] a stored chat of %zu tokens cannot be read\n", from->ids.size()); forget(from); return start(ids, n, mark); }
        } else if (from) (live ? n_.live : on_cards(*from) ? n_.pool : n_.ram)++;
        else n_.fresh++;
        if (from) n_.reread += std::max(0, std::min(common(from->ids, ids, n - 1), n) - at);
        if (out && out != from) unseat(out);
        else if (out) { keep_ring(*out, (int) out->ids.size(), true); seat_[(size_t) s] = nullptr, out->seat = -1; }
        ChatP c = from;
        if (!goes_on) {
            c = std::make_shared<Chat>();
            c->id = next_++;
            if (from) {                        // whole pages are shared; the rest of the last one is copied, for both may write into it
                if (!back(*from, at) || (at % PAGE && !room_pool(1, from.get()))) return {-1, 0, "no room beside the running replies"};
                c->ids.assign(ids, ids + at);
                for (int i = 0; i < at / PAGE; i++) { Page p = from->kv[(size_t) i]; refs_[(size_t) p.pool]++; c->kv.push_back(p); }
                if (at % PAGE) { const int p = take(); m_.page_copy(from->kv[(size_t) (at / PAGE)].pool, p); c->kv.push_back({p, nullptr}); }
                for (auto& r : from->rings) if (r.first <= at) c->rings.insert(r);
                for (int e : from->ends) if (e <= at) c->ends.push_back(e);
            }
            chats_.push_front(c);
        } else {
            if (from->seat >= 0 && !live) { keep_ring(*from, (int) from->ids.size(), true); seat_[(size_t) from->seat] = nullptr; from->seat = -1; }
            cut(*c, at);
        }
        c->busy = true;
        if (!back(*c, at) || !give(*c, n + 8)) {
            c->busy = false;
            if (!goes_on) forget(c);
            return {-1, 0, "no room beside the running replies"};
        }
        seat_[(size_t) s] = c, c->seat = s, c->tool = false, c->parked = false, c->used = ++clock_;
        c->mark = mark >= lim_.least && mark < n ? mark : 0;
        drop_asked(*c), c->asked = n - 1;
        m_.table(s, pool_list(*c));
        if (at && !live) { const BlobP& b = c->rings.at(at); m_.ring(s, b->p, b->drafter, false); }
        m_.begin(s, at);
        return {s, at, ""};
    }
    // where the next piece of the prompt has to end at the latest
    int stop(int seat, int upto) const {
        const Chat& c = *seat_[(size_t) seat];
        const int p = (int) c.ids.size();
        upto = std::min(upto, (p / lim_.every + 1) * lim_.every);
        return c.mark > p ? std::min(upto, c.mark) : upto;
    }
    // rows of these tokens are there now (a piece of the prompt, a step of the reply)
    void done(int seat, const int* ids, int n) {
        Chat& c = *seat_[(size_t) seat];
        if (!c.ids.empty() && c.ids.size() % PAGE && n) c.kv[c.ids.size() / PAGE].ram = nullptr;      // its copy is of the shorter page
        c.ids.insert(c.ids.end(), ids, ids + n);
        const int p = (int) c.ids.size();
        // (a reply can come back as other tokens of the same text, or without its thinking: then the chat goes on from where it began)
        if (!c.parked && (p == c.mark || p == c.asked || (p % lim_.every == 0 && n > 32))) keep_ring(c, p, p % lim_.every != 0 || p == c.mark);
    }
    bool grow(int seat, int tokens) {          // pages for the next step. false: park a reply
        Chat& c = *seat_[(size_t) seat];
        if (tokens > lim_.chat) return false;
        const size_t had = c.kv.size();
        if (!give(c, tokens)) return false;
        if (c.kv.size() != had) m_.table(seat, pool_list(c));
        return true;
    }
    int youngest(int but) const { int s = -1; for (int i = 0; i < lim_.seats; i++) if (i != but && seat_[(size_t) i] && seat_[(size_t) i]->busy && !seat_[(size_t) i]->parked && (s < 0 || seat_[(size_t) i]->used > seat_[(size_t) s]->used)) s = i; return s; }
    bool park(int seat) {                      // a running reply gives its pages to the others and waits; it keeps its seat number
        ChatP c = seat_[(size_t) seat];
        trim(*c);
        if (!keep_ring(*c, (int) c->ids.size(), true) || !copy_pages(*c)) return false;
        for (auto& p : c->kv) drop(p.pool);
        c->parked = true, n_.parked++;
        return true;
    }
    long long age(int seat) const { return seat_[(size_t) seat] ? seat_[(size_t) seat]->used : 0; }
    bool shrink() { return ram_leaves(nullptr); }      // the machine is short of memory
    bool parked(int seat) const { return seat_[(size_t) seat]->parked; }
    bool unpark(int seat) {
        Chat& c = *seat_[(size_t) seat];
        const int n = (int) c.ids.size();
        int busy = 0;
        for (auto& x : seat_) if (x && x->busy && !x->parked) busy++;
        if (!room_pool(std::min(pages_of(std::min(n + (busy ? 2048 : 40), lim_.chat)), lim_.pages), &c)) return false;
        if (!back(c, n) || !give(c, n + 40)) return false;
        m_.table(seat, pool_list(c));
        const BlobP& b = c.rings.at(n);
        m_.ring(seat, b->p, b->drafter, false), m_.begin(seat, n);
        c.parked = false;
        return true;
    }
    // The reply is over. keep = false: the chat is not wanted again (or its numbers are broken); tool: it ended in a call
    void release(int seat, bool keep, bool tool) {
        ChatP c = seat_[(size_t) seat];
        c->busy = false, c->tool = tool, c->used = ++clock_;
        if (!keep || (int) c->ids.size() < lim_.least) { forget(c); return; }
        trim(*c);
        const int n = (int) c->ids.size();
        if (c->parked) { c->parked = false, seat_[(size_t) seat] = nullptr, c->seat = -1; }
        else keep_ring(*c, n, true);
        if (c->ends.empty() || c->ends.back() != n) c->ends.push_back(n);
        while ((int) c->ends.size() > lim_.ends) {
            const int e = c->ends.front();
            c->ends.erase(c->ends.begin());
            if (e != c->mark && e % lim_.every) c->rings.erase(e);
        }
    }
    // between steps: copies of idle chats to host memory, about `budget` bytes, so that they can leave the cards at once. true: nothing left to copy
    bool archive(long long budget) {
        for (auto& c : chats_) if (!c->busy && !c->kv.empty()) for (auto& p : c->kv) if (!p.ram && p.pool >= 0) {
            if (held_ + std::min(budget, (long long) c->kv.size() * (long long) m_.page_size()) > lim_.ram) break;       // (nobody leaves for a copy made ahead)
            copy_pages(*c, budget);
            return false;
        }
        return true;
    }
    // The chats whose files the disk has room for, the one used last first: an engine that is stopped while it writes has kept the newest ones. How many files it wrote
    int persist() {
        if (lim_.dir.empty()) return 0;
        std::vector<ChatP> v(chats_.begin(), chats_.end()), keep, out;
        std::stable_sort(v.begin(), v.end(), [](auto& a, auto& b) { return a->used > b->used; });
        double room = (double) lim_.disk;
        if (const double left = lim_.keep_free > 0 ? lim_.disk_left(lim_.dir) : -1; left >= 0) room = std::min(room, left - lim_.keep_free + (double) on_disk());
        for (auto& c : v) {
            c->goes = true;                    // its file, if it has one, is the first to make room
            if (c->busy || (!filed(*c) && c->kv.empty())) continue;
            if (std::any_of(keep.begin(), keep.end(), [&](auto& o) { return holds(*o, *c); })) { if (!filed(*c)) out.push_back(c); continue; }      // (written only if the longer one cannot be)
            const double need = (double) (filed(*c) ? file_size(*c) : size(*c) + (c->seat >= 0 && !c->rings.count((int) c->ids.size()) ? (long long) m_.ring_size(true) + 8 : 0));
            if (need > room) continue;         // a smaller one may still fit
            room -= need, c->goes = false, keep.push_back(c);
            if (!filed(*c)) out.push_back(c);
        }
        auto held = [&](const ChatP& c) { return std::any_of(v.begin(), v.end(), [&](auto& o) { return o != c && filed(*o) && holds(*o, *c); }); };
        int k = 0, n = 0, k_held = 0, missing = 0;
        for (auto& c : out) {
            if (c->goes && held(c)) { std::fprintf(stderr, "[fastcore] Muse: waiting chat %d of %d: %d tokens, a longer kept chat begins with it\n", ++n, (int) out.size(), (int) c->ids.size()); k_held++; continue; }
            const auto t = std::chrono::steady_clock::now();
            const bool ok = save(*c, true);
            k += ok, n++;
            std::fprintf(stderr, "[fastcore] Muse: waiting chat %d of %d, the one used last first: %d tokens, %lld bytes, %.1f s%s\n", n, (int) out.size(), (int) c->ids.size(), ok ? file_size(*c) : 0ll,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(), ok ? "" : ", NOT written");
        }
        for (auto& c : v) missing += !filed(*c) && !held(c);
        if (missing) std::fprintf(stderr, "[fastcore] Muse: %d of %d waiting chats are NOT on disk (%d of them without room or in use)\n", missing, (int) v.size(), missing - (n - k - k_held));
        else if (!v.empty()) std::fprintf(stderr, "[fastcore] Muse: waiting chats on disk: all kept (%d)\n", (int) v.size());
        for (auto& c : v) c->goes = false;
        return k;
    }
    // One chat in a file of its own, on request: the one used last. > 0: its tokens; 0: refused (why), -1: the disk, -2: no memory
    int save_to(const std::string& path, long long& bytes, std::string& why) {
        ChatP c;
        for (auto& x : chats_) if (!c || x->used > c->used) c = x;
        if (!c || c->busy || c->ids.empty()) { why = c && c->busy ? "a reply is running" : "no chat to save"; return 0; }
        const Hold h(c);
        if (c->kv.empty() && !load(*c)) { why = "the stored chat cannot be read"; return -1; }
        if ((c->seat >= 0 && !keep_ring(*c, (int) c->ids.size(), true)) || !copy_pages_direct(*c) || c->rings.empty()) { why = "not enough host memory for a copy of the chat"; return -2; }
        if (!write(*c, path)) { why = "writing the file failed"; return -1; }
        bytes = size(*c);
        return (int) c->ids.size();
    }
    int restore_from(const std::string& path, long long& bytes, std::string& why) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { why = "the file cannot be opened"; return -1; }
        struct Close { std::FILE* f; ~Close() { std::fclose(f); } } close{f};
        File h{};
        auto c = std::make_shared<Chat>();
        std::vector<int32_t> r;
        if (std::fread(&h, sizeof h, 1, f) != 1 || std::memcmp(h.magic, "MUSECV2", 8)) { why = "not a chat of this engine"; return 0; }
        if (h.print != lim_.print) { why = "the chat was saved with another model or by another version of the engine"; return 0; }
        if (h.n > lim_.chat) { why = "the chat has " + std::to_string(h.n) + " tokens, here a chat has at most " + std::to_string(lim_.chat); return 0; }
        std::rewind(f);
        fc_os::FileInfo i;
        Sum sum;
        bool ok = head(f, lim_, h, *c, r, &sum) && fc_os::file_info(path, &i);
        long long want = (long long) (sizeof(File) + sizeof(uint64_t) + (c->ids.size() + c->ends.size() + r.size()) * 4 + (size_t) pages_of((long long) c->ids.size()) * m_.page_size());
        for (size_t k = 0; ok && k < r.size(); k += 2) want += (long long) m_.ring_size(r[k + 1] != 0);
        if (!ok || i.size != want) { why = "the file is damaged"; return 0; }
        if (want > lim_.ram) { why = "the chat needs more host memory than waiting chats have here"; return -2; }
        if (const int k = body(f, *c, r, nullptr, sum); k != 1) { why = k ? "not enough host memory for the chat" : "the file is damaged (checksum)"; return k; }
        for (auto it = chats_.begin(); it != chats_.end();) { const ChatP o = *it++; if (!o->busy && !o->hold && o->ids == c->ids) forget(o); }     // the same chat, still here
        c->id = next_++, c->used = ++clock_, c->at.clear();
        chats_.push_front(c);
        bytes = want;
        return h.n;
    }
    const std::vector<int>& ids(int seat) const { return seat_[(size_t) seat]->ids; }
    const Counts& counts() const { return n_; }
    long long held() const { return held_; }
    int free_pages() const { return (int) free_.size(); }
    size_t chats() const { return chats_.size(); }
    std::string check() const {                // the test: references, free pages, sizes
        std::vector<int> r(refs_.size(), 0);
        for (auto& c : chats_) {
            for (auto& p : c->kv) { if (p.pool >= 0) r[(size_t) p.pool]++; if (p.pool < 0 && !p.ram) return "a page is nowhere"; }
            if (c->kv.empty() && !filed(*c)) return "a chat is nowhere";
            if (!c->kv.empty() && (int) c->kv.size() < pages_of((long long) c->ids.size())) return "pages are missing";
            if (!c->busy && c->seat < 0 && !c->kv.empty() && c->rings.empty()) return "a waiting chat without a ring";
            if (c->seat >= 0 && seat_[(size_t) c->seat] != c) return "seat";
        }
        if (r != refs_) return "references";
        for (size_t i = 0; i < r.size(); i++) if ((r[i] == 0) != (free_.count((int) i) != 0)) return "free pages";
        return "";
    }

private:
    void drop_asked(Chat& c) {                 // the last question's ring, when nothing else wants it
        const int p = c.asked;
        if (p && p != c.mark && p % lim_.every && std::find(c.ends.begin(), c.ends.end(), p) == c.ends.end() && p != (int) c.ids.size()) c.rings.erase(p);
    }
    void trim(Chat& c) { for (size_t k = (size_t) pages_of((long long) c.ids.size()); c.kv.size() > k; c.kv.pop_back()) drop(c.kv.back().pool); }
    void cut(Chat& c, int at) {                // back to position `at`, a ring's or its end
        if (at == (int) c.ids.size()) return;
        c.ids.resize((size_t) at);
        trim(c);
        c.rings.erase(c.rings.upper_bound(at), c.rings.end());
        while (!c.ends.empty() && c.ends.back() > at) c.ends.pop_back();
    }
};
}  // namespace muse
