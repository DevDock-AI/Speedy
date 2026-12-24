// Chats of Muse (seats.h) on a machine in plain memory whose rows are hashes of all text before them: a wrong page, a wrong ring or a wrong position is seen at the next token. No cards.
// The request orders are made up here (agents with tool calls, sub-agents, edited histories, waiting chats); lengths are scaled down.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "muse_fake_cards.h"

using namespace muse;
static int bad = 0, seen = 0;
static void chk(bool ok, const std::string& what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what.c_str()); }
static std::mt19937 rng(7);
static int rnd(int a, int b) { return a + (int) (rng() % (unsigned) (b - a + 1)); }

using Fake = FakeCards<Machine>;
struct Run {                                   // the server's part: a request's text, pieces of 2,048 tokens, a reply
    Fake f; Seats s;
    std::vector<std::vector<int>> text;        // by seat: prompt and reply
    std::vector<int> n, end;
    Run(const Limits& l) : f(l.pages, l.seats), s(f, l), text((size_t) l.seats), n((size_t) l.seats), end((size_t) l.seats) {}
    int open(const std::vector<int>& p, int mark, int reply, int* from = nullptr) {
        const auto r = s.start(p.data(), (int) p.size(), mark);
        if (r.seat < 0) { why = r.why; return r.seat; }
        if (from) *from = r.from;
        text[(size_t) r.seat] = p, n[(size_t) r.seat] = (int) p.size(), end[(size_t) r.seat] = (int) p.size() + reply;
        chk(std::equal(p.begin(), p.begin() + r.from, s.ids(r.seat).begin()) && (int) s.ids(r.seat).size() == r.from, "the text it goes on from");
        return r.seat;
    }
    std::string why;
    bool step(int k) {                         // a piece of the prompt or some tokens of the reply; false: over
        auto& t = text[(size_t) k];
        const int p = (int) s.ids(k).size();
        if (p >= end[(size_t) k] - 1) return false;
        int e;
        if (p < n[(size_t) k] - 1) e = s.stop(k, std::min(n[(size_t) k] - 1, p + 2048));
        else {
            if (s.parked(k) && !s.unpark(k)) return true;
            e = std::min(p + rnd(1, 16), end[(size_t) k] - 1);
            while (!s.grow(k, e + 1)) { const int y = s.youngest(k); if (y < 0) { chk(s.park(k), "park itself"); return true; } chk(s.park(y), "park"); }
            while ((int) t.size() <= e) t.push_back(rnd(0, 200000));
        }
        chk(f.rows(k, t, e - p), "the cards hold the text before position " + std::to_string(p));
        s.done(k, t.data() + p, e - p);
        return true;
    }
    std::vector<int> close(int k, bool tool) { auto t = text[(size_t) k]; s.release(k, true, tool); return t; }
    std::vector<int> all(const std::vector<int>& p, int mark, int reply, bool tool = false, int* from = nullptr) {
        const int k = open(p, mark, reply, from);
        chk(k >= 0, "start: " + why);
        if (k < 0) return p;
        while (step(k)) {}
        return close(k, tool);
    }
    void ok(const char* where) { const std::string e = s.check(); chk(e.empty(), std::string(where) + ": " + e); }
};
static std::vector<int> words(int n) { std::vector<int> v((size_t) n); for (int& x : v) x = rnd(0, 200000); return v; }
static void add(std::vector<int>& t, int n) { const auto w = words(n); t.insert(t.end(), w.begin(), w.end()); }

// agents that take turns: each turn adds a tool result or a question; some start sub-agents with the same system part, some go back and change something
static Counts replay(Limits l, int agents, int turns, const char* name) {
    Run r(l);
    const auto sys = words(3000);
    struct A { std::vector<int> t; int seat = -1; bool tool = false; };
    std::vector<A> a((size_t) agents);
    for (auto& x : a) x.t = sys, add(x.t, rnd(100, 3000));
    long long asked = 0;
    for (int k = 0, live = 0; k < turns || live;) {
        for (auto& x : a) {
            if (x.seat < 0 && k < turns && rnd(0, 9) < 3) {
                if (x.t.size() > 22000) x.t = sys, add(x.t, rnd(100, 3000));
                const int reply = rnd(20, 700);
                x.seat = r.open(x.t, 3000, reply);
                chk(x.seat != -2, "never: " + r.why);
                if (x.seat >= 0) x.tool = rnd(0, 3) > 0, asked += (long long) x.t.size(), k++, live++;
            } else if (x.seat >= 0) {
                for (int i = 0; i < 12; i++) if (!r.step(x.seat)) {
                    x.t = r.close(x.seat, x.tool), x.seat = -1, live--;
                    if (rnd(0, 19) == 0) x.t.resize(x.t.size() - (size_t) rnd(1, (int) x.t.size() - 3050));      // an edited history
                    add(x.t, rnd(10, 1500));
                    break;
                }
            }
        }
        if (rnd(0, 3) == 0) r.s.archive(1 << 16);
        r.ok(name);
    }
    const Counts c = r.s.counts();
    chk(r.f.most <= l.ram + 200 * (long long) r.f.page_size() * 4, "host memory within its limit");
    printf("%-22s %d requests, %lld tokens asked for: from its seat %lld, the cards %lld, RAM %lld, disk %lld, from the start %lld; %lld tokens read again, %lld parked, lost %lld (with RAM left %lld), %zu chats kept\n", name, turns, asked, c.live, c.pool,
           c.ram, c.disk, c.fresh, c.reread, c.parked, c.lost, c.lost_with_ram, r.s.chats());
    return c;
}
int main(int, char**) {
    const char* tmp = std::getenv("TMPDIR");
    const std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/muse_seats_test_" + std::to_string((unsigned) std::random_device{}());
    Limits l;
    l.seats = 4, l.chat = 40000, l.pages = 1600, l.ram = 1ll << 40;
    {   // one chat: turns, a fork, an edit, the exact place it goes on from
        Run r(l);
        int from = -1;
        auto t = r.all(words(5000), 2000, 300, false, &from);
        chk(from == 0, "new chat");
        const int e1 = (int) t.size() - 1;
        {   // the reply comes back with another token in it: only the reply is read again
            auto o = t; o[5003]++, add(o, 40);
            Run q(l); q.all(std::vector<int>(t.begin(), t.begin() + 5000), 2000, 300);
            q.all(o, 2000, 50, false, &from), chk(from == 4999, "goes on where the reply began"), q.ok("another reply");
        }
        add(t, 100);
        t = r.all(t, 2000, 200, true, &from), chk(from == e1, "goes on where the reply ended");
        auto u = t; u.resize(4000), add(u, 3000);
        auto v = r.all(u, 2000, 50, false, &from); chk(from == 2000, "an edit goes on at the shared part's ring");
        auto w = t; w.resize((size_t) e1), add(w, 60);
        r.all(w, 2000, 50, false, &from), chk(from == e1, "back to the end of a reply reads nothing again");
        add(t, 40), r.all(t, 2000, 50, false, &from), chk(from > e1 + 100, "the chat beside its fork is whole");
        auto z = words(30000); r.all(z, 0, 10); z.resize(20000), add(z, 9); r.all(z, 0, 10, false, &from); chk(from == 16384, "ring of a long prompt");
        r.ok("one chat");
        chk(r.open(words(40000), 0, 1) == -2, "too long");
        int k[4]; for (int& x : k) x = r.open(words(300), 0, 9), chk(x >= 0, "four at once");
        chk(r.open(words(300), 0, 9) == -1, "a fifth waits");
        for (int x : k) { while (r.step(x)) {} r.close(x, false); }
    }
    {   // four replies that outgrow the pool: all of them end, each with its own text
        Limits x = l; x.pages = 600;
        Run r(x);
        int k[4], left = 4;
        for (int& s : k) s = r.open(words(7000), 0, 9000), chk(s >= 0, "start of a long reply: " + r.why);
        for (long long i = 0; left && i < 2000000; i++) for (int& s : k) if (s >= 0 && !r.step(s)) r.close(s, false), s = -1, left--;
        chk(!left && r.s.counts().parked > 0 && !r.s.counts().lost, "all replies end");
        printf("replies over the pool: %lld times parked\n", r.s.counts().parked), r.ok("over the pool");
    }
    {   // eight seats of 200 share a pool of four: five chats grow to their limit, others come and go beside them; everyone ends with its own text, nobody is forgotten
        Limits x = l; x.seats = 8, x.chat = 200 * PAGE, x.pages = 800;
        Run r(x);
        int k[8], from = 0, waited = 0, big = 5, small = 12;
        std::vector<std::vector<int>> done;
        for (int& s : k) s = -1;
        std::vector<std::vector<int>> p; for (int i = 0; i < 5; i++) p.push_back(words(165 * PAGE + i * 40));
        for (long long i = 0; (big || small || std::any_of(k, k + 8, [](int s) { return s >= 0; })) && i < 4000000; i++) {
            if (big) { const int s = r.open(p[(size_t) big - 1], 0, 30 * PAGE); if (s >= 0) k[s] = s, big--; else waited++; }
            else if (small && i % 50 == 0) { const int s = r.open(words(rnd(200, 3000)), 0, 300); if (s >= 0) k[s] = s, small--; }
            for (int& s : k) if (s >= 0 && !r.step(s)) done.push_back(r.close(s, false)), s = -1;
        }
        chk(!big && !small && done.size() == 17 && waited && !r.s.counts().lost, "eight seats, a pool for four");
        for (auto t : done) if (t.size() > 100u * PAGE) { add(t, 30); r.all(t, 0, 20, false, &from), chk(from > 190 * PAGE, "a chat from the full pool goes on where it ended"); }
        printf("eight seats, a pool for four: %d times a prompt waited, %lld times parked\n", waited, r.s.counts().parked), r.ok("eight seats");
    }
    Counts c = replay(l, 6, 600, "enough RAM");
    chk(!c.lost && c.fresh < 60 && c.ram > 0 && c.pool > 0, "enough RAM: nothing lost");
    l.ram = 6000000, l.dir = dir, l.disk = 1ll << 40, l.print = 5;
    c = replay(l, 14, 900, "little RAM, disk");
    chk(!c.lost && c.disk > 0, "disk: nothing lost");
    {   // a new process finds the chats
        std::vector<int> t = words(6000);
        { Run r(l); t = r.all(t, 0, 100); chk(r.s.persist() == 1, "persist"); }
        const std::string half = dir + "/muse-0000000000000099.conv.part";      // left by an engine that was stopped while it wrote
        std::fclose(std::fopen(half.c_str(), "wb"));
        { Run r(l); std::FILE* f = std::fopen(half.c_str(), "rb"); chk(!f, "a half written file goes"); if (f) std::fclose(f); add(t, 50); int from = 0; const int e = (int) t.size() - 51; r.all(t, 0, 20, false, &from); chk(from == e && r.s.counts().disk == 1, "after a restart"); }
        {   // a kept file with a wrong bit: the chat is read again from the start
            std::vector<int> u = words(6000);
            { Run r(l); u = r.all(u, 0, 100); r.s.persist(); }
            std::vector<std::string> v; fc_os::dir_list(dir, v);
            for (auto& f : v) if (f.size() > 5 && f.substr(f.size() - 5) == ".conv") { std::FILE* g = std::fopen((dir + "/" + f).c_str(), "r+b"); std::fseek(g, -5000, SEEK_END); const int c = std::fgetc(g); std::fseek(g, -5000, SEEK_END); std::fputc(c ^ 4, g); std::fclose(g); }
            Run r(l); add(u, 50); int from = 9; r.all(u, 0, 20, false, &from); chk(from == 0 && !r.s.counts().disk, "a kept file with a wrong bit"), r.ok("wrong bit");
        }
        {   // what stays free on the disk: older files make room, but not when that would not be enough
            static double size, files;
            static std::string at; at = dir;
            auto sum = [] { double n = 0; std::vector<std::string> v; fc_os::dir_list(at, v); fc_os::FileInfo i; for (auto& f : v) if (f.size() > 5 && f.substr(f.size() - 5) == ".conv" && fc_os::file_info(at + "/" + f, &i)) n += (double) i.size; return n; };
            static double (*used)(); used = sum;
            std::vector<std::string> v; fc_os::dir_list(dir, v); for (auto& f : v) if (f != "." && f != "..") fc_os::file_remove(dir + "/" + f);
            Limits x = l; x.ram = 1ll << 40; x.keep_free = 1000;
            size = 1e15, x.disk_left = [](const std::string&) { return std::max(0.0, size - used()); };
            Run r(x);
            r.all(words(6000), 0, 100), chk(r.s.persist() == 1 && (files = used()) > 0, "free disk: written");
            size = files * 1.5 + 1000; std::vector<int> newest = r.all(words(6000), 0, 100); chk(r.s.persist() == 1 && used() > 0 && used() < files * 1.4, "free disk: the older file makes room");
            { Run q(x); chk(q.s.chats() == 1, "free disk: one chat is there after a restart"); add(newest, 50); int from = 0; q.all(newest, 0, 20, false, &from); chk(from > 6000, "free disk: it is the one used last"); }
            size = 999, files = used(), r.all(words(6000), 0, 100), chk(r.s.persist() == 0 && used() == files, "a disk filled by others: nothing written, the kept file stays");
            x.disk_left = [](const std::string&) { return -1.0; }; Run q(x); q.all(words(6000), 0, 100), chk(q.s.persist() == 1, "free disk not known: written");
        }
        {   // what a stop keeps: files with their order of use
            auto clean = [&] { std::vector<std::string> v; fc_os::dir_list(dir, v); for (auto& f : v) if (f != "." && f != "..") fc_os::file_remove(dir + "/" + f); };
            struct Kept { int n, order; std::string file; };
            auto kept = [&] {                  // the files' tokens and order, the one used last first
                std::vector<std::string> v; fc_os::dir_list(dir, v); std::vector<Kept> k;
                for (auto& f : v) if (f.size() > 5 && f.substr(f.size() - 5) == ".conv") { int32_t h[10] = {0}; std::FILE* g = std::fopen((dir + "/" + f).c_str(), "rb"); chk(std::fread(h, 4, 10, g) == 10, "head"); std::fclose(g); k.push_back({h[6], h[9], dir + "/" + f}); }
                std::sort(k.begin(), k.end(), [](auto& a, auto& b) { return a.order > b.order; });
                return k;
            };
            auto from = [&](Run& r, std::vector<int> t) { int f = 0; add(t, 40); r.all(t, 0, 5, false, &f); return f; };
            auto time_of = [](const std::string& f) { fc_os::FileInfo i; return fc_os::file_info(f, &i) ? (long long) i.changed : -1; };
            auto pause = [] { std::this_thread::sleep_for(std::chrono::milliseconds(1100)); };
            Limits x = l; x.ram = 1ll << 40;
            std::vector<int> a, b, c;
            clean();
            {   Run r(x); a = r.all(words(3000), 0, 20), b = r.all(words(4000), 0, 20), c = r.all(words(5000), 0, 20), chk(r.s.persist() == 3, "three files"), chk(!r.s.persist(), "nothing to write again"); }
            auto k = kept();
            chk(k.size() == 3 && k[0].n > k[1].n && k[1].n > k[2].n && k[2].order > 0, "the order of use is in the files");
            chk(k.size() == 3 && time_of(k[0].file) <= time_of(k[1].file) && time_of(k[1].file) <= time_of(k[2].file), "the newest was written first");
            const double one = [&] { fc_os::FileInfo i; return fc_os::file_info(k[0].file, &i) ? (double) i.size : 0; }();
            {   // after a restart the oldest makes room, though its file is the last one written; a chat of now is newer than all of them
                Run r(x); chk(r.s.chats() == 3, "three chats after a restart");
                const std::vector<int> d = r.all(words(5000), 0, 20); r.s.persist(); k = kept();
                chk(k.size() == 4 && std::abs(k[0].n - (int) d.size()) <= 1 && k[0].order > k[1].order, "a chat of now is the newest");
            }
            {   Limits y = x; y.disk = (long long) (one * 3.2); Run r(y); r.all(words(5000), 0, 20); r.s.persist(); k = kept();
                bool old = false; for (auto& i : k) old |= std::abs(i.n - (int) a.size()) <= 1;
                chk(k.size() >= 2 && !old, "the oldest one goes first after a restart"); }
            {   // files of before: no order in them; the files' times count, and they are older than those with an order
                clean();
                { Run r(x); r.all(a, 0, 5), r.s.persist(), pause(), r.all(b, 0, 5), r.s.persist(), pause(), r.all(c, 0, 5), r.s.persist(); }
                k = kept(); chk(k.size() == 3, "three files of before");
                for (size_t i = 1; i < k.size(); i++) {      // the two older ones as an engine of before wrote them: 0 there, the sum over it
                    std::FILE* g = std::fopen(k[i].file.c_str(), "r+b"); std::fseek(g, 0, SEEK_END); const long n = std::ftell(g); std::vector<char> t((size_t) n); std::rewind(g); chk(std::fread(t.data(), 1, t.size(), g) == t.size(), "read");
                    int32_t h[10]; std::memcpy(h, t.data(), 40); h[9] = 0; std::memcpy(t.data(), h, 40);
                    Sum m; size_t at = 0; auto part = [&](size_t z) { m.add(t.data() + at, z), at += z; };
                    part(40), part((size_t) h[6] * 4), part((size_t) h[8] * 4);
                    std::vector<int32_t> q((size_t) h[7] * 2); std::memcpy(q.data(), t.data() + at, q.size() * 4); part(q.size() * 4);
                    Fake f(1, 1);
                    for (size_t j = 1; j < q.size(); j += 2) part(f.ring_size(q[j] != 0));
                    while (at + 8 < t.size()) part(f.page_size());
                    std::memcpy(t.data() + at, &m.h, 8); std::rewind(g); std::fwrite(t.data(), 1, t.size(), g); std::fclose(g);
                    if (i == 1) pause();
                }                              // (now the oldest has the latest time of the two: it counts as the newer one)
                Run r(x); chk(r.s.chats() == 3, "files of before are taken");
                Limits y = x; y.disk = (long long) (one * 2.5);
                { Run q(y); chk(from(q, c) > (int) c.size() - 50 && q.s.counts().disk == 1, "the one with an order"); q.s.persist(); }
                k = kept(); chk(k.size() == 2 && std::abs(k[1].n - (int) a.size()) <= 6 && !k[1].order, "of the files of before the one with the later time stays"), r.ok("files of before");
                Run z(x); chk(from(z, a) > 2900 && z.s.counts().disk == 1, "a file of before is read"), z.ok("files of before, read");
            }
            {   // the newest and a small old one have room, a big one between them has not
                clean();
                Limits y = x; y.disk = (long long) (one * 2.4);
                std::vector<int> big; { Run r(y); a = r.all(words(3000), 0, 20), big = r.all(words(14000), 0, 20), c = r.all(words(5000), 0, 20); chk(r.s.persist() == 2, "the one without room is left out"); }
                k = kept(); chk(k.size() == 2 && k[0].n < 6000 && k[1].n < 4000, "the smaller older one stays");
            }
            {   // an older copy that is the beginning of a newer chat
                clean();
                std::vector<int> t = words(6000);
                { Run r(x); std::vector<int> p = r.all(t, 0, 20); add(p, 3000); int f = 0; const int s1 = r.open(p, 0, 20, &f); while (r.step(s1)) {} r.close(s1, false); r.s.persist(); chk(kept().size() == 1, "one chat that went on is one file"); }
                clean();
                Run r(x);                      // two chats at once from the same text: the second one does not go on in the first one's place
                const int s0 = r.open(t, 0, 20); while (r.step(s0)) {} std::vector<int> p = r.close(s0, false);
                p.pop_back();                  // what has rows
                std::vector<int> q = p, u = p; add(q, 3000), add(u, 10);
                const int s1 = r.open(u, 0, 3, nullptr), s2 = r.open(q, 0, 20, nullptr); chk(s1 >= 0 && s2 >= 0, "two from one"); while (r.step(s1)) {} r.close(s1, false); while (r.step(s2)) {} r.close(s2, false);
                r.s.persist(); chk(kept().size() == 2, "chats that differ are both kept");
            }
            for (const bool ring : {true, false}) {      // the same with the ring there and not there: every = the older one's length or not
                clean();
                std::vector<int> t = words(4096), q; q = t; add(q, 3000);
                Limits y = x; y.every = ring ? 4096 : 100000; Run r(y);
                const int s2 = r.open(q, 0, 2);          // first the long one's seat, so that the short one cannot give it its text
                const int s1 = r.open(t, 0, 1); chk(s1 >= 0 && s2 >= 0 && s1 != s2, "two seats");
                while (r.step(s1)) {} r.s.done(s1, t.data() + r.s.ids(s1).size(), 4096 - (int) r.s.ids(s1).size()); r.s.release(s1, true, false);
                while (r.step(s2)) {} r.close(s2, false);
                chk(r.s.persist() == (ring ? 1 : 2), ring ? "the longer one has a ring at its end: one file" : "no ring there: both files");
            }
#ifndef _WIN32
            {   // stopped in the middle: the newest is whole, the half one goes at the next start
                clean();
                std::vector<int> t = words(3000);
                std::fflush(nullptr);
                const pid_t p = fork();
                if (!p) {
                    Run r(x); r.all(words(9000), 0, 20); r.all(t, 0, 20);
                    const rlimit core{0, 0}, most{(rlim_t) (one * 1.2), (rlim_t) (one * 1.2)};
                    setrlimit(RLIMIT_CORE, &core), signal(SIGXFSZ, SIG_DFL), setrlimit(RLIMIT_FSIZE, &most);      // the older, bigger file kills it on the way
                    r.s.persist(); _exit(0);
                }
                int how = 0; waitpid(p, &how, 0);
                chk(WIFSIGNALED(how) && WTERMSIG(how) == SIGXFSZ, "killed while it wrote");
                auto parts = [&] { std::vector<std::string> v; fc_os::dir_list(dir, v); int n = 0; for (auto& f : v) n += f.size() > 5 && f.substr(f.size() - 5) == ".part"; return n; };
                chk(parts() == 1 && kept().size() == 1, "one whole file and a half one");
                Run r(x); chk(!parts() && r.s.chats() == 1 && from(r, t) == 2999 && r.s.counts().disk == 1, "the newest is there, the half one is gone"), r.ok("after a kill");
            }
#endif
            clean();
        }
        Limits x = l; x.print = 6; Run r(x); chk(r.s.chats() == 0, "another model's files");
    }
    std::vector<std::string> v; fc_os::dir_list(dir, v); for (auto& f : v) if (f != "." && f != "..") fc_os::file_remove(dir + "/" + f);
    std::remove(dir.c_str());
    l.dir.clear(), l.disk = 0;
    {   // a chat to a file of its own and back, also into an engine that never saw it; other files are refused and leave nothing behind
        Limits x = l; x.ram = 1ll << 40;
        const std::string file = dir + ".one";
        std::string why;
        long long a = 0, b = 0;
        int from = 0;
        Run r(x);
        chk(r.s.save_to(file, a, why) == 0, "nothing to save");
        r.all(words(3000), 0, 40);
        auto t = r.all(words(9000), 700, 100);
        const int n = (int) t.size() - 1, open = r.open(words(300), 0, 5);
        chk(r.s.save_to(file, a, why) == 0 && why == "a reply is running", "not while a reply runs");
        r.s.release(open, false, false);
        chk(r.s.save_to(file, a, why) == n, "save: " + why), r.ok("save");
        auto u = t; add(u, 70);
        for (int k = 0; k < 2; k++) {
            Run q(x);
            if (k) q.all(words(5000), 0, 30);
            chk(q.s.restore_from(file, b, why) == n && a == b, "restore: " + why), q.ok("restore");
            chk(q.s.restore_from(file, b, why) == n && (int) q.s.chats() == 1 + k, "twice is once"), q.ok("restore again");
            q.all(u, 700, 50, false, &from), chk(from == n, "it goes on where it ended"), q.ok("after it");
            auto v = t; v.resize(4000), add(v, 9), q.all(v, 700, 20, false, &from), chk(from == 700, "and at the shared part");
        }
        const size_t had = r.s.chats();
        r.all(u, 700, 50, false, &from), chk(from == n, "the one that never left"), chk(r.s.chats() == had, "the same chat");
        auto refuse = [&](const Limits& y, const char* what) { Run q(y); chk(q.s.restore_from(file, b, why) <= 0 && !q.s.chats() && !q.s.held(), what), q.ok(what); };
        Limits y = x; y.print++, refuse(y, "another model"); y = x, y.chat = 9000, refuse(y, "too long for this one"); y = x, y.ram = 1000, refuse(y, "no memory");
        std::vector<char> all((size_t) a);
        std::FILE* f = std::fopen(file.c_str(), "rb"); chk(std::fread(all.data(), 1, all.size(), f) == all.size(), "its size"), std::fclose(f);
        auto put = [&](size_t len) { std::FILE* g = std::fopen(file.c_str(), "wb"); std::fwrite(all.data(), 1, len, g), std::fclose(g); };
        for (size_t len : {(size_t) 0, (size_t) 20, sizeof(int) * 100, all.size() / 2, all.size() - 1}) put(len), refuse(x, "a part of a file");
        all.push_back(0), put(all.size()), refuse(x, "more than a file"), all.pop_back(), all[0] ^= 1, put(all.size()), refuse(x, "a foreign file");
        all[0] ^= 1;
        const size_t len = all.size();
        for (int k = 0; k < 300; k++) {        // one bit, anywhere: the head, the tokens, the numbers, the checksum itself
            const size_t i = k < 48 ? (size_t) k : k < 56 ? len - 1 - (size_t) (k - 48) : (size_t) (rng() % len);
            const char bit = (char) (1 << rnd(0, 7));
            all[i] ^= bit, put(len), refuse(x, "one bit is wrong"), all[i] ^= bit;
        }
        put(len);
        { Run q(x); chk(q.s.restore_from(file, b, why) == n, "whole again: " + why); }
        fc_os::file_remove(file), refuse(x, "no file");
    }
    c = replay(l, 14, 600, "little RAM, no disk");
    chk(c.lost > 0 && !c.lost_with_ram, "lost only when RAM is full");
    printf("muse_seats_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
