// The engine of Muse without a model and without cards, for the server's tests: a reply is a line of token ids from the file MUSE_FAKE_REPLIES, line k for the k-th turn of a chat (the last line
// for all later ones). Every row is checked against the text (muse_fake_cards.h); some drafts are wrong on purpose.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "engine.h"
#include "muse_fake_cards.h"
#include "unit_fake.h"
#include "vision.h"

long long muse_fake_begins = 0;                // muse_full_pool_test.cpp
namespace muse {
namespace {
struct FakeEngine : FakeCards<Engine> {
    std::vector<std::vector<int>> text, line;
    int np;
    bool trees = false;
    long long trees_seen = 0;
    ~FakeEngine() override { if (pics_seen) std::fprintf(stderr, "[fake] picture rows read: %lld\n", pics_seen); if (trees) std::fprintf(stderr, "[fake] steps of a seat with a tree: %lld\n", trees_seen); }
    std::map<uint64_t, std::vector<int>> known;
    std::ofstream texts;
    FakeEngine(int pages, int seats) : FakeCards<Engine>(pages, seats), text((size_t) seats), np(pages) {
        const char* f = std::getenv("MUSE_FAKE_REPLIES");
        std::ifstream in(f ? f : "");
        for (std::string s; std::getline(in, s);) { std::istringstream w(s); std::vector<int> v; for (int x; w >> x;) v.push_back(x); if (!v.empty()) line.push_back(v); }
        if (const char* t = std::getenv("MUSE_FAKE_TEXTS")) {       // the texts of an earlier process, for the chats it left in files
            std::ifstream old(t);
            for (std::string s; std::getline(old, s);) { std::istringstream w(s); uint64_t h; w >> h; auto& v = known[h]; v.clear(); for (int x; w >> x;) v.push_back(x); }
            texts.open(t, std::ios::app);
        }
        if (line.empty()) line = {{328, 76976, 200023, 13347, 200008}};
    }
    int pool_pages() const override { return np; }
    void sampling(int, const Sampling&) override {}
    // the text of a seat lies in its ring's copy too, so a chat that comes back brings its text: here a table by the hash of the text
    void begin(int s, int pos) override {
        if (const char* d = std::getenv("MUSE_FAKE_DUMP")) { std::ofstream o(d, std::ios::app); for (auto& t : text) { for (int x : t) o << x << ' '; o << '\n'; } }
        muse_fake_begins++;
        FakeCards<Engine>::begin(s, pos);
        text[(size_t) s] = pos ? known.at(st[(size_t) s].h) : std::vector<int>{};
        if ((int) text[(size_t) s].size() != pos) throw std::runtime_error("the ring is of another position");
    }
    void add(int s, const int* ids, int n) {
        auto& t = text[(size_t) s];
        t.insert(t.end(), ids, ids + n);
        if (!this->rows(s, t, n)) throw std::runtime_error("the cards hold another text");
        known[st[(size_t) s].h] = t;
        if (texts.is_open()) { texts << st[(size_t) s].h; for (int x : t) texts << ' ' << x; texts << std::endl; }
    }
    void read(int s, const int* ids, int n, const uint16_t* pictures) override {
        if (fake.prompt_breaks) fake.prompt_breaks = false, throw std::runtime_error("the prompt broke");
        if (n > PIECE) throw std::runtime_error("a piece is too long");
        for (int i = 0; i < n; i++) if (ids[i] >= PICTURE) {      // the row must be this place's: FakeVision
            if (!pictures) throw std::runtime_error("a picture without its rows");
            if (i && ids[i - 1] >= PICTURE && pictures[1] != pictures[1 - H] + 1) throw std::runtime_error("the rows of a picture are out of order");
            pics_seen++, pictures += H;
        }
        add(s, ids, n);
    }
    long long pics_seen = 0;
    int next(const std::vector<int>& t) const {
        size_t a = t.size();
        while (a >= 2 && !(t[a - 2] == 200022 && t[a - 1] == 140680 && (a < 3 || t[a - 3] != 200007))) a--;       // where the turn's first head begins
        int turn = 0;                          // the assistant's turns before this one
        for (size_t i = 1; i + 2 < a; i++) turn += t[i] == 200022 && t[i + 1] == 140680 && t[i - 1] != 200007;
        const auto& r = line[(size_t) std::min(turn, (int) line.size() - 1)];
        return t.size() - a < r.size() ? r[t.size() - a] : 200008;
    }
    // a model that knows nothing of the schema: the reply's own token where the mask has it, the end where it may end, else mostly a closing sign and now and then any token that is allowed
    static int allowed(const unsigned* m, int t, const std::vector<int>& text) {
        auto on = [&](int i) { return m[i / 32] >> (i % 32) & 1; };
        if (on(t)) return t;
        if (on(200008)) return 200008;
        uint64_t h = 1469598103934665603ull + text.size();
        for (size_t i = text.size() - std::min<size_t>(text.size(), 12); i < text.size(); i++) h = (h ^ (uint64_t) text[i]) * 1099511628211ull;
        h ^= h >> 29;
        if (h % 4) for (int i : {14, 105, 73}) if (on(i)) return i;          // " } ]
        std::vector<int> all;
        for (int i = 0; i < VOCAB; i++) if (on(i)) all.push_back(i);
        if (all.empty()) throw std::runtime_error("a mask allows no token");
        return all[(size_t) (h / 4 % all.size())];
    }
    void step(const std::vector<Job>& in, std::vector<Out>& out) override {
        out.clear();
        int all = 0, share = MAX_ROWS / (int) in.size() - 1;
        for (const Job& j : in) {
            Out o;
            int row = j.tok, at = 0;
            all += 1 + (int) j.drafts.size();
            if (all > MAX_ROWS || (!j.parent.empty() && (j.parent.size() != j.drafts.size() || j.masks)) || ((j.tree > 0 || !j.parent.empty()) && !trees)) throw std::runtime_error("a step that the cards refuse");
            for (int t : j.drafts) if (t == 200008) throw std::runtime_error("the end of a reply is a draft");
            trees_seen += !j.parent.empty();
            for (size_t k = 0;; k++) {
                add(j.seat, &row, 1);
                int t = next(text[(size_t) j.seat]);
                if (j.masks) t = allowed(j.masks + k * ((VOCAB + 31) / 32), t, text[(size_t) j.seat]);
                o.toks.push_back(t);
                size_t to = j.parent.empty() ? k : 0;
                while (!j.parent.empty() && to < j.drafts.size() && (j.parent[to] != at || j.drafts[to] != t)) to++;
                if (to >= j.drafts.size() || j.drafts[to] != t) break;
                row = t, at = (int) to + 1;
            }
            auto t = text[(size_t) j.seat];
            t.push_back(o.toks.back());
            if (j.tree > 0) for (int k = 0, on = 0; k < j.next && (int) o.drafts.size() + 2 <= share; k++) {      // a wrong one and the right one after each
                const int x = next(t);
                o.drafts.push_back(1 + k), o.parent.push_back(on), o.drafts.push_back(x), o.parent.push_back(on), on = (int) o.drafts.size(), o.plain.push_back(x), o.hope += .8f, t.push_back(x);
            } else for (int k = 0; k < j.next; k++) o.drafts.push_back((t.size() % 7) ? next(t) : 1), t.push_back(o.drafts.back());
            if (fake.bad_seat == j.seat) fake.bad_seat = -1, o.bad = true;
            o.pass = j.next > 0;
            if (j.rep) for (int x : o.toks) j.rep->saw(x);
            out.push_back(o);
        }
    }
    bool logits(int, int, float* to) override { std::fill(to, to + VOCAB, 0.f); return true; }
    bool broken() const override { return false; }
    long long free_bytes(int) const override { return 1ll << 30; }
};
struct FakeVision final : Vision {             // a row: 1, its number, zeros
    void encode(const uint8_t*, int w, int h, std::vector<uint16_t>& rows) override {
        const int n = w / 28 * (h / 28);
        std::fprintf(stderr, "[fake] a picture of %d rows\n", n);
        rows.assign((size_t) n * H, 0);
        for (int i = 0; i < n; i++) rows[(size_t) i * H] = 0x3c00, rows[(size_t) i * H + 1] = (uint16_t) i;
    }
};
}  // namespace
std::unique_ptr<Vision> open_vision(const std::string&, int) { return std::make_unique<FakeVision>(); }
std::vector<Card> cards(const std::string&) { return {{0, "a test's card", 20}, {1, "a test's card", 10}}; }
// MUSE_FAKE_FREE="20.22,9.56": GB the engine can take of its cards
static void room_of_the_cards(Setting& s) {
    const char* v = std::getenv("MUSE_FAKE_FREE");
    double a = 20.22, b = 9.56;
    if (v && *v) std::sscanf(v, "%lf,%lf", &a, &b);
    s.usable[0] = (long long) (a * 1e9 + 0.5), s.usable[1] = (long long) (b * 1e9 + 0.5);
}
std::unique_ptr<Engine> open(const Config& asked) {
    Config c = asked;
    room_of_the_cards(c.set);
    if (fake.no_start) throw std::runtime_error("no card in this test");
    Room r[2];
    int pages = 0;
    if (const std::string e = fit_error(c.set, r, &pages); !e.empty()) throw NoRoom(e, c.set);
    std::fprintf(stderr, "%s", room_table(r).c_str());
    auto f = std::make_unique<FakeEngine>(pages, c.set.seats);
    f->trees = c.trees;
    return f;
}
}  // namespace muse
FAKE_CARDS
