// fast core: a reply under a JSON schema (grammar_seat.hpp).  CPU only.
//   fastcore_grammar_seat_test                     the checks, with a small vocabulary
//   fastcore_grammar_seat_test FILE EOS SCHEMAS    the times with a real token file; SCHEMAS: a schema and an answer per line, tab between
#include "speedy/fastcore/grammar_seat.hpp"

#include <cstdlib>

using namespace speedy::fastcore;
static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

static const std::vector<std::string> kText = {"{", "}", "\"", "a", "b", ":", ",", "1", "\n\n", "\"kind\"", "\"kind", " ", "one", "two", "x",
                                               "\"}", "", "", "\"count", "\n", "\xe4\xb8", "\xad"};
enum { OPEN = 0, SHUT = 1, Q = 2, A = 3, COLON = 5, COMMA = 6, ONE = 7, NL2 = 8, KEY = 9, KIND = 10, SPACE = 11, W1 = 12, X = 14, QSHUT = 15, END = 16,
       CLOSE = 17, COUNT = 18, NL = 19, HALF1 = 20, HALF2 = 21 };
static const char* kSchema = R"({"type":"object","properties":{"kind":{"enum":["one","two"]},"count":{"type":"integer"}},"required":["kind","count"]})";

struct Plan {
    std::vector<uint32_t> rows = std::vector<uint32_t>(8);
    int d[8] = {0}, n = 0;
    bool has(int row, int t) const { return rows[(size_t) row] >> t & 1; }
};
static Plan plan(GrammarSeat& s, std::vector<int> own, int most = 7) {
    Plan p;
    p.n = s.plan(own.data(), (int) own.size(), most, p.rows.data(), 1, p.d);
    return p;
}

static int times(char** argv) {
    GrammarBook book;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    if (!book.load(argv[1], 248320, {std::atoi(argv[2])}, err)) { std::printf("%s\n", err.c_str()); return 1; }
    std::printf("vocabulary %.1f ms\n", ms());
    std::ifstream f(argv[3]);
    std::vector<double> all;
    const size_t words = (book.vocab().size() + 31) / 32;
    std::vector<uint32_t> rows(words * 8);
    for (std::string line; std::getline(f, line);) {
        const size_t tab = line.find('\t');
        std::string answer = line.substr(tab + 1);
        std::replace(answer.begin(), answer.end(), (char) 1, (char) 10);     // (a line break of the answer)
        t0 = std::chrono::steady_clock::now();
        const auto* g = book.get(line.substr(0, tab), err);
        const double made = ms();
        if (!g) { std::printf("no grammar: %s\n", err.c_str()); return 1; }
        for (int round = 0; round < 2; ++round) {       // the second: the same schema again
            GrammarSeat s;
            s.start(book, *g, -1);
            std::vector<int> out;
            std::vector<double> t;
            for (size_t p = 0; p < answer.size();) {
                size_t len = 0;
                int d[8];
                out.push_back(book.vocab().longest_match(std::string_view(answer).substr(p), len));
                p += len;
                t0 = std::chrono::steady_clock::now();
                s.plan(nullptr, 0, 0, rows.data(), words, d);
                t.push_back(ms() * 1000);
                if (!(rows[(size_t) out.back() >> 5] >> (out.back() & 31) & 1)) { std::printf("REFUSED at %s\n", answer.substr(p - len, 30).c_str()); return 1; }
                s.feed(out);
            }
            if (round == 0) all.insert(all.end(), t.begin(), t.end());
            std::sort(t.begin(), t.end());
            double sum = 0;
            for (double v : t) sum += v;
            std::printf("grammar %.2f ms, %zu masks: mean %.0f us, median %.0f, longest %.0f\n", made, t.size(), sum / t.size(), t[t.size() / 2], t.back());
        }
    }
    std::sort(all.begin(), all.end());
    std::printf("first use, all schemas: 99 of 100 masks within %.0f us\n", all[all.size() * 99 / 100]);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 3) return times(argv);
    GrammarBook book;
    std::string err;
    check(!book.ready(), "no vocabulary yet");
    book.set(kText, {END});
    const auto* g = book.get(kSchema, err);
    check(g && book.get(kSchema, err) == g, "one grammar per schema");
    check(!book.get(R"({"$ref":"#/nope"})", err) && !err.empty(), "a schema without a grammar");

    // the answer from the first token on, a token at a time
    GrammarSeat s;
    check(!s.used() && !s.masks(), "off");
    s.start(book, *g, -1);
    check(s.used() && s.masks() && s.think_close() < 0, "the answer starts at once");
    const std::vector<int> whole = {NL2, OPEN, KEY, COLON, Q, W1, Q, COMMA, COUNT, Q, COLON, ONE, SHUT};
    std::vector<int> out;
    for (int t : whole) {
        const Plan p = plan(s, {}, 0);
        check(p.has(0, t) && !p.has(0, END) && !p.has(0, CLOSE), "the mask has the next token, no end and no control token");
        check(p.n == 0, "no room, no draft");
        out.push_back(t);
        s.feed(out);
        check(s.masks(), "still inside");
    }
    Plan p = plan(s, {});
    check(p.has(0, END) && !p.has(0, OPEN) && !p.has(0, X), "a whole answer: only the end (or white space)");
    out.push_back(END);
    s.feed(out);
    check(s.phase() == GrammarSeat::Done && !s.masks(), "ended");

    // drafts: up to the first one the grammar refuses
    s = {};
    s.start(book, *g, -1);
    p = plan(s, {OPEN, KEY, COLON, Q, X, W1});
    check(p.n >= 4 && p.d[0] == OPEN && p.d[3] == Q && s.kept == 4 && s.proposed == 6, "four of six drafts");
    check(p.has(1, KEY) && !p.has(1, SHUT) && !p.has(4, X) && p.has(4, W1), "the rows' masks follow the drafts");
    p = plan(s, {OPEN, KEY, COLON}, 2);
    check(p.n == 2 && p.has(2, COLON), "no more drafts than the step takes");
    p = plan(s, {END});
    check(p.n == 0 || p.d[0] != END, "no end in the middle");

    // text that has to follow is drafted
    s = {};
    s.start(book, *g, -1);
    out = {OPEN, KEY, COLON, Q, W1, Q, COMMA, COUNT};
    s.feed(out);
    p = plan(s, {});
    check(p.n >= 1 && p.d[0] == Q && s.forced >= 1, "the key's closing quote");

    // half characters in a string
    const auto* str = book.get(R"({"type":"object","properties":{"kind":{"type":"string"}},"required":["kind"]})", err);
    s = {};
    s.start(book, *str, -1);
    s.feed({OPEN, KEY, COLON, Q, HALF1});
    p = plan(s, {});
    check(s.masks() && p.has(0, HALF2) && !p.has(0, A) && !p.has(0, Q), "a character is finished first");

    // the thinking is free, also of what looks like JSON; its closing token starts the answer
    s = {};
    s.start(book, *g, CLOSE);
    check(!s.masks() && s.think_close() == CLOSE, "thinking");
    out = {X, OPEN, SHUT, SHUT};
    s.feed(out);
    check(!s.masks(), "still thinking");
    p = plan(s, {A, CLOSE, NL2, X});         // (a reply that is masked for another reason)
    check(p.n >= 3 && p.has(0, X) && p.has(2, OPEN) && !p.has(2, X) && !p.has(3, X) && p.has(3, OPEN), "the grammar starts in the middle of a step");
    out.push_back(CLOSE);
    s.feed(out);
    check(s.masks() && s.think_close() < 0, "the answer");
    p = plan(s, {});
    check(p.has(0, NL) && p.has(0, NL2) && p.has(0, OPEN) && !p.has(0, X) && !p.has(0, CLOSE), "line breaks or the object");

    // several tokens open the answer (Muse: the head of a message to the user), also behind a beginning of them; and a reply that goes on in another slot
    for (size_t cut = 0; cut <= 9; ++cut) {
        const std::vector<int> all = {X, A, A, CLOSE, X, A, A, A, CLOSE};       // opened by A A A CLOSE
        GrammarSeat w;
        w.start(book, *g, std::vector<int>{A, A, A, CLOSE});
        w.go_on(all.data(), cut);
        check(w.masks() == (cut == 9) && w.think_close() == (cut == 9 ? -1 : CLOSE), "in the middle of the head");
        std::vector<int> rest(all.begin() + (std::ptrdiff_t) cut, all.end());
        rest.push_back(OPEN);
        w.feed(rest);
        p = plan(w, {});
        check(w.masks() && !p.has(0, X) && !p.has(0, OPEN), "goes on behind the head");
    }

    // a token the grammar does not have: the reply goes on free
    out.push_back(X);
    s.feed(out);
    check(s.phase() == GrammarSeat::Off && !s.masks() && s.used(), "off after a wrong token");

    // the optional key keeps its place
    const auto* opt = book.get(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"},"x":{"type":"integer"}},"required":["a","x"]})", err);
    s = {};
    s.start(book, *opt, -1);
    s.feed({OPEN, Q, A, Q, COLON, ONE, COMMA, Q, 4, Q, COLON, ONE, COMMA, Q, X, Q, COLON, ONE, SHUT});
    p = plan(s, {});
    check(s.masks() && p.has(0, END), "a, b, x");

    // strings with a limit: every token's bit against the grammar itself
    std::vector<std::string> many = {""};
    for (const char* a : {"a", "e", "z", "Z", "7", " ", "\"", "\\", "\n", "\xc3\xa9", "\xe4\xb8\xad", "\xe4\xb8", "\xb8", "\xf0\x9f\x99\x82"})
        for (const char* b : {"", "b", "e", "\"", "\xc3\xa9", "\xe4\xb8", "\\n"})
            for (const char* d : {"", "c", "ee", "\"}", "\xe4\xb8\xad", "eeeeee"}) many.push_back(std::string(a) + b + d);
    GrammarBook big;
    big.set(many, {0});
    const size_t words = (many.size() + 31) / 32;
    for (const char* rule : {R"("maxLength":5)", R"("minLength":3,"maxLength":9)", R"("maxLength":40)", R"("minLength":2)"})
        for (const char* extra : {"", R"(,"y":{"enum":["\u00e9a","\u4e2d"]})"}) {      // (with letters past ASCII in the grammar)
            const auto* gs = big.get(std::string(R"({"type":"object","properties":{"x":{"type":"string",)") + rule + "}" + extra + "}}", err);
            check(gs != nullptr, "a grammar with a limit");
            auto at = *gs;
            for (const char* part : {"{\"x\":\"", "a", "\xc3\xa9", "Zz", "\xe4\xb8\xad"}) {
                check(at.accept(part), "the string goes on");
                std::vector<uint32_t> scratch;
                const uint32_t* m = at.fill_bitmask_view(big.vocab(), scratch);
                check(at.dead() || words == scratch.size() || m != nullptr, "a mask");
                for (size_t t = 1; t < many.size(); ++t) check((m[t >> 5] >> (t & 31) & 1) == (at.allows(many[t], (int32_t) t) ? 1u : 0u), "one bit");
                if (std::string(rule) == R"("maxLength":5)" && part[0] == 'Z') break;
            }
        }

    // the token file
    const std::string path = "grammar_seat_test.bin";
    auto save = [&](const std::string& t) { std::ofstream(path, std::ios::binary) << t; };
    std::string file("SVB1\3\0\0\0\1\0{\0\0\2\0\xc3\xa9", 17);
    save(file);
    GrammarBook b2;
    check(b2.load(path, 5, {1}, err) && b2.vocab().size() == 5 && b2.vocab().bytes(0) == "{" && b2.vocab().bytes(2) == "\xc3\xa9" && b2.vocab().bytes(4).empty(), "read back");
    check(!b2.load(path, 2, {1}, err), "more tokens than the model");
    save(file.substr(0, 16));
    check(!b2.load(path, 5, {1}, err), "cut off");
    save(file + "x");
    check(!b2.load(path, 5, {1}, err), "too long");
    save("abc");
    check(!b2.load(path, 5, {1}, err) && !b2.load("not/there", 5, {1}, err), "not one");
    std::remove(path.c_str());
    std::printf("fastcore_grammar_seat_test: %d checks passed\n", checks);
}
