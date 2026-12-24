// speedy-muse-check: the engine of Muse against the dumps of tools/muse_ref, and its speed. One mode per call; the last line is "PASS mode" or "FAIL mode".
//   --model DIR [--drafter DIR] [--devices 0,1] [--kv-heads-b 0|1] [--chat N] [--pool N] [--seats N] MODE
//   load                         loads, prints the free memory
//   layers --dump F [--dump F] [--only 1,3,7] [--limit 3e-2] [--rows N]     every layer from the reference's input; as a step in several sizes and as a prompt piece, which must agree bit for bit
//   head --dump F                the head on the reference's last rows
//   text --dump F --best F [--drafter DIR --trees 1]       tokens of a text one after the other: how often the best next token is the reference's (--best: a file with them)
//   follow --ids F --best F --dump ROWS [--dump ROWS]     a prompt with a picture (ids from 1 << 30 on: its rows, in ROWS as fp16), then the reference's answer token by token: how often the best next
//                                token is the reference's, and how far its token is behind ours where it is not; for every file of rows
//   drafter --dump F            the drafter on the reference's sums: its best tokens and values (tools/muse_ref/dump_drafter.py)
//   speed --ids F --prompt N --gen N [--temp T] [--drafts N] [--seed S] [--profile] [--alone]     N chats at once; --alone: each of them once more alone, the text must be the same
//   drafts --ids F --prompt N --gen N [--trees 1|2]   the same chats without and with drafts: the same text, tokens per step, speed. With --alone the drafts of each chat are compared too
//          --fixed N: always N drafts, not the number that pays; --save F: what the cards keep of the read prompt; --load F: every chat begins with that instead of reading
//   keep --ids F --prompt N --gen N --trees 2       what is kept of a chat after trees = after single tokens, byte for byte
//   rows --load F --best F --seats 4 --trees 1     the logits of the same rows alone, among many, in trees and beside other chats, bit for bit
//   mix --ids F --arms none,lines,trees,repeat [--seats N] [--gen N] [--log F] [--load F --best F]      fixed texts, see mix(); --best: the tokens of the chat that --load brings
//   bench --only 3 --prompt N [--rows N]    one layer behind N tokens (nothing is read, the K/V are zeros): time of every kernel for steps of several sizes and for a prompt piece
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "drafting.h"
#include "tree.h"
#include "pick.h"
#include "engine.h"
#include "layout.h"
#include "speedy/fastcore/safetensors.h"

using namespace muse;
namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// limit of `layers`: the engine's attention takes queries and weights in fp16, which moves some INT8 codes by one step. The reference with the same fp16 roundings is as far from itself: 5e-4 to 2e-2 a layer
struct Opts {
    Config c;
    std::vector<int> at;                       // steptime: contexts
    std::string mode, ids, best;
    std::vector<std::string> dumps;
    std::string save, load;
    int fixed = -1, prompt = 4000, gen = 200, drafts = MAX_DRAFTS, rows = 1 << 30, trees = 0;     // trees: 1 where they bring more than lines, 2 always
    float temp = 1;
    double limit = 3e-2;
    unsigned long long seed = 1;
    bool profile = false, alone = false, repeat = false, empty = false;
    std::string arms = "none,lines", log, steptime;
};
std::vector<int> numbers(const std::string& s) { std::vector<int> v; for (const char* p = s.c_str(); *p;) { char* e; const long x = std::strtol(p, &e, 10); if (e == p) p++; else v.push_back((int) x), p = e; } return v; }
std::vector<int> file_numbers(const std::string& f) { std::ifstream i(f); if (!i) throw std::runtime_error(f + ": cannot be read"); return numbers(std::string(std::istreambuf_iterator<char>(i), {})); }
struct Dump {
    SafeTensors t;
    std::vector<int> ids;
    int n = 0, keep = 0;
    explicit Dump(const std::string& f) {
        t.open(f);
        const TensorInfo& i = t.get("ids");
        for (size_t k = 0; k < i.nbytes / 8; k++) { long long x; std::memcpy(&x, i.data + k * 8, 8); ids.push_back((int) x); }
        n = (int) ids.size(), keep = (int) t.get("h").shape[0];
    }
    const float* f32(const std::string& name) const { const TensorInfo& i = t.get(name); if (i.dtype != "F32") throw std::runtime_error(name + ": not fp32"); return (const float*) i.data; }
    std::vector<float> kv(const std::string& name) const {               // [2][n][128]
        const TensorInfo& i = t.get(name);
        std::vector<float> v((size_t) (KH * n * HD));
        for (size_t k = 0; k < v.size(); k++) if (i.dtype == "BF16") { uint16_t b; std::memcpy(&b, i.data + 2 * k, 2); const uint32_t u = (uint32_t) b << 16; std::memcpy(&v[k], &u, 4); } else std::memcpy(&v[k], i.data + 4 * k, 4);
        return v;
    }
};
// pages one after the other for every seat, so nothing of seats.h is needed
std::vector<std::vector<int>> given;           // [seat] pages
void give_pages(Engine& e, int seats, int tokens) {
    const int k = pages_of(tokens);
    if (k * seats > e.pool_pages()) throw std::runtime_error("the pool is too small for this check");
    const long long all = (long long) k * seats, step = all % 7919 ? 7919 : 1;      // spread over the pool, no two the same
    given.clear();
    for (int s = 0; s < seats; s++) { std::vector<int> v; for (int i = 0; i < k; i++) v.push_back((int) ((s * k + i) * step % all)); e.table(s, v), e.begin(s, 0), given.push_back(v); }
}
// A chat in a file: {tokens, rings' first position of the drafter, drafter?}, pages, rings of the two K/V heads side by side, the drafter's ring. The same file for either split of the heads
struct Kept {
    int n = 0, dfrom = 0, dr = 0, layout = CHAT_LAYOUT;
    std::vector<char> pages, rings, dring;
};
// out: cards -> k; back: k -> seat. The engine's copies have card A's heads of all layers first
void move_chat(Probe& e, const Split& sp, int seat, Kept& k, bool out) {
    const int np = pages_of(k.n);
    const size_t pb = e.page_size(), rb = e.ring_size(false), db = k.dr ? (size_t) DRING_BYTES : 0, rings = rb - 64;
    auto order = [&](char* cards, char* file, int layers, size_t head) {         // head: bytes of a head's keys and values in a layer
        for (int c = 0, first = 0; c < 2; first += sp.kv_heads(c++)) for (int l = 0; l < layers; l++) for (int h = 0; h < sp.kv_heads(c); h++) {
            char *a = cards + ((size_t) layers * first + (size_t) (l * sp.kv_heads(c) + h)) * head, *b = file + (size_t) (l * KH + first + h) * head;
            std::memcpy(out ? b : a, out ? a : b, head);
        }
    };
    if (out) k.pages.resize(pb * np), k.rings.resize(rings), k.dring.resize(db);
    char* h = (char*) e.host(std::max((size_t) 256 * pb, rb + db));
    if (!h) throw std::runtime_error("no pinned host memory left");
    for (int p = 0; p < np; p += 256) {
        std::vector<Machine::Move> v;
        for (int i = p; i < std::min(np, p + 256); i++) { v.push_back({given[(size_t) seat][(size_t) i], h + (size_t) (i - p) * pb}); if (!out) order((char*) v.back().host, &k.pages[(size_t) i * pb], NGLOB, 2 * KV_PART); }
        e.pages(v, out);
        if (out) for (int i = p; i < p + (int) v.size(); i++) order((char*) v[(size_t) (i - p)].host, &k.pages[(size_t) i * pb], NGLOB, 2 * KV_PART);
    }
    if (!out) order(h, k.rings.data(), NLOC, (size_t) (RING * RING_ROW)), std::memcpy(h + rings, &k.dfrom, 4), std::memcpy(h + rb, k.dring.data(), db);
    e.ring(seat, h, k.dr, out);
    if (out) order(h, k.rings.data(), NLOC, (size_t) (RING * RING_ROW)), std::memcpy(&k.dfrom, h + rings, 4), std::memcpy(k.dring.data(), h + rb, db);
    e.host_free(h, 0);
    if (!out) e.begin(seat, k.n);
}
Kept kept_file(const std::string& f, bool drafter) {
    std::ifstream i(f, std::ios::binary);
    Kept k;
    i.read((char*) &k, 16);
    if (k.layout != CHAT_LAYOUT) throw std::runtime_error(f + ": kept in an older layout, read the chat again");
    k.pages.resize((size_t) pages_of(k.n) * PAGE * KV_ROW * NGLOB * KH), k.rings.resize((size_t) (RING * RING_ROW * NLOC * KH)), k.dring.resize(k.dr ? (size_t) DRING_BYTES : 0);
    i.read(k.pages.data(), (std::streamsize) k.pages.size()), i.read(k.rings.data(), (std::streamsize) k.rings.size()), i.read(k.dring.data(), (std::streamsize) k.dring.size());
    if (!i) throw std::runtime_error(f + ": cannot be read");
    if (drafter && !k.dr) throw std::runtime_error(f + ": was kept without the drafter");
    if (!drafter) k.dr = 0;
    return k;
}
void keep_file(const std::string& f, const Kept& k) {
    std::ofstream o(f, std::ios::binary);
    o.write((const char*) &k, 16), o.write(k.pages.data(), (std::streamsize) k.pages.size()), o.write(k.rings.data(), (std::streamsize) k.rings.size()), o.write(k.dring.data(), (std::streamsize) k.dring.size());
    if (!o) throw std::runtime_error(f + ": cannot be written");
}
double far(const float* a, const float* b, int n) { double d = 0, s = 0; for (int i = 0; i < n; i++) d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]), s += (double) b[i] * b[i]; return std::sqrt(d / std::max(s, 1e-30)); }

bool layers(const Opts& o) {
    auto e = open_probe(o.c);
    bool ok = true;
    double worst = 0;
    std::vector<int> all = o.c.only;
    if (all.empty()) for (int l = 1; l < NL; l++) all.push_back(l);
    for (const std::string& f : o.dumps) {
        const Dump d(f);
        const int n = std::min(d.keep, o.rows), p0 = d.n - d.keep;       // rows p0 .. are run, the ones before them come from the reference's K/V
        give_pages(*e, 1, d.n + 8);
        std::printf("%s: %d tokens, %d rows a layer\n", f.c_str(), d.n, n);
        std::vector<float> a((size_t) n * H), b(a.size());
        for (int l : all) {
            if (l < 1) continue;
            const float *in = d.f32("x." + std::to_string(l - 1)), *want = d.f32("x." + std::to_string(l));
            std::vector<float> kk, vv;
            if (p0) for (int v = 0; v < 2; v++) { const auto k = d.kv((v ? "v." : "k.") + std::to_string(l)); for (int h = 0; h < KH; h++) (v ? vv : kk).insert((v ? vv : kk).end(), &k[(size_t) (h * d.n) * HD], &k[(size_t) (h * d.n) * HD] + (size_t) p0 * HD); }
            auto before = [&] { if (p0) e->put_kv(l, 0, 0, p0, kk.data(), vv.data()); };       // (again before the second way: a ring keeps 2,080 rows, the first way wrote over what its first rows need)
            before();
            const int sizes[] = {1, 5, 16, 17, 32, 2};
            for (int at = 0, k = 0; at < n; k++) { const int m = std::min(n - at, sizes[k % 6]); e->put_x(in + (size_t) at * H, m), e->layer(l, 0, p0 + at, m, false), e->get_x(&a[(size_t) at * H], m), at += m; }
            before();
            for (int at = 0, k = 0; at < n; k++) { const int m = std::min(n - at, k ? 2048 : std::max(1, n * 2 / 3)); e->put_x(in + (size_t) at * H, m), e->layer(l, 0, p0 + at, m, true), e->get_x(&b[(size_t) at * H], m), at += m; }
            int same = 0;
            double mean = 0, most = 0;
            for (int r = 0; r < n; r++) { same += !std::memcmp(&a[(size_t) r * H], &b[(size_t) r * H], H * 4); const double x = far(&a[(size_t) r * H], want + (size_t) r * H, H); mean += x / n, most = std::max(most, x); }
            const bool good = same == n && mean <= o.limit;
            std::printf("layer %2d %-6s relative difference mean %.2e largest row %.2e, step = piece in %d of %d rows%s\n", l, is_global(l) ? "global" : "window", mean, most, same, n, good ? "" : "  <-- FAIL"), std::fflush(stdout);
            ok = ok && good, worst = std::max(worst, mean);
        }
    }
    std::printf("worst layer %.2e (limit %.0e)\n", worst, o.limit);
    return ok;
}
bool head(const Opts& o) {
    auto e = open_probe(o.c);
    bool ok = true;
    for (const std::string& f : o.dumps) {
        const Dump d(f);
        const TensorInfo& t = d.t.get("logits");
        const int n = (int) t.shape[0];
        std::vector<float> z((size_t) n * VOCAB);
        e->head(d.f32("h") + (size_t) (d.keep - n) * H, n, z.data());
        for (int r = 0; r < n; r++) {
            const float *a = &z[(size_t) r * VOCAB], *b = (const float*) t.data + (size_t) r * VOCAB;
            const double x = far(a, b, VOCAB);
            const long ba = std::max_element(a, a + VOCAB) - a, bb = std::max_element(b, b + VOCAB) - b;
            std::printf("%s row %d: relative difference %.2e, best token %ld, reference %ld\n", f.c_str(), r, x, ba, bb);
            ok = ok && x < 1e-4 && ba == bb;
        }
    }
    return ok;
}
bool text(const Opts& o) {
    Config c = o.c;
    auto e = open_probe(c);
    const Dump d(o.dumps.at(0));
    const std::vector<int> best = file_numbers(o.best);                  // after each of the last best.size() tokens
    const int from = d.n - (int) best.size();
    give_pages(*e, 2, d.n + 8);
    int right = 0, same = 0;
    for (int s = 0; s < 2; s++) {                                       // seat 0: token by token; seat 1: up to 31 "drafts" that are the text itself. The same bits
        e->sampling(s, Sampling{});
        for (int p = 0; p < from; p += PIECE) e->read(s, d.ids.data() + p, std::min(PIECE, from - p));
    }
    std::vector<int> got, two;
    std::vector<Out> out;
    for (int p = from; p < d.n; p++) { Job j{0, d.ids[(size_t) p], {}, {}, nullptr, 0}; e->step({j}, out), got.push_back(out[0].toks.at(0)); }
    std::vector<float> za((size_t) VOCAB), zb(za.size());
    e->logits(0, 0, za.data());
    for (int p = from; p < d.n;) {
        Job j{1, d.ids[(size_t) p], {}, {}, nullptr, 0};
        for (int k = 1; k < 32 && p + k < d.n; k++) j.drafts.push_back(d.ids[(size_t) (p + k)]);
        e->step({j}, out);
        for (int t : out[0].toks) two.push_back(t);
        p += (int) out[0].toks.size();
        if (p == d.n) e->logits(1, (int) out[0].toks.size() - 1, zb.data());
    }
    const bool bits = !std::memcmp(za.data(), zb.data(), za.size() * 4);
    std::vector<int> three;                    // the same as trees: the text in some rows, wrong tokens beside it. The same bits again
    bool leaf = true;
    if (c.trees) {
        e->begin(1, 0);
        for (int p = 0; p < from; p += PIECE) e->read(1, d.ids.data() + p, std::min(PIECE, from - p));
        unsigned rnd = 12345;
        auto dice = [&](unsigned n) { return (int) ((rnd = rnd * 1664525u + 1013904223u) >> 8) % (int) n; };
        for (int p = from; p < d.n;) {
            Job j{1, d.ids[(size_t) p], {}, {}, nullptr, 0};
            int at = 0, deep = 0;              // the text's last row and its depth
            std::vector<int> dep{0};
            while (j.drafts.size() < 31) {
                const bool good = dice(2) && deep < 15 && p + deep + 1 < d.n;
                const int b = good ? at : dice((unsigned) dep.size());
                if (dep[(size_t) b] >= 15) continue;
                j.parent.push_back(b), dep.push_back(dep[(size_t) b] + 1), j.drafts.push_back(good ? d.ids[(size_t) (p + ++deep)] : 1000 + dice(100000));
                if (good) at = (int) j.drafts.size();
            }
            e->step({j}, out);
            for (int t : out[0].toks) three.push_back(t);
            p += (int) out[0].toks.size();
            if (p == d.n) e->logits(1, (int) out[0].toks.size() - 1, zb.data()), leaf = !std::memcmp(za.data(), zb.data(), za.size() * 4);
        }
        int equal = 0;
        for (size_t i = 0; i < best.size(); i++) equal += i < three.size() && three[i] == got[i];
        std::printf("as trees: %d of %zu, last row's logits %s\n", equal, best.size(), leaf ? "the same bits" : "DIFFER");
        leaf = leaf && equal == (int) best.size();
    }
    for (size_t i = 0; i < best.size(); i++) right += got[i] == best[i], same += i < two.size() && got[i] == two[i];
    std::printf("best next token as the reference: %d of %zu (%.1f %%); token by token = many rows: %d of %zu, last row's logits %s\n", right, best.size(), 100. * right / (double) best.size(), same, best.size(), bits ? "the same bits" : "DIFFER");
    return same == (int) best.size() && bits && leaf && right >= (int) (0.8 * (double) best.size());      // (rounding makes any two correct engines differ here: a change of 1e-7 leaves 87 to 97 % the same)
}
bool follow(const Opts& o) {
    const std::vector<int> ids = file_numbers(o.ids), best = file_numbers(o.best);
    auto e = open_probe(o.c);
    std::vector<std::vector<int>> all;
    for (const std::string& f : o.dumps) {
        std::ifstream in(f, std::ios::binary);
        const std::string b((std::istreambuf_iterator<char>(in)), {});
        std::vector<uint16_t> rows(b.size() / 2);
        std::memcpy(rows.data(), b.data(), rows.size() * 2);
        if (rows.size() != (size_t) H * (size_t) std::count_if(ids.begin(), ids.end(), [](int i) { return i >= PICTURE; })) throw std::runtime_error(f + ": not the rows of this prompt");
        give_pages(*e, 1, (int) (ids.size() + best.size()) + 8), e->sampling(0, Sampling{});
        const uint16_t* at = rows.data();
        const int n = (int) ids.size() - 1;
        for (int p = 0; p < n; p += PIECE) {
            const int k = std::min(PIECE, n - p);
            e->read(0, ids.data() + p, k, at);
            for (int i = p; i < p + k; i++) if (ids[(size_t) i] >= PICTURE) at += H;
        }
        std::vector<int> got;
        std::vector<Out> out;
        std::vector<float> z((size_t) VOCAB);
        std::string gaps;
        for (size_t i = 0; i < best.size(); i++) {
            e->step({Job{0, i ? best[i - 1] : ids.back(), {}, {}, nullptr, 0}}, out), got.push_back(out[0].toks.at(0));
            if (got[i] == best[i]) continue;
            e->logits(0, 0, z.data());
            char t[48];
            std::snprintf(t, sizeof t, " %zu:%.2f", i, (double) (z[(size_t) got[i]] - z[(size_t) best[i]])), gaps += t;
        }
        int right = 0;
        for (size_t i = 0; i < best.size(); i++) right += got[i] == best[i];
        std::printf("%s: best next token as the reference: %d of %zu (%.1f %%); where not, ours is ahead by%s\n", f.c_str(), right, best.size(), 100. * right / (double) best.size(), gaps.c_str());
        all.push_back(got);
    }
    if (all.size() > 1) { int k = 0; for (size_t i = 0; i < best.size(); i++) k += all[0][i] == all[1][i]; std::printf("the same best token with either rows: %d of %zu\n", k, best.size()); }
    return true;
}
// behind a kept chat (--load): the values of the head for 32 rows, token by token, then the same rows in steps of 2 to 32 rows from several places: bit for bit
bool deep(const Opts& o) {
    Config c = o.c;
    auto e = open_probe(c);
    const Kept k = kept_file(o.load, c.set.drafts);
    const auto ids = file_numbers(o.ids);
    const int P = k.n, N = 32;
    if ((int) ids.size() < P + N) throw std::runtime_error("the text is too short");
    give_pages(*e, 1, P + 64);
    move_chat(*e, c.set.split, 0, const_cast<Kept&>(k), false), e->sampling(0, Sampling{});
    std::vector<float> one((size_t) N * VOCAB), z((size_t) VOCAB);
    std::vector<Out> out;
    for (int i = 0; i < N; i++) e->step({Job{0, ids[(size_t) (P + i)], {}, {}, nullptr, 0}}, out), e->logits(0, 0, one.data() + (size_t) i * VOCAB), e->begin(0, P + i + 1);
    bool ok = true;
    for (int n : {1, 2, 4, 8, 9, 16, 17, 24, 32}) {
        int same = 0, all = 0;
        for (int at = 0; at + n <= N; at += n) {
            e->begin(0, P + at);
            Job j{0, ids[(size_t) (P + at)], {}, {}, nullptr, 0};
            for (int i = 1; i < n; i++) j.drafts.push_back(ids[(size_t) (P + at + i)]);
            e->step({j}, out);
            for (int i = 0; i < n; i++, all++) e->logits(0, i, z.data()), same += !std::memcmp(z.data(), one.data() + (size_t) (at + i) * VOCAB, (size_t) VOCAB * 4);
            e->begin(0, P + at + n);
        }
        std::printf("steps of %2d rows behind %d tokens: all %d values the same bits as token by token in %d of %d rows\n", n, P, VOCAB, same, all), ok = ok && same == all;
    }
    return ok;
}
bool drafter(const Opts& o) {
    setenv("MUSE_WHOLE_HEAD", "1", 1);         // (all values of the head are compared)
    auto e = open_probe(o.c);
    SafeTensors t;
    t.open(o.dumps.at(0));
    const TensorInfo &x = t.get("taps"), &zt = t.get("z"), &gt = t.get("g"), &at = t.get("blocks");       // [5][n][H], [blocks][B][VOCAB], [blocks][B][256], [blocks][start, token]
    const int n = (int) x.shape[1], blocks = (int) zt.shape[0], B = (int) zt.shape[1];
    give_pages(*e, 1, n + 32);
    std::vector<float> part, z((size_t) B * VOCAB), g((size_t) B * DRANK);
    for (int p = 0, k = 0; p < n; k++) {       // prompt pieces and steps in turn
        const int m = std::min(n - p, k % 2 ? 7 : 600);
        part.resize((size_t) DL * m * H);
        for (int i = 0; i < DL; i++) std::memcpy(&part[(size_t) i * m * H], (const float*) x.data + ((size_t) i * n + (size_t) p) * H, (size_t) m * H * 4);
        e->context(0, part.data(), p, m), p += m;
    }
    double mz = 0, mg = 0;
    int same = 0;
    for (int b = 0; b < blocks; b++) {
        long long w[2];
        std::memcpy(w, at.data + b * 16, 16);
        e->draft_block(0, (int) w[0], (int) w[1], B, z.data(), g.data());
        for (int r = 0; r < B; r++) {
            const float *a = &z[(size_t) r * VOCAB], *c = (const float*) zt.data + ((size_t) b * B + (size_t) r) * VOCAB;
            mz += far(a, c, VOCAB), mg += far(&g[(size_t) r * DRANK], (const float*) gt.data + ((size_t) b * B + (size_t) r) * DRANK, DRANK), same += std::max_element(a, a + VOCAB) - a == std::max_element(c, c + VOCAB) - c;
        }
    }
    const double k = blocks * B;
    std::printf("%d blocks of %d behind up to %d tokens: values of the head differ by %.2e, of the selector by %.2e (relative), the same best token in %d of %.0f rows\n", blocks, B, n, mz / k, mg / k, same, k);
    return mz / k < .1 && mg / k < .1 && same >= .9 * k;
}
struct Run { std::vector<std::vector<int>> text; double tok_s = 0, ms = 0; long long steps = 0, toks = 0, drafted = 0, right = 0, trees = 0, treed = 0, tree_right = 0; double hope = 0; std::vector<std::vector<int>> given; std::vector<std::array<int, 3>> each; };      // given: all drafts of a chat; each: drafts, right ones, steps
// a seat's part of a step, at most `room` drafts; true: a tree
bool put_in(std::vector<Job>& in, int seat, int tok, Hand& h, int next, const Drafting& rule, bool repeat, int room) {
    if ((int) h.drafts.size() > room) h.drafts.resize((size_t) std::max(room, 0));
    if (h.parent.size() > h.drafts.size()) h.parent.resize(h.drafts.size());
    in.push_back({seat, tok, h.drafts, h.parent, nullptr, next, rule.trees ? h.tree.trust() : 0.f, repeat ? &h.rep : nullptr});
    return !h.parent.empty();
}
Run generate(Probe& e, const Opts& o, const std::vector<int>& ids, const std::vector<int>& chats, int drafts, bool read) {
    Run r;
    const int n = (int) chats.size();
    std::vector<int> last, pos;
    r.text.resize((size_t) n), r.given.resize((size_t) n), r.each.resize((size_t) n);
    Kept kept;
    if (!o.load.empty()) if (kept = kept_file(o.load, o.c.set.drafts); kept.n != o.prompt - 1) throw std::runtime_error(o.load + " has " + std::to_string(kept.n) + " tokens, not --prompt less one");
    for (int i = 0; i < n; i++) {
        Sampling s;
        s.temp = o.temp, s.top_p = .95f, s.top_k = 64, s.seed = o.seed + (unsigned) chats[(size_t) i];
        e.begin(i, 0), e.sampling(i, s);
        const size_t from = !o.load.empty() ? 0 : (size_t) chats[(size_t) i] * 1777 % std::max<size_t>(1, ids.size() - (size_t) o.prompt + 1);
        const double t0 = now();
        if (!o.load.empty()) move_chat(e, o.c.set.split, i, kept, false);
        else for (int p = 0; p < o.prompt - 1; p += PIECE) e.read(i, ids.data() + from + p, std::min(PIECE, o.prompt - 1 - p));
        if (!o.save.empty() && read && !i) { Kept k; k.n = o.prompt - 1, k.dr = o.c.set.drafts, move_chat(e, o.c.set.split, i, k, true), keep_file(o.save, k); }
        if (read && o.load.empty()) std::printf("chat %d: %d tokens read in %.2f s, %.0f tok/s\n", chats[(size_t) i], o.prompt, now() - t0, o.prompt / (now() - t0));
        last.push_back(ids[from + (size_t) o.prompt - 1]);
    }
    std::vector<Hand> hand((size_t) n);
    Drafting rule;
    if (o.trees && drafts) { rule.mode = o.trees, rule.pick = false; if (o.repeat) for (int i = 0; i < n; i++) hand[(size_t) i].rep.add(std::vector<int>(ids.begin(), ids.begin() + o.prompt)); }
    std::vector<Out> out;
    const double t0 = now();
    if (o.profile && (drafts || !o.drafts)) e.profile(true);
    for (bool on = true; on;) {
        std::vector<Job> in;
        std::vector<Hand*> hs;
        std::vector<int> cap, who;
        int d = 0;
        bool was = false;
        for (int i = 0; i < n; i++) if ((int) r.text[(size_t) i].size() < 5 * o.gen) who.push_back(i), hs.push_back(&hand[(size_t) i]), cap.push_back(drafts);
        auto next = rule.plan(e, hs, cap, o.prompt + (int) r.toks / n, std::vector<char>(who.size()));
        if (o.fixed >= 0) next.assign(who.size(), std::min({o.fixed, drafts, MAX_ROWS / (int) who.size() - 1}));
        for (size_t k = 0; k < who.size(); k++) was |= put_in(in, who[k], last[(size_t) who[k]], *hs[k], next[k], rule, o.trees && o.repeat, MAX_ROWS - (int) who.size() - d), d += (int) in.back().drafts.size();
        const double a = now();
        e.step(in, out);
        const double b = now();
        if (int t = 0; r.steps) { for (auto& x : out) t += (int) x.toks.size(); rule.took((int) who.size(), d, out[0].pass, was, t, (float) ((b - a) * 1e3)); }
        r.trees += was, r.steps++, r.drafted += d;
        for (size_t k = 0; k < who.size(); k++) {
            const size_t i = (size_t) who[k];
            if (out[k].bad) throw std::runtime_error("a number overflowed");
            Hand& h = hand[i];
            const int ok = (int) out[k].toks.size() - 1;
            if (!h.parent.empty()) r.hope += h.hope, r.treed++, r.tree_right += ok;
            r.right += ok, r.toks += ok + 1;
            r.given[i].insert(r.given[i].end(), h.drafts.begin(), h.drafts.end()), r.each[i][0] += (int) h.drafts.size(), r.each[i][1] += ok, r.each[i][2]++;
            r.text[i].insert(r.text[i].end(), out[k].toks.begin(), out[k].toks.end()), last[i] = out[k].toks.back(), h.saw(out[k]);
        }
        on = false;
        for (auto& t : r.text) on = on || (int) t.size() < o.gen;
    }
    const double s = now() - t0;
    if (o.profile && (drafts || !o.drafts)) e.profile(false);
    // (every chat writes until the slowest has its tokens: else the step would have fewer rows towards the end)
    r.tok_s = (double) r.toks / s, r.ms = s * 1e3 / (double) r.steps;
    for (auto& t : r.text) t.resize((size_t) o.gen);
    return r;
}
int equal(const std::vector<int>& a, const std::vector<int>& b) { size_t i = 0; while (i < a.size() && i < b.size() && a[i] == b[i]) i++; return i == a.size() && i == b.size() ? -1 : (int) i; }
// The fixed texts (bench/eng/muse-1222/mix.sh): every line of --ids is KIND NAME SEED tokens. --seats of them at a time, each until it ends or has --gen tokens, behind --load if given; time and tokens count
// while all of them write. Arms (--arms): none, lines, lines7 (always so many drafts), auto (trees or lines, as the server), trees, repeat (trees that also take what the chat repeats), alltrees, mixed (as repeat, the first seat has a line: a tool call under a grammar). A text that differs between arms makes the run invalid
struct Told { std::string kind, name; unsigned seed = 0; std::vector<int> ids; };
bool mix(const Opts& o) {
    std::vector<Told> all;
    std::ifstream f(o.ids);
    for (std::string l; std::getline(f, l);) { std::istringstream s(l); Told t; s >> t.kind >> t.name >> t.seed; for (int x; s >> x;) t.ids.push_back(x); if (!t.ids.empty()) all.push_back(t); }
    if (all.empty()) throw std::runtime_error("--ids has no texts");
    auto e = open_probe(o.c);
    const int n = o.c.set.seats;
    size_t longest = 0;
    for (auto& t : all) longest = std::max(longest, t.ids.size());
    Kept kept;
    std::vector<int> old;
    if (!o.load.empty()) kept = kept_file(o.load, o.c.set.drafts), old = file_numbers(o.best), old.resize((size_t) kept.n);
    give_pages(*e, n, kept.n + (int) longest + o.gen + 2 * MAX_ROWS);
    std::ofstream log(o.log);
    std::map<std::string, std::vector<std::vector<int>>> texts;
    std::string arms = o.arms, first;
    bool same = true;
    std::vector<Kept> at(all.size());          // the read prompts: later arms begin with them
    bool warm = false;                         // the first text of the first arm runs twice, the cold start does not count
    for (size_t p = 0; p < arms.size();) {
        const size_t z = std::min(arms.find(',', p), arms.size());
        const std::string arm = arms.substr(p, z - p);
        p = z + 1;
        const bool trees = arm == "trees" || arm == "repeat" || arm == "alltrees" || arm == "mixed" || arm == "auto", repeat = arm == "repeat" || arm == "mixed", mixed = arm == "mixed";
        const int drafts = arm == "none" ? 0 : o.drafts, fixed = arm.rfind("lines", 0) == 0 && arm.size() > 5 ? std::stoi(arm.substr(5)) : -1;
        Drafting rule;                         // it goes on from text to text, as the server's
        if (trees) rule.mode = arm == "alltrees" ? ALL_TREES : TREES;
        rule.split = mixed, rule.pick = arm == "auto";
        if (!o.steptime.empty() && !rule.time.load(o.steptime.c_str())) throw std::runtime_error(o.steptime + ": not a whole table");
        auto& text = texts[arm + "/" + std::to_string(p)];
        text.resize(all.size());
        double sec = 0, sum = 0, plan_ms = 0, grow_ms = 0;
        long long toks = 0, steps = 0, rows = 0, nopass = 0;
        int groups = 0;
        for (size_t g = 0; g + (size_t) n <= all.size(); g += (size_t) n, groups++) {
            std::vector<Hand> hand((size_t) n);
            std::vector<int> last((size_t) n);
            for (int i = 0; i < n; i++) {
                const Told& t = all[g + (size_t) i];
                Sampling s;
                s.temp = o.temp, s.top_p = .95f, s.top_k = 64, s.seed = t.seed;
                e->begin(i, 0);
                Kept& k = at[g + (size_t) i];
                if (k.n) move_chat(*e, o.c.set.split, i, k, false);
                else {
                    if (kept.n) move_chat(*e, o.c.set.split, i, kept, false);
                    for (int q = 0; q < (int) t.ids.size() - 1; q += PIECE) e->read(i, t.ids.data() + q, std::min(PIECE, (int) t.ids.size() - 1 - q));
                    if (!kept.n) k.n = (int) t.ids.size() - 1, k.dr = o.c.set.drafts, move_chat(*e, o.c.set.split, i, k, true);
                }
                e->sampling(i, s);
                last[(size_t) i] = t.ids.back();
                if (repeat) { hand[(size_t) i].rep.add(old), hand[(size_t) i].rep.add(t.ids); }
            }
            std::vector<Out> out;
            double gs = 0;
            long long gt = 0;
            for (int step = 0;; step++) {
                std::vector<Job> in;
                std::vector<Hand*> hs;
                std::vector<int> cap, who;
                int d = 0;
                bool was = false;
                for (int i = 0; i < n; i++) if (const auto& t = text[g + (size_t) i]; (int) t.size() < o.gen && (t.empty() || (t.back() != 200008 && t.back() != 200001))) who.push_back(i), hs.push_back(&hand[(size_t) i]), cap.push_back(drafts);
                if (who.empty()) break;
                const double a = now();
                std::vector<char> held(who.size());
                if (mixed) held[0] = who[0] == 0;
                int behind = 0;
                for (int i : who) behind = std::max(behind, kept.n + (int) all[g + (size_t) i].ids.size() + (int) text[g + (size_t) i].size());
                auto next = rule.plan(*e, hs, cap, behind, held);
                if (fixed >= 0) std::fill(next.begin(), next.end(), fixed);
                for (size_t k = 0; k < who.size(); k++) {
                    Hand& h = *hs[k];
                    auto stop = [](int t) { return t == 200008 || t == 200001; };       // as the server does
                    if (h.parent.empty()) h.drafts.erase(std::find_if(h.drafts.begin(), h.drafts.end(), stop), h.drafts.end()); else prune(h.drafts, h.parent, MAX_ROWS, stop);
                    was |= put_in(in, who[k], last[(size_t) who[k]], h, next[k], rule, repeat, MAX_ROWS - (int) who.size() - d), in.back().tree *= !held[k], d += (int) h.drafts.size();
                }
                const double c = now();
                e->step(in, out);
                const double b = now();
                if (int t = 0; step) { for (auto& x : out) t += (int) x.toks.size(); rule.took((int) who.size(), d, out[0].pass, was, t, (float) ((b - a) * 1e3)); }
                const bool counts = (int) who.size() == n;
                if (counts) gs += b - a, steps++, rows += (long long) who.size() + d, plan_ms += (c - a) * 1e3, grow_ms += e->grow_ms, nopass += !out[0].pass;
                if (log.is_open()) log << "S " << arm << ' ' << g / (size_t) n << ' ' << step << ' ' << (b - a) * 1e3 << ' ' << who.size() + (size_t) d << ' ' << was << ' ' << out[0].pass << '\n';
                for (size_t k = 0; k < who.size(); k++) {
                    const size_t i = (size_t) who[k];
                    if (out[k].bad) throw std::runtime_error("a number overflowed");
                    auto& t = text[g + i];
                    const int fits = std::min((int) out[k].toks.size(), o.gen - (int) t.size());      // (what a long step gives past the limit is not counted)
                    t.insert(t.end(), out[k].toks.begin(), out[k].toks.end());
                    if (counts) gt += fits;
                    if (log.is_open()) {
                        const Told& w = all[g + i];
                        log << "T " << arm << ' ' << w.kind << ' ' << w.name << ' ' << w.seed << ' ' << counts << ' ' << fits << ' ' << hs[k]->drafts.size() << ' ' << hs[k]->hope;
                        for (int x : out[k].toks) log << ' ' << x;
                        log << '\n';
                        if (!hs[k]->parent.empty()) { log << 'N'; for (size_t q = 0; q < hs[k]->drafts.size(); q++) log << ' ' << hs[k]->drafts[q] << ':' << hs[k]->parent[q]; log << '\n'; }
                    }
                    last[i] = out[k].toks.back(), hs[k]->saw(out[k]);
                }
            }
            if (!warm) { warm = true, steps = rows = nopass = 0, plan_ms = grow_ms = 0; for (int i = 0; i < n; i++) text[g + (size_t) i].clear(); g -= (size_t) n, groups--; if (log.is_open()) log.close(), log.open(o.log); continue; }
            sec += gs, toks += gt, sum += (double) gt / gs;
        }
        std::printf("%-8s %d at once behind %d tokens: %6.1f tok/s together, %5.1f each (all tokens / all seconds), mean of the groups %6.1f, %.2f tokens a step and chat, %.2f ms a step, %.1f rows; without the drafter's pass %lld of %lld steps, host: plan %.3f, trees %.3f ms a step\n", arm.c_str(), n, kept.n, (double) toks / sec, (double) toks / sec / n, sum / groups, (double) toks / (double) steps / n, sec * 1e3 / (double) steps, (double) rows / (double) steps, nopass, steps, plan_ms / (double) steps, grow_ms / (double) steps);
        for (auto& t : text) if ((int) t.size() > o.gen) t.resize((size_t) o.gen);
        if (first.empty()) first = arm + "/" + std::to_string(p);
        else for (size_t i = 0; i < text.size(); i++) if (const int at = equal(texts[first][i], text[i]); at >= 0) same = false, std::printf("INVALID: %s %s seed %u: another text than %s from token %d on\n", arm.c_str(), all[i].name.c_str(), all[i].seed, first.c_str(), at);
        std::fflush(stdout);
    }
    std::printf("texts of all arms: %s\n", same ? "the same" : "DIFFER, the run is INVALID");
    return same;
}
// the same bytes of all rows in two copies of a chat; t: the texts are the same
bool kept_same(const Opts& o, const Engine& e, const Kept& a, const Kept& b, bool t, int s) {
    const int n = a.n;
    size_t bad[3] = {0, 0, 0}, all[3] = {0, 0, 0};
    auto same = [&](int w, const char* x, const char* y, size_t bytes) { all[w] += bytes; for (size_t i = 0; i < bytes; i++) bad[w] += x[i] != y[i]; };
    for (int p = 0; p < n; p++) for (int h = 0; h < NGLOB * KH * 2; h++) {
        const size_t at = (size_t) (p / PAGE) * e.page_size() + (size_t) h * KV_PART, c = at + (size_t) (p % PAGE * (HD / 2)), so = at + (size_t) (PAGE * HD / 2 + p % PAGE * 16);
        same(0, &a.pages[c], &b.pages[c], HD / 2), same(0, &a.pages[so], &b.pages[so], 16);
    }
    for (int p = std::max(0, n - WIN + 1); p < n; p++) {
        for (int h = 0; h < NLOC * KH * 2; h++) for (int d = 0; d < HD; d++) { const size_t at = (((size_t) h * PIECES + (size_t) (p / 16 % PIECES)) * 2048 + (size_t) (h % 2 ? v_at(p % 16, d) : k_at(p % 16, d))) * 2; same(1, &a.rings[at], &b.rings[at], 2); }
        if (o.c.set.drafts) for (int h = 0; h < DL * DKH * 2; h++) for (int d = 0; d < HD; d++) { const size_t at = ((size_t) h * DRING + (size_t) (p % DRING / 16 * 16)) * HD * 2 + (size_t) (h % 2 ? v_at(p % 16, d) : p % 16 * HD + d) * 2; same(2, &a.dring[at], &b.dring[at], 2); }
    }
    std::printf("seat %d, %d tokens in all: the text %s; other bytes: pages %zu of %zu, rings %zu of %zu, the drafter's ring %zu of %zu\n", s, n, t ? "is the same" : "DIFFERS", bad[0], all[0], bad[1], all[1], bad[2], all[2]);
    return t && !bad[0] && !bad[1] && !bad[2];
}
// What the cards keep of a chat after steps with trees = after plain steps, byte for byte: pages, rings on both cards, the drafter's ring
bool keep_check(const Opts& o) {
    auto e = open_probe(o.c);
    const auto ids = file_numbers(o.ids);
    const int S = o.c.set.seats;
    Kept kept;
    if (!o.load.empty()) kept = kept_file(o.load, o.c.set.drafts);
    give_pages(*e, S, o.prompt + 64 * S + o.gen + 2 * MAX_ROWS);
    std::vector<std::vector<int>> text[2];
    std::vector<Kept> k[2];
    long long trees = 0, together = 0;
    bool ok = true;
    // seat s: 64 s tokens less of the prompt, its own seed; the second one ends in the middle. First all of them a token at a time, then trees in the same steps
    auto gen = [&](int s) { return s == 1 ? o.gen / 2 : o.gen; };
    auto len = [&](int s) { return kept.n ? kept.n + 1 : o.prompt - 64 * s; };
    for (int way = 0; way < 2; way++) {
        std::vector<Hand> h((size_t) S);
        std::vector<int> last((size_t) S);
        Drafting rule;
        rule.mode = ALL_TREES, text[way].resize((size_t) S), k[way].resize((size_t) S);
        for (int s = 0; s < S; s++) {
            Sampling m;
            m.temp = o.temp, m.top_p = .95f, m.top_k = 64, m.seed = o.seed + (unsigned) s;
            e->begin(s, 0);
            if (kept.n) move_chat(*e, o.c.set.split, s, kept, false); else for (int p = 0; p < len(s) - 1; p += PIECE) e->read(s, ids.data() + p, std::min(PIECE, len(s) - 1 - p));
            e->sampling(s, m), h[(size_t) s].rep.add(std::vector<int>(ids.begin(), ids.begin() + len(s))), last[(size_t) s] = ids[(size_t) len(s) - 1];
        }
        for (;;) {
            std::vector<Job> in;
            std::vector<Out> out;
            std::vector<Hand*> hs;
            std::vector<int> who;
            for (int s = 0; s < S; s++) if ((int) text[way][(size_t) s].size() < gen(s)) who.push_back(s), hs.push_back(&h[(size_t) s]);
            if (who.empty()) break;
            const auto next = way ? rule.plan(*e, hs, std::vector<int>(who.size(), o.drafts), o.prompt, std::vector<char>(who.size())) : std::vector<int>(who.size(), 0);
            int d = 0, t = 0;
            for (size_t i = 0; i < who.size(); i++) {
                Hand& x = *hs[i];
                const int left = gen(who[i]) - (int) text[way][(size_t) who[i]].size() - 1;         // both ways end at the same token
                if (x.parent.empty()) x.drafts.resize(std::min(x.drafts.size(), (size_t) left)); else prune(x.drafts, x.parent, left, [](int) { return false; });
                t += put_in(in, who[i], last[(size_t) who[i]], x, next[i], rule, way == 1, MAX_ROWS - (int) who.size() - d), d += (int) x.drafts.size();
                if (!way) in.back().tree = 0;
            }
            trees += t, together += t > 1;
            e->step(in, out);
            for (size_t i = 0; i < who.size(); i++) {
                if (out[i].bad) throw std::runtime_error("a number overflowed");
                auto& x = text[way][(size_t) who[i]];
                x.insert(x.end(), out[i].toks.begin(), out[i].toks.end()), last[(size_t) who[i]] = out[i].toks.back(), hs[i]->saw(out[i]);
            }
        }
        for (int s = 0; s < S; s++) { Kept& x = k[way][(size_t) s]; x.n = len(s) - 1 + gen(s), x.dr = o.c.set.drafts, move_chat(*e, o.c.set.split, s, x, true); }
    }
    std::printf("%lld trees, %lld steps with more than one\n", trees, together);
    for (int s = 0; s < S; s++) ok = kept_same(o, *e, k[0][(size_t) s], k[1][(size_t) s], text[0][(size_t) s] == text[1][(size_t) s], s) && ok;
    return ok && trees && (S == 1 || together);
}
// rows: the same 32 tokens behind a kept chat (--load) as steps of one row alone, of 8 and of 32, in trees, beside other chats' lines and trees, and behind a prompt piece: every row's logits bit for bit
bool rows_check(const Opts& o) {
    auto e = open_probe(o.c);
    const Kept kept = kept_file(o.load, o.c.set.drafts);
    const int S = o.c.set.seats, N = 32;
    const std::vector<int> old = file_numbers(o.best);
    give_pages(*e, S, kept.n + 2 * N + MAX_ROWS);
    Sampling m;
    m.temp = o.temp, m.top_p = .95f, m.top_k = 64, m.seed = o.seed;
    std::vector<int> ids{old.at((size_t) kept.n - 1)};
    std::vector<std::vector<float>> want((size_t) N, std::vector<float>((size_t) VOCAB));
    std::vector<float> z((size_t) VOCAB);
    std::vector<Out> out;
    auto fresh = [&](int seats) { for (int s = 0; s < seats; s++) e->begin(s, 0), move_chat(*e, o.c.set.split, s, const_cast<Kept&>(kept), false), e->sampling(s, m); };
    fresh(1);
    for (int i = 0; i < N; i++) { e->step({Job{0, ids.back(), {}, {}, nullptr, 0}}, out); if (!e->logits(0, 0, want[(size_t) i].data())) throw std::runtime_error("no logits"); ids.push_back(out[0].toks.at(0)); }
    unsigned rnd = 12345;
    auto dice = [&](unsigned n) { return (int) (((rnd = rnd * 1664525u + 1013904223u) >> 8) % n); };
    // a job of `rows` rows from place p of the text: a line, or a tree with the text in some rows and wrong tokens beside it
    auto job = [&](int seat, int p, int rows, bool tree) {
        Job j{seat, ids[(size_t) p], {}, {}, nullptr, 0};
        if (!tree) { for (int k = 1; k < rows && p + k < N; k++) j.drafts.push_back(ids[(size_t) (p + k)]); return j; }
        std::vector<int> dep{0};
        for (int at = 0, deep = 0; (int) j.drafts.size() + 1 < rows;) {
            const bool good = dice(2) && deep < 15 && p + deep + 1 < N;
            const int b = good ? at : dice((unsigned) dep.size());
            if (dep[(size_t) b] >= 15) continue;
            j.parent.push_back(b), dep.push_back(dep[(size_t) b] + 1), j.drafts.push_back(good ? ids[(size_t) (p + ++deep)] : 1000 + dice(100000));
            if (good) at = (int) j.drafts.size();
        }
        return j;
    };
    bool ok = true;
    auto run = [&](const char* name, int rows, bool tree, int others, int other_rows, bool other_tree) {
        fresh(1 + others);
        int same = 0, seen = 0, first = -1, texts = 0;
        std::vector<int> at((size_t) (1 + others), 0);
        for (int p = 0; p < N;) {
            std::vector<Job> in{job(0, p, rows, tree)};
            for (int s = 1; s <= others; s++) in.push_back(job(s, at[(size_t) s] % N, other_rows, other_tree));
            for (int s = 1; s <= others; s++) if (at[(size_t) s] >= N) in[(size_t) s].drafts.clear(), in[(size_t) s].parent.clear();
            e->step(in, out);
            for (int s = 1; s <= others; s++) at[(size_t) s] += (int) out[(size_t) s].toks.size();
            const int k = std::min((int) out[0].toks.size(), N - p);
            for (int r = 0; r < k; r++) {
                if (!e->logits(0, r, z.data())) throw std::runtime_error("no logits");
                const bool b = !std::memcmp(z.data(), want[(size_t) (p + r)].data(), z.size() * 4);
                same += b, seen++, texts += out[0].toks[(size_t) r] == ids[(size_t) (p + r + 1)];
                if (!b && first < 0) first = p + r;
            }
            p += (int) out[0].toks.size();
        }
        std::printf("%-58s %d of %d rows the same bits, %d tokens the same%s\n", name, same, seen, texts, first < 0 ? "" : (", the first other one: row " + std::to_string(first)).c_str());
        ok = ok && same == seen && texts == seen;
    };
    run("one row alone, once more", 1, false, 0, 0, false), run("8 rows", 8, false, 0, 0, false), run("16 rows", 16, false, 0, 0, false), run("32 rows", 32, false, 0, 0, false);
    if (o.c.trees) run("a tree of 8 rows", 8, true, 0, 0, false), run("a tree of 32 rows", 32, true, 0, 0, false);
    if (S >= 4) {
        run("one row beside three chats with 1 row", 1, false, 3, 1, false), run("one row beside three chats with 10 rows", 1, false, 3, 10, false), run("8 rows beside three chats with 8 rows", 8, false, 3, 8, false);
        if (o.c.trees) run("one row beside three trees of 10 rows", 1, false, 3, 10, true), run("8 rows beside three trees of 8 rows", 8, false, 3, 8, true), run("a tree of 8 rows beside three trees of 8 rows", 8, true, 3, 8, true);
    }
    // for information, not part of the verdict: the same tokens as pieces of a prompt, then one row
    for (int n : {8, 31}) {
        fresh(1);
        e->read(0, ids.data(), n), e->step({Job{0, ids[(size_t) n], {}, {}, nullptr, 0}}, out), e->logits(0, 0, z.data());
        std::printf("one row behind %d tokens read as a prompt: %s (relative distance %.1e)\n", n, std::memcmp(z.data(), want[(size_t) n].data(), z.size() * 4) ? "OTHER bits" : "the same bits", far(z.data(), want[(size_t) n].data(), VOCAB));
    }
    return ok;
}
bool bench(const Opts& o) {
    auto e = open_probe(o.c);
    give_pages(*e, 1, o.prompt + PIECE);
    std::vector<float> x((size_t) PIECE * H);
    for (size_t i = 0; i < x.size(); i++) x[i] = (float) ((i * 2654435761u >> 16) % 2001) / 1000.f - 1.f;
    for (int l : o.c.only) for (int n : {1, 2, 4, 8, 16, 32, PIECE}) {
        if (n > o.rows) continue;
        const int times = n == PIECE ? 4 : 100;
        e->put_x(x.data(), n), e->layer(l, 0, o.prompt, n, n == PIECE);
        std::printf("== layer %d behind %d tokens, %d rows, %d times\n", l, o.prompt, n, times);
        e->profile(true);
        for (int i = 0; i < times; i++) e->layer(l, 0, o.prompt, n, n == PIECE);
        e->profile(false);
    }
    return true;
}
// The time of a step by its rows, one chat, drafts that are all wrong: median of 40 steps. A line "rows context pass tree ms" each (--save FILE: also there); pass: with the drafter's block for the next step
// (as many rows as this one, 8 to 16). --profile: the kernels of 1, 8, 16 and 32 rows instead. --load: a kept chat for the last context. --empty: nothing is read, the chat has zeros up to there: the time is the same, and that of a prompt piece is told too
bool steptime(const Opts& o) {
    auto e = open_probe(o.c);
    const auto ids = file_numbers(o.ids);
    std::ofstream to(o.save);
    if (!o.save.empty()) to << "# speedy-muse-check steptime: rows context pass tree ms\n";
    std::vector<int> at = o.at;
    if (at.empty()) at = {1000, 30000, 100000};
    give_pages(*e, 1, at.back() + (o.empty ? 12000 : 4000));
    for (int c : at) {
        Sampling smp;
        smp.temp = o.temp, smp.top_p = .95f, smp.top_k = 64, smp.seed = 1;
        e->begin(0, 0), e->sampling(0, smp);
        Kept kept;
        if (c == at.back() && !o.load.empty() && (kept = kept_file(o.load, o.c.set.drafts)).n == c - 1) move_chat(*e, o.c.set.split, 0, kept, false);
        else if (o.empty) {
            double ms[5];
            e->begin(0, c - 1);
            for (double& m : ms) { const double t = now(); e->read(0, ids.data(), PIECE); m = (now() - t) * 1e3; }
            std::sort(ms, ms + 5), std::printf("a prompt piece of %d tokens behind %d: %.0f ms, %.0f tok/s\n", PIECE, c, ms[2], PIECE / ms[2] * 1e3);
            for (int n : {33, 64, 128, 192, 256, 512}) {      // short parts of a prompt: as one piece, and 32 rows at a time as steps
                double two[2][3];
                for (int way = 0; way < 2; way++) for (double& m : two[way]) {
                    e->begin(0, c - 1);
                    const double t = now();
                    for (int p = 0; p < n; p += way ? 32 : n) e->read(0, ids.data() + p, std::min(way ? 32 : n, n - p));
                    m = (now() - t) * 1e3;
                }
                for (auto& w : two) std::sort(w, w + 3);
                std::printf("%d tokens behind %d: as a piece %.1f ms, as steps of 32 rows %.1f ms\n", n, c, two[0][1], two[1][1]), std::fflush(stdout);
            }
            e->begin(0, c - 1);
        } else for (int p = 0; p < c - 1; p += PIECE) e->read(0, ids.data() + p, std::min(PIECE, c - 1 - p));
        int tok = o.empty ? ids[0] : ids[(size_t) c - 1];
        std::vector<Out> out;
        for (int pass = 0; pass < (o.c.set.drafts ? 2 : 1); pass++) for (int n : o.profile ? std::vector<int>{1, 8, 16, 17, 24, 32} : std::vector<int>{1, 2, 4, 8, 9, 12, 16, 17, 24, 32}) {
            if (o.profile && !pass && o.c.set.drafts) continue;
            std::vector<double> ms, q0, q1;
            const int next = pass ? std::clamp(n, 8, 16) - 1 : 0, times = o.profile ? 20 : 44;
            for (int i = 0; i < times + 2; i++) {
                if (o.profile && i == 2) e->profile(true);
                std::vector<int> d;
                for (int k = 1; k < n; k++) d.push_back(1000 + (i * 37 + k * 101) % 90000);
                const double t = now();
                e->step({{0, tok, d, {}, nullptr, next}}, out);
                if (i >= 4) ms.push_back((now() - t) * 1e3), q0.push_back(e->queue_ms[0]), q1.push_back(e->queue_ms[1]);
                tok = out[0].toks.back();
            }
            const auto mid = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            std::printf("%s%2d rows behind %6d, drafter's rows %2d: %6.2f ms, to queue it %.2f + %.2f ms\n", o.profile ? "== " : "", n, c, next ? next + 1 : 0, mid(ms), mid(q0), mid(q1));
            if (o.profile) e->profile(false);
            if (n == 32 && pass == (o.c.set.drafts ? 1 : 0)) std::printf("free: %.2f GB, %.2f GB\n", (double) e->free_bytes(0) / 1e9, (double) e->free_bytes(1) / 1e9);
            if (!o.save.empty()) to << n << ' ' << c << ' ' << pass << " 0 " << mid(ms) << '\n';
        }
    }
    return true;
}
bool speed(const Opts& o, bool compare) {
    auto e = open_probe(o.c);
    const auto ids = file_numbers(o.ids);
    if ((int) ids.size() < o.prompt) throw std::runtime_error("--ids has fewer tokens than --prompt");
    const int n = o.c.set.seats;
    give_pages(*e, n, o.prompt + 5 * o.gen + 2 * MAX_ROWS);
    std::vector<int> chats;
    for (int i = 0; i < n; i++) chats.push_back(i);
    bool ok = true;
    const Run a = generate(*e, o, ids, chats, compare ? 0 : o.drafts, true);
    auto say = [&](const char* w, const Run& r) { std::printf("%s: %d chats at %d tokens: %.1f tok/s together, %.1f each, %.2f ms a step, %.2f tokens a step and chat, %lld drafts, %lld right\n", w, n, o.prompt, r.tok_s, r.tok_s / n, r.ms, (double) r.toks / (double) r.steps / n, r.drafted, r.right); if (r.drafted) for (size_t i = 0; i < r.each.size(); i++) std::printf("  chat %d: %d of %d drafts right, %.2f a step\n", chats[i], r.each[i][1], r.each[i][0], (double) r.each[i][1] / std::max(1, r.each[i][2])); };
    say(compare ? "without drafts" : "writing", a);
    Run with = a;
    if (compare) {
        const Run b = generate(*e, o, ids, chats, o.drafts, false);
        say("with drafts", b), with = b;
        if (b.trees) std::printf("trees in %lld of %lld steps: %.2f drafts right a tree, %.2f hoped for\n", b.trees, b.steps, (double) b.tree_right / (double) b.treed, b.hope / (double) b.treed);
        for (int i = 0; i < n; i++) if (const int at = equal(a.text[(size_t) i], b.text[(size_t) i]); at >= 0) ok = false, std::printf("chat %d: another text from token %d on\n", i, at);
        std::printf("drafts change the speed by %+.1f %%, the text %s\n", 100 * (b.tok_s / a.tok_s - 1), ok ? "not at all" : "TOO");
    }
    if (o.alone) for (int i = 0; i < n; i++) {
        const Run b = generate(*e, o, ids, {i}, o.drafts, false);
        if (o.drafts) { const auto &u = with.given[(size_t) i], &v = b.given[0]; const size_t m = std::min(u.size(), v.size()); size_t s = 0; while (s < m && u[s] == v[s]) s++; std::printf("chat %d: %zu and %zu drafts together and alone, the first %zu the same; alone %d of %d right\n", i, u.size(), v.size(), s, b.each[0][1], b.each[0][0]); }
        const int at = equal(a.text[(size_t) i], b.text[0]);
        std::printf("chat %d alone: %.1f tok/s, %s\n", i, b.tok_s, at < 0 ? "the same text" : ("ANOTHER TEXT from token " + std::to_string(at) + " on").c_str());
        ok = ok && at < 0;
    }
    for (int i = 0; i < n; i++) { std::printf("text %d:", i); for (int k = 0; k < std::min(o.gen, 400); k++) std::printf(" %d", a.text[(size_t) i][(size_t) k]); std::printf("\n"); }
    for (int c = 0; c < 2; c++) std::printf("card %d: %.2f GB free\n", c + 1, (double) e->free_bytes(c) / 1e9);
    return ok;
}
}  // namespace
int main(int argc, char** argv) {
    Opts o;
    o.c.set.seats = 1;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string a = argv[i];
            if (a.compare(0, 2, "--")) { o.mode = a; continue; }
            if (a == "--profile") { o.profile = true; continue; }
            if (a == "--alone") { o.alone = true; continue; }
            if (a == "--empty") { o.empty = true; continue; }
            if (++i >= argc) throw std::runtime_error(a + " needs a value");
            const std::string v = argv[i];
            if (a == "--model") o.c.model = v; else if (a == "--drafter") o.c.drafter = v; else if (a == "--devices") o.c.devices = v; else if (a == "--kv-heads-b") o.c.set.split.kv_b = std::stoi(v);
            else if (a == "--chat") o.c.set.chat = std::stoi(v); else if (a == "--pool") o.c.set.pool = std::stoll(v); else if (a == "--seats") o.c.set.seats = std::stoi(v); else if (a == "--dump") o.dumps.push_back(v);
            else if (a == "--only") o.c.only = numbers(v); else if (a == "--limit") o.limit = std::stod(v); else if (a == "--at") o.at = numbers(v); else if (a == "--rows") o.rows = std::stoi(v); else if (a == "--save") o.save = v; else if (a == "--load") o.load = v; else if (a == "--fixed") o.fixed = std::stoi(v); else if (a == "--best") o.best = v; else if (a == "--ids") o.ids = v;
            else if (a == "--prompt") o.prompt = std::stoi(v); else if (a == "--gen") o.gen = std::stoi(v); else if (a == "--temp") o.temp = std::stof(v); else if (a == "--arms") o.arms = v; else if (a == "--log") o.log = v; else if (a == "--steptime") o.steptime = v; else if (a == "--repeat") o.repeat = v != "0"; else if (a == "--trees") o.trees = std::stoi(v); else if (a == "--drafts") o.drafts = std::stoi(v); else if (a == "--seed") o.seed = std::stoull(v);
            else throw std::runtime_error("unknown option " + a);
        }
        o.c.set.drafts = !o.c.drafter.empty(), o.c.trees = o.trees > 0 || o.arms.find("trees") != std::string::npos || o.arms.find("repeat") != std::string::npos || o.arms.find("mixed") != std::string::npos || o.arms.find("auto") != std::string::npos;
        if (!o.c.set.drafts) o.drafts = 0;
        bool ok;
        const double t0 = now();
        if (o.mode == "load") { auto e = open_probe(o.c); std::printf("loaded in %.0f s, %s, pool %lld tokens, free %.2f and %.2f GB\n", now() - t0, e->peer() ? "peer access" : "through host memory", (long long) e->pool_pages() * PAGE, (double) e->free_bytes(0) / 1e9, (double) e->free_bytes(1) / 1e9); ok = true; }
        else if (o.mode == "layers") ok = layers(o); else if (o.mode == "head") ok = head(o); else if (o.mode == "text") ok = text(o); else if (o.mode == "drafter") ok = drafter(o); else if (o.mode == "follow") ok = follow(o); else if (o.mode == "deep") ok = deep(o);
        else if (o.mode == "mix") ok = mix(o); else if (o.mode == "keep") ok = keep_check(o); else if (o.mode == "rows") ok = rows_check(o); else if (o.mode == "steptime") ok = steptime(o); else if (o.mode == "bench") ok = bench(o); else if (o.mode == "speed" || o.mode == "drafts") ok = speed(o, o.mode == "drafts"); else throw std::runtime_error("modes: load, layers, head, text, drafter, speed, drafts, mix, keep, rows, deep, steptime, bench");
        std::printf("%s %s, %.0f s\n", ok ? "PASS" : "FAIL", o.mode.c_str(), now() - t0);
        return ok ? 0 : 1;
    } catch (const std::exception& x) { std::printf("FAIL %s: %s\n", o.mode.c_str(), x.what()); std::fflush(stdout); return 2; }
}
