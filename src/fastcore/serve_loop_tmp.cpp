// the fast core: Speedy's engine protocol (stdin / stdout, as `speedy --serve`) over an engine that exports the fc_*
// C API (core/fc_capi.h).  Uses that API only, nothing of the engine's internals, so another engine can sit behind it.
// Protocol: GEN / STOP / QUIT in; INFO, READY, RESUME, PP, T, LP, DONE, ERR out.  One request at a time.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>


#include "speedy/fastcore/session_tmp.h"
#include "speedy/fastcore/os.hpp"
#include "speedy/fastcore/draft_counts.hpp"
#include "speedy/fastcore/tool_name_constraint.hpp"
#include "speedy/fastcore/grammar_seat.hpp"
#include "speedy/fastcore/request.hpp"
#include "speedy/fastcore/shape.hpp"
#include "speedy/fastcore/sampler.hpp"

extern "C" {   // exported by the engine, not in its header
void fc_log_drain();
int fc_slot_fault(void* e, int slot, char* buf, int n);
void fc_lookup_corpus(void* e, const int* ids, int n);
void fc_expert_cache_stats(void* e, long long* out);
void fc_drafter_steps(void* e, long long* out);
void fc_draft_counts(void* e, int slot, speedy::fastcore::DraftCounts* out);
}

using speedy::fastcore::Request;
using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// ---- output: the protocol has its own fd; everything else the process prints goes to stderr (the engine log)
static int g_out = 1;
static void put(const std::string& s) {
    size_t at = 0;
    while (at < s.size()) {
        const int64_t n = fc_os::pipe_write(g_out, s.data() + at, s.size() - at);
        if (n <= 0) fc_os::leave(0);   // the server is gone
        at += (size_t) n;
    }
}
template <class... A> static void putf(const char* f, A... a) {
    char b[1024];
    std::snprintf(b, sizeof b, f, a...);
    put(b);
}
static void err_line(const std::string& s) { put("ERR " + s + "\n"); }

// ---- input: a reader thread; STOP is a flag, cleared by the next GEN line
struct Input {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    bool batch = false;                          // several replies: STOP is a line like the others
    std::atomic<bool> quit{false};

    void run() {
        std::string buf;
        std::vector<char> chunk(1 << 16);
        for (;;) {
            const int64_t n = fc_os::pipe_read(0, chunk.data(), chunk.size());
            if (n <= 0) break;
            size_t from = buf.size();
            buf.append(chunk.data(), (size_t) n);
            size_t start = 0;
            for (size_t nl; (nl = buf.find('\n', std::max(from, start))) != std::string::npos;) {
                std::string l = buf.substr(start, nl - start);
                start = nl + 1;
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP" && !batch) { stop = true; continue; }
                if (l == "QUIT") { quit = true; stop = true; }
                std::lock_guard<std::mutex> lk(mu);
                if (l.rfind("GEN", 0) == 0) stop = false;
                lines.push_back(std::move(l));
                cv.notify_one();
            }
            buf.erase(0, start);
        }
        quit = true;
        stop = true;
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    }
    // 1: a line; 0: none within ms; -1: end of input
    int next(std::string& out, int ms) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return !lines.empty() || eof; });
        if (!lines.empty()) { out = std::move(lines.front()); lines.pop_front(); return 1; }
        return eof ? -1 : 0;
    }
};

struct Opts {
    std::string model, devices, split;
    int max_context = 262144;
    int k = 2;              // MTP chain length (fast core's own default for Qwen4)
    int chunk = 4096;       // prompt rows per engine call
    int batch = 0;          // replies at once (0: one, the plain GEN protocol)
    int chat_context = 0;   // the longest one chat may get (0: the whole --max-context, which all chats share)
    int busy_chunk = 2048;  // prompt rows per call while replies run
    double share = 0.5;     // the running replies' part of the time while a prompt is read
    double file_after_s = 30;   // idle seconds before the conversations go to the disk cache
    int archive_mb = 64;    // host-RAM copy of idle conversations, MB per idle step
    int turn = 248045, user = 846;              // <|im_start|>, "user"
    int image_pad = 248056, embd = speedy::fastcore::shape::kBuilt.hidden;  // <|image_pad|>, the width of a picture row
    bool vision = false;
    std::vector<int> eos{248046, 248044};
};

static bool parse_ints(const char* p, std::vector<int>& out) {
    while (*p == ' ') ++p;
    if (!*p) return false;
    for (;;) {
        char* e = nullptr;
        const long long v = std::strtoll(p, &e, 10);
        if (e == p) return false;
        out.push_back((int) v);
        p = e;
        while (*p == ' ') ++p;
        if (!*p) return true;
        if (*p++ != ',') return false;
    }
}

#include "serve_masks.hpp"

static std::string lp_line(const std::vector<float>& row, int tok, int k, const std::vector<int>& allowed) {
    if (tok < 0 || (size_t) tok >= row.size()) return "LP nan\n";
    float mx = -INFINITY;
    for (float v : row) mx = std::max(mx, v);
    double se = 0;
    for (float v : row) se += std::exp((double) v - (double) mx);
    const double lse = (double) mx + std::log(se);
    char b[64];
    std::snprintf(b, sizeof b, "LP %.6f", (double) row[(size_t) tok] - lse);
    std::string s = b;
    auto add = [&](int id) { std::snprintf(b, sizeof b, " %d:%.6f", id, (double) row[(size_t) id] - lse); s += b; };
    if (!allowed.empty()) {
        for (int id : allowed) if (id != tok && id >= 0 && (size_t) id < row.size()) add(id);
    } else if (k > 0) {
        std::vector<int> o(row.size());
        for (size_t i = 0; i < o.size(); ++i) o[i] = (int) i;
        k = std::min<int>(k, (int) o.size());
        std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int x, int y) { return row[(size_t) x] > row[(size_t) y]; });
        for (int i = 0; i < k; ++i) add(o[(size_t) i]);
    }
    return s + "\n";
}

// The pictures of a GENI request: speedy-vision's records (magic "SVE1", rows, nx, ny, width, then floats), turned into
// the engine's form: bf16 rows, a content id per row (the prefix cache tells pictures apart by it) and (t, h, w) positions.
#ifdef FC_PICTURES       // another model's (mistral5_serve)
#include FC_PICTURES
#else
struct Pictures {
    static constexpr int kRow = 1 << 30;         // engine: ids from here on are picture rows
    std::vector<uint16_t> rows;
    std::vector<int> rope;
    int n_rows = 0, delta = 0;

    bool load(const std::string& path, const Opts& o, std::vector<int>& ids, std::string& err) {
        struct Img { int n, nx, ny; uint32_t h; };
        std::vector<Img> imgs;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "cannot open " + path; return false; }
        std::vector<float> v;
        int32_t h[5];
        while (err.empty() && std::fread(h, 4, 5, f) == 5) {
            if (h[0] != 0x31455653 || h[1] < 1 || h[2] < 1 || h[3] < 1 || (int64_t) h[2] * h[3] != h[1] || h[4] != o.embd) {
                err = "bad embeddings file (expected speedy-vision records of width " + std::to_string(o.embd) + ")";
                break;
            }
            v.resize((size_t) h[1] * (size_t) h[4]);
            if (std::fread(v.data(), 4, v.size(), f) != v.size()) { err = "short embeddings file"; break; }
            uint64_t k = 1469598103934665603ull ^ (uint64_t) h[2];
            const size_t at = rows.size();
            rows.resize(at + v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                uint32_t u;
                std::memcpy(&u, &v[i], 4);
                k = (k ^ u) * 1099511628211ull;
                rows[at + i] = (uint16_t) ((u + 0x7fffu + (u >> 16 & 1u)) >> 16);   // to nearest, ties to even
            }
            imgs.push_back({h[1], h[2], h[3], (uint32_t) (k ^ k >> 32)});
            n_rows += h[1];
        }
        std::fclose(f);
        if (!err.empty()) return false;
        const size_t n = ids.size();
        rope.resize(n * 3);
        size_t k = 0;
        int p = 0;
        for (size_t i = 0; i < n;) {
            if (ids[i] != o.image_pad) { rope[i * 3] = rope[i * 3 + 1] = rope[i * 3 + 2] = p++; ++i; continue; }
            if (k >= imgs.size()) { err = "the prompt has more images than the embeddings file"; return false; }
            const Img& im = imgs[k++];
            for (int j = 0; j < im.n; ++j) {
                const size_t c = i + (size_t) j;
                if (c >= n || ids[c] != o.image_pad) { err = "image " + std::to_string(k) + " has more rows than <|image_pad|> tokens"; return false; }
                ids[c] = kRow | (int) ((im.h + (uint32_t) j) & (uint32_t) (kRow - 1));
                rope[c * 3] = p;
                rope[c * 3 + 1] = p + j / im.nx;
                rope[c * 3 + 2] = p + j % im.nx;
            }
            i += (size_t) im.n;
            p += std::max(im.nx, im.ny);
        }
        if (k != imgs.size()) { err = "the embeddings file has more images than the prompt"; return false; }
        if (n && ids[n - 1] >= kRow) { err = "the prompt cannot end in an image"; return false; }
        delta = p - (int) n;
        return true;
    }
};
#endif
#ifndef FC_INFO
#define FC_INFO ""      // more words of the INFO line
#endif

struct Server {
    void* e = nullptr;
    Opts o;
    Input in;
    int ctx = 0, vocab = 0;
    Clock::time_point last_guard = Clock::now();
    speedy::fastcore::GrammarBook book;          // the tokens' text, from the server's file (SPEEDY_FC_VOCAB_BYTES)

    void open_book() {
        const char* f = std::getenv("SPEEDY_FC_VOCAB_BYTES");
        std::string err;
        if (f && *f && !book.load(f, vocab, o.eos, err)) std::fprintf(stderr, "[fastcore] no grammars: %s: %s\n", f, err.c_str());
    }
    // the request's grammar; one that cannot be used leaves the reply free, and the server checks it afterwards
    void grammar(const Request& r, Masks& m) {
        if (r.grammar.empty()) return;
        std::string err = "the engine has no token file";
        const speedy::grammar::GrammarState* g = book.ready() ? book.get(r.grammar, err) : nullptr;
        if (g) {
            const size_t done = std::min((size_t) r.grammar_done, r.ids.size());
            m.gram.start(book, *g, r.grammar_think), m.gram.go_on(r.ids.data() + r.ids.size() - done, done);
        }
        else std::fprintf(stderr, "[fastcore] grammar off: %s\n", err.c_str());
    }

    void guard() {
        if (ms_since(last_guard) < 1000) return;
        last_guard = Clock::now();
        fc_mem_guard(e);
    }

    void generate(const std::string& line) {
        const auto t0 = Clock::now();
        Request r;
        std::string err;
        if (!speedy::fastcore::parse_request(line, vocab, r, err)) return err_line(err);
        if (r.prefill_only) r.ids.pop_back();   // up to where the first step would start
        const int n = (int) r.ids.size();
        if ((long long) n + r.max_new > ctx) {
            putf("ERR prompt (%d tokens) + max_new (%lld) exceeds the context (%d)\n", n, r.max_new, ctx);
            return;
        }
        Pictures pic;
        if (r.geni && !pic.load(r.pics, o, r.ids, err)) return err_line(err);
        Masks m;
        m.init(vocab);
        if (r.has_tnc && !speedy::core::parse_tool_name_constraint(r.tnc, vocab, m.tnc, err)) return err_line("tool_name_constraint: " + err);
        grammar(r, m);
        // the end of the system prompt: a checkpoint there serves other conversations with the same one
        int sys_end = 0;
        for (int i = 1; i + 1 < n; ++i) if (r.ids[(size_t) i] == o.turn && (o.user < 0 || r.ids[(size_t) i + 1] == o.user)) { sys_end = i; break; }
        // pin=N: the checkpoint there is the one that is kept outside the cache's turnover
        int mark = sys_end;
        if (r.pin > 0) {
            if (!r.keep || r.pin >= n - 1) std::fprintf(stderr, "[fastcore] pin=%lld ignored: %s\n", r.pin, r.keep ? "the prefix must be shorter than the prompt" : "ckpt=0 keeps no checkpoint");
            else mark = (int) r.pin;
        }
        fc_set_keep(e, r.keep ? 1 : 0);
        unsigned long long affinity = 1469598103934665603ull;
        for (int i = 0; i < sys_end; ++i) affinity = (affinity ^ (unsigned) r.ids[(size_t) i]) * 1099511628211ull;

        int slot;
        for (int tries = 0;; ++tries) {
            slot = fc_start_begin(e, r.ids.data(), n, o.k, affinity, mark, pic.n_rows ? pic.rows.data() : nullptr, pic.n_rows,
                                  pic.n_rows ? pic.rope.data() : nullptr, pic.delta);
            if ((slot != -4 && slot != -5) || tries >= 3000 || in.stop) break;   // busy / being read from disk
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (slot < 0) {
            const char* why = slot == -1 ? "no room for this prompt in the KV pool" : slot == -2 ? "invalid prompt" :
                              slot == -3 ? "the prompt is too long for the engine's context" : "the engine is busy";
            return err_line(why);
        }
        const int resume = std::max(0, fc_prefill_pos(e, slot));
        putf("RESUME %d\n", resume);

        float temp = r.temperature, top_p = r.top_p, min_p = r.min_p;
        int top_k = r.top_k;
        if (top_p <= 0.f) temp = 0.f;
        const unsigned long long seed = r.seed ? r.seed : (unsigned long long) std::chrono::system_clock::now().time_since_epoch().count();
        fc_set_sampling(e, temp, top_p, top_k, min_p, seed);
        if (r.window_cut()) std::fprintf(stderr, "[fastcore] penalties count the last %d tokens: the request's window of %d is longer than this engine keeps\n", r.last_n, r.last_n_asked);
        if (r.ruled()) {
            static const bool whole = speedy::kernels::penalty_counts_prompt(std::getenv("SPEEDY_PENALTY_PROMPT"));
            if (!fc_set_rules(e, slot, r.last_n, r.repeat, r.freq, r.present, r.bias.empty() ? nullptr : r.bias.data(), r.rule_from(whole))) {
                fc_release(e, slot);
                return err_line("logit_bias and penalties need the two-stage head, which this start has no memory for");
            }
        }
        fc_set_prio(e, slot, 1);

        const bool lp = r.logprobs >= 0;
        m.begin(e, slot, lp);
        if (lp) fc_logits_capture(e, slot, 1);

        // ---- the prompt
        bool done = false;
        int read = resume;
        while (!done) {
            if (in.stop) break;
            guard();
            done = fc_prefill_more_slot(e, slot, o.chunk) != 0;
            const int pos = read = done ? n : std::max(0, fc_prefill_pos(e, slot));
            const double ms = ms_since(t0);
            putf("PP %d %d %.0f %.1f\n", pos, n, ms, ms > 0 ? 1000.0 * (pos - resume) / ms : 0.0);
        }
        if (!done) {
            putf("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0 0 0 0.0 %d 0\n", n, ms_since(t0), resume, std::max(0, read - resume));
            fc_release(e, slot);
            return;
        }
        speedy::fastcore::DraftCounts dc0, dc1;
        const long long *ds0 = dc0.sum, *ds1 = dc1.sum;
        fc_draft_counts(e, slot, &dc0);
        long long dm0[4] = {0}, dm1[4] = {0};
        fc_drafter_steps(e, dm0);
        const int first = fc_start_finish_slot(e, slot);
        const double prompt_ms = ms_since(t0);
        const auto t1 = Clock::now();
        std::vector<int> out;
        const char* finish = nullptr;
        bool capped = r.think_cap > 0;
        if (r.prefill_only) finish = "length";
        else if (first < 0) {
            char b[512] = "";
            fc_slot_fault(e, slot, b, sizeof b);
            std::fprintf(stderr, "[fastcore] the prompt failed: %s\n", b);
            finish = "nonfinite";
        } else {
            fc_set_limit(e, slot, (int) r.limit(capped) - 1);
            m.first(e, slot);
        }

        std::vector<float> row;
        // takes a step's tokens: prints them, finds the end
        auto take = [&](const int* t, int c) {
            std::string s;
            for (int i = 0; i < c && !finish; ++i) {
                out.push_back(t[i]);
                s += "T " + std::to_string(t[i]) + "\n";
                if (lp) {
                    row.resize((size_t) vocab);
                    s += fc_logits_read(e, slot, i, row.data()) > 0 ? lp_line(row, t[i], r.logprobs, r.allowed) : "LP nan\n";
                }
                if (capped && t[i] == r.think_close) {   // the thinking ended by itself: the full length again
                    capped = false;
                    fc_set_limit(e, slot, (int) (r.max_new - (long long) out.size()));
                }
                if (std::find(o.eos.begin(), o.eos.end(), t[i]) != o.eos.end()) finish = "stop";
                else if ((long long) out.size() >= r.limit(capped)) finish = "length";
            }
            put(s);
        };
        if (!finish) take(&first, 1);

        // ---- the reply
        int buf[64];
        int empty = 0;
        while (!finish) {
            if (in.stop) { finish = "cancel"; break; }
            guard();
            m.next(e, slot, out, r.limit(capped) - (long long) out.size(), o.k);
            const int c = fc_spec_step(e, buf);
            if (c > 0) { empty = 0; take(buf, c); continue; }
            char b[512] = "";
            if (fc_slot_fault(e, slot, b, sizeof b)) {
                std::fprintf(stderr, "[fastcore] the reply failed: %s\n", b);
                finish = "nonfinite";
            } else if (++empty >= 500) {
                std::fprintf(stderr, "[fastcore] no token for 500 steps: the reply ends here\n");
                finish = "length";
            } else {
                fc_resume(e, slot);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        const double decode_ms = ms_since(t1);
        fc_draft_counts(e, slot, &dc1);
        long long ec[11] = {0};   // routed experts outside the fixed ones: found in the VRAM cache, looked up
        fc_expert_cache_stats(e, ec);
        char fixed[512];
        std::snprintf(fixed, sizeof fixed, "DONE %zu %d %.1f %.1f %s %lld %lld %d %lld %lld 0 0 0.0 %d 0", r.prefill_only ? (size_t) 0 : out.size(), n, prompt_ms, r.prefill_only ? 0.0 : decode_ms, finish,
             ds1[2] - ds0[2] + ds1[4] - ds0[4], ds1[1] - ds0[1] + ds1[3] - ds0[3], resume, ec[1] - ec[2], ec[1], n - resume);
        put(fixed + dc1.since(dc0) + "\n");
        std::fprintf(stderr, "[fastcore] prompt %d (reused %d) %.1f ms, reply %zu in %.1f ms (%.1f tok/s), %s, steps %lld, lookup %lld/%lld%s\n",
                     n, resume, prompt_ms, out.size(), decode_ms, decode_ms > 0 ? 1000.0 * (double) out.size() / decode_ms : 0.0, finish,
                     ds1[0] - ds0[0], ds1[4] - ds0[4], ds1[3] - ds0[3], m.note().c_str());
        fc_drafter_steps(e, dm1);
        std::fprintf(stderr, "[fastcore] drafters: MTP steps %lld tokens %lld, block steps %lld tokens %lld, drafts %lld accepted %lld\n",
                     dm1[0] - dm0[0], dm1[1] - dm0[1], dm1[2] - dm0[2], dm1[3] - dm0[3], ds1[1] - ds0[1], ds1[2] - ds0[2]);
        fc_release(e, slot);
        if (std::strcmp(finish, "nonfinite") != 0 && !out.empty()) fc_lookup_corpus(e, out.data(), (int) out.size());
    }

    // SAVE / RESTORE <path>: the conversation used last, in a file
    void session(const std::string& l) {
        const bool save = l[0] == 'S';
        const std::string path = l.substr(save ? 5 : 8);
        const auto t0 = Clock::now();
        char why[512] = "missing path";
        long long bytes = 0;
        int n = 0;
        if (!path.empty()) {
            putf("SWAIT %s 600\n", save ? "write" : "read");
            n = save ? fc_session_save(e, path.c_str(), &bytes, why, sizeof why) : fc_session_restore(e, path.c_str(), &bytes, why, sizeof why);
        }
        if (n > 0) return putf("%s %d %lld %.1f\n", save ? "SAVED" : "RESTORED", n, bytes, ms_since(t0));
        for (char* c = why; *c; ++c) if (*c == '\n' || *c == '\r') *c = ' ';
        std::fprintf(stderr, "[fastcore] session %s %s: %s\n", save ? "save" : "restore", path.c_str(), why);
        putf("SERR %s 0 %s\n", n == -1 ? "io" : n == -2 ? "memory" : "invalid", why);
    }
    // VRAM [mib]: keep that much of every card free (no number: what the start kept)
    void vram(const std::string& l) {
        char* end = nullptr;
        const bool bare = l.find_first_not_of(' ', 4) == std::string::npos;
        const long long mib = bare ? 0 : std::strtoll(l.c_str() + 4, &end, 10);
        if (!bare && (end == l.c_str() + 4 || *end || mib < 0 || mib > 1 << 20)) return err_line("expected: VRAM [reserve_mib]");
        long long v[3] = {0};
        fc_vram_hold(e, mib << 20, v);
        putf("VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld vram_free_mib=%lld\n", mib, v[1], v[2], v[0] >> 20);
    }

    int run() {
        std::thread([this] { in.run(); }).detach();
        putf("INFO engine=fastcore logit_bias=1 tool_name_constraint=2 think_cap=1 grammar=%d%s" FC_INFO "\n", book.ready() ? 1 : 0, fc_chats_on_disk_only(e) ? " chats_on_disk_only=1" : "");
        putf("READY %d stop\n", ctx);
        bool archived = false, filed = true, later = false;   // later: host memory is short, the copy is asked for again once a second
        Clock::time_point idle = Clock::now();
        std::string l;
        for (;;) {
            const int got = in.next(l, archived || later ? 1000 : 0);
            if (in.quit || got < 0) break;
            if (got == 0) {   // idle: the last conversation's copy in host RAM, a piece at a time
                guard();
                if ((archived || later) && !filed && ms_since(idle) >= o.file_after_s * 1000.0) { fc_persist(e); filed = true; }   // then its file
                if (!archived) { const int r = fc_archive_more(e, (long long) o.archive_mb << 20); archived = r == 1; later = r == 2; }
                continue;
            }
            if (l.rfind("GEN ", 0) == 0 || (o.vision && l.rfind("GENI ", 0) == 0)) { generate(l); archived = filed = later = false; idle = Clock::now(); }
            else if (l.rfind("GENI ", 0) == 0) err_line("this engine was started without --vision");
            else if (l.rfind("SAVE ", 0) == 0 || l.rfind("RESTORE ", 0) == 0) session(l);
            else if (l.rfind("VRAM", 0) == 0) vram(l);
            else if (!l.empty()) err_line("expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>");
        }
        if (!filed) fc_persist(e);
        if (!fc_disk_flush(e, 15.0)) std::fprintf(stderr, "[fastcore] the disk cache was not finished in 15 s: the newest conversations may be missing after a restart\n");
        return 0;
    }
};

#include "serve_batch.hpp"

static int visible_cards() {
    const char* v = std::getenv("CUDA_VISIBLE_DEVICES");
    if (!v || !*v) return 1;
    return 1 + (int) std::count(v, v + std::strlen(v), ',');
}

int serve_main(int argc, char** argv) {
    // the protocol keeps the real stdout; a restart by the engine (execve) finds it again through the variable
    if (const char* f = std::getenv("SPEEDY_FC_PROTO_FD")) g_out = std::atoi(f);
    else {
        g_out = fc_os::protocol_open();
        fc_os::env_put("SPEEDY_FC_PROTO_FD", std::to_string(g_out));
    }
    BatchServer s;
    Opts& o = s.o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") continue;
        if (a == "--vision") { o.vision = true; continue; }
        if (i + 1 >= argc) { std::fprintf(stderr, "the fast core: %s needs a value\n", a.c_str()); return 2; }
        const char* v = argv[++i];
        if (a == "--model") o.model = v;
        else if (a == "--devices") o.devices = v;
        else if (a == "--split") o.split = v;
        else if (a == "--max-context") o.max_context = std::atoi(v);
        else if (a == "--drafter") fc_os::env_put("SPEEDY_FC_DFLASH_MODEL", v);
        else if (a == "--spec") o.k = std::atoi(v);
        else if (a == "--prefill") o.chunk = std::max(512, std::atoi(v));
        else if (a == "--busy-prefill") o.busy_chunk = std::max(512, std::atoi(v));
        else if (a == "--conversation-disk") fc_os::env_put("SPEEDY_FC_DISK_CACHE", v);
        else if (a == "--conversation-disk-gb") fc_os::env_put("SPEEDY_FC_DISK_CACHE_GB", v);          // its size at most (32)
        else if (a == "--conversation-disk-free-gb") fc_os::env_put("SPEEDY_FC_DISK_RESERVE_GB", v);   // what stays free on that disk
        else if (a == "--chat-context") o.chat_context = std::max(0, std::atoi(v));
        else if (a == "--batch") o.batch = std::max(0, std::min(32, std::atoi(v)));
        else if (a == "--warmup") std::fprintf(stderr, "the fast core: --warmup has no effect, there is nothing to warm\n");  // (kept for older command lines)
        else if (a == "--eos") { o.eos.clear(); if (!parse_ints(v, o.eos)) return 2; }
        else if (a == "--turn-user") { std::vector<int> t; if (!parse_ints(v, t) || t.size() != 2) return 2; o.turn = t[0]; o.user = t[1]; }
        else { std::fprintf(stderr, "the fast core: unknown option %s\n", a.c_str()); return 2; }
    }
    if (o.model.empty()) { std::fprintf(stderr, "the fast core: --model DIR is needed\n"); return 2; }
    if (o.devices.empty()) for (int i = 0, n = visible_cards(); i < n; ++i) o.devices += (i ? "," : "") + std::to_string(i);
    if (!std::getenv("SPEEDY_FC_MAX_SEQS")) fc_os::env_put("SPEEDY_FC_MAX_SEQS", std::to_string(std::max(1, o.batch)));
    s.e = fc_create(o.model.c_str(), o.devices.c_str(), o.max_context, o.split.c_str());
    if (!s.e) { fc_log_drain(); return 3; }
    s.vocab = fc_vocab(s.e);
    s.open_book();
    s.ctx = fc_max_context(s.e);
    const long long pool = fc_pool_tokens(s.e);
    if (pool > 0 && pool < s.ctx) s.ctx = (int) pool;
    if (o.chat_context > 0 && o.chat_context < s.ctx) s.ctx = o.chat_context;
    s.ctx -= 16;   // room for the drafts of the last steps
    fc_set_concurrent(s.e, 1);
    fc_set_lookahead(s.e, 1);
    std::fprintf(stderr, "[fastcore] ready: context %d, %d slot(s)\n", s.ctx, fc_num_slots(s.e));
    s.in.batch = o.batch > 0;
    if (o.batch > 0) s.run();
    else s.Server::run();
    fc_log_drain();
    fc_os::leave(0);   // the driver frees the cards and the pinned memory
}
