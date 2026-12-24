// the fast core with several replies at once (--batch N), included by serve_loop_tmp.cpp. On top of its protocol:
// BGEN / BGENI <slot> / BSTOP <slot> / BYIELD <slot> in; BADM, BT, BDONE, YIELDED out (docs/BATCHING.md).
#pragma once
#include <memory>

struct Reply {
    Request r;
    Pictures pic;
    Masks m;
    int label = -1;                  // the server's batch slot; -1: a plain GEN
    int n = 0, mark = 0, resume = 0;
    unsigned long long affinity = 0;
    int slot = -1;                   // the engine's
    bool cancel = false, going = false, lp = false, capped = false;
    int yield_to = -1;               // >= 0: give way, the part read waits under this label
    Clock::time_point t0, t1, quiet;
    double prompt_ms = 0;
    speedy::fastcore::DraftCounts ds0;
    std::vector<int> out;
    const char* finish = nullptr;

    long long limit() const { return r.limit(capped); }
};
using ReplyP = std::unique_ptr<Reply>;

// --batch N: up to N replies at once, one prompt read at a time
struct BatchServer : Server {
    ReplyP adm;                      // the request whose prompt is being read (or waits for room)
    std::vector<ReplyP> act;         // the replies being written
    std::deque<std::string> later;   // request lines that came while another prompt was being read
    Clock::time_point decode_until{}, next_try{};
    bool archived = false, filed = true, ahead = true;
    Clock::time_point idle_at = Clock::now();
    std::vector<float> row;

    void lookahead(bool on) {
        if (on != ahead) fc_set_lookahead(e, on ? 1 : 0);
        ahead = on;
    }

    // ---- a GEN / GENI / BGEN / BGENI line
    void open(const std::string& line) {
        auto p = std::make_unique<Reply>();
        Reply& q = *p;
        q.t0 = Clock::now();
        std::string text = line, err;
        if (line[0] == 'B') {
            const bool img = line.rfind("BGENI ", 0) == 0;
            char* end = nullptr;
            const long b = std::strtol(line.c_str() + (img ? 6 : 5), &end, 10);
            bool used = b < 0 || b >= o.batch;
            for (auto& a : act) used = used || a->label == (int) b;
            if (used) return err_line("BGEN: no such free slot");
            q.label = (int) b;
            text = std::string(img ? "GENI" : "GEN") + end;
        }
        if (!speedy::fastcore::parse_request(text, vocab, q.r, err)) return err_line(err);
        if (q.r.prefill_only) return err_line("prefill=1 is not supported with --batch");
        const int n = q.n = (int) q.r.ids.size();
        if ((long long) n + q.r.max_new > ctx) {
            putf("ERR prompt (%d tokens) + max_new (%lld) exceeds the context (%d)\n", n, q.r.max_new, ctx);
            return;
        }
        if (q.r.geni && !q.pic.load(q.r.pics, o, q.r.ids, err)) return err_line(err);
        q.m.init(vocab);
        if (q.r.has_tnc && !speedy::core::parse_tool_name_constraint(q.r.tnc, vocab, q.m.tnc, err)) return err_line("tool_name_constraint: " + err);
        grammar(q.r, q.m);
        q.capped = q.r.think_cap > 0;
        // the checkpoint other conversations share: pin=N, else the end of the system prompt
        int sys_end = 0;
        for (int i = 1; i + 1 < n; ++i)
            if (q.r.ids[(size_t) i] == o.turn && (o.user < 0 || q.r.ids[(size_t) i + 1] == o.user)) { sys_end = i; break; }
        q.mark = q.r.pin > 0 && q.r.keep && q.r.pin < n - 1 ? (int) q.r.pin : sys_end;
        q.affinity = 1469598103934665603ull;
        for (int i = 0; i < sys_end; ++i) q.affinity = (q.affinity ^ (unsigned) q.r.ids[(size_t) i]) * 1099511628211ull;
        adm = std::move(p);
        next_try = {};
        start();
    }

    // an engine slot for adm; with none free it waits for a running reply to end
    void start() {
        Reply& q = *adm;
        if (Clock::now() < next_try) return;
        const Pictures& pic = q.pic;
        lookahead(false);
        fc_set_keep(e, q.r.keep ? 1 : 0);
        const int slot = fc_start_begin(e, q.r.ids.data(), q.n, o.k, q.affinity, q.mark, pic.n_rows ? pic.rows.data() : nullptr, pic.n_rows,
                                        pic.n_rows ? pic.rope.data() : nullptr, pic.delta);
        if (slot < 0) {
            if ((slot == -4 || slot == -5 || slot == -1) && (!act.empty() || (slot != -1 && ms_since(q.t0) < 60000))) {
                lookahead(true);
                next_try = Clock::now() + std::chrono::milliseconds(20);
                return;
            }
            const char* why = slot == -1 ? "no room for this prompt in the KV pool" : slot == -2 ? "invalid prompt" :
                              slot == -3 ? "the prompt is too long for the engine's context" : "the engine is busy";
            err_line(why);
            adm.reset();
            return;
        }
        q.slot = slot;
        q.resume = std::max(0, fc_prefill_pos(e, slot));
        putf("RESUME %d\n", q.resume);
        const Request& r = q.r;
        float temp = r.temperature, top_p = r.top_p, min_p = r.min_p;
        int top_k = r.top_k;
        if (top_p <= 0.f) temp = 0.f;
        const unsigned long long seed = r.seed ? r.seed : (unsigned long long) std::chrono::system_clock::now().time_since_epoch().count();
        fc_set_sampling(e, temp, top_p, top_k, min_p, seed);
        if (r.ruled()) {
            static const bool whole = speedy::kernels::penalty_counts_prompt(std::getenv("SPEEDY_PENALTY_PROMPT"));
            if (!fc_set_rules(e, slot, r.last_n, r.repeat, r.freq, r.present, r.bias.empty() ? nullptr : r.bias.data(), r.rule_from(whole))) {
                fc_release(e, slot);
                err_line("logit_bias and penalties need the two-stage head, which this start has no memory for");
                adm.reset();
                return;
            }
        }
        fc_set_prio(e, slot, 1);
        q.lp = r.logprobs >= 0;
        q.m.begin(e, slot, q.lp);
        if (q.lp) fc_logits_capture(e, slot, 1);
    }

    // named: the counts behind the fixed fields; none on the line that ends an admission (its reply goes on, BDONE has them)
    void done_line(const Reply& q, double decode_ms, const char* finish, const speedy::fastcore::DraftCounts& ds1, bool named) {
        const long long *b = ds1.sum, *a = q.ds0.sum;
        char s[512];
        std::snprintf(s, sizeof s, "DONE %zu %d %.1f %.1f %s %lld %lld %d 0 0 0 0 0.0 %d 0", q.out.size(), q.n, q.prompt_ms, decode_ms, finish,
                      b[2] - a[2] + b[4] - a[4], b[1] - a[1] + b[3] - a[3], q.resume, q.n - q.resume);
        put(s + (named ? ds1.since(q.ds0) : std::string()) + "\n");
    }

    // the read ends without a reply: a STOP, or it gives way to a shorter prompt (what was read stays cached)
    void drop_read() {
        Reply& q = *adm;
        int pos = 0;
        if (q.slot >= 0) {
            pos = std::max(0, fc_prefill_pos(e, q.slot));
            fc_release(e, q.slot);
        }
        if (q.yield_to >= 0 && !q.cancel) putf("YIELDED %d %d\n", q.yield_to, pos);
        putf("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0 0 0 0.0 0 0\n", q.n, ms_since(q.t0), q.resume);
        if (q.label >= 0) putf("BADM %d 0\n", q.label);
        adm.reset();
    }

    void read_more() {
        Reply& q = *adm;
        const auto tc = Clock::now();
        lookahead(act.empty() || (fc_prefill_piped(e, q.slot) != 0));
        const bool done = fc_prefill_more_slot(e, q.slot, act.empty() ? o.chunk : o.busy_chunk) != 0;
        const int pos = done ? q.n : std::max(0, fc_prefill_pos(e, q.slot));
        const double ms = ms_since(q.t0);
        putf("PP %d %d %.0f %.1f\n", pos, q.n, ms, ms > 0 ? 1000.0 * (pos - q.resume) / ms : 0.0);
        if (!act.empty() && o.share > 0 && o.share < 1)
            decode_until = Clock::now() + std::chrono::microseconds((long long) (ms_since(tc) * 1000.0 * o.share / (1.0 - o.share)));
        if (done) first_token();
    }

    void first_token() {
        ReplyP p = std::move(adm);
        Reply& q = *p;
        fc_draft_counts(e, q.slot, &q.ds0);
        const int first = fc_start_finish_slot(e, q.slot);
        q.prompt_ms = ms_since(q.t0);
        q.t1 = q.quiet = Clock::now();
        if (first < 0) {
            char b[512] = "";
            fc_slot_fault(e, q.slot, b, sizeof b);
            std::fprintf(stderr, "[fastcore] the prompt failed: %s\n", b);
            q.finish = "nonfinite";
        } else {
            fc_set_limit(e, q.slot, (int) q.limit() - 1);
            q.m.first(e, q.slot);
            take(q, &first, 1);
        }
        if (q.label >= 0) {          // the admission ends here: its DONE, then whether it goes on in the batch slot
            done_line(q, 0.0, q.finish ? q.finish : "length", q.ds0, false);
            q.going = !q.finish;         // (BDONE follows only then)
            putf("BADM %d %d\n", q.label, q.going ? 1 : 0);
        }
        act.push_back(std::move(p));
    }

    // a step's tokens: prints them, finds the end
    void take(Reply& q, const int* t, int c) {
        std::string s;
        const std::string head = q.label >= 0 && !q.out.empty() ? "BT " + std::to_string(q.label) + " " : "T ";
        for (int i = 0; i < c && !q.finish; ++i) {
            q.out.push_back(t[i]);
            s += head + std::to_string(t[i]) + "\n";
            if (q.lp) {
                row.resize((size_t) vocab);
                s += fc_logits_read(e, q.slot, i, row.data()) > 0 ? lp_line(row, t[i], q.r.logprobs, q.r.allowed) : "LP nan\n";
            }
            if (q.capped && t[i] == q.r.think_close) {      // the thinking ended by itself: the full length again
                q.capped = false;
                fc_set_limit(e, q.slot, (int) std::max(0ll, q.r.max_new - (long long) (q.out.size() + (size_t) (c - 1 - i))));
            }
            if (std::find(o.eos.begin(), o.eos.end(), t[i]) != o.eos.end()) q.finish = "stop";
            else if ((long long) q.out.size() >= q.limit()) q.finish = "length";
        }
        put(s);
    }

    void ended(Reply& q) {
        const double ms = ms_since(q.t1);
        speedy::fastcore::DraftCounts ds1;
        fc_draft_counts(e, q.slot, &ds1);
        if (q.label < 0) done_line(q, ms, q.finish, ds1, true);
        else if (q.going) {
            char s[128];
            std::snprintf(s, sizeof s, "BDONE %d %zu %s %.1f", q.label, q.out.size(), q.finish, ms);
            put(s + ds1.since(q.ds0) + "\n");
        }
        std::fprintf(stderr, "[fastcore] %s%d prompt %d (reused %d) %.1f ms, reply %zu in %.1f ms (%.1f tok/s), %s, steps %lld, running %zu%s\n",
                     q.label >= 0 ? "slot " : "solo ", q.label, q.n, q.resume, q.prompt_ms, q.out.size(), ms,
                     ms > 0 ? 1000.0 * (double) q.out.size() / ms : 0.0, q.finish, ds1.sum[0] - q.ds0.sum[0], act.size(), q.m.note().c_str());
        fc_release(e, q.slot);
        if (act.size() == 1 && !adm && !q.out.empty() && std::strcmp(q.finish, "nonfinite") != 0) fc_lookup_corpus(e, q.out.data(), (int) q.out.size());
        next_try = {};
        archived = filed = false;
        idle_at = Clock::now();
    }
    void sweep() {
        for (size_t i = 0; i < act.size();) {
            if (act[i]->cancel && !act[i]->finish) act[i]->finish = "cancel";
            if (!act[i]->finish) { ++i; continue; }
            ended(*act[i]);
            act.erase(act.begin() + (std::ptrdiff_t) i);
        }
    }

    // one step of every running reply
    void step() {
        std::vector<Reply*> run;
        int got = 0;
        int buf[32 * 64], cnt[32], slots[32];
        for (auto& a : act) {
            a->m.next(e, a->slot, a->out, a->limit() - (long long) a->out.size(), o.k);
            if (!a->lp) { run.push_back(a.get()); continue; }
            fc_resume(e, a->slot);      // a reply with logprobs steps alone
            got += stepped(*a, buf, fc_spec_step(e, buf));
        }
        if (run.size() == 1) {
            fc_resume(e, run[0]->slot);
            got += stepped(*run[0], buf, fc_spec_step(e, buf));
        } else if (!run.empty()) {
            const int n = (int) std::min<size_t>(run.size(), 32);
            for (int i = 0; i < n; ++i) { slots[i] = run[(size_t) i]->slot; cnt[i] = 0; }
            fc_step_batch(e, slots, n, buf, cnt);
            for (int i = 0; i < n; ++i) got += stepped(*run[(size_t) i], buf + (size_t) i * 64, cnt[i]);
        }
        if (!got) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    int stepped(Reply& q, const int* t, int c) {
        if (c > 0) {
            q.quiet = Clock::now();
            take(q, t, c);
            return c;
        }
        char b[512] = "";
        if (fc_slot_fault(e, q.slot, b, sizeof b)) {
            std::fprintf(stderr, "[fastcore] the reply failed: %s\n", b);
            q.finish = "nonfinite";
        } else if (ms_since(q.quiet) > 5000 && act.size() == 1 && !adm) {     // (paused for room: it waits for the others)
            std::fprintf(stderr, "[fastcore] no token for 5 s: the reply ends here\n");
            q.finish = "length";
        }
        return 0;
    }

    void line(const std::string& l) {
        auto num = [&](size_t at) { return std::atoi(l.c_str() + std::min(at, l.size())); };
        if (l == "STOP") {          // the prompt being read, else the plain request
            if (adm) adm->cancel = true;
            else for (auto& a : act) if (a->label < 0) a->cancel = true;
        } else if (l.rfind("BSTOP ", 0) == 0) {
            const int b = num(6);
            if (adm && adm->label == b) adm->cancel = true;
            for (auto& a : act) if (a->label == b) a->cancel = true;
        } else if (l.rfind("BYIELD", 0) == 0) {
            if (adm) adm->yield_to = num(7);
        } else if (l.rfind("GEN ", 0) == 0 || (o.batch > 0 && l.rfind("BGEN ", 0) == 0) ||
                   (o.vision && (l.rfind("GENI ", 0) == 0 || (o.batch > 0 && l.rfind("BGENI ", 0) == 0)))) {
            later.push_back(l);
        } else if (l.rfind("SAVE ", 0) == 0 || l.rfind("RESTORE ", 0) == 0 || l.rfind("VRAM", 0) == 0) {
            if (adm || !act.empty() || !later.empty()) return l[0] == 'V' ? err_line("busy: replies are running") : putf("SERR memory 0 replies are running: try again when they have ended\n");
            if (l[0] == 'V') vram(l);
            else session(l);
        } else if (!l.empty()) {
            err_line(l.find("GENI ") <= 1 ? "this engine was started without --vision" : "unsupported command");
        }
    }

    int run() {
        std::thread([this] { in.run(); }).detach();
        putf("INFO engine=fastcore logit_bias=1 tool_name_constraint=2 think_cap=1 slot_rules=1 grammar=%d batch_slots=%d%s" FC_INFO "\n", book.ready() ? 1 : 0, o.batch, fc_chats_on_disk_only(e) ? " chats_on_disk_only=1" : "");
        putf("READY %d stop\n", ctx);
        std::string l;
        while (!in.quit) {
            const bool idle = !adm && act.empty() && later.empty();
            int got;
            while ((got = in.next(l, idle && archived ? 1000 : 0)) == 1) {
                line(l);
                if (idle) break;
            }
            if (in.quit || got < 0) break;
            guard();
            if (!adm && !later.empty() && (act.empty() || later.front()[0] == 'B')) {
                l = std::move(later.front());
                later.pop_front();
                open(l);
            }
            if (adm && (adm->cancel || adm->yield_to >= 0)) drop_read();
            sweep();
            if (adm && adm->slot < 0) start();
            if (adm && adm->slot >= 0 && (act.empty() || Clock::now() >= decode_until)) read_more();
            else if (!adm) lookahead(true);
            sweep();
            if (!act.empty()) step();
            sweep();
            if (adm && adm->slot < 0 && act.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            // idle: the last conversations' copies in host RAM, a piece at a time
            if (!adm && act.empty() && later.empty()) {
                if (archived && !filed && ms_since(idle_at) >= o.file_after_s * 1000.0) { fc_persist(e); filed = true; }
                if (!archived) archived = fc_archive_more(e, (long long) o.archive_mb << 20) != 0;
            }
        }
        if (!filed) fc_persist(e);
        if (!fc_disk_flush(e, 15.0)) std::fprintf(stderr, "[fastcore] the disk cache was not finished in 15 s: the newest conversations may be missing after a restart\n");
        return 0;
    }
};
