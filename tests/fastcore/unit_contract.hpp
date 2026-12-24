// What the server may count on, whichever unit answers: start, prompt, steps, stop, a chat's next turn, a full pool, saved and restored chats, a fault in one reply, tokens under masks. Through the
// functions of session_tmp.h only, over the unit's engine without cards, and the same text for every unit: muse_contract_test.cpp and mistral5_contract_test.cpp say how a unit is opened and what
// a chat looks like there. A new unit adds such a file.
//   struct Chats {
//       static constexpr int CHAT, SEATS;                    // tokens a chat may have; replies at once
//       static void* open(int chats, bool files);            // SEATS seats on a pool for so many chats of CHAT tokens; files: a later engine reads what this one saves
//       static std::vector<int> prompt(int i);               // the i-th chat's; no two begin alike
//       static void more(std::vector<int>& text);            // the user's next turn behind a prompt and its reply
//   };
#pragma once
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "speedy/fastcore/session_tmp.h"
#include "unit_fake.h"

static int bad = 0, seen = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) std::printf("FAILED %s\n", what); }

template <class Chats> struct Contract {
    using Text = std::vector<int>;
    static constexpr int S = Chats::SEATS;
    void* e = nullptr;

    struct One { int slot = -1, resume = 0, first = -1; };
    One begin(const Text& p, bool keep = true) {       // as the server does: begin, position, sampling, pieces, the first token
        One o;
        fc_set_keep(e, keep);
        o.slot = fc_start_begin(e, p.data(), (int) p.size(), 2, 1, 0, nullptr, 0, nullptr, 0);
        chk(o.slot >= 0 && o.slot < fc_num_slots(e), "a prompt has a seat");
        if (o.slot < 0) return o;
        o.resume = fc_prefill_pos(e, o.slot);
        chk(o.resume >= 0 && o.resume < (int) p.size(), "it goes on before its end");
        fc_set_sampling(e, 0.f, 1.f, 0, 0.f, 1), fc_set_prio(e, o.slot, 1);
        int n = 0;
        for (int was = o.resume; !fc_prefill_more_slot(e, o.slot, 512) && n < 10000; n++) { const int at = fc_prefill_pos(e, o.slot); chk(at > was, "every piece goes on"), was = at; }
        o.first = fc_start_finish_slot(e, o.slot);
        return o;
    }
    bool faulted(int slot, std::string* why = nullptr) { char b[256] = ""; const bool f = fc_slot_fault(e, slot, b, sizeof b) != 0; if (f) chk(*b, "a fault says why"); if (why) *why = b; return f; }
    // replies until each has n tokens. alone: every one in a step of its own. Returns how often one got nothing
    int write(const std::vector<int>& slot, std::vector<Text>& t, size_t n, bool alone) {
        std::vector<char> over(slot.size(), 0);
        int waits = 0, idle = 0;
        for (size_t left = slot.size(); left && idle < 4;) {
            std::vector<int> run, who, out((size_t) std::max(S, 1) * 64), cnt((size_t) S, 0);
            bool any = false;
            auto took = [&](size_t i, const int* x, int c) {
                chk(c >= 0 && c <= 64, "0 to 64 tokens a step");
                t[i].insert(t[i].end(), x, x + c), any |= c > 0;
                if (!c) { if (faulted(slot[i])) over[i] = 1, left--, chk(false, "no fault here"); else waits++; }
                else if (t[i].size() >= n) over[i] = 1, left--, fc_release(e, slot[i]);
            };
            for (size_t i = 0; i < slot.size(); i++) if (!over[i]) {
                if (alone) { fc_resume(e, slot[i]); const int c = fc_spec_step(e, out.data()); took(i, out.data(), c); }
                else run.push_back(slot[i]), who.push_back((int) i);
            }
            if (!run.empty()) {
                fc_step_batch(e, run.data(), (int) run.size(), out.data(), cnt.data());
                for (size_t j = 0; j < who.size(); j++) took((size_t) who[j], out.data() + j * 64, cnt[j]);
            }
            idle = any ? 0 : idle + 1;
        }
        chk(std::count(over.begin(), over.end(), 1) == (long) over.size(), "every reply ends");
        for (Text& x : t) x.resize(std::min(x.size(), n));
        return waits;
    }
    Text reply(const Text& p, size_t n, int* resume = nullptr, bool keep = true) {     // of a chat alone
        const One o = begin(p, keep);
        chk(o.first >= 0 && o.first < fc_vocab(e), "a first token");
        std::vector<Text> t{{o.first}};
        if (resume) *resume = o.resume;
        if (o.slot >= 0) write({o.slot}, t, n, true);
        return t[0];
    }
    bool open(int chats, bool files) { e = Chats::open(chats, files); chk(e, "the engine starts"); return e != nullptr; }

    void run() {
        const size_t N = 60, LONG = (size_t) Chats::CHAT * 3 / 4;
        fake.no_start = true;
        chk(!Chats::open(S, false), "an engine that cannot start is no engine, and the process lives");
        fake.no_start = false, fake.cards_busy = true;
        chk(!Chats::open(S, false), "nor does one start on cards that another engine has");
        fake.cards_busy = false;
        std::vector<Text> alone, whole;
        if (!open(S, false)) return;
        // ---- start
        chk(fc_num_slots(e) == S && fc_vocab(e) > 0 && fc_max_context(e) == Chats::CHAT && fc_pool_tokens(e) >= Chats::CHAT, "seats, vocabulary, context and pool");
        { char why[256] = ""; long long b = 0; const auto f = file("none"); chk(fc_session_save(e, f.c_str(), &b, why, sizeof why) <= 0 && *why, "nothing to save yet, and a reason"); }
        chk(fc_start_begin(e, Text((size_t) Chats::CHAT + 1, 1000).data(), Chats::CHAT + 1, 2, 1, 0, nullptr, 0, nullptr, 0) < 0, "a prompt longer than a chat is refused");
        // ---- prompt and steps, one alone, a stop in the prompt and one in the reply
        for (int i = 0; i < S; i++) alone.push_back(reply(Chats::prompt(i), N));
        for (int i = 1; i < S; i++) chk(Chats::prompt(i) != Chats::prompt(0), "chats differ");
        {
            const Text p = Chats::prompt(S);
            const int k = fc_start_begin(e, p.data(), (int) p.size(), 2, 1, 0, nullptr, 0, nullptr, 0);
            chk(k >= 0 && !fc_prefill_more_slot(e, k, 256), "a piece is not the whole prompt");
            fc_release(e, k), fc_release(e, k);
            chk(fc_prefill_pos(e, k) <= (int) p.size(), "stopped in the prompt");
            const One o = begin(p);
            fc_release(e, o.slot);             // after the first token
            chk(reply(p, N).size() == N, "a stopped chat can be asked again");
        }
        // ---- the next turn goes on from what is kept
        {
            Text p = Chats::prompt(0);
            const int before = (int) p.size();
            p.insert(p.end(), alone[0].begin(), alone[0].end()), Chats::more(p);
            int from = 0;
            const Text a = reply(p, N, &from);
            chk(from >= before / 2 && from > 0, "the next turn reads only what is new");
            open(S, false);
            chk(reply(p, N, &from, false) == a && from == 0, "and says what it says without the first turn");
            chk(reply(p, N, &from) == a && from == 0, "a chat that is not to be kept left nothing");
        }
        // ---- several at once, in one step and each in its own; one more than there are seats
        for (const bool one : {false, true}) {
            std::vector<int> slot;
            std::vector<Text> t;
            for (int i = 0; i < S; i++) { const One o = begin(Chats::prompt(i)); slot.push_back(o.slot), t.push_back({o.first}); }
            for (int i = 0; i < S; i++) for (int j = 0; j < i; j++) chk(slot[(size_t) i] != slot[(size_t) j], "a seat of its own");
            const Text p = Chats::prompt(S);
            const int k = fc_start_begin(e, p.data(), (int) p.size(), 2, 1, 0, nullptr, 0, nullptr, 0);
            chk(k < 0 && k >= -5 && k != -2 && k != -3, "no seat is free: to be asked again");
            write(slot, t, N, one);
            chk(t == alone, "beside others a reply is the one of a chat alone");
        }
        // ---- a fault in one reply, in the prompt and in a step
        {
            const Text p = Chats::prompt(S + 1);
            const One a = begin(Chats::prompt(0));
            const int k = fc_start_begin(e, p.data(), (int) p.size(), 2, 1, 0, nullptr, 0, nullptr, 0);
            fake.prompt_breaks = true;
            chk(k >= 0 && fc_prefill_more_slot(e, k, 512) == 1 && fc_start_finish_slot(e, k) < 0 && faulted(k), "a prompt that breaks ends with a fault");
            fc_release(e, k);
            std::vector<Text> t{{a.first}};
            write({a.slot}, t, N, true);
            chk(t[0] == alone[0], "the reply beside it goes on");
            chk(reply(p, N).size() == N, "the same prompt again");
        }
        for (const bool one : {false, true}) {
            std::vector<int> slot, rest;
            std::vector<Text> t;
            for (int i = 0; i < S; i++) { const One o = begin(Chats::prompt(i)); slot.push_back(o.slot), t.push_back({o.first}); }
            fake.bad_seat = slot[1];
            bool ended = false;
            for (int k = 0; k < 3 && !ended; k++) {
                std::vector<int> out((size_t) S * 64), cnt((size_t) S, 0);
                if (one) for (int i = 0; i < S; i++) fc_resume(e, slot[(size_t) i]), cnt[(size_t) i] = fc_spec_step(e, out.data() + i * 64);
                else fc_step_batch(e, slot.data(), S, out.data(), cnt.data());
                for (int i = 0; i < S; i++) t[(size_t) i].insert(t[(size_t) i].end(), out.begin() + i * 64, out.begin() + i * 64 + cnt[(size_t) i]);
                for (int i = 0; i < S; i++) if (!cnt[(size_t) i]) { const bool f = faulted(slot[(size_t) i]); chk(f == (i == 1), "only the one that broke has a fault"), ended |= f; }
            }
            chk(ended, "the broken reply says so");
            fc_release(e, slot[1]);
            std::vector<Text> others;
            for (int i = 0; i < S; i++) if (i != 1) rest.push_back(slot[(size_t) i]), others.push_back(t[(size_t) i]);
            write(rest, others, N, one);
            for (int i = 0, j = 0; i < S; i++) if (i != 1) chk(others[(size_t) j++] == alone[(size_t) i], "the others go on as if nothing was");
            chk(reply(Chats::prompt(1), N) == alone[1], "its chat can be asked again");
        }
        // ---- masks: all allowed changes nothing, one allowed is the one
        {
            const One o = begin(Chats::prompt(0));
            const size_t w = (size_t) (fc_vocab(e) + 31) / 32;
            unsigned* m = fc_mask_buffer(e, o.slot);
            int* io = fc_spec_io(e, o.slot);
            chk(m && io, "room for masks and drafts");
            std::fill(m, m + w, ~0u), io[16] = 0;
            fc_constrain(e, o.slot, 1), fc_resume(e, o.slot);
            int out[64];
            chk(fc_spec_step(e, out) == 1 && out[0] == alone[0][1], "a mask that allows all changes nothing");
            std::fill(m, m + w, 0u), m[4321 / 32] |= 1u << (4321 % 32), io[16] = 0;
            chk(fc_spec_step(e, out) == 1 && out[0] == 4321, "the only token that is allowed comes");
            fc_release(e, o.slot);
            chk(reply(Chats::prompt(0), N) == alone[0], "the next reply is free again");
        }
        // ---- a full pool: some wait (parked by the unit itself), all end with their own text
        if (!open(S, false)) return;
        for (int i = 0; i < S; i++) whole.push_back(reply(Chats::prompt(i), LONG));
        for (const bool one : {false, true}) {
            if (!open(S / 2, false)) return;
            std::vector<int> slot;
            std::vector<Text> t;
            for (int i = 0; i < S; i++) { const One o = begin(Chats::prompt(i)); slot.push_back(o.slot), t.push_back({o.first}); }
            chk(write(slot, t, LONG, one) > 0, "somebody had to wait");
            chk(t == whole, "who waited says the same");
        }
        // ---- the server's own park, where a unit has it: a handle that comes back; else refused
        {
            const One o = begin(Chats::prompt(0));
            const int h = fc_park(e, o.slot);
            int extra = -1;
            chk(fc_unpark(e, 12345, 2, &extra) == -2, "no such parked reply");
            std::vector<Text> t{{o.first}};
            int k = o.slot;
            if (h >= 0) { k = fc_unpark(e, h, 2, &extra); chk(k >= 0, "a parked reply comes back"); if (extra >= 0) t[0].push_back(extra); }
            write({k}, t, N, true);
            chk(t[0] == alone[0], "parked or refused, the reply goes on");
        }
        // ---- idle, save, restore in another engine
        if (!open(S, true)) return;
        const auto f = file("chat");
        Text p = Chats::prompt(2);
        const Text a = reply(p, N);
        int n = 0;
        while (!fc_archive_more(e, 1 << 20) && n < 100000) n++;
        chk(n < 100000, "copying idle chats comes to an end");
        fc_mem_guard(e), fc_persist(e);
        chk(fc_disk_flush(e, 5.0) == 1, "nothing waits for the disk");
        char why[256] = "";
        long long bytes = 0, back = 0;
        const int saved = fc_session_save(e, f.c_str(), &bytes, why, sizeof why);
        std::error_code none;
        chk(saved > (int) p.size() && bytes > 0 && (long long) std::filesystem::file_size(f, none) == bytes, "the chat is saved");
        p.insert(p.end(), a.begin(), a.end()), Chats::more(p);
        const Text next = reply(p, N);
        if (!open(S, true)) return;
        chk(fc_session_restore(e, f.c_str(), &back, why, sizeof why) == saved && back == bytes, "and restored in another engine");
        int from = 0;
        chk(reply(p, N, &from) == next && from >= (int) p.size() / 2, "where it goes on with the same words");
        { std::ofstream o(f, std::ios::trunc); o << "not a chat"; }
        *why = 0;
        chk(fc_session_restore(e, f.c_str(), &back, why, sizeof why) <= 0 && *why, "another file is refused, with a reason");
        chk(fc_session_restore(e, file("missing").c_str(), &back, why, sizeof why) <= 0, "so is none");
        chk(reply(Chats::prompt(0), N) == alone[0], "and the engine goes on");
        std::filesystem::remove(f, none);
        long long v[3] = {-1, -1, -1};
        fc_vram_hold(e, 0, v), chk(v[0] >= 0 && v[1] >= 0 && v[2] >= 0, "graphics memory in numbers");
        fc_log_drain();
    }
    static std::string file(const char* name) {
        static const std::string base = (std::filesystem::temp_directory_path() / ("unit_contract_" + std::to_string(std::random_device{}()))).string();
        return base + "." + name;
    }
    int result(const char* unit) { run(); std::printf("%s contract: %d checks, %d failed\n", unit, seen, bad); return bad != 0; }
};
