// Eight seats that share a pool for four chats, through the functions the server calls (muse_serve/engine_api.cpp) and the engine without cards, which checks every row against the chat's text:
// the newest reply waits, one that comes back makes a step before it can wait again and brings no drafts of before, and every reply ends with its own text.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../../src/fastcore/muse_serve/setup.h"
#include "speedy/fastcore/session_tmp.h"

extern "C" int fc_slot_fault(void* e, int k, char* b, int n);
extern long long muse_fake_begins;             // how often a seat was told where it goes on
static int bad = 0, seen = 0, gone_before = 0, home_before = 0;
static std::string log_file;
static void chk(bool ok, const char* what) { seen++; if (!ok && bad++ < 20) std::printf("FAILED %s\n", what); }

static void run(const char* name, bool trees, const std::vector<int>& reply) {
    constexpr int S = 8, CHAT = 8192;
    g_muse = MuseSetup{};
    chk(g_muse.seats == S, "eight seats without being asked");
    g_muse.drafter = "x", g_muse.chat = CHAT, g_muse.pool = 4 * CHAT, g_muse.trees = trees, g_muse.repeats = trees, g_muse.ram_gb = 8;
    void* e = fc_create("x", "0,1", CHAT, "");
    chk(e, "the engine starts");
    if (!e) return;
    std::vector<int> slot, got(S, 0), was(S, 1);
    std::vector<std::vector<int>> text(S);
    for (int i = 0; i < S; i++) {
        std::vector<int> p(900 + 70 * (size_t) i, 1000 + i);
        p.push_back(200022), p.push_back(140680);      // the head of a reply: the engine counts from there
        const int k = fc_start_begin(e, p.data(), (int) p.size(), 0, 0, 0, nullptr, 0, nullptr, 0);
        chk(k >= 0, "a prompt has room");
        while (!fc_prefill_more_slot(e, k, 2048)) {}
        fc_set_sampling(e, 1.f, 1.f, 0, 0.f, 1);
        slot.push_back(k), text[(size_t) i].push_back(fc_start_finish_slot(e, k));
    }
    long long back = 0, begins = muse_fake_begins;
    int parks = 0, left = S;
    std::vector<char> over(S, 0);
    for (int step = 0; left && step < 200000; step++) {
        std::vector<int> run, who, out(S * 64), cnt(S);
        for (int i = 0; i < S; i++) if (!over[(size_t) i]) run.push_back(slot[(size_t) i]), who.push_back(i);
        fc_step_batch(e, run.data(), (int) run.size(), out.data(), cnt.data());
        int newest = -1;                       // that wrote in this step
        for (size_t j = 0; j < who.size(); j++) if (cnt[j]) newest = std::max(newest, who[j]);
        chk(newest >= 0, "somebody writes in every step");
        for (size_t j = 0; j < who.size(); j++) {
            const size_t i = (size_t) who[j];
            char why[200] = "";
            if (fc_slot_fault(e, slot[i], why, 200)) { std::printf("%s: ", why), chk(false, "a reply without a fault"), over[i] = 1, left--; continue; }
            if (!cnt[j] && was[i]) parks++, chk((int) i > newest, "the newest one waits");
            if (cnt[j] && !was[i]) back++;
            was[i] = cnt[j] > 0;
            text[i].insert(text[i].end(), out.begin() + (long) j * 64, out.begin() + (long) j * 64 + cnt[j]);
            if (text[i].back() == 200008 || (int) text[i].size() >= (int) reply.size()) over[i] = 1, left--, fc_release(e, slot[i]);
        }
    }
    chk(!left, "all replies end");
    for (auto& t : text) { t.resize(std::min(t.size(), reply.size())); chk(t == reply, "a reply is the one of a chat alone"); }
    std::fflush(stderr);
    int gone = 0, home = 0;                    // the log says when a reply leaves the cards and when it is back
    { std::ifstream f(log_file); for (std::string l; std::getline(f, l);) gone += l.find("waits in host memory, ") != l.npos, home += l.find("is back on the cards after ") != l.npos; }
    chk(gone - gone_before == parks && home - home_before == back, "a line in the log for every reply that waits and for every one that comes back");
    gone_before = gone, home_before = home;
    chk(parks > 0 && back == muse_fake_begins - begins, "who comes back makes a step at once");
    std::printf("%s: %d times a reply waited, %lld came back, %lld seats told where to go on\n", name, parks, back, muse_fake_begins - begins);
}
int main() {
    std::mt19937 rng(5);
    std::vector<int> reply;
    for (int i = 0; i < 6000; i++) reply.push_back(300 + (int) (rng() % 50000));
    reply.push_back(200008);
    const auto file = std::filesystem::temp_directory_path() / ("muse_full_pool_" + std::to_string(std::random_device{}()));
    { std::ofstream o(file); for (int t : reply) o << t << ' '; o << '\n'; }
    log_file = file.string() + ".log";
    if (!std::freopen(log_file.c_str(), "w", stderr)) return 1;
#ifdef _WIN32
    _putenv_s("MUSE_FAKE_REPLIES", file.string().c_str());
#else
    setenv("MUSE_FAKE_REPLIES", file.string().c_str(), 1);
#endif
    run("lines", false, reply), run("trees", true, reply);
    std::fclose(stderr);
    std::error_code none;
    std::filesystem::remove(file, none), std::filesystem::remove(log_file, none);
    std::printf("muse_full_pool_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
