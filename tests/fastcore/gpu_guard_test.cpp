// One engine per card (gpu_lock.h, unit/cards.cpp), with processes that hold cards and cards of paper (gpu_guard/cuda_runtime.h). What ran before the units had the lock still runs:
// two units on different cards, two on one card with room, a restart right after a stop, a program that starts itself again, FC_ALLOW_SHARED_GPU=1.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>

#include "../../src/fastcore/unit/cards.cpp"
#include "speedy/fastcore/gpu_guard.h"

static int bad = 0, seen = 0;
static std::string self, dir;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::string text(const std::string& f) { std::ifstream i(f); return {std::istreambuf_iterator<char>(i), {}}; }
static void write(const std::string& f, const std::string& s) { std::ofstream(f + ".new") << s; fc_os::file_replace(f + ".new", f); }
static void free_gb(const char* s) { write(dir + "/free", s); }

// another process: the core ("core") or a unit ("unit") takes the cards, says what came of it and keeps them until it is told to end
struct Other {
    std::string tag, out;
    std::thread t;
    Other(const char* kind, const char* cards) {
        static int n = 0;
        tag = dir + "/p" + std::to_string(n++);
        t = std::thread([this, k = std::string(kind), c = std::string(cards)] { const char* a[] = {self.c_str(), k.c_str(), c.c_str(), tag.c_str(), nullptr}; out = fc_os::output_of(a, 60); });
    }
    std::string said() { for (int i = 0; i < 3000 && !fc_os::file_readable(tag + ".said"); i++) fc_os::nap_ms(10); return text(tag + ".said"); }
    void end() { write(tag + ".end", "x"); if (t.joinable()) t.join(); }
    ~Other() { end(); }
};
static void chk(bool ok, const char* what, const std::string& got = "") { seen++; if (!ok) bad++, std::printf("FAILED %s %s\n", what, got.c_str()); }
static bool no(const std::string& s) { return s.find("is used by fastcore pid ") != s.npos && s.find("FC_ALLOW_SHARED_GPU=1") != s.npos; }

int main(int argc, char** argv) {
    fc_os::process_begin();
    self = argv[0];
    if (argc == 4 || argc == 5) {
        const std::string kind = argv[1], tag = argv[3];
        std::string r = kind == "core" ? fc_gpu_guard::take({std::atoi(argv[2])}) : unit_cards(argv[2]);
#ifndef _WIN32
        if (kind == "again" && argc == 4) { if (r.empty()) fc_os::restart({argv[0], kind, argv[2], tag, "2"}, fc_os::env_all()); r = "no restart: " + r; }
#endif
        write(tag + ".said", r.empty() ? "yes" : r);
        if (r.empty()) for (int i = 0; i < 6000 && !fc_os::file_readable(tag + ".end"); i++) fc_os::nap_ms(10);
        fc_os::leave(0);
    }
    dir = (std::filesystem::temp_directory_path() / ("gpu_guard_test_" + std::to_string(std::random_device{}()))).string();
    std::filesystem::create_directories(dir);
    for (const char* v : {"HOME", "LOCALAPPDATA"}) fc_os::env_put(v, dir);
    fc_os::env_put("FAKE_FREE", dir + "/free"), fc_os::env_put("FC_GPU_LOCK_WAIT_S", "2"), fc_os::env_put("FC_ALLOW_SHARED_GPU", "0");
    const std::string full = "0.4 0.4 0.4 0.4", room = "24 24 24 24";
    free_gb(full.c_str());
    {
        Other a("unit", "0"), b("unit", "1,2");
        chk(a.said() == "yes" && b.said() == "yes", "two units on different cards");
        const double t = now();
        Other c("unit", "3,0");
        const std::string s = c.said();
        chk(no(s) && s.find(" unit 0 ") != s.npos, "a full card that a unit has: refused, with its command", s);
        chk(now() - t < 10, "after a short wait");
        const double t2 = now();
        fc_os::env_put("FC_GPU_LOCK_WAIT_S", "4");
        Other two("unit", "0,1");
        const bool was_no = no(two.said());
        const double took = now() - t2;
        chk(was_no && took < 7, "two full cards: one wait for both, not one each", std::to_string(took));
        fc_os::env_put("FC_GPU_LOCK_WAIT_S", "2");
        chk(!unit_cards("0").empty() && unit_cards_refused(), "a unit can ask whether it was refused");
        Other d("unit", "3");
        chk(d.said() == "yes", "who is refused keeps no card");
        Other e("core", "1");
        chk(no(e.said()), "the core on a unit's full card", e.said());
        free_gb(room.c_str());
        Other f("unit", "0"), g("core", "0");
        chk(f.said() == "yes" && g.said() == "yes", "beside a unit where there is room");
        free_gb("-1 -1 -1 -1");
        Other h("unit", "0");
        chk(no(h.said()), "a card that cannot even be asked has no room");
        fc_os::env_put("FC_ALLOW_SHARED_GPU", "1");
        Other i("unit", "0"), j("core", "0");
        chk(i.said() == "yes" && j.said() == "yes", "FC_ALLOW_SHARED_GPU=1");
        fc_os::env_put("FC_ALLOW_SHARED_GPU", "0");
    }
    free_gb(room.c_str());
    chk(unit_cards("3").empty() && !unit_cards_refused(), "and after a start that went well it was not");
    {
        Other a("core", "0");
        chk(a.said() == "yes", "the core alone");
        Other b("core", "0"), c("unit", "0");
        chk(no(b.said()), "two cores on one card: refused with room too, as ever", b.said());
        chk(c.said() == "yes", "a unit beside the core where there is room");
    }
    free_gb(full.c_str());
    {
        fc_os::env_put("FC_GPU_LOCK_WAIT_S", "15");
        Other a("unit", "0,1");
        chk(a.said() == "yes", "a unit");
        Other b("unit", "0,1");                    // started while the first one is still being stopped
        fc_os::nap_ms(1500);
        a.end();
        chk(b.said() == "yes", "a restart right after a stop", b.said());
        b.end();
        Other c("unit", "0,1");
        chk(c.said() == "yes", "and one after the end");
    }
#ifndef _WIN32
    {
        Other a("again", "0,1");
        chk(a.said() == "yes", "a program that starts itself again has its cards again", a.said());
    }
#endif
    // no folder for the locks: no lock, and no start is stopped for it
    write(dir + "/file", "x");
    for (const char* v : {"HOME", "LOCALAPPDATA"}) fc_os::env_put(v, dir + "/file");
    { Other a("unit", "0"), b("unit", "0"); chk(a.said() == "yes" && b.said() == "yes", "no place for a lock"); }
    std::error_code none;
    std::filesystem::remove_all(dir, none);
    std::printf("gpu_guard_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
