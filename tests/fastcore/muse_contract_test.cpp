// unit_contract.hpp for the Muse unit: muse_serve/engine_api.cpp over the engine without cards of muse_fake_engine.cpp. With and without trees of drafts.
#include "../../src/fastcore/muse_serve/setup.h"
#include "unit_contract.hpp"

static bool trees = false;
static void put(const char* name, const std::string& v) {
#ifdef _WIN32
    _putenv_s(name, v.c_str());
#else
    v.empty() ? unsetenv(name) : setenv(name, v.c_str(), 1);
#endif
}
struct Chats {
    static constexpr int CHAT = 8192, SEATS = 4;
    static void* open(int chats, bool files) {
        put("MUSE_FAKE_TEXTS", files ? Contract<Chats>::file("texts") : "");
        g_muse = MuseSetup{};
        g_muse.drafter = "x", g_muse.seats = SEATS, g_muse.chat = CHAT, g_muse.pool = (long long) chats * CHAT, g_muse.trees = g_muse.repeats = trees, g_muse.ram_gb = 8;
        return fc_create("x", "0,1", CHAT, "");
    }
    static void head(std::vector<int>& t) { t.push_back(200022), t.push_back(140680); }        // of a reply: the engine counts from there
    static std::vector<int> prompt(int i) { std::vector<int> t(900 + 70 * (size_t) i, 1000 + i); head(t); return t; }
    static void more(std::vector<int>& t) { t.insert(t.end(), {200008, 200022, 1556, 200023}), t.insert(t.end(), 80, 777), t.push_back(200008), head(t); }
};
int main() {
    const std::string lines = Contract<Chats>::file("replies");
    {   // the first turn's reply and the second's
        std::mt19937 rng(5);
        std::ofstream o(lines);
        for (int l = 0; l < 2; l++, o << '\n') for (int i = 0; i < 7000; i++) o << 300 + rng() % 50000 << ' ';
    }
    put("MUSE_FAKE_REPLIES", lines);
    int rc = Contract<Chats>{}.result("Muse, lines of drafts");
    trees = true, rc |= Contract<Chats>{}.result("Muse, trees of drafts");
    {   // two cards of 12 GB: the usual cuts have no room, an uneven one has; two of 8 GB: none has
        MuseSetup set;
        set.drafter = "x";
        g_muse = set, put("MUSE_FAKE_FREE", "12.4,12.4");
        void* e = fc_create("x", "0,1", 200000, "");
        g_muse = set, put("MUSE_FAKE_FREE", "8.2,8.2");
        void* no = fc_create("x", "0,1", 200000, "");
        put("MUSE_FAKE_FREE", "");
        if (!e || no) std::printf("FAILED: a start on two cards of 12 GB, a refusal on two of 8 GB\n"), rc = 1;
        if (e) fc_destroy(e);
    }
    std::error_code none;
    std::filesystem::remove(lines, none), std::filesystem::remove(Contract<Chats>::file("texts"), none);
    return rc;
}
