// unit_contract.hpp for the Mistral 5 unit: mistral5_serve/engine_api.cpp over an engine without cards.
#include "../../src/fastcore/mistral5_serve/engine_api.cpp"
#include "unit_contract.hpp"
#include "mistral5_fake_engine.hpp"

struct Chats {
    static constexpr int CHAT = m5::CTX, SEATS = 4;
    static void* open(int chats, bool) {
        g_m5 = M5Setup{}, g_m5.seats = SEATS, g_m5.archive_gb = 1;
        return fc_create("x", "0,1", chats * CHAT, "");
    }
    // the fake engine's texts: every token follows from the first one and the place
    static void on(std::vector<int>& t, int n) { while (n-- > 0) t.push_back(m5::word(t[0], (int) t.size())); }
    static std::vector<int> prompt(int i) { std::vector<int> t{70 + i}; on(t, 699 + 40 * i); return t; }
    static void more(std::vector<int>& t) { on(t, 90); }
};
int main() { return Contract<Chats>{}.result("Mistral 5"); }
