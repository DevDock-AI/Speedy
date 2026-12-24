// What a test asks of a unit's engine without cards (muse_fake_engine.cpp, mistral5_fake_engine.hpp).
#pragma once
#include <string>

struct Fake {
    bool no_start = false;                     // the engine cannot be opened
    bool cards_busy = false;                   // another engine has the cards
    bool prompt_breaks = false;                // the next piece of a prompt throws
    int bad_seat = -1;                         // a number overflows in this seat's next step, once
};
inline Fake fake;
// in place of src/fastcore/unit/cards.cpp
#define FAKE_CARDS std::string unit_cards(const char*) { return fake.cards_busy ? "GPU 0 is used by a test" : ""; }
