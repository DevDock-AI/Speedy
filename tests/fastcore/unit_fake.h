// What a test asks of a unit's engine without cards (muse_fake_engine.cpp, mistral5_fake_engine.hpp).
#pragma once
struct Fake {
    bool no_start = false;                     // the engine cannot be opened
    bool prompt_breaks = false;                // the next piece of a prompt throws
    int bad_seat = -1;                         // a number overflows in this seat's next step, once
};
inline Fake fake;
