// One engine per card for the units (gpu_lock.h): held from the start until the process ends.
#include <cstdlib>
#include <string>
#include <vector>

#include "speedy/fastcore/gpu_lock.h"

static bool refused = false;
bool unit_cards_refused() { return refused; }

std::string unit_cards(const char* devices) {
    std::vector<int> v;
    for (const char* p = devices ? devices : ""; *p;) {
        char* end = nullptr;
        const long d = std::strtol(p, &end, 10);
        if (end == p) break;                     // (not a list of numbers: the engine says so itself)
        v.push_back((int) d);
        p = *end == ',' ? end + 1 : end;
    }
    const std::string busy = fc_gpu_guard::take(v, true);
    refused = !busy.empty();
    return busy;
}
