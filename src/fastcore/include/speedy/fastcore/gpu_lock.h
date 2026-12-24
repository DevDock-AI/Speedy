#pragma once
// What an engine does at its start with the cards' locks of gpu_guard.h: take().  Two cores on one card are refused as ever.  The
// other units (Mistral, Muse: unit/cards.cpp) take the lock too, but between them, and between one of them and the core, a
// lock alone stops nothing: before they had it, two engines that both fit on a large card ran side by side.  Next to such a
// holder a start goes on while the card has kRoom free (its own check of the room decides, and a line names the holder);
// with less nothing can start there, so it ends with gpu_guard.h's message, after a short wait for a holder that is just
// being stopped.
// (A file of its own, and gpu_guard.h as it was: core.cu and comm.cu include that one, and the compiler orders their host
// code anew for any change in it.)
#include <string>
#include <vector>

namespace fc_gpu_guard {
// "" when the process may use the cards (CUDA's numbers), else why not. shares: this engine is a unit that may run beside another one where there is room
std::string take(const std::vector<int>& devs, bool shares = false);
}
