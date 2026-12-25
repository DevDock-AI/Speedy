#pragma once
// How much of the host's memory the engine leaves alone, and what Windows lets it use. Pure: host_mem.h and os_windows.cpp give
// the numbers, tests/fastcore/choices_test.cpp has a table of computers.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace fc_hostrule {

// Bytes of free memory that stay free: 8 GB, or 5 % of a big machine. With the Windows rules a PC below 64 GB keeps an eighth of
// its memory instead, 4 GB at least: 8 GB were a quarter of a 32 GB PC, and no conversation got a copy there.
inline double margin(double total, bool windows) {
    const double most = std::max(8e9, total / 20);
    return windows ? std::min(most, std::max(4e9, total / 8)) : most;
}

// Windows gives memory only while the commit limit (RAM + page file) has room, however much RAM is free
inline uint64_t usable(uint64_t ram_free, uint64_t commit_left) { return std::min(ram_free, commit_left); }

// The hint for a PC where the page file is what limits it: more RAM is free than may be used, and what may be used does not
// reach the margin and `want` bytes. "": nothing to say
inline std::string page_file_hint(double ram_free, double commit_left, double margin_bytes, double want) {
    if (commit_left >= ram_free || commit_left >= margin_bytes + want) return "";
    char b[400];
    snprintf(b, sizeof b, "%.1f GB of RAM are free, but Windows lets programs take only %.1f GB more: the page file is too small. Let Windows "
             "manage its size, or make it at least %.0f GB larger (System > Advanced > Performance > Virtual memory)",
             ram_free / 1e9, commit_left / 1e9, std::max(1.0, (std::min(ram_free, margin_bytes + want) - commit_left) / 1e9 + 0.5));
    return b;
}

}  // namespace fc_hostrule
