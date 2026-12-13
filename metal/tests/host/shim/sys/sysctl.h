// stands in for macOS's header when stream.cpp is built for the host test: 32 GB of RAM, and reads as slow as an SSD's
// (a page-cache read would hide an expert used before it has arrived)
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unistd.h>
inline int sysctlbyname(const char*, void* p, size_t* n, void*, size_t) {
    const uint64_t v = 32ull << 30;
    if (p && n && *n == 8) std::memcpy(p, &v, 8);
    return 0;
}
inline bool g_slow_reads = false;   // set by the test once the arena is filled
inline ssize_t slow_pread(int fd, void* p, size_t n, off_t o) {
    if (g_slow_reads) ::usleep(300);
    return ::pread(fd, p, n, o);
}
#define pread slow_pread
