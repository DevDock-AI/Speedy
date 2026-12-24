// The four calls gpu_guard.h and gpu_lock.h make, for its test: cards 0 to 3, whose free memory in GB is in the file FAKE_FREE.
#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdlib>
typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
struct cudaDeviceProp { struct { char bytes[16]; } uuid; };
inline thread_local int fake_device = 0;
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) { if (d < 0 || d > 3) return 1; p->uuid.bytes[0] = (char) (d + 1); return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) { fake_device = d; return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) {
    double gb[4] = {0};
    std::FILE* h = std::fopen(std::getenv("FAKE_FREE"), "r");
    if (!h) return 1;
    const int n = std::fscanf(h, "%lf %lf %lf %lf", gb, gb + 1, gb + 2, gb + 3);
    std::fclose(h);
    *f = (size_t) (gb[fake_device] * 1073741824.), *t = (size_t) 48 << 30;
    return n == 4 && gb[fake_device] >= 0 ? cudaSuccess : 1;
}
