#pragma once
// Large page-locked host buffers: the embeddings, the n-gram table, experts the cards do not hold.
//
// cudaHostAlloc fills 2-3 GB/s and holds the driver's lock meanwhile. Here ordinary memory is filled by many threads and
// registered with the driver (8-12 GB/s). The card's address is the host's. A buffer registered in parts is for kernels only:
// a cudaMemcpy that crosses from one part into the next fails.
#include <atomic>
#include <cstddef>
#include <string>
#include <vector>

namespace speedy::fastcore {

// n bytes copied from src, or zeros (src null). parts: every thread registers what it filled, otherwise the whole buffer is
// one registration. nodes: the NUMA nodes for the pages, one or several in turn
char* pin_host(const void* src, size_t n, int threads = 32, bool parts = false, const std::vector<int>& nodes = {});

// n bytes of a file at `at`, in parts. src is the file's mapping: what the system has in memory is copied from there, the
// rest is read past the page cache, which would push out weights that are read next
char* pin_host_file(const std::string& path, size_t at, size_t n, const void* src, int threads = 32, const std::vector<int>& nodes = {});

// Gives a buffer of pin_host or pin_host_file back while the engine serves: nothing may read it any more. False: not such a
// buffer, stop was raised, or the driver kept a part (failed counts them; their memory stays too).
// slowest_ms: the longest single call into the driver
bool unpin_host(const void* buffer, const std::atomic<bool>* stop, size_t* bytes, double* slowest_ms = nullptr, int* failed = nullptr);

}  // namespace speedy::fastcore
