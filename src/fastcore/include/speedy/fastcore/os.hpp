// What the fast core needs from the operating system. Every other file of the core calls only these: os_linux.cpp and
// os_windows.cpp (src/fastcore) are the two that know a system. Sizes and file offsets are 64 bits everywhere.
#pragma once
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

namespace fc_os {

#ifdef _WIN32
inline constexpr bool kWindows = true;
#else
inline constexpr bool kWindows = false;
#endif
// the choices that are better where the driver puts every copy of a card into one queue and limits what it may map of the
// host's memory. SPEEDY_FC_TEST_WINDOWS=1 takes them elsewhere, to test them
inline bool windows_rules() {
    static const bool on = [] {
        const char* v = std::getenv("SPEEDY_FC_TEST_WINDOWS");
        return kWindows || (v && std::atoi(v) != 0);
    }();
    return on;
}

// ---- files, by descriptor. A failed call leaves the reason in errno. Paths are UTF-8 on every system.
enum How : unsigned {
    kRead = 1,
    kWrite = 2,
    kCreate = 4,     // make it when it is missing
    kEmpty = 8,      // drop what it held
    kNewOnly = 16,   // fail when it exists
    kUnbuffered = 32 // past the page cache: buffers, lengths and offsets in whole 4 KB
};
int file_open(const std::string& path, unsigned how);
int file_close(int fd);
int file_dup(int fd);
int64_t file_read_at(int fd, void* to, size_t n, int64_t at);          // bytes read, 0 at the end, -1
int64_t file_write_at(int fd, const void* from, size_t n, int64_t at);
int64_t file_append(int fd, const void* from, size_t n);               // where the last one ended (files opened kWrite only)
bool file_flush(int fd, bool dates = true);                            // on the disk; dates = false: the content is enough
bool file_flush(FILE* f);
bool file_resize(int fd, int64_t bytes);
int file_reserve(int fd, int64_t bytes);                               // 0, or an errno value (ENOSPC: the disk is full)
bool file_lock(int fd, bool wait);                                     // one holder, which may ask again (one unlock ends it); gone when its process ends
void file_unlock(int fd);
void file_forget(int fd, int64_t at = 0, int64_t n = 0);               // its pages need not stay in memory (n = 0: to the end)
int64_t file_in_memory(int fd, const void* mapped, size_t n);          // its bytes in the page cache, -1: unknown

struct FileInfo {
    int64_t size = 0, changed = 0;  // bytes; seconds since 1970
    bool regular = false;
};
bool file_info(const std::string& path, FileInfo* out);
bool file_info(int fd, FileInfo* out);
bool file_readable(const std::string& path);
bool link_exists(const std::string& path);   // the name itself, also a link to nothing
bool link_dangles(const std::string& path);  // a link whose target is missing, or one this system cannot follow
bool file_replace(const std::string& from, const std::string& to);     // to is the new file at once, also while others read the old one
bool file_remove(const std::string& path);
void file_used(const std::string& path);     // its date is now
int temp_file(std::string& path);            // path ends in XXXXXX: filled in, the file made and opened; readable by everyone
std::string real_path(const std::string& path);                        // "" when there is none
bool dir_list(const std::string& path, std::vector<std::string>& names);  // in the system's order; false: cannot be read
bool dir_make(const std::string& path);      // with its parents; true when it is there
void dir_flush(const std::string& path);     // the names in it are on the disk
double disk_free(const std::string& path);   // bytes, -1: unknown
int disk_spins(const std::string& path);     // 1: a hard disk holds it, 0: no moving parts, -1: unknown (network, RAM, some volumes)
std::string cache_home();                    // the user's home (Windows: local application data), "" when unknown

// ---- memory
void* mem_aligned(size_t align, size_t n);   // nullptr: none left. Given back with mem_free only
void mem_free(void* p);
size_t mem_page();
void mem_big_pages(void* p, size_t n, bool on);
void mem_drop(void* p, size_t n);            // before mem_free: give the pages back piece by piece
void mem_on_nodes(void* p, size_t n, const std::vector<int>& nodes);  // before the first touch: one node preferred, several in turn
std::vector<int> mem_nodes();
void heap_trim();
void* zeros_reserve(size_t n);               // address space only, it costs no memory; nullptr: none
bool zeros_use(void* p, size_t n);           // before a part is touched (again): it reads as zeros, or keeps what it holds; false: no memory
void zeros_again(void* p, size_t n);         // a part's memory is given back; zeros after the next zeros_use
void zeros_release(void* p, size_t n);
const void* map_read(int fd, size_t n);      // a whole file, read only; nullptr
void map_release(const void* p, size_t n);
enum class Ahead { Random, Soon, Now };      // a mapped range: no read-ahead / read it in the background / read it here
void map_ahead(const void* p, size_t n, Ahead a);
void map_forget(const void* p, size_t n, bool from_cache = false);  // a mapped range leaves this process (and the page cache, where allowed)
bool map_in_memory(const void* p, size_t n, std::vector<unsigned char>& scratch);  // false: not all of it, or unknown
uint64_t meminfo_kb(const char* key);        // MemTotal, MemAvailable, MemFree, Cached, SwapTotal, SwapFree; Windows: CommitLeft (else 0)
std::string memory_report();                 // one line for a failed pinning, "" where nothing is known
// what a card may map of the host's memory, bytes; 0: no limit known. luid: the 8 bytes cudaDeviceProp names so
double card_host_budget(const char* luid);

// ---- threads and time
void nap_ms(int ms);
[[noreturn]] void wait_forever();
uint64_t thread_number();
int processor_cores();                       // that this process may use, without their second threads
#if defined(__CUDA_ARCH__)  // (the device pass parses host code too)
inline void cpu_pause() {}
inline void fence() {}
#elif defined(_MSC_VER)
inline void cpu_pause() { _mm_pause(); }
inline void fence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
#else
inline void cpu_pause() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}
inline void fence() { __sync_synchronize(); }
#endif
template <class T> inline T load_relaxed(const T& x) {
#if defined(_MSC_VER)
    return std::atomic_ref<T>(const_cast<T&>(x)).load(std::memory_order_relaxed);
#else
    return __atomic_load_n(&x, __ATOMIC_RELAXED);
#endif
}
inline void add_shared(volatile unsigned* x, unsigned d) {
#if defined(_MSC_VER)
    std::atomic_ref<unsigned>(*const_cast<unsigned*>(x)).fetch_add(d);
#else
    __atomic_add_fetch(const_cast<unsigned*>(x), d, __ATOMIC_SEQ_CST);
#endif
}

// ---- the process
void process_begin();                        // first in main
unsigned process_number();
[[noreturn]] void leave(int code);           // at once: no destructors, no exit handlers
void env_put(const char* name, const std::string& value);
std::vector<std::string> env_all();          // NAME=value
std::string command_line();                  // the arguments, each followed by a 0 byte
bool restart(std::vector<std::string> args, std::vector<std::string> env);  // returns only when it cannot
std::string output_of(const char* const argv[], double timeout_s);  // what argv printed; never waits longer, then ends it
bool debugged();                             // a debugger holds this process
std::string process_name(unsigned pid);      // "" when unknown
enum class Other { Runs, Ends, Unseen };     // Ends: dying, e.g. writing its core dump
Other process_state(unsigned pid);
bool process_maps(unsigned pid, const char* word);  // one of its program files has word in its name
std::string process_space();                 // two processes with different ones cannot see each other; "" unknown
struct Resident { uint64_t kb; std::string who; };
std::vector<Resident> process_memory();      // every process this one can see: "pid name"
void report_crashes(const std::atomic<const char*>* job);  // a fatal signal prints what ran and the stack, once
void ignore_size_limit();                    // a file size limit is a failed write, not the end of the process

// ---- the line protocol: its own output, everything else the process prints goes to stderr
int protocol_open();                         // the descriptor of the real stdout
int64_t pipe_write(int fd, const char* p, size_t n);
int64_t pipe_read(int fd, char* p, size_t n);
bool line_read(FILE* f, std::string& line);  // with its line end; false at the end of the file

// ---- libraries
extern const char* const kNvmlFile;
void* library_open(const char* name);
void* library_symbol(void* lib, const char* name);
std::vector<uintptr_t> own_functions();      // the addresses of this program's functions; empty: unknown

}  // namespace fc_os
