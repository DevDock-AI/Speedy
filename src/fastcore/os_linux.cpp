// os.hpp on Linux
#ifndef _WIN32
#include "speedy/fastcore/os.hpp"

#include <climits>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <elf.h>
#include <execinfo.h>
#include <fcntl.h>
#include <malloc.h>
#include <poll.h>
#include <sched.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <set>
#include <thread>

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#ifndef __NR_cachestat
#define __NR_cachestat 451  // (the same number on x86-64 and aarch64, Linux 6.5)
#endif

namespace fc_os {

static std::string text_of(const std::string& path, size_t most = 1 << 20) {
    std::string s;
    if (FILE* f = fopen(path.c_str(), "r")) {
        char b[4096];
        for (size_t n; s.size() < most && (n = fread(b, 1, sizeof b, f)) > 0;) s.append(b, n);
        fclose(f);
    }
    return s;
}

// ---- files
int file_open(const std::string& path, unsigned how) {
    int f = O_CLOEXEC | ((how & (kRead | kWrite)) == (kRead | kWrite) ? O_RDWR : how & kWrite ? O_WRONLY : O_RDONLY);
    if (how & kCreate) f |= O_CREAT;
    if (how & kEmpty) f |= O_TRUNC;
    if (how & kNewOnly) f |= O_EXCL;
    if (how & kUnbuffered) f |= O_DIRECT;
    return ::open(path.c_str(), f, 0644);
}
int file_close(int fd) { return ::close(fd); }
int file_dup(int fd) { return ::fcntl(fd, F_DUPFD_CLOEXEC, 0); }
int64_t file_read_at(int fd, void* to, size_t n, int64_t at) { return ::pread(fd, to, n, at); }
int64_t file_write_at(int fd, const void* from, size_t n, int64_t at) { return ::pwrite(fd, from, n, at); }
int64_t file_append(int fd, const void* from, size_t n) { return ::write(fd, from, n); }
bool file_flush(int fd, bool dates) { return (dates ? ::fsync(fd) : ::fdatasync(fd)) == 0; }
bool file_flush(FILE* f) { return fflush(f) == 0 && ::fsync(fileno(f)) == 0; }
bool file_resize(int fd, int64_t bytes) { return ::ftruncate(fd, bytes) == 0; }
int file_reserve(int fd, int64_t bytes) { return ::posix_fallocate(fd, 0, bytes); }
bool file_lock(int fd, bool wait) { return ::flock(fd, LOCK_EX | (wait ? 0 : LOCK_NB)) == 0; }
void file_unlock(int fd) { (void)::flock(fd, LOCK_UN); }
void file_forget(int fd, int64_t at, int64_t n) { (void)::posix_fadvise(fd, at, n, POSIX_FADV_DONTNEED); }

// cachestat needs only the descriptor; before it, mincore on the mapping, which the kernel answers truthfully only for a
// file this user owns or may write (else every page reads as present)
int64_t file_in_memory(int fd, const void* mapped, size_t n) {
    struct { uint64_t off, len; } all = {0, 0};
    struct { uint64_t cached, dirty, writeback, evicted, recently_evicted; } got = {};
    const size_t pg = mem_page();
    if (fd >= 0 && ::syscall(__NR_cachestat, fd, &all, &got, 0) == 0) return (int64_t)(got.cached * pg);
    struct stat st;
    if (fd < 0 || ::fstat(fd, &st) != 0 || (st.st_uid != ::geteuid() && ::faccessat(fd, "", W_OK, AT_EMPTY_PATH) != 0)) return -1;
    std::vector<unsigned char> v;
    uint64_t in = 0;
    constexpr size_t kPiece = (size_t)1 << 30;
    for (size_t o = 0; o < n; o += kPiece) {
        const size_t len = std::min(n - o, kPiece);
        v.resize((len + pg - 1) / pg);
        if (::mincore((char*)const_cast<void*>(mapped) + o, len, v.data()) != 0) return -1;
        for (unsigned char c : v) in += c & 1 ? pg : 0;
    }
    return (int64_t)std::min<uint64_t>(in, n);
}

static void fill(const struct stat& s, FileInfo* o) {
    o->size = s.st_size;
    o->changed = s.st_mtime;
    o->regular = S_ISREG(s.st_mode);
}
bool file_info(const std::string& path, FileInfo* out) {
    struct stat s;
    if (::stat(path.c_str(), &s) != 0) return false;
    fill(s, out);
    return true;
}
bool file_info(int fd, FileInfo* out) {
    struct stat s;
    if (::fstat(fd, &s) != 0) return false;
    fill(s, out);
    return true;
}
bool file_readable(const std::string& path) { return ::access(path.c_str(), R_OK) == 0; }
bool link_exists(const std::string& path) {
    struct stat s;
    return ::lstat(path.c_str(), &s) == 0;
}
bool link_dangles(const std::string& path) {
    struct stat s;
    return ::stat(path.c_str(), &s) != 0 && errno == ENOENT && ::lstat(path.c_str(), &s) == 0 && S_ISLNK(s.st_mode);
}
bool file_replace(const std::string& from, const std::string& to) { return ::rename(from.c_str(), to.c_str()) == 0; }
bool file_remove(const std::string& path) { return ::unlink(path.c_str()) == 0; }
void file_used(const std::string& path) { (void)::utimensat(AT_FDCWD, path.c_str(), nullptr, 0); }
int temp_file(std::string& path) {
    const int fd = ::mkostemp(path.data(), O_CLOEXEC);
    if (fd >= 0) (void)!::fchmod(fd, 0644);
    return fd;
}
std::string real_path(const std::string& path) {
    char b[PATH_MAX];
    return ::realpath(path.c_str(), b) ? b : "";
}
bool dir_list(const std::string& path, std::vector<std::string>& names) {
    DIR* d = ::opendir(path.c_str());
    if (!d) return false;
    while (dirent* e = ::readdir(d)) names.push_back(e->d_name);
    ::closedir(d);
    return true;
}
bool dir_make(const std::string& path) {
    struct stat s;
    for (size_t i = 1; i <= path.size(); i++) {
        if (i < path.size() && path[i] != '/') continue;
        const std::string p = path.substr(0, i);
        if (::stat(p.c_str(), &s) != 0 && ::mkdir(p.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
    return true;
}
void dir_flush(const std::string& path) {
    const int d = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (d < 0) return;
    (void)::fsync(d);
    ::close(d);
}
double disk_free(const std::string& path) {
    struct statvfs v;
    return ::statvfs(path.c_str(), &v) == 0 ? (double)v.f_bavail * (double)v.f_frsize : -1;
}
int disk_spins(const std::string& path) {
    struct stat s;
    if (::stat(path.c_str(), &s) != 0) return -1;
    const std::string at = "/sys/dev/block/" + std::to_string(major(s.st_dev)) + ":" + std::to_string(minor(s.st_dev));
    for (const char* q : {"/queue/rotational", "/../queue/rotational"}) {  // (a whole disk or a mapped one; a partition of a disk)
        FILE* f = ::fopen((at + q).c_str(), "re");
        if (!f) continue;
        const int c = ::fgetc(f);
        ::fclose(f);
        return c == '1' ? 1 : c == '0' ? 0 : -1;
    }
    return -1;
}
std::string cache_home() {
    const char* h = getenv("HOME");
    return h ? h : "";
}

// ---- memory
void* mem_aligned(size_t align, size_t n) {
    void* p = nullptr;
    return ::posix_memalign(&p, align, n) == 0 ? p : nullptr;
}
void mem_free(void* p) { ::free(p); }
size_t mem_page() {
    static const long p = ::sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t)p : 4096;
}
void mem_big_pages(void* p, size_t n, bool on) { (void)::madvise(p, n, on ? MADV_HUGEPAGE : MADV_NOHUGEPAGE); }
void mem_drop(void* p, size_t n) { (void)::madvise(p, n, MADV_DONTNEED); }
void mem_on_nodes(void* p, size_t n, const std::vector<int>& nodes) {
    uint64_t mask[2] = {0, 0};
    for (int x : nodes)
        if (x >= 0 && x < 128) mask[x / 64] |= (uint64_t)1 << (x % 64);
    if (!mask[0] && !mask[1]) return;
    constexpr int kPreferred = 1, kInterleave = 3;  // (linux/mempolicy.h)
    const uintptr_t pg = mem_page(), a = (uintptr_t)p & ~(pg - 1), e = (uintptr_t)p + n;
    if (::syscall(SYS_mbind, (void*)a, e - a, nodes.size() == 1 ? kPreferred : kInterleave, mask, (uint64_t)129, 0u) != 0)
        fprintf(stderr, "[comm] NUMA: mbind of %.1f MB failed (%s), default placement\n", n / 1e6, strerror(errno));
}
std::vector<int> mem_nodes() {
    std::vector<int> v;
    std::vector<std::string> names;
    dir_list("/sys/devices/system/node", names);
    for (auto& n : names)
        if (n.size() > 4 && n.compare(0, 4, "node") == 0 && n[4] >= '0' && n[4] <= '9') v.push_back(atoi(n.c_str() + 4));
    std::sort(v.begin(), v.end());
    return v;
}
void heap_trim() { (void)::malloc_trim(0); }
void* zeros_reserve(size_t n) {
    void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}
bool zeros_use(void*, size_t) { return true; }  // (the first touch does it)
void zeros_again(void* p, size_t n) { (void)::madvise(p, n, MADV_DONTNEED); }
void zeros_release(void* p, size_t n) { (void)::munmap(p, n); }
const void* map_read(int fd, size_t n) {
    void* p = ::mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    return p == MAP_FAILED ? nullptr : p;
}
void map_release(const void* p, size_t n) { (void)::munmap(const_cast<void*>(p), n); }
void map_ahead(const void* p, size_t n, Ahead a) {
    (void)::madvise(const_cast<void*>(p), n, a == Ahead::Random ? MADV_RANDOM : a == Ahead::Soon ? MADV_WILLNEED : MADV_POPULATE_READ);
}
void map_forget(const void* p, size_t n, bool from_cache) {
    if (from_cache) (void)::madvise(const_cast<void*>(p), n, MADV_PAGEOUT);  // (reclaims at once where allowed)
    (void)::madvise(const_cast<void*>(p), n, MADV_DONTNEED);
}
bool map_in_memory(const void* p, size_t n, std::vector<unsigned char>& v) {
    const size_t pg = mem_page(), k = (n + pg - 1) / pg;
    if (v.size() < k) v.resize(k);
    if (::mincore(const_cast<void*>(p), n, v.data()) != 0) return false;
    for (size_t i = 0; i < k; i++)
        if (!(v[i] & 1)) return false;
    return true;
}
uint64_t meminfo_kb(const char* key) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t v = 0;
    const size_t k = strlen(key);
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, key, k) && line[k] == ':') { v = strtoull(line + k + 1, nullptr, 10); break; }
    fclose(f);
    return v;
}
std::string memory_report() { return ""; }
double card_host_budget(const char*) { return 0; }

// ---- threads and time
void nap_ms(int ms) { ::usleep((useconds_t)ms * 1000); }
void wait_forever() { for (;;) ::pause(); }
uint64_t thread_number() { return (uint64_t)::gettid(); }
static long number_in(const std::string& path) {
    long v = -1;
    if (FILE* f = fopen(path.c_str(), "r")) {
        if (fscanf(f, "%ld", &v) != 1) v = -1;
        fclose(f);
    }
    return v;
}
int processor_cores() {
    constexpr int kMost = 4096;
    cpu_set_t* set = CPU_ALLOC(kMost);
    const size_t n = CPU_ALLOC_SIZE(kMost);
    std::set<std::pair<long, long>> cores;
    if (set && ::sched_getaffinity(0, n, set) == 0)
        for (int c = 0; c < kMost; c++) {
            if (!CPU_ISSET_S(c, n, set)) continue;
            const std::string at = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
            const long core = number_in(at + "core_id");
            cores.insert(core < 0 ? std::pair<long, long>{-1, c} : std::pair<long, long>{number_in(at + "physical_package_id"), core});
        }
    if (set) CPU_FREE(set);
    double most = std::max<double>(1, (double)cores.size());
    // a container may have less time than the processors it sees
    if (FILE* f = fopen("/sys/fs/cgroup/cpu.max", "r")) {
        double quota = 0, period = 0;
        if (fscanf(f, "%lf %lf", &quota, &period) == 2 && quota > 0 && period > 0) most = std::clamp(quota / period, 1.0, most);
        fclose(f);
    }
    return (int)most;
}

// ---- the process
void process_begin() {}
unsigned process_number() { return (unsigned)::getpid(); }
void leave(int code) { ::_exit(code); }
void env_put(const char* name, const std::string& value) { (void)::setenv(name, value.c_str(), 1); }
std::vector<std::string> env_all() {
    std::vector<std::string> v;
    for (char** e = environ; e && *e; e++) v.push_back(*e);
    return v;
}
std::string command_line() { return text_of("/proc/self/cmdline"); }
bool restart(std::vector<std::string> args, std::vector<std::string> env) {
    if (args.size() < 1) { errno = EINVAL; return false; }
    std::vector<char*> a, e;
    for (auto& x : args) a.push_back(x.data());
    for (auto& x : env) e.push_back(x.data());
    a.push_back(nullptr);
    e.push_back(nullptr);
    ::execve("/proc/self/exe", a.data(), e.data());
    return false;
}
// On expiry the child is killed and left: one stuck in the driver ignores even that until its call returns, so nothing here
// waits for it without an end
std::string output_of(const char* const argv[], double timeout_s) {
    using Clock = std::chrono::steady_clock;
    std::string out;
    int fd[2];
    if (::pipe2(fd, O_CLOEXEC) != 0) return out;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd[1], 1);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    pid_t pid = -1;
    const int rc = ::posix_spawnp(&pid, argv[0], &fa, nullptr, const_cast<char* const*>(argv), environ);
    posix_spawn_file_actions_destroy(&fa);
    ::close(fd[1]);
    if (rc != 0) { ::close(fd[0]); return out; }
    const auto until = Clock::now() + std::chrono::duration<double>(timeout_s);
    bool ended = false;
    while (!ended) {
        const double left = std::chrono::duration<double>(until - Clock::now()).count();
        if (left <= 0) break;
        pollfd pf{fd[0], POLLIN, 0};
        const int r = ::poll(&pf, 1, (int)(left * 1000) + 1);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        char b[512];
        const ssize_t n = ::read(fd[0], b, sizeof b);
        if (n < 0 && errno == EINTR) continue;
        if (n > 0) out.append(b, (size_t)n);
        else ended = true;
    }
    ::close(fd[0]);
    int st = 0;
    if (!ended || ::waitpid(pid, &st, WNOHANG) == 0) {
        ::kill(pid, SIGKILL);
        for (int i = 0; i < 20 && ::waitpid(pid, &st, WNOHANG) == 0; i++) nap_ms(10);
    }
    return out;
}
bool debugged() {
    const std::string s = text_of("/proc/self/status", 4096);
    const size_t a = s.find("\nTracerPid:");
    return a != std::string::npos && atoi(s.c_str() + a + 11) != 0;
}
std::string process_name(unsigned pid) {
    std::string s = text_of("/proc/" + std::to_string(pid) + "/comm", 256);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}
Other process_state(unsigned pid) {
    const std::string s = text_of("/proc/" + std::to_string(pid) + "/stat", 1024);
    if (s.empty()) return ::access(("/proc/" + std::to_string(pid)).c_str(), F_OK) == 0 ? Other::Runs : Other::Unseen;
    const size_t q = s.rfind(')');  // (the name before it may hold anything)
    char st = 0;
    uint64_t flags = 0;
    int skip[5];
    if (q == std::string::npos || q + 4 > s.size() ||
        sscanf(s.c_str() + q + 2, "%c %d %d %d %d %d %lu", &st, skip, skip + 1, skip + 2, skip + 3, skip + 4, &flags) != 7)
        return Other::Runs;
    constexpr uint64_t kExiting = 0x4, kDumpsCore = 0x200;
    return st == 'Z' || st == 'X' || (flags & (kExiting | kDumpsCore)) ? Other::Ends : Other::Runs;
}
bool process_maps(unsigned pid, const char* word) {
    FILE* f = fopen(("/proc/" + std::to_string(pid) + "/maps").c_str(), "r");
    if (!f) return false;
    char line[1024];
    bool hit = false;
    while (!hit && fgets(line, sizeof line, f)) hit = strstr(line, word) != nullptr;
    fclose(f);
    return hit;
}
std::string process_space() {
    char b[64];
    const ssize_t n = ::readlink("/proc/self/ns/pid", b, sizeof b);
    return n > 0 ? std::string(b, (size_t)n) : "";
}
std::vector<Resident> process_memory() {
    std::vector<Resident> v;
    std::vector<std::string> names;
    dir_list("/proc", names);
    for (auto& d : names) {
        if (d[0] < '0' || d[0] > '9') continue;
        FILE* f = fopen(("/proc/" + d + "/status").c_str(), "r");
        if (!f) continue;
        char line[256], name[64] = "?";
        uint64_t kb = 0;
        while (fgets(line, sizeof line, f)) {
            if (!strncmp(line, "Name:", 5)) sscanf(line + 5, "%63s", name);
            else if (!strncmp(line, "VmRSS:", 6)) kb = strtoull(line + 6, nullptr, 10);
        }
        fclose(f);
        if (kb) v.push_back({kb, d + " " + name});
    }
    return v;
}

// ---- fatal signals. Only calls that are safe in a handler; what ran before gets the signal next
static const std::atomic<const char*>* g_job = nullptr;
static struct sigaction g_before[65];
static const char* signal_word(int s) {
    return s == SIGSEGV ? "SIGSEGV" : s == SIGBUS ? "SIGBUS" : s == SIGABRT ? "SIGABRT" : s == SIGFPE ? "SIGFPE" : "SIGILL";
}
static void on_crash(int sig, siginfo_t* si, void*) {
    static std::atomic<int> first{0};
    static std::atomic<uint64_t> reporter{0};
    int was = 0;
    if (!first.compare_exchange_strong(was, sig)) {  // one report: a fault while printing it ends the process, another thread waits 5 s for that
        if (reporter.load() != thread_number())
            for (int i = 0; i < 500; i++) {
                struct timespec ts{0, 10000000};
                ::nanosleep(&ts, nullptr);
            }
        ::_exit(128 + was);
    }
    reporter.store(thread_number());
    const char* job = g_job ? g_job->load() : nullptr;
    char b[320];
    const int n = snprintf(b, sizeof b,
                           "\nfastcore: fatal signal %d (%s) at address %p in thread %llu; engine job: %s\nnative backtrace "
                           "(FC_CORE_DUMP=1 keeps a core dump):\n",
                           sig, signal_word(sig), si ? si->si_addr : nullptr, (unsigned long long)thread_number(), job ? job : "none");
    if (n > 0) (void)!::write(2, b, (size_t)n);
    void* at[64];
    ::backtrace_symbols_fd(at, ::backtrace(at, 64), 2);
    ::sigaction(sig, &g_before[sig], nullptr);
    if (sig != SIGABRT) return;  // the instruction faults again, into the handler before
    // abort(): the handler before runs inside this one. In a container's first process the default action does nothing, and
    // returning into abort() would end in a second fault: exit with abort's status instead
    sigset_t m;
    sigemptyset(&m);
    sigaddset(&m, SIGABRT);
    ::pthread_sigmask(SIG_UNBLOCK, &m, nullptr);
    ::raise(sig);
    ::_exit(128 + sig);
}
void report_crashes(const std::atomic<const char*>* job) {
    g_job = job;
    void* at[4];
    ::backtrace(at, 4);  // loads its library now, not inside the handler
    for (int s : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) {
        struct sigaction a{};
        a.sa_sigaction = on_crash;
        a.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&a.sa_mask);
        ::sigaction(s, &a, &g_before[s]);
    }
}
void ignore_size_limit() { std::signal(SIGXFSZ, SIG_IGN); }

// ---- the line protocol
int protocol_open() {
    const int fd = ::dup(1);  // (kept over a restart: no close-on-exec)
    ::dup2(2, 1);
    return fd;
}
int64_t pipe_write(int fd, const char* p, size_t n) {
    ssize_t r;
    do r = ::write(fd, p, n);
    while (r < 0 && errno == EINTR);
    return r;
}
int64_t pipe_read(int fd, char* p, size_t n) {
    ssize_t r;
    do r = ::read(fd, p, n);
    while (r < 0 && errno == EINTR);
    return r;
}
bool line_read(FILE* f, std::string& line) {
    static thread_local struct Buf { char* p = nullptr; size_t cap = 0; ~Buf() { ::free(p); } } b;
    const ssize_t n = ::getline(&b.p, &b.cap, f);
    line.assign(n > 0 ? b.p : "", n > 0 ? (size_t)n : 0);
    return n > 0;
}

// ---- libraries
const char* const kNvmlFile = "libnvidia-ml.so.1";
void* library_open(const char* name) { return ::dlopen(name, RTLD_NOW | RTLD_LOCAL); }
void* library_symbol(void* lib, const char* name) { return ::dlsym(lib, name); }
std::vector<uintptr_t> own_functions() {
    std::set<uintptr_t> at;
    Dl_info me{};
    if (!::dladdr((const void*)&own_functions, &me) || !me.dli_fname) return {};
    const int fd = file_open(me.dli_fname, kRead);
    FileInfo fi;
    if (fd < 0) return {};
    const char* f = file_info(fd, &fi) ? (const char*)map_read(fd, (size_t)fi.size) : nullptr;
    ::close(fd);
    if (!f) return {};
    const size_t n = (size_t)fi.size;
    const Elf64_Ehdr* eh = (const Elf64_Ehdr*)f;
    if (n > sizeof *eh && memcmp(eh->e_ident, ELFMAG, SELFMAG) == 0 && eh->e_ident[EI_CLASS] == ELFCLASS64 && eh->e_shoff < n &&
        (size_t)eh->e_shnum * sizeof(Elf64_Shdr) <= n - eh->e_shoff) {
        const Elf64_Shdr* sh = (const Elf64_Shdr*)(f + eh->e_shoff);
        for (const Elf64_Shdr* s = sh; s < sh + eh->e_shnum; s++) {
            if ((s->sh_type != SHT_SYMTAB && s->sh_type != SHT_DYNSYM) || s->sh_offset >= n || s->sh_size > n - s->sh_offset) continue;
            const Elf64_Sym* y = (const Elf64_Sym*)(f + s->sh_offset);
            for (const Elf64_Sym* e = y + s->sh_size / sizeof *y; y < e; y++)
                if (ELF64_ST_TYPE(y->st_info) == STT_FUNC && y->st_value && y->st_shndx != SHN_UNDEF) at.insert((uintptr_t)me.dli_fbase + y->st_value);
        }
    }
    map_release(f, n);
    return {at.begin(), at.end()};
}

}  // namespace fc_os
#endif
