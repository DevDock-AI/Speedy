// os.hpp on Windows 10 1809 and later. Paths arrive in UTF-8 and go to the wide calls; a descriptor is the C runtime's number
// for a handle of ours, always binary. Files that are only read, or opened unbuffered, are opened for overlapped calls: many
// threads then read one descriptor at once, as with pread (src/platform/direct_file.cpp, src/dsv41/ds4_os.hpp do the same).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <intrin.h>
#include <psapi.h>
#include <shellapi.h>
#include <timeapi.h>
#include <winioctl.h>
#include <tlhelp32.h>

#include "speedy/fastcore/host_rule.h"
#include "speedy/fastcore/os.hpp"

#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <set>
#ifdef _MSC_VER
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "psapi.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "winmm.lib")
#endif

namespace fc_os {

static std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)std::max(n, 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
static std::string utf8(const wchar_t* w, int len = -1) {
    if (len < 0) len = (int)wcslen(w);
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr);
    std::string s((size_t)std::max(n, 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w, len, s.data(), n, nullptr, nullptr);
    return s;
}
// a path for the wide calls; one near the old 260-character limit as \\?\C:\...
static std::wstring path_of(const std::string& s) {
    std::wstring w = wide(s);
    if (w.size() < 240 || w.compare(0, 4, L"\\\\?\\") == 0) return w;
    const DWORD n = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
    std::wstring f(n, L'\0');
    f.resize(GetFullPathNameW(w.c_str(), n, f.data(), nullptr));
    return f.compare(0, 2, L"\\\\") == 0 ? L"\\\\?\\UNC" + f.substr(1) : L"\\\\?\\" + f;
}
static int reason(DWORD e) {
    switch (e) {
        case ERROR_FILE_NOT_FOUND: case ERROR_PATH_NOT_FOUND: case ERROR_INVALID_NAME: case ERROR_BAD_NETPATH: return ENOENT;
        case ERROR_ACCESS_DENIED: case ERROR_SHARING_VIOLATION: case ERROR_WRITE_PROTECT: return EACCES;
        case ERROR_LOCK_VIOLATION: case ERROR_IO_PENDING: return EWOULDBLOCK;
        case ERROR_FILE_EXISTS: case ERROR_ALREADY_EXISTS: return EEXIST;
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: return ENOSPC;
        case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: case ERROR_COMMITMENT_LIMIT: case ERROR_NO_SYSTEM_RESOURCES: return ENOMEM;
        case ERROR_TOO_MANY_OPEN_FILES: return EMFILE;
        case ERROR_INVALID_PARAMETER: case ERROR_INVALID_HANDLE: return EINVAL;
        case ERROR_BROKEN_PIPE: case ERROR_NO_DATA: return EPIPE;
        default: return EIO;
    }
}
static bool ok(BOOL r) {
    if (!r) errno = reason(GetLastError());
    return r != 0;
}
static HANDLE handle(int fd) { return (HANDLE)_get_osfhandle(fd); }

// ---- files
int file_open(const std::string& path, unsigned how) {
    const bool reads = (how & kRead) || !(how & kWrite);
    const DWORD access = (reads ? GENERIC_READ : 0) | (how & kWrite ? GENERIC_WRITE : 0);
    const DWORD make = how & kNewOnly ? CREATE_NEW : how & kCreate ? (how & kEmpty ? CREATE_ALWAYS : OPEN_ALWAYS) : how & kEmpty ? TRUNCATE_EXISTING : OPEN_EXISTING;
    DWORD flags = FILE_ATTRIBUTE_NORMAL;
    if (how & kUnbuffered) flags |= FILE_FLAG_NO_BUFFERING;
    if ((how & kUnbuffered) || !(how & kWrite)) flags |= FILE_FLAG_OVERLAPPED;
    // (delete sharing: a file others still read can be replaced and removed, as on Linux)
    const HANDLE h = CreateFileW(path_of(path).c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, make, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) { errno = reason(GetLastError()); return -1; }
    const int fd = _open_osfhandle((intptr_t)h, _O_BINARY | _O_NOINHERIT | (how & kWrite ? 0 : _O_RDONLY));
    if (fd < 0) CloseHandle(h);
    return fd;
}
// The descriptors that hold a lock. LockFileEx refuses a second lock also to the handle that has the first one, where flock
// grants it (os.hpp: file_lock). Never destroyed: files are still closed while the process ends
struct Held {
    std::mutex mu;
    std::set<int> fds;
    bool has(int fd) { std::lock_guard<std::mutex> l(mu); return fds.count(fd) != 0; }
    void add(int fd) { std::lock_guard<std::mutex> l(mu); fds.insert(fd); }
    void drop(int fd) { std::lock_guard<std::mutex> l(mu); fds.erase(fd); }
};
static Held& held() {
    static Held& h = *new Held;
    return h;
}
int file_close(int fd) {
    held().drop(fd);  // (before the number can be given out again)
    return _close(fd);
}
int file_dup(int fd) { return _dup(fd); }

static int64_t at_offset(int fd, void* p, size_t n, int64_t at, bool write) {
    struct Event {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Event() { if (h) CloseHandle(h); }
    };
    static thread_local Event ev;
    const HANDLE h = handle(fd);
    OVERLAPPED o{};
    o.Offset = (DWORD)((uint64_t)at & 0xffffffffu);
    o.OffsetHigh = (DWORD)((uint64_t)at >> 32);
    o.hEvent = ev.h;
    const DWORD ask = (DWORD)std::min<size_t>(n, (size_t)1 << 30);
    DWORD got = 0;
    if (!(write ? WriteFile(h, p, ask, nullptr, &o) : ReadFile(h, p, ask, nullptr, &o))) {
        const DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) return 0;
        if (e != ERROR_IO_PENDING) { errno = reason(e); return -1; }
    }
    if (!GetOverlappedResult(h, &o, &got, TRUE)) {
        const DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) return 0;
        errno = reason(e);
        return -1;
    }
    return got;
}
int64_t file_read_at(int fd, void* to, size_t n, int64_t at) { return at_offset(fd, to, n, at, false); }
int64_t file_write_at(int fd, const void* from, size_t n, int64_t at) { return at_offset(fd, const_cast<void*>(from), n, at, true); }
int64_t file_append(int fd, const void* from, size_t n) {
    DWORD got = 0;
    return ok(WriteFile(handle(fd), from, (DWORD)std::min<size_t>(n, (size_t)1 << 30), &got, nullptr)) ? (int64_t)got : -1;
}
bool file_flush(int fd, bool) { return ok(FlushFileBuffers(handle(fd))); }
bool file_flush(FILE* f) { return fflush(f) == 0 && file_flush(_fileno(f)); }
bool file_resize(int fd, int64_t bytes) {
    FILE_END_OF_FILE_INFO i;
    i.EndOfFile.QuadPart = bytes;
    return ok(SetFileInformationByHandle(handle(fd), FileEndOfFileInfo, &i, sizeof i));
}
int file_reserve(int fd, int64_t bytes) {
    FILE_ALLOCATION_INFO a;
    a.AllocationSize.QuadPart = bytes;
    if (!SetFileInformationByHandle(handle(fd), FileAllocationInfo, &a, sizeof a)) return reason(GetLastError());
    return file_resize(fd, bytes) ? 0 : errno;
}
// Windows locks keep others from the locked bytes: one far past any content, so that the holder's name stays readable
static OVERLAPPED lock_place() {
    OVERLAPPED o{};
    o.OffsetHigh = 0x40000000u;
    return o;
}
bool file_lock(int fd, bool wait) {
    if (held().has(fd)) return true;
    OVERLAPPED o = lock_place();
    o.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    DWORD n = 0;
    BOOL r = LockFileEx(handle(fd), LOCKFILE_EXCLUSIVE_LOCK | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY), 0, 1, 0, &o);
    if (!r && GetLastError() == ERROR_IO_PENDING) r = GetOverlappedResult(handle(fd), &o, &n, TRUE);
    const DWORD e = r ? 0 : GetLastError();
    if (o.hEvent) CloseHandle(o.hEvent);
    if (!r) errno = reason(e);
    else held().add(fd);
    return r != 0;
}
void file_unlock(int fd) {
    held().drop(fd);
    OVERLAPPED o = lock_place();
    (void)UnlockFileEx(handle(fd), 0, 1, 0, &o);
}
void file_forget(int, int64_t, int64_t) {}  // (no such request here; what must not be cached is opened unbuffered)
int64_t file_in_memory(int, const void*, size_t) { return -1; }

static int64_t unix_seconds(const FILETIME& t) {
    const int64_t v = (int64_t)(((uint64_t)t.dwHighDateTime << 32) | t.dwLowDateTime);  // 100 ns since 1601
    return v / 10000000 - 11644473600ll;
}
static bool info_of(HANDLE h, FileInfo* out) {
    BY_HANDLE_FILE_INFORMATION i;
    if (!ok(GetFileInformationByHandle(h, &i))) return false;
    out->size = (int64_t)(((uint64_t)i.nFileSizeHigh << 32) | i.nFileSizeLow);
    out->changed = unix_seconds(i.ftLastWriteTime);
    out->regular = !(i.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && GetFileType(h) == FILE_TYPE_DISK;
    return true;
}
bool file_info(const std::string& path, FileInfo* out) {
    // (backup semantics: folders too; links are followed)
    const HANDLE h = CreateFileW(path_of(path).c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) { errno = reason(GetLastError()); return false; }
    const bool r = info_of(h, out);
    CloseHandle(h);
    return r;
}
bool file_info(int fd, FileInfo* out) { return info_of(handle(fd), out); }
bool file_readable(const std::string& path) {
    const int fd = file_open(path, kRead);
    if (fd < 0) return false;
    file_close(fd);
    return true;
}
bool link_exists(const std::string& path) { return GetFileAttributesW(path_of(path).c_str()) != INVALID_FILE_ATTRIBUTES; }
bool link_dangles(const std::string& path) {
    const DWORD a = GetFileAttributesW(path_of(path).c_str());  // (of the link itself)
    FileInfo i;
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_REPARSE_POINT) && !file_info(path, &i);
}
// Replacing and removing as on Linux: the name changes at once, open readers keep the old content. File systems without it
// (FAT, some network shares) get the plain calls
static HANDLE for_delete(const std::wstring& p) {
    return CreateFileW(p.c_str(), DELETE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                       FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
}
bool file_replace(const std::string& from, const std::string& to) {
    const std::wstring a = path_of(from), b = path_of(to);
    const HANDLE h = for_delete(a);
    if (h != INVALID_HANDLE_VALUE) {
        std::vector<char> mem(sizeof(FILE_RENAME_INFO) + (b.size() + 1) * sizeof(wchar_t));
        FILE_RENAME_INFO* r = reinterpret_cast<FILE_RENAME_INFO*>(mem.data());
        constexpr DWORD kReplace = 1, kPosix = 2;  // FILE_RENAME_FLAG_...
        const DWORD fl = kReplace | kPosix;
        memcpy(mem.data(), &fl, sizeof fl);  // (the union's Flags member, absent from older SDKs' structure)
        r->FileNameLength = (DWORD)(b.size() * sizeof(wchar_t));
        memcpy(r->FileName, b.c_str(), (b.size() + 1) * sizeof(wchar_t));
        const BOOL done = SetFileInformationByHandle(h, (FILE_INFO_BY_HANDLE_CLASS)22 /* FileRenameInfoEx */, r, (DWORD)mem.size());
        CloseHandle(h);
        if (done) return true;
    }
    return ok(MoveFileExW(a.c_str(), b.c_str(), MOVEFILE_REPLACE_EXISTING));
}
bool file_remove(const std::string& path) {
    const std::wstring p = path_of(path);
    const HANDLE h = for_delete(p);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD fl = 1 | 2 | 16;  // FILE_DISPOSITION_FLAG_: delete, POSIX semantics, also a read-only file
        const BOOL done = SetFileInformationByHandle(h, (FILE_INFO_BY_HANDLE_CLASS)21 /* FileDispositionInfoEx */, &fl, sizeof fl);
        CloseHandle(h);
        if (done) return true;
    }
    return ok(DeleteFileW(p.c_str()));
}
void file_used(const std::string& path) {
    const HANDLE h = CreateFileW(path_of(path).c_str(), FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return;
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    (void)SetFileTime(h, nullptr, &now, &now);
    CloseHandle(h);
}
int temp_file(std::string& path) {
    if (path.size() < 6) { errno = EINVAL; return -1; }
    for (int i = 0; i < 100; i++) {
        uint64_t x = GetTickCount64() ^ ((uint64_t)GetCurrentProcessId() << 20) ^ __rdtsc() ^ (uint64_t)i * 0x9e3779b97f4a7c15ull;
        for (size_t k = path.size() - 6; k < path.size(); k++, x /= 36) path[k] = "0123456789abcdefghijklmnopqrstuvwxyz"[x % 36];
        const int fd = file_open(path, kWrite | kCreate | kNewOnly);
        if (fd >= 0 || errno != EEXIST) return fd;
    }
    return -1;
}
std::string real_path(const std::string& path) {
    const HANDLE h = CreateFileW(path_of(path).c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) { errno = reason(GetLastError()); return ""; }
    std::wstring w(GetFinalPathNameByHandleW(h, nullptr, 0, 0), L'\0');
    if (!w.empty()) w.resize(std::min<size_t>(w.size(), GetFinalPathNameByHandleW(h, w.data(), (DWORD)w.size(), 0)));
    CloseHandle(h);
    if (w.compare(0, 8, L"\\\\?\\UNC\\") == 0) w = L"\\" + w.substr(7);
    else if (w.compare(0, 4, L"\\\\?\\") == 0) w = w.substr(4);
    return utf8(w.c_str());
}
bool dir_list(const std::string& path, std::vector<std::string>& names) {
    WIN32_FIND_DATAW d;
    const HANDLE h = FindFirstFileW(path_of(path + "\\*").c_str(), &d);
    if (h == INVALID_HANDLE_VALUE) { errno = reason(GetLastError()); return false; }
    do names.push_back(utf8(d.cFileName));
    while (FindNextFileW(h, &d));
    FindClose(h);
    return true;
}
bool dir_make(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path p(wide(path));
    std::filesystem::create_directories(p, ec);
    if (std::filesystem::is_directory(p, ec)) return true;
    errno = ec ? reason((DWORD)ec.value()) : ENOENT;
    return false;
}
void dir_flush(const std::string&) {}  // (NTFS logs names itself)
double disk_free(const std::string& path) {
    ULARGE_INTEGER mine;
    return GetDiskFreeSpaceExW(path_of(path).c_str(), &mine, nullptr, nullptr) ? (double)mine.QuadPart : -1;
}
int disk_spins(const std::string& path) {
    wchar_t root[1024], vol[64];
    if (GetFileAttributesW(path_of(path).c_str()) == INVALID_FILE_ATTRIBUTES) return -1;  // (the drive of a missing folder would answer)
    if (!GetVolumePathNameW(path_of(path).c_str(), root, 1024) || !GetVolumeNameForVolumeMountPointW(root, vol, 64)) return -1;
    std::wstring v = vol;  // (\\?\Volume{...}\: without the last backslash it names the volume, not its root folder)
    if (!v.empty() && v.back() == L'\\') v.pop_back();
    const HANDLE h = CreateFileW(v.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    STORAGE_PROPERTY_QUERY q{};
    q.PropertyId = StorageDeviceSeekPenaltyProperty;
    q.QueryType = PropertyStandardQuery;
    DEVICE_SEEK_PENALTY_DESCRIPTOR d{};
    DWORD n = 0;
    const BOOL ok = DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, &d, sizeof d, &n, nullptr);
    CloseHandle(h);
    return ok && n >= sizeof d ? (d.IncursSeekPenalty ? 1 : 0) : -1;
}
std::string cache_home() {
    for (const wchar_t* v : {L"LOCALAPPDATA", L"USERPROFILE"}) {
        wchar_t b[1024];
        const DWORD n = GetEnvironmentVariableW(v, b, 1024);
        if (n > 0 && n < 1024) return utf8(b, (int)n);
    }
    return "";
}

// ---- memory
void* mem_aligned(size_t align, size_t n) { return _aligned_malloc(n, align); }
void mem_free(void* p) { _aligned_free(p); }
size_t mem_page() {
    static const size_t p = [] { SYSTEM_INFO s; GetSystemInfo(&s); return (size_t)s.dwPageSize; }();
    return p;
}
void mem_big_pages(void*, size_t, bool) {}  // (large pages need a right that users do not have)
void mem_drop(void*, size_t) {}             // (mem_free gives it all back)
void mem_on_nodes(void*, size_t, const std::vector<int>&) {}
std::vector<int> mem_nodes() { return {0}; }  // (the system places pages by the thread that touches them first)
void heap_trim() { (void)_heapmin(); }
// (committed memory counts against the commit limit whether it is touched or not: only the parts in use are)
void* zeros_reserve(size_t n) { return VirtualAlloc(nullptr, n, MEM_RESERVE, PAGE_READWRITE); }
bool zeros_use(void* p, size_t n) { return !n || ok(VirtualAlloc(p, n, MEM_COMMIT, PAGE_READWRITE) != nullptr); }
void zeros_again(void* p, size_t n) {
    // whole pages go back; the rest of a page at either end may belong to a neighbour that is in use
    const uintptr_t pg = mem_page(), a = (uintptr_t)p, z = a + n, a1 = (a + pg - 1) / pg * pg, z1 = z / pg * pg;
    if (a1 >= z1) { memset(p, 0, n); return; }
    memset(p, 0, a1 - a);
    memset((void*)z1, 0, z - z1);
    if (!VirtualFree((void*)a1, z1 - a1, MEM_DECOMMIT)) memset((void*)a1, 0, z1 - a1);
}
void zeros_release(void* p, size_t) { (void)VirtualFree(p, 0, MEM_RELEASE); }
const void* map_read(int fd, size_t n) {
    const HANDLE m = CreateFileMappingW(handle(fd), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { errno = reason(GetLastError()); return nullptr; }
    const void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, n);
    if (!p) errno = reason(GetLastError());
    CloseHandle(m);  // (the view keeps it)
    return p;
}
void map_release(const void* p, size_t) { (void)UnmapViewOfFile(p); }
void map_ahead(const void* p, size_t n, Ahead a) {
    if (a == Ahead::Random) return;
    WIN32_MEMORY_RANGE_ENTRY r{const_cast<void*>(p), n};
    (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
    if (a != Ahead::Now) return;
    volatile const char* c = (volatile const char*)p;
    for (size_t o = 0; o < n; o += 4096) (void)c[o];
}
void map_forget(const void* p, size_t n, bool) { (void)VirtualUnlock(const_cast<void*>(p), n); }  // (pages that are not locked leave the working set)
bool map_in_memory(const void*, size_t, std::vector<unsigned char>&) { return false; }

uint64_t meminfo_kb(const char* key) {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    PERFORMANCE_INFORMATION p{};
    p.cb = sizeof p;
    if (!GlobalMemoryStatusEx(&m) || !GetPerformanceInfo(&p, sizeof p)) return 0;
    const uint64_t page = p.PageSize, swap_all = (uint64_t)p.CommitLimit * page - std::min<uint64_t>((uint64_t)p.CommitLimit * page, m.ullTotalPhys);
    const auto is = [&](const char* k) { return strcmp(key, k) == 0; };
    if (is("MemTotal")) return m.ullTotalPhys >> 10;
    // (also bounded by what may still be committed: allocations fail there although pages are free)
    if (is("MemAvailable")) return fc_hostrule::usable(m.ullAvailPhys, m.ullAvailPageFile) >> 10;
    if (is("CommitLeft")) return m.ullAvailPageFile >> 10;
    if (is("MemFree")) return m.ullAvailPhys >> 10;
    if (is("Cached")) return (uint64_t)p.SystemCache * page >> 10;
    if (is("SwapTotal") || is("SwapFree")) return swap_all >> 10;
    return 0;
}
std::string memory_report() {
    const DWORD e = GetLastError();
    SIZE_T lo = 0, hi = 0;
    DWORD fl = 0;
    PROCESS_MEMORY_COUNTERS_EX c{};
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    (void)GetProcessWorkingSetSizeEx(GetCurrentProcess(), &lo, &hi, &fl);
    (void)GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&c, sizeof c);
    (void)GlobalMemoryStatusEx(&m);
    char b[320];
    snprintf(b, sizeof b, "working set %.1f GB (limits %.1f to %.1f), committed %.1f GB; system: %.1f GB RAM free, %.1f GB may still be committed; last error %lu",
             c.WorkingSetSize / 1e9, lo / 1e9, hi / 1e9, c.PrivateUsage / 1e9, m.ullAvailPhys / 1e9, m.ullAvailPageFile / 1e9, e);
    return b;
}
double card_host_budget(const char* luid) {
    IDXGIFactory4* f = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f))) return 0;
    LUID id;
    memcpy(&id, luid, sizeof id);
    double bytes = 0;
    IDXGIAdapter3* a = nullptr;
    if (SUCCEEDED(f->EnumAdapterByLuid(id, __uuidof(IDXGIAdapter3), (void**)&a))) {
        DXGI_QUERY_VIDEO_MEMORY_INFO v{};
        if (SUCCEEDED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &v))) bytes = (double)v.Budget;
        a->Release();
    }
    f->Release();
    return bytes;
}

// ---- threads and time
void nap_ms(int ms) { Sleep((DWORD)std::max(ms, 0)); }
void wait_forever() { for (;;) Sleep(INFINITE); }
uint64_t thread_number() { return GetCurrentThreadId(); }
int processor_cores() {
    DWORD n = 0;
    (void)GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
    std::vector<char> b(n);
    int cores = 0;
    if (n && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)b.data(), &n))
        for (DWORD at = 0; at < n; at += ((const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(b.data() + at))->Size) cores++;
    return std::max(cores, 1);
}

// ---- the process
void process_begin() {
    (void)timeBeginPeriod(1);  // sleeps end within about 1 ms instead of 15.6
    (void)SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);  // (a crash ends it: no dialog waits for a click)
    // a busy process without a window is slowed down as background work otherwise
    PROCESS_POWER_THROTTLING_STATE t{};
    t.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    t.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    (void)SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &t, sizeof t);
}
unsigned process_number() { return GetCurrentProcessId(); }
void leave(int code) {  // (not _exit: it runs every library's detach, where the CUDA driver can wait for a stuck card)
    fflush(stdout);
    fflush(stderr);
    TerminateProcess(GetCurrentProcess(), (UINT)code);
    for (;;) Sleep(INFINITE);
}
void env_put(const char* name, const std::string& value) { (void)_putenv_s(name, value.c_str()); }  // (the C runtime's copy and the process's)
std::vector<std::string> env_all() {
    std::vector<std::string> v;
    wchar_t* all = GetEnvironmentStringsW();
    for (const wchar_t* e = all; e && *e; e += wcslen(e) + 1)
        if (*e != L'=') v.push_back(utf8(e));  // (=C: and the like are the shell's)
    if (all) FreeEnvironmentStringsW(all);
    return v;
}
std::string command_line() {
    int n = 0;
    std::string s;
    wchar_t** a = CommandLineToArgvW(GetCommandLineW(), &n);
    for (int i = 0; a && i < n; i++) s += utf8(a[i]) + '\0';
    if (a) LocalFree(a);
    return s;
}
bool restart(std::vector<std::string>, std::vector<std::string>) {  // a process cannot become another one here, and the server watches this one
    errno = ENOSYS;
    return false;
}
static std::wstring quoted(const std::string& a) {  // one argument as CommandLineToArgvW reads it back
    std::wstring w = wide(a), o;
    if (!w.empty() && w.find_first_of(L" \t\"") == std::wstring::npos) return w;
    size_t slashes = 0;
    o = L"\"";
    for (wchar_t c : w) {
        if (c == L'"') o.append(slashes + 1, L'\\');
        slashes = c == L'\\' ? slashes + 1 : 0;
        o += c;
    }
    return o.append(slashes, L'\\') + L"\"";
}
std::string output_of(const char* const argv[], double timeout_s) {
    std::string out;
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return out;
    (void)SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    const HANDLE nul = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    std::wstring cmd;
    for (int i = 0; argv[i]; i++) cmd += (i ? L" " : L"") + quoted(argv[i]);
    // only these two handles go to the child: it must not keep our protocol pipe open
    HANDLE pass[2] = {wr, nul};
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> mem(size);
    STARTUPINFOEXW si{};
    si.lpAttributeList = (LPPROC_THREAD_ATTRIBUTE_LIST)mem.data();
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = si.StartupInfo.hStdError = nul;
    si.StartupInfo.hStdOutput = wr;
    PROCESS_INFORMATION pi{};
    bool run = InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &size) != 0;
    if (run) {
        run = UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, pass, sizeof pass, nullptr, nullptr) &&
              CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr, &si.StartupInfo, &pi);
        DeleteProcThreadAttributeList(si.lpAttributeList);
    }
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (run) {
        const uint64_t until = GetTickCount64() + (uint64_t)(timeout_s * 1000);
        for (;;) {
            DWORD there = 0, n = 0;
            if (!PeekNamedPipe(rd, nullptr, 0, nullptr, &there, nullptr)) break;  // (the child closed it)
            if (there) {
                char b[512];
                if (!ReadFile(rd, b, (DWORD)std::min<size_t>(there, sizeof b), &n, nullptr) || !n) break;
                out.append(b, n);
            } else if (GetTickCount64() >= until) break;
            else Sleep(5);
        }
        if (WaitForSingleObject(pi.hProcess, 0) != WAIT_OBJECT_0) TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    CloseHandle(rd);
    return out;
}
bool debugged() { return IsDebuggerPresent() != 0; }
static std::wstring program_of(unsigned pid) {
    std::wstring w;
    if (const HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)) {
        wchar_t b[2048];
        DWORD n = 2048;
        if (QueryFullProcessImageNameW(h, 0, b, &n)) w.assign(b, n);
        CloseHandle(h);
    }
    return w;
}
std::string process_name(unsigned pid) {
    const std::wstring w = program_of(pid);
    return utf8(w.substr(w.find_last_of(L'\\') + 1).c_str());
}
Other process_state(unsigned pid) {
    const HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED ? Other::Runs : Other::Unseen;
    const DWORD r = WaitForSingleObject(h, 0);
    CloseHandle(h);
    return r == WAIT_OBJECT_0 ? Other::Ends : Other::Runs;
}
bool process_maps(unsigned pid, const char* word) { return utf8(program_of(pid).c_str()).find(word) != std::string::npos; }
std::string process_space() { return "windows"; }
std::vector<Resident> process_memory() {
    std::vector<Resident> v;
    const HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (s == INVALID_HANDLE_VALUE) return v;
    PROCESSENTRY32W e{};
    e.dwSize = sizeof e;
    for (BOOL more = Process32FirstW(s, &e); more; more = Process32NextW(s, &e)) {
        const HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, e.th32ProcessID);
        if (!h) continue;
        PROCESS_MEMORY_COUNTERS c{};
        if (GetProcessMemoryInfo(h, &c, sizeof c)) v.push_back({c.WorkingSetSize >> 10, std::to_string(e.th32ProcessID) + " " + utf8(e.szExeFile)});
        CloseHandle(h);
    }
    CloseHandle(s);
    return v;
}

// ---- crashes: what ran and the stack as module + offset, then the handler before
static const std::atomic<const char*>* g_job = nullptr;
static LPTOP_LEVEL_EXCEPTION_FILTER g_before = nullptr;
static void crash_lines(const char* what, const void* at) {
    static std::atomic_flag once = ATOMIC_FLAG_INIT;
    if (once.test_and_set()) return;
    const char* job = g_job ? g_job->load() : nullptr;
    char b[512];
    const auto say = [&](int n) { DWORD w; if (n > 0) WriteFile(GetStdHandle(STD_ERROR_HANDLE), b, (DWORD)std::min<int>(n, sizeof b - 1), &w, nullptr); };
    say(snprintf(b, sizeof b, "\nfastcore: %s at address %p in thread %lu; engine job: %s\nnative stack (module + offset):\n", what, at, GetCurrentThreadId(), job ? job : "none"));
    void* f[64];
    for (USHORT i = 0, n = CaptureStackBackTrace(0, 64, f, nullptr); i < n; i++) {
        HMODULE m = nullptr;
        char name[MAX_PATH] = "?";
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)f[i], &m)) GetModuleFileNameA(m, name, MAX_PATH);
        say(snprintf(b, sizeof b, "  %s + 0x%llx\n", name, (unsigned long long)((uintptr_t)f[i] - (uintptr_t)m)));
    }
}
static LONG WINAPI on_crash(EXCEPTION_POINTERS* e) {
    char what[64];
    snprintf(what, sizeof what, "exception 0x%08lx", e->ExceptionRecord->ExceptionCode);
    crash_lines(what, e->ExceptionRecord->ExceptionAddress);
    return g_before ? g_before(e) : EXCEPTION_EXECUTE_HANDLER;
}
void report_crashes(const std::atomic<const char*>* job) {
    g_job = job;
    g_before = SetUnhandledExceptionFilter(on_crash);
    std::signal(SIGABRT, [](int) { crash_lines("abort()", nullptr); leave(134); });  // (the status a shell reports on Linux)
}
void ignore_size_limit() {}

// ---- the line protocol: binary, or every \n would leave as \r\n
int protocol_open() {
    const int fd = _dup(1);
    _dup2(2, 1);
    (void)SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE));
    (void)_setmode(fd, _O_BINARY);
    (void)_setmode(0, _O_BINARY);
    return fd;
}
int64_t pipe_write(int fd, const char* p, size_t n) { return _write(fd, p, (unsigned)std::min<size_t>(n, 1 << 20)); }
int64_t pipe_read(int fd, char* p, size_t n) { return _read(fd, p, (unsigned)std::min<size_t>(n, 1 << 20)); }
bool line_read(FILE* f, std::string& line) {
    line.clear();
    char b[4096];
    while (fgets(b, sizeof b, f)) {
        line += b;
        if (line.back() == '\n') break;
    }
    return !line.empty();
}

// ---- libraries
const char* const kNvmlFile = "nvml.dll";
void* library_open(const char* name) { return (void*)LoadLibraryExW(wide(name).c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); }  // (the driver's: never one beside the model)
void* library_symbol(void* lib, const char* name) { return (void*)GetProcAddress((HMODULE)lib, name); }
std::vector<uintptr_t> own_functions() { return {}; }  // (a program file names no functions here)

}  // namespace fc_os
#endif
