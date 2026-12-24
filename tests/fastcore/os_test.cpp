// The system layer (os.hpp) on the machine it was built for: files, locks, replacing, unbuffered reads, mappings, processes, the
// line reader. No card, no model.   fastcore_os_test [a folder to work in]
#include "speedy/fastcore/os.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
using namespace fc_os;
static int bad = 0;
#define IS(x) do { if (!(x)) { std::printf("FAIL line %d: %s (%s)\n", __LINE__, #x, std::strerror(errno)); bad++; } } while (0)

int main(int argc, char** argv) {
    process_begin();
    if (argc > 2 && !std::strcmp(argv[1], "--say")) { std::printf("[%s]\n", argv[2]); return 0; }
    if (argc > 1 && !std::strcmp(argv[1], "--hang")) wait_forever();
    if (argc > 2 && !std::strcmp(argv[1], "--lock")) {  // another process asks for the lock
        const int fd = file_open(argv[2], kRead | kWrite);
        std::printf("%s\n", fd >= 0 && file_lock(fd, false) ? "got" : "refused");
        return 0;
    }
    const std::string self = argv[0], dir = std::string(argc > 1 ? argv[1] : ".") + "/os test \xC3\xA4\xD0\x96\xE4\xB8\xAD/a/b", f = dir + "/one file.bin", g = dir + "/two.bin";
    IS(dir_make(dir)); IS(dir_make(dir)); IS(!file_readable(dir + "/none")); IS(errno == ENOENT);

    constexpr size_t N = 3 << 20;
    unsigned char* a = (unsigned char*)mem_aligned(4096, N), *b = (unsigned char*)mem_aligned(4096, N);
    IS(a && b && ((uintptr_t)a & 4095) == 0);
    for (size_t i = 0; i < N; i++) a[i] = (unsigned char)(i * 2654435761u >> 13);
    // written in order, \n and \r\n included, read back in every way
    int fd = file_open(f, kWrite | kCreate | kEmpty);
    IS(fd >= 0);
    for (size_t o = 0; o < N;) { const int64_t w = file_append(fd, a + o, std::min<size_t>(N - o, 1000003)); IS(w > 0); if (w <= 0) break; o += (size_t)w; }
    IS(file_flush(fd)); IS(file_close(fd) == 0);
    FileInfo fi;
    IS(file_info(f, &fi) && fi.size == (int64_t)N && fi.regular && fi.changed > 1700000000); IS(file_info(dir, &fi) && !fi.regular);
    for (unsigned how : {kRead + 0u, kRead | kUnbuffered}) {
        fd = file_open(f, how);
        if (fd < 0 && (how & kUnbuffered)) { std::printf("(no unbuffered reads on this file system)\n"); continue; }
        IS(fd >= 0); std::memset(b, 0, N);
        std::vector<std::thread> th;  // eight threads, one descriptor
        for (int t = 0; t < 8; t++) th.emplace_back([&, t] { for (size_t o = (size_t)t * 4096; o < N; o += 8 * 4096) if (file_read_at(fd, b + o, 4096, (int64_t)o) != 4096) bad++; });
        for (auto& t : th) t.join();
        IS(std::memcmp(a, b, N) == 0); IS(file_read_at(fd, b, 4096, (int64_t)N) == 0);
        const int d2 = file_dup(fd); file_close(fd); IS(file_read_at(d2, b, 4096, 8192) == 4096 && !std::memcmp(b, a + 8192, 4096)); file_close(d2);
    }
    fd = file_open(f, kRead); const void* m = map_read(fd, N); file_close(fd); IS(m && !std::memcmp(m, a, N));
    map_ahead(m, N, Ahead::Now); map_forget(m, N); IS(!std::memcmp(m, a, N)); map_release(m, N);
    // past 4 GB: reserve or a sparse file, one block at 5 GB
    fd = file_open(g, kRead | kWrite | kCreate | kNewOnly); IS(fd >= 0); const int64_t far = 5ll << 30;
    IS(file_resize(fd, far + 4096)); IS(file_write_at(fd, a, 4096, far) == 4096); IS(file_read_at(fd, b, 4096, far) == 4096 && !std::memcmp(a, b, 4096));
    IS(file_info(fd, &fi) && fi.size == far + 4096); IS(file_resize(fd, 8192)); IS(file_reserve(fd, 16384) == 0); file_close(fd);
    IS(file_open(g, kRead | kWrite | kCreate | kNewOnly) < 0 && errno == EEXIST);
    // a lock keeps another process out, the text under it stays readable; gone once closed
    fd = file_open(g, kRead | kWrite); IS(file_lock(fd, false)); IS(file_write_at(fd, "1234\n", 5, 0) == 5);
    { const char* av[] = {self.c_str(), "--lock", g.c_str(), nullptr}; IS(output_of(av, 20).find("refused") == 0);
      const int r = file_open(g, kRead); char t[5]; IS(file_read_at(r, t, 5, 0) == 5 && !std::memcmp(t, "1234\n", 5)); file_close(r);
      // the holder asks again (gpu_guard.h does): granted, waiting or not; others stay out, and one unlock ends it
      IS(file_lock(fd, false)); IS(file_lock(fd, true)); IS(output_of(av, 20).find("refused") == 0);
      const int o = file_open(g, kRead | kWrite); IS(o >= 0 && !file_lock(o, false) && errno == EWOULDBLOCK); file_close(o);
      file_unlock(fd); IS(output_of(av, 20).find("got") == 0);
      // closed without an unlock: free, and the same number opened again holds nothing by itself
      IS(file_lock(fd, false)); file_close(fd); IS(output_of(av, 20).find("got") == 0);
      fd = file_open(g, kRead | kWrite); IS(output_of(av, 20).find("got") == 0); IS(file_lock(fd, false)); IS(output_of(av, 20).find("refused") == 0); }
    file_close(fd);
    // replaced and removed while a reader holds the old one
    fd = file_open(f, kRead); IS(file_replace(g, f)); IS(file_read_at(fd, b, 4096, 4096) == 4096 && !std::memcmp(b, a + 4096, 4096)); IS(!file_readable(g));
    IS(file_remove(f)); IS(!link_exists(f)); IS(file_read_at(fd, b, 4096, 0) == 4096 && !std::memcmp(b, a, 4096)); file_close(fd);
    std::string tmp = dir + "/t.XXXXXX", tmp2 = tmp; fd = temp_file(tmp); const int fe = temp_file(tmp2); IS(fd >= 0 && fe >= 0 && tmp != tmp2); file_close(fd); file_close(fe);
    std::vector<std::string> names; IS(dir_list(dir, names)); IS(std::count_if(names.begin(), names.end(), [](auto& n) { return n[0] == 't'; }) == 2);
    IS(!dir_list(dir + "/none", names)); IS(!link_dangles(tmp)); IS(!real_path(tmp).empty() && real_path(dir + "/none").empty()); IS(disk_free(dir) > 0); IS(disk_spins(dir) >= -1 && disk_spins(dir) <= 1); IS(disk_spins(dir + "/none") == -1); file_remove(tmp); file_remove(tmp2);
    // memory
    char* z = (char*)zeros_reserve(1 << 22); IS(z && zeros_use(z, 1 << 22) && z[12345] == 0); std::memset(z, 7, 1 << 22); zeros_again(z + 65536, 65536); IS(zeros_use(z + 65536, 65536)); IS(zeros_use(z, 1 << 22)); IS(z[65535] == 7 && z[65536] == 0 && z[131071] == 0 && z[131072] == 7); zeros_release(z, 1 << 22);
    // address space costs nothing until it is used (Windows: 8 GB leave the commit limit alone, 256 MB in use do count)
    { const int64_t c0 = (int64_t)meminfo_kb("CommitLeft"); char* r = (char*)zeros_reserve((size_t)8 << 30); IS(r); const int64_t c1 = (int64_t)meminfo_kb("CommitLeft");
      IS(kWindows ? c0 > 0 && c0 - c1 < (2 << 20) : c0 == 0); IS(zeros_use(r + ((size_t)5 << 30), (size_t)256 << 20)); r[((size_t)5 << 30) + 77] = 1; IS(r[((size_t)5 << 30) + 78] == 0);
      std::printf("may still be committed: %.2f GB, %.2f with 8 GB reserved, %.2f with 256 MB of it in use\n", c0 / 1048576., c1 / 1048576., meminfo_kb("CommitLeft") / 1048576.);
      // a part that does not end on pages: its neighbours stay
      char* u = r + ((size_t)5 << 30); std::memset(u, 9, 65536); zeros_again(u + 4096, 8192); IS(zeros_use(u + 4096, 8192)); IS(u[4095] == 9 && u[4096] == 0 && u[12287] == 0 && u[12288] == 9);
      zeros_release(r, (size_t)8 << 30); }
    IS(meminfo_kb("MemTotal") > 1000000 && meminfo_kb("MemAvailable") > 0 && meminfo_kb("MemAvailable") <= meminfo_kb("MemTotal")); IS(!mem_nodes().empty()); mem_free(a); mem_free(b);
    // processes: arguments arrive as given, the deadline holds
    { const char* av[] = {self.c_str(), "--say", "two words \"q\" back\\ \xC3\xA4", nullptr}; const std::string s = output_of(av, 20); IS(s.find("[two words \"q\" back\\ \xC3\xA4]") == 0);
      const char* hang[] = {self.c_str(), "--hang", nullptr}; const auto t0 = std::chrono::steady_clock::now(); IS(output_of(hang, 0.5).empty());
      IS(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)); }
    IS(process_state(process_number()) == Other::Runs); IS(process_name(process_number()).find("fastcore_os") != std::string::npos); IS(process_state(0x7ffffff0) == Other::Unseen); IS(!process_memory().empty());
    env_put("FC_OS_TEST", "x y"); { const auto e = env_all(); IS(std::count(e.begin(), e.end(), "FC_OS_TEST=x y") == 1); IS(!std::strcmp(std::getenv("FC_OS_TEST"), "x y")); }
    IS(command_line().find(argv[0]) == 0); IS(library_open("no such library") == nullptr);
    const std::string lf = dir + "/lines.txt"; fd = file_open(lf, kWrite | kCreate); const std::string text = std::string(10000, 'q') + "\nsecond\nlast"; file_append(fd, text.data(), text.size()); file_close(fd);
    if (FILE* h = std::fopen(lf.c_str(), "rb")) { std::string l; IS(line_read(h, l) && l.size() == 10001); IS(line_read(h, l) && l == "second\n"); IS(line_read(h, l) && l == "last"); IS(!line_read(h, l)); std::fclose(h); } else IS(!"fopen with other letters");
    file_remove(lf);
    std::printf(bad ? "%d checks failed\n" : "os: all checks passed\n", bad);
    return bad ? 1 : 0;
}
