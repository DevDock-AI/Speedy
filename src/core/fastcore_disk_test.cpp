// The conversation files of the fast core never take a disk below the bytes that must stay free.
#include "speedy/fastcore/disk_tier_file.h"
#include "speedy/fastcore/kv_disk.h"

#include <cstdio>
#include <string>
#include <vector>

static int bad = 0;
#define EXPECT(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); ++bad; } } while (0)

static kvd::Job job(const std::string& path, const std::vector<char>& data, uint64_t keep) {
    kvd::Job j;
    j.path = path;
    j.keep_free = keep;
    j.m.fp = "test";
    j.m.toks = {1, 2, 3};
    j.m.kv_n = 3;
    j.m.ng = 1;
    kvd::BlobMeta b;
    b.kind = kvd::KV_SEG;
    b.b = 3;
    b.size.push_back(data.size());
    j.m.blobs.push_back(b);
    j.ptr.push_back({data.data()});
    return j;
}

int main() {
    namespace fs = std::filesystem;
    const fs::path d = fs::temp_directory_path() / ("speedy-disk-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(d);
    const std::string p = (d / "a.qfk").string();
    const std::vector<char> data(3 << 20, 'x');
    const uint64_t gb = 1ull << 30, left = kvd::disk_space(p, false);
    EXPECT(left > 0 && left <= kvd::disk_space(p, true));
    EXPECT(kvd::disk_space("/no/such/place/a.qfk", false) == 0);

    int err = 0;
    auto full = job(p, data, left + gb);              // more must stay free than there is
    EXPECT(!kvd::write_file(full, nullptr, err) && err == ENOSPC);
    EXPECT(fs::is_empty(d));
    err = 0;
    auto fits = job(p, data, 0);
    EXPECT(kvd::write_file(fits, nullptr, err) && err == 0);
    EXPECT(fs::exists(p) && fs::file_size(p) > data.size() && !fs::exists(p + ".part"));

    // a write cut short by the end of the program: the next start removes only that file
    for (const char* n : {"b.qfk.part", "c.qfk.part", "notes.part", ".qfk.lock"}) std::fclose(std::fopen((d / n).string().c_str(), "w"));
    EXPECT(kvd::remove_unfinished(d.string()) == 2);
    EXPECT(!fs::exists(d / "b.qfk.part") && !fs::exists(d / "c.qfk.part"));
    EXPECT(fs::exists(p) && fs::exists(d / "notes.part") && fs::exists(d / ".qfk.lock"));
    EXPECT(kvd::remove_unfinished(d.string()) == 0 && kvd::remove_unfinished("/no/such/place") == 0);

    EXPECT(kvd::default_keep_free(0) == 20 * gb);
    EXPECT(kvd::default_keep_free(100 * gb) == 20 * gb);
    EXPECT(kvd::default_keep_free(1000 * gb) == 50 * gb);
    EXPECT(kvd::default_keep_free(8000 * gb) == 100 * gb);
    // the line while a prompt is read: none for a quick one, then one per 5 s; a decode step or a long pause starts again
    {
        fc_disktier::PromptProgress g;
        double t = 100;
        long long b = 7000000000;  // (read before this prompt)
        int said = 0;
        std::string s;
        for (int batch = 0; batch < 3; batch++)
            for (int li = 0; li < 40; li++, t += 0.25, b += 50000000) {  // 10 s and 2 GB per batch
                const std::string x = g.gate(t, b, li, 40, 512);
                if (!x.empty()) said++, s = x;
                if (t < 105) EXPECT(x.empty());
                if (t == 105) EXPECT(x == "reading a prompt for 5 s: 0 tokens done, the next 512 at layer 21 of 40; 1.0 GB from the disk (200 MB/s)");
            }
        EXPECT(said == 5);
        EXPECT(s == "reading a prompt for 25 s: 1024 tokens done, the next 512 at layer 21 of 40; 5.0 GB from the disk (200 MB/s)");
        g.end();
        EXPECT(g.gate(t + 6, b, 0, 40, 9).empty() && g.gate(t + 10, b, 1, 40, 9).empty());
        EXPECT(g.gate(t + 11, b, 2, 40, 9).find("for 5 s: 0 tokens done, the next 9 at layer 3 of 40; 0.0 GB") != std::string::npos);
        EXPECT(g.gate(t + 400, b, 3, 40, 9).empty());
    }
    fs::remove_all(d);
    std::printf("fastcore_disk_test: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
