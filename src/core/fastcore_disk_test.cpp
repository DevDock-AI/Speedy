// The conversation files of the fast core never take a disk below the bytes that must stay free.
#include "speedy/fastcore/disk_tier_file.h"
#include "speedy/fastcore/kv_disk.h"

#include <cstdio>
#include <cstring>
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

// Without a copy in host memory (an archive budget of 0): written from where the rows lie, the file is the one that the archive's
// copy gives, byte for byte, and only the one small buffer is host memory. "Cards" are plain memory here
static void direct(const std::filesystem::path& d) {
    auto bytes = [](const std::filesystem::path& p) { std::string s; if (FILE* f = std::fopen(p.string().c_str(), "rb")) { char b[65536]; for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) s.append(b, n); std::fclose(f); } return s; };
    // two cards; the rows in several pieces, the state in odd sizes
    const std::vector<std::vector<std::vector<size_t>>> sizes = {{{100000, 8, 77, 40000}, {65536, 1}}, {{12345}, {0, 7, 31, 1 << 20}}};
    std::vector<std::vector<std::vector<std::vector<char>>>> card(2);
    kvd::Job j;
    j.path = (d / "copy.qfk").string();
    j.m.fp = "direct"; j.m.ng = 2; j.m.kv_n = 4; j.m.toks = {5, 6, 7, 8};
    std::vector<std::vector<std::vector<kvd::Place>>> spots(2);
    std::vector<std::vector<std::vector<char>>> whole(2);
    unsigned x = 1;
    for (int i = 0; i < 2; i++) {
        kvd::BlobMeta b;
        b.kind = i ? kvd::END_STATE : kvd::KV_SEG; b.a = i ? 4 : 0; b.b = i ? 2 : 4; b.pend = i;
        card[i].resize(2); spots[i].resize(2); whole[i].resize(2); j.ptr.emplace_back();
        for (int r = 0; r < 2; r++) {
            for (size_t n : sizes[i][r]) {
                std::vector<char> v(n);
                for (char& c : v) c = (char)((x = x * 1103515245 + 12345) >> 16);
                whole[i][r].insert(whole[i][r].end(), v.begin(), v.end());
                card[i][r].push_back(std::move(v));
            }
            for (auto& v : card[i][r]) spots[i][r].push_back({v.data(), v.size(), v.size()});
            b.size.push_back(whole[i][r].size());
            j.ptr[i].push_back(whole[i][r].data());
        }
        j.m.blobs.push_back(b);
    }
    kvd::Meta m = j.m;
    int err = 0;
    EXPECT(kvd::write_file(j, nullptr, err));
    const std::string want = bytes(d / "copy.qfk");
    for (size_t buf : {(size_t)32, (size_t)4096, (size_t)16 << 20}) {
        std::vector<char> b(buf);
        size_t most = 0;
        const std::string p = (d / "direct.qfk").string();
        kvd::Meta w = m;
        EXPECT(kvd::write_direct(p, w, spots, 0, {b.data(), b.size()}, [&](int, const char* from, char* to, size_t n) {
            EXPECT(to >= b.data() && to + n <= b.data() + b.size());
            most = std::max(most, n); std::memcpy(to, from, n); }, err));
        EXPECT(most <= buf && bytes(p) == want && !std::filesystem::exists(p + ".part"));
        // back into other places; of the rows only the first part of each piece where a start needs less
        for (bool all : {true, false}) {
            kvd::Meta got;
            EXPECT(kvd::read_header(p, "direct", got) == kvd::RD_OK && got.toks == m.toks);
            const int fd = fc_os::file_open(p, fc_os::kRead);
            for (int i = 0; i < 2; i++)
                for (int r = 0; r < 2; r++) {
                    std::vector<std::vector<char>> to;
                    std::vector<kvd::Place> at;
                    for (auto& v : card[i][r]) to.emplace_back(v.size() + 1, '#');
                    for (auto& v : to) at.push_back({v.data(), v.size() - 1, all ? v.size() - 1 : (v.size() - 1) / 3});
                    bool damaged = false;
                    EXPECT(kvd::read_direct(fd, got, i, r, at, {b.data(), b.size()}, [](int, char* t, const char* f, size_t n) { std::memcpy(t, f, n); }, damaged) && !damaged);
                    for (size_t k = 0; k < to.size(); k++) {
                        if (at[k].use) EXPECT(!std::memcmp(to[k].data(), card[i][r][k].data(), at[k].use));
                        for (size_t o = at[k].use; o < to[k].size(); o++) if (to[k][o] != '#') { EXPECT(!"past the part"); break; }
                    }
                }
            fc_os::file_close(fd);
        }
    }
    // one flipped byte is found; a full disk leaves nothing behind
    const std::string p = (d / "direct.qfk").string();
    std::vector<char> b(4096);
    kvd::Meta got;
    EXPECT(kvd::read_header(p, "direct", got) == kvd::RD_OK);
    int fd = fc_os::file_open(p, fc_os::kRead | fc_os::kWrite);
    const uint64_t at = kvd::blob_off(got, 1, 1) + 5000;
    char c = 0;
    EXPECT(kvd::read_all(fd, &c, 1, at)); c ^= 4; EXPECT(fc_os::file_write_at(fd, &c, 1, (int64_t)at) == 1);
    for (int r = 0; r < 2; r++) {
        bool damaged = false;
        const bool ok = kvd::read_direct(fd, got, 1, r, spots[1][r], {b.data(), b.size()}, [](int, char*, const char*, size_t) {}, damaged);
        EXPECT(ok == (r == 0) && damaged == (r == 1));
    }
    fc_os::file_close(fd);
    kvd::Meta w = m;
    err = 0;
    EXPECT(!kvd::write_direct((d / "full.qfk").string(), w, spots, kvd::disk_space(d.string(), false) + (1ull << 30), {b.data(), b.size()},
                              [](int, const char*, char*, size_t) {}, err) && err == ENOSPC);
    EXPECT(!std::filesystem::exists(d / "full.qfk") && !std::filesystem::exists(d / "full.qfk.part"));
    for (const char* n : {"copy.qfk", "direct.qfk"}) std::filesystem::remove(d / n);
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

    direct(d);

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
