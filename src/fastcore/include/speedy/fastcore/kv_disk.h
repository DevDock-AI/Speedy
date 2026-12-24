#pragma once
#include "speedy/fastcore/os.hpp"
// Flash-Next disk cache (--disk-cache): the file format and the background writer.
// One file per conversation under the host-RAM archive: its KV segments and recurrent states, as the archive holds them.
//
// A file serves only the engine that wrote it, or one equal in everything that shapes its bytes (the fingerprint: build,
// weights, layout, see FE::dk_fingerprint), and a damaged file is refused, never restored:
//   header (magic, length, fingerprint, tokens, one entry per blob with its size and hash per card), hash of the header, data.
// Written to <path>.part, synced, then renamed: a crash leaves a .part (removed at the next start) or a whole file.
//
// Header only and no GPU types, so that tests/kv_disk_unit.cpp runs all of this without a card.
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kvd {

constexpr char kMagic[8] = {'Q', 'F', 'K', 'V', '0', '0', '0', '2'};
constexpr uint32_t kMaxHeader = 1u << 28;
constexpr size_t kChunk = (size_t)64 << 20;

// four 64-bit lanes, a multiply and a rotate per word (several GB/s on one core): finds torn and flipped data, not an attacker.
// In parts: every one but the last has a multiple of 32 bytes; n: the bytes of all
class Hash {
public:
    explicit Hash(uint64_t n) : n_(n) {}
    void add(const void* data, size_t n) {
        const char* p = (const char*)data;
        size_t i = 0;
        for (; i + 32 <= n; i += 32)
            for (int k = 0; k < 4; k++) {
                uint64_t w;
                memcpy(&w, p + i + 8 * k, 8);
                h_[k] = rot(h_[k] + w * P2, 31) * P1;
            }
        memcpy(tail_, p + i, nt_ = n - i);
    }
    uint64_t value() const {
        uint64_t t = n_;
        for (int k = 0; k < 4; k++) t = rot(t ^ h_[k], 27) * P1 + P2;
        for (size_t i = 0; i < nt_; i++) t = rot(t ^ (uint64_t)tail_[i] * P1, 11) * P2;
        t ^= t >> 29;
        t *= P2;
        return t ^ (t >> 32);
    }
private:
    static constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
    static uint64_t rot(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    uint64_t h_[4] = {P1 + P2, P2, 0, 0 - P1}, n_;
    uint8_t tail_[32];
    size_t nt_ = 0;
};
inline uint64_t hash_bytes(const void* data, size_t n) {
    Hash h(n);
    if (n) h.add(data, n);
    return h.value();
}

// A steering key that means the same after a restart. The engine's key holds the vector's index in the loaded list, which changes
// with FC_STEER_DIR; this holds its name, a hash of what it applies (every layer and mode, sidecar scale and strengths folded in) and
// the request's mode, layers and scale. A vector changed or gone yields no matching id, so its files are never loaded as a match.
inline std::string steer_id(const std::string& name, uint64_t vec_hash, int mode, int lo, int hi, float scale) {
    uint32_t bits;
    memcpy(&bits, &scale, 4);
    char b[96];
    snprintf(b, sizeof b, ":%016llx|%d|%d|%d|%08x", (unsigned long long)vec_hash, mode, lo, hi, bits);
    return name + b;
}

enum BlobKind { KV_SEG = 0, END_STATE = 1, CK_STATE = 2 };
struct BlobMeta {
    int kind = KV_SEG;
    int a = 0, b = 0;       // KV_SEG: positions [a, b). A state: position a, prev_m b
    int pend = 0, st_kind = 0;
    std::vector<uint64_t> size, hash;  // per card
};
struct Meta {
    std::string fp;
    std::string steer;  // the steering it was computed with (steer_id), empty: none. Per file: another vector set keeps the unsteered files
    std::vector<int> toks;
    int kv_n = 0, ng = 0;
    std::vector<BlobMeta> blobs;
    uint64_t data_off = 0, total = 0;  // file offset of the first blob, bytes of all blobs
};
inline uint64_t data_bytes(const Meta& m) {
    uint64_t t = 0;
    for (auto& b : m.blobs)
        for (uint64_t s : b.size) t += s;
    return t;
}

template <class T>
void put(std::vector<char>& v, const T& x) {
    const char* p = (const char*)&x;
    v.insert(v.end(), p, p + sizeof(T));
}
// the whole header; sets m.data_off, m.total
inline std::vector<char> encode_header(Meta& m) {
    std::vector<char> body;
    put(body, (uint32_t)m.fp.size());
    body.insert(body.end(), m.fp.begin(), m.fp.end());
    put(body, (uint32_t)m.steer.size());
    body.insert(body.end(), m.steer.begin(), m.steer.end());
    put(body, (int32_t)m.toks.size());
    put(body, (int32_t)m.kv_n);
    put(body, (int32_t)m.ng);
    put(body, (uint32_t)m.blobs.size());
    for (auto& b : m.blobs) {
        for (int x : {b.kind, b.a, b.b, b.pend, b.st_kind}) put(body, (int32_t)x);
        for (int r = 0; r < m.ng; r++) {
            put(body, (uint64_t)b.size[r]);
            put(body, (uint64_t)b.hash[r]);
        }
    }
    const char* t = (const char*)m.toks.data();
    body.insert(body.end(), t, t + m.toks.size() * 4);
    std::vector<char> out(kMagic, kMagic + 8);
    put(out, (uint32_t)body.size());
    out.insert(out.end(), body.begin(), body.end());
    put(out, hash_bytes(body.data(), body.size()));
    m.data_off = out.size();
    m.total = data_bytes(m);
    return out;
}

inline bool read_all(int fd, void* dst, size_t n, uint64_t off) {
    char* d = (char*)dst;
    while (n) {
        const int64_t r = fc_os::file_read_at(fd, d, std::min(n, kChunk), (int64_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        d += r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
    return true;
}
inline bool write_all(int fd, const void* src, size_t n, const std::atomic<bool>* cancel = nullptr) {
    const char* s = (const char*)src;
    while (n) {
        if (cancel && cancel->load()) return false;
        const int64_t w = fc_os::file_append(fd, s, std::min(n, kChunk));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            if (w == 0) errno = ENOSPC;
            return false;
        }
        s += w;
        n -= (size_t)w;
    }
    return true;
}

enum Read {
    RD_OK,
    RD_NOT_OURS,  // no magic: not touched
    RD_OTHER,     // a valid file of another engine or configuration (fingerprint): refused, not touched
    RD_BAD,       // truncated or damaged
};
// the header of a file; the file's length is checked too. A file of another fingerprint: only that verdict
inline Read read_header(const std::string& path, const std::string& fp, Meta& m, const char** why = nullptr) {
    auto bad = [&](const char* w) { if (why) *why = w; return RD_BAD; };
    const int fd = fc_os::file_open(path, fc_os::kRead);
    if (fd < 0) return bad("cannot open");
    struct Close { int fd; ~Close() { fc_os::file_close(fd); } } cl{fd};
    fc_os::FileInfo st;
    if (!fc_os::file_info(fd, &st) || !st.regular) return bad("not a regular file");
    char mg[8];
    uint32_t len = 0;
    if ((size_t)st.size < 8) return RD_NOT_OURS;
    if (!read_all(fd, mg, 8, 0)) return bad("cannot read");
    if (memcmp(mg, kMagic, 8) != 0) return RD_NOT_OURS;
    if ((size_t)st.size < 12 || !read_all(fd, &len, 4, 8)) return bad("truncated header");
    if (len > kMaxHeader || (uint64_t)st.size < 12ull + len + 8) return bad("truncated header");
    std::vector<char> body(len);
    uint64_t h = 0;
    if (!read_all(fd, body.data(), len, 12) || !read_all(fd, &h, 8, 12ull + len)) return bad("cannot read the header");
    if (h != hash_bytes(body.data(), len)) return bad("header checksum");
    size_t off = 0;
    auto get = [&](void* d, size_t n) {
        if (off + n > len) return false;
        memcpy(d, body.data() + off, n);
        off += n;
        return true;
    };
    uint32_t fl = 0, nb = 0;
    int32_t n = 0, kv = 0, ng = 0;
    if (!get(&fl, 4) || fl > len - off) return bad("header fields");
    m.fp.assign(body.data() + off, fl);
    off += fl;
    if (m.fp != fp) return RD_OTHER;
    uint32_t sl = 0;
    if (!get(&sl, 4) || sl > len - off) return bad("header fields");
    m.steer.assign(body.data() + off, sl);
    off += sl;
    if (!get(&n, 4) || !get(&kv, 4) || !get(&ng, 4) || !get(&nb, 4)) return bad("header fields");
    if (n <= 0 || kv < 0 || kv > n || ng <= 0 || ng > 64 || nb > 1u << 16) return bad("header fields");
    m.kv_n = kv;
    m.ng = ng;
    m.blobs.resize(nb);
    for (auto& b : m.blobs) {
        int32_t f[5];
        if (!get(f, sizeof f)) return bad("header fields");
        b.kind = f[0]; b.a = f[1]; b.b = f[2]; b.pend = f[3]; b.st_kind = f[4];
        b.size.resize(ng);
        b.hash.resize(ng);
        for (int r = 0; r < ng; r++)
            if (!get(&b.size[r], 8) || !get(&b.hash[r], 8)) return bad("header fields");
        if (b.kind < KV_SEG || b.kind > CK_STATE || b.a < 0) return bad("header fields");
        if (b.kind == KV_SEG ? b.b <= b.a || b.a >= n : b.a > n) return bad("header fields");
    }
    m.toks.resize(n);
    if (!get(m.toks.data(), (size_t)n * 4) || off != len) return bad("header fields");
    m.data_off = 12ull + len + 8;
    m.total = data_bytes(m);
    if ((uint64_t)st.size != m.data_off + m.total) return bad("truncated data");
    return RD_OK;
}

// offset of blob i, card r
inline uint64_t blob_off(const Meta& m, size_t i, int r) {
    uint64_t o = m.data_off;
    for (size_t k = 0; k < i; k++)
        for (uint64_t s : m.blobs[k].size) o += s;
    for (int q = 0; q < r; q++) o += m.blobs[i].size[q];
    return o;
}
// one card's bytes of a blob into memory, checked
inline bool read_blob(int fd, const Meta& m, size_t i, int r, void* dst) {
    const uint64_t n = m.blobs[i].size[r];
    return read_all(fd, dst, n, blob_off(m, i, r)) && hash_bytes(dst, n) == m.blobs[i].hash[r];
}

// Free space: a cache or session file never takes the disk below `keep` bytes (asked before every file and every 256 MB
// of it: other programs write too).  A disk that does not answer counts as full
inline uint64_t disk_space(const std::string& path, bool capacity) {
    std::error_code ec;
    std::filesystem::path d = std::filesystem::path(path);
    if (!std::filesystem::is_directory(d, ec)) d = d.parent_path();
    if (d.empty()) d = ".";
    const std::filesystem::space_info s = std::filesystem::space(d, ec);
    return ec ? 0 : (uint64_t)(capacity ? s.capacity : s.available);
}
// what stays free without a setting: a twentieth of the disk, 20 to 100 GB
inline uint64_t default_keep_free(uint64_t capacity) {
    return std::min<uint64_t>(std::max<uint64_t>(capacity / 20, 20ull << 30), 100ull << 30);
}

// files a write left unfinished (the program ended in the middle): they go; how many
inline int remove_unfinished(const std::string& dir) {
    static const std::string end = ".qfk.part";
    std::error_code ec;
    std::vector<std::filesystem::path> gone;
    for (std::filesystem::directory_iterator i(dir, ec), last; !ec && i != last; i.increment(ec)) {
        const std::string name = i->path().filename().string();
        if (name.size() > end.size() && name.compare(name.size() - end.size(), end.size(), end) == 0) gone.push_back(i->path());
    }
    int n = 0;
    for (const auto& p : gone) n += std::filesystem::remove(p, ec);
    return n;
}

// A job: the conversation's blobs (ptr[blob][card], held until written: the archive never changes a blob once it is filled)
struct Job {
    long long key = 0;           // the conversation: a newer job of the same one replaces this one
    std::string path, old_path;  // old_path: the file this one replaces, for the caller
    uint64_t keep_free = 0;      // bytes of the disk that stay free
    Meta m;
    std::vector<std::vector<const char*>> ptr;
    std::vector<std::shared_ptr<const void>> hold;
};
struct Done {
    long long key = 0;
    std::string path, old_path;
    Meta m;
    uint64_t reserved = 0;  // what the caller counted for it
    bool ok = false, cancelled = false;
    int err = 0;
    double ms = 0;
};
// The file around its data: header, body(put), sync, rename; what put() writes is counted against the disk's free space. A
// cancel between chunks stops it. false: nothing stays behind. late: the hashes are known only after the data, so the header
// is written again before the sync (the same length)
template <class Body>
bool write_around(const std::string& path, Meta& m, uint64_t keep_free, bool late, const std::atomic<bool>* cancel, int& err, Body body) {
    std::vector<char> h = encode_header(m);
    const std::string tmp = path + ".part";
    uint64_t left = h.size() + data_bytes(m), since = 0;  // still to write; written since the last look at the disk
    auto room = [&] { if (disk_space(path, false) >= left + keep_free) return true; err = ENOSPC; return false; };
    if (!room()) return false;
    const int fd = fc_os::file_open(tmp, fc_os::kWrite | fc_os::kCreate | fc_os::kEmpty);
    if (fd < 0) { err = errno; return false; }
    bool ok = write_all(fd, h.data(), h.size(), cancel);
    if (ok) ok = body([&](const char* p, uint64_t n) {
        for (uint64_t o = 0; o < n;) {
            const uint64_t k = std::min<uint64_t>(n - o, 256ull << 20);
            if (since + k > (256ull << 20)) {
                if (!room()) return false;
                since = 0;
            }
            if (!write_all(fd, p + o, k, cancel)) return false;
            o += k, since += k, left -= k;
        }
        return true;
    });
    if (ok && late) {
        h = encode_header(m);
        ok = fc_os::file_write_at(fd, h.data(), h.size(), 0) == (int64_t)h.size();
    }
    if (ok) ok = fc_os::file_flush(fd, false);
    if (!ok && !err) err = errno;
    if (ok) fc_os::file_forget(fd);  // no gigabytes of page cache in front of the n-gram table (disk mode)
    if (fc_os::file_close(fd) != 0 && ok) { err = errno; ok = false; }
    if (ok && !fc_os::file_replace(tmp, path)) { err = errno; ok = false; }
    if (!ok) fc_os::file_remove(tmp);
    return ok;
}
// a job whose bytes lie in host memory
inline bool write_file(Job& j, const std::atomic<bool>* cancel, int& err) {
    Meta& m = j.m;
    for (size_t i = 0; i < m.blobs.size(); i++) {
        m.blobs[i].hash.resize(m.ng);
        for (int r = 0; r < m.ng; r++) {
            if (cancel && cancel->load()) return false;
            m.blobs[i].hash[r] = hash_bytes(j.ptr[i][r], m.blobs[i].size[r]);
        }
    }
    return write_around(j.path, m, j.keep_free, false, cancel, err, [&](auto put) {
        for (size_t i = 0; i < m.blobs.size(); i++)
            for (int r = 0; r < m.ng; r++)
                if (!put(j.ptr[i][r], m.blobs[i].size[r])) return false;
        return true;
    });
}

// ---- without a copy in host memory: straight between the file and where the bytes lie, through one buffer (a multiple of 32
// bytes). For machines whose memory has no room for the archive. The files are the same.
// The pieces of one blob on one card, in the file's order. use: the first bytes of it that a read puts back
struct Place { char* p; uint64_t n, use; };
struct Buffer { char* p; size_t n; };
// spots[blob][card]; get(card, from, to, n) copies n bytes of a piece into the buffer
template <class Get>
bool write_direct(const std::string& path, Meta& m, const std::vector<std::vector<std::vector<Place>>>& spots, uint64_t keep_free, Buffer b, Get get, int& err) {
    for (auto& x : m.blobs) x.hash.assign(m.ng, 0);
    return write_around(path, m, keep_free, true, nullptr, err, [&](auto put) {
        for (size_t i = 0; i < m.blobs.size(); i++)
            for (int r = 0; r < m.ng; r++) {
                Hash h(m.blobs[i].size[r]);
                uint64_t all = 0;
                size_t full = 0;
                auto out = [&] { h.add(b.p, full); all += full; const bool ok = put(b.p, full); full = 0; return ok; };
                for (const Place& q : spots[i][r])
                    for (uint64_t o = 0; o < q.n;) {
                        const size_t k = (size_t)std::min<uint64_t>(q.n - o, b.n - full);
                        get(r, q.p + o, b.p + full, k);
                        o += k, full += k;
                        if (full == b.n && !out()) return false;
                    }
                if (full && !out()) return false;
                if (all != m.blobs[i].size[r]) { err = EINVAL; return false; }
                m.blobs[i].hash[r] = h.value();
            }
        return true;
    });
}
// one card's bytes of blob i into its places; put(card, to, from, n). false: a read error, or (damaged) the bytes are not the
// ones written: what was put is not to be used
template <class Put>
bool read_direct(int fd, const Meta& m, size_t i, int r, const std::vector<Place>& places, Buffer b, Put put, bool& damaged) {
    const uint64_t n = m.blobs[i].size[r], at = blob_off(m, i, r);
    Hash h(n);
    size_t q = 0;
    uint64_t in = 0;  // into places[q]
    for (uint64_t o = 0; o < n;) {
        const size_t k = (size_t)std::min<uint64_t>(n - o, b.n);
        if (!read_all(fd, b.p, k, at + o)) return false;
        h.add(b.p, k);
        for (size_t d = 0; d < k;) {
            while (q < places.size() && in == places[q].n) q++, in = 0;
            if (q == places.size()) { damaged = true; return false; }
            const size_t c = (size_t)std::min<uint64_t>(k - d, places[q].n - in);
            if (in < places[q].use) put(r, places[q].p + in, b.p + d, (size_t)std::min<uint64_t>(c, places[q].use - in));
            d += c, in += c;
        }
        o += k;
    }
    damaged = h.value() != m.blobs[i].hash[r];
    return !damaged;
}

// One background thread; the caller's thread pushes jobs and collects results, the writer touches nothing else.
class Writer {
public:
    Writer() : th_([this] { loop(); }) {}
    ~Writer() { stop(); }
    // A job of the same conversation still queued is replaced, one being written is cancelled (it stops within a chunk).
    // cancel_running = false (, a write after every reply): the one being written finishes (at most one in flight
    // and one queued per conversation; a newer job replaces only the queued one)
    void push(Job&& j, uint64_t reserved, bool cancel_running = true) {
        std::lock_guard<std::mutex> l(mu_);
        for (auto it = q_.begin(); it != q_.end();) {
            if (it->j.key == j.key) {
                finish_locked(it->j, it->reserved, false, true, 0, 0);
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
        if (cancel_running && busy_ && cur_key_ == j.key) cancel_ = true;
        q_.push_back(Item{std::move(j), reserved});
        cv_.notify_all();
    }
    size_t queued() const { std::lock_guard<std::mutex> l(mu_); return q_.size() + (busy_ ? 1 : 0); }
    long long running_key() const { std::lock_guard<std::mutex> l(mu_); return busy_ ? cur_key_ : 0; }  // (0: idle; tests)
    // this file is queued or being written
    bool has(const std::string& path) const {
        std::lock_guard<std::mutex> l(mu_);
        for (auto& x : q_)
            if (x.j.path == path) return true;
        return busy_ && cur_path_ == path;
    }
    // the path being written for conversation `key` (empty: none running for it)
    std::string running_path(long long key) const {
        std::lock_guard<std::mutex> l(mu_);
        return busy_ && cur_key_ == key ? cur_path_ : std::string();
    }
    // blobs held by queued and running jobs: an eviction of their conversation frees nothing until they are written
    void held(std::vector<const void*>& out) const {
        std::lock_guard<std::mutex> l(mu_);
        for (auto& x : q_)
            for (auto& h : x.j.hold) out.push_back(h.get());
        for (const void* p : cur_hold_) out.push_back(p);
    }
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> l(mu_);
        std::vector<Done> d;
        d.swap(done_);
        return d;
    }
    // until nothing is queued or running; false: the time ran out (a hung disk: the caller goes on)
    bool wait(double seconds) {
        std::unique_lock<std::mutex> l(mu_);
        return cv_.wait_for(l, std::chrono::duration<double>(seconds), [&] { return q_.empty() && !busy_; });
    }
    void stop() {  // the queue is finished first
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

private:
    struct Item { Job j; uint64_t reserved; };
    void finish_locked(Job& j, uint64_t reserved, bool ok, bool cancelled, int err, double ms) {
        Done d;
        d.key = j.key;
        d.path = std::move(j.path);
        d.old_path = std::move(j.old_path);
        d.m = std::move(j.m);
        d.reserved = reserved;
        d.ok = ok;
        d.cancelled = cancelled;
        d.err = err;
        d.ms = ms;
        done_.push_back(std::move(d));
    }
    void loop() {
        std::unique_lock<std::mutex> l(mu_);
        while (true) {
            cv_.wait(l, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) return;
            Item it = std::move(q_.front());
            q_.pop_front();
            busy_ = true;
            cancel_ = false;
            cur_key_ = it.j.key;
            cur_path_ = it.j.path;
            cur_hold_.clear();
            for (auto& h : it.j.hold) cur_hold_.push_back(h.get());
            l.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            int err = 0;
            const bool ok = write_file(it.j, &cancel_, err);
            it.j.hold.clear();  // (the blobs of an evicted conversation go back to the archive's memory here)
            it.j.ptr.clear();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            l.lock();
            finish_locked(it.j, it.reserved, ok, !ok && cancel_.load(), err, ms);
            busy_ = false;
            cur_hold_.clear();
            cv_.notify_all();
        }
    }
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::vector<Done> done_;
    std::vector<const void*> cur_hold_;
    long long cur_key_ = 0;
    std::string cur_path_;
    bool busy_ = false, stop_ = false;
    std::atomic<bool> cancel_{false};
    std::thread th_;
};

}  // namespace kvd
