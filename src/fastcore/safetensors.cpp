#include "speedy/fastcore/safetensors.h"
#include "speedy/fastcore/os.hpp"


#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

bool SafeTensors::usable(const std::string& path, std::string* why) {
    // (ws3_review #3) only what cannot be a shard is skipped: a dangling symlink, a name that is not a regular file and, on
    // Windows, a link file (a reparse point, or a WSL / git link left as a small plain file without a safetensors header).
    // A regular file that fails to open or has a bad header fails the start in open(), naming the file
    if (fc_os::link_dangles(path)) {
        if (why) *why = "dangling symlink";
        return false;
    }
    fc_os::FileInfo st;
    if (!fc_os::file_info(path, &st)) return true;  // (open() reports it)
    if (!st.regular) {
        if (why) *why = "not a regular file";
        return false;
    }
    if (fc_os::kWindows && st.size < 1024) {  // (git and WSL leave a link as a small plain file there)
        unsigned char h[9] = {0};
        bool got = false;
        if (FILE* f = fopen(path.c_str(), "rb")) {
            got = fread(h, 1, 9, f) == 9;
            fclose(f);
        }
        uint64_t hlen = 0;
        memcpy(&hlen, h, 8);
        if (!got || st.size < 10 || hlen > (uint64_t)st.size - 8 || h[8] != '{') {
            if (why) *why = "a link file (" + std::to_string(st.size) + " bytes, no safetensors header)";
            return false;
        }
    }
    return true;
}

bool SafeTensors::open_scanned(const std::string& path, const char* tag) {
    std::string why;
    if (!usable(path, &why)) {
        fprintf(stderr, "%sskipped %s: %s\n", tag, path.c_str(), why.c_str());
        return false;
    }
    open(path);
    return true;
}

void SafeTensors::open(const std::string& path, const std::set<std::string>* only, bool shadow) {
    int fd = fc_os::file_open(path, fc_os::kRead);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    fc_os::FileInfo st;
    fc_os::file_info(fd, &st);
    const size_t size = (size_t)st.size;
    void* base = const_cast<void*>(fc_os::map_read(fd, size));
    fc_os::file_close(fd);
    if (!base) throw std::runtime_error("mmap failed " + path);
    maps_.push_back({base, size});
    paths_.push_back(path);

    uint64_t hlen = 0;
    if (size >= 8) memcpy(&hlen, base, 8);
    // bounds (a truncated file, or not a safetensors file at all, e.g. a PyTorch .pt zip): a clear error, no wild read
    if (size < 10 || hlen > size - 8 || ((const char*)base)[8] != '{')
        throw std::runtime_error("not a safetensors file (bad header): " + path);
    std::string header((const char*)base + 8, hlen);
    Json j = Json::parse(header);
    const char* data = (const char*)base + 8 + hlen;
    const size_t dsize = size - 8 - hlen;
    for (auto& [name, v] : j.obj) {
        if (name == "__metadata__") continue;
        if (only && !only->count(name)) continue;
        TensorInfo t;
        t.dtype = v["dtype"].str;
        for (auto& d : v["shape"].arr) t.shape.push_back(d.i());
        size_t b = v["data_offsets"][0].i(), e = v["data_offsets"][1].i();
        if (b > e || e > dsize) throw std::runtime_error("tensor " + name + ": data offsets outside the file " + path);
        t.data = data + b;
        t.nbytes = e - b;
        // a name in two files is allowed only with identical content (MTP: mtp.safetensors and mtp-int4 both carry the
        // unquantised tensors); a differing duplicate (e.g. a stale expert link next to a re-converted layer file)
        // would otherwise override silently, depending on the directory order
        auto it = tensors_.find(name);
        if (!shadow && it != tensors_.end() && (it->second.dtype != t.dtype || it->second.shape != t.shape ||
                                     it->second.nbytes != t.nbytes || memcmp(it->second.data, t.data, t.nbytes) != 0)) {
            size_t off = 0;
            throw std::runtime_error("tensor " + name + " in both " + file_of(it->second.data, &off) + " and " + path +
                                     " with different content");
        }
        tensors_[name] = t;
        if (shadow) made_.erase(name);  // get() would still answer with the made tensor (a GGUF's MTP)
    }
}

void SafeTensors::put_made(const std::string& name, TensorInfo t, const std::string& file, std::function<void(char*)> make) {
    auto m = std::make_unique<Made>();
    t.data = nullptr;
    m->t = t;
    m->file = file;
    m->make = std::move(make);
    tensors_[name] = t;  // (has() and the name scans; get() answers from the made copy)
    made_[name] = std::move(m);
}

const void* SafeTensors::map_file(const std::string& path, size_t* size) {
    const int fd = fc_os::file_open(path, fc_os::kRead);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    fc_os::FileInfo st;
    if (!fc_os::file_info(fd, &st)) { fc_os::file_close(fd); throw std::runtime_error("cannot read " + path); }
    void* base = const_cast<void*>(fc_os::map_read(fd, (size_t)st.size));
    fc_os::file_close(fd);
    if (!base) throw std::runtime_error("mmap failed " + path);
    maps_.push_back({base, (size_t)st.size});
    paths_.push_back(path);
    if (size) *size = (size_t)st.size;
    return base;
}

std::string SafeTensors::file_of(const void* p, size_t* off) const {
    for (auto& [n, m] : made_) {
        std::lock_guard<std::mutex> lk(m->mu);
        if (m->buf && (const char*)p >= m->buf.get() && (const char*)p < m->buf.get() + m->t.nbytes) { *off = 0; return m->file; }
    }
    for (size_t i = 0; i < maps_.size(); i++) {
        const char* b = (const char*)maps_[i].first;
        if ((const char*)p >= b && (const char*)p < b + maps_[i].second) {
            *off = (const char*)p - b;
            return paths_[i];
        }
    }
    return std::string();
}

void SafeTensors::read_now(const char* what) const {
    size_t total = 0, done = 0;
    for (auto& [b, n] : maps_) total += n;
    // all of it asked for at once and in the order of the file; the tensors are used in another order
    for (auto& [b, n] : maps_) fc_os::map_ahead(b, n, fc_os::Ahead::Soon);
    auto last = std::chrono::steady_clock::now();
    constexpr size_t step = (size_t)16 << 20;
    for (auto& [b, n] : maps_)
        for (size_t o = 0; o < n; o += step) {
            const size_t k = std::min(step, n - o);
            fc_os::map_ahead((const char*)b + o, k, fc_os::Ahead::Now);
            done += k;
            const auto now = std::chrono::steady_clock::now();
            if (!what || done == total || now - last < std::chrono::seconds(5)) continue;
            last = now;
            fprintf(stderr, "[fastcore] %s: %.0f of %.0f MB read (slow disk?)\n", what, done / 1e6, total / 1e6);
        }
}

long long meminfo_cached() {
    const uint64_t kb = fc_os::meminfo_kb("Cached");
    return kb ? (long long)(kb * 1024) : -1;
}

void drop_file_cache(const std::string& path, void* p, size_t n, PageOut* out) {
    const int fd = fc_os::file_open(path, fc_os::kRead);
    const long long before = (long long)fc_os::file_in_memory(fd, p, n);
    fc_os::map_forget(p, n, true);  // (a clean read-only mapping: no data lost)
    if (fd >= 0) fc_os::file_forget(fd);  // drops the cached pages no process maps
    const long long after = (long long)fc_os::file_in_memory(fd, p, n);
    if (fd >= 0) fc_os::file_close(fd);
    out->requested += n;
    if (before < 0 || after < 0) out->measured = false;
    else out->dropped += before > after ? (size_t)(before - after) : 0;
}

PageOut SafeTensors::page_out(const std::function<bool(const void* base, size_t size)>& keep) {
    PageOut o;
    for (size_t i = 0; i < maps_.size(); i++)
        if (!keep(maps_[i].first, maps_[i].second)) drop_file_cache(paths_[i], maps_[i].first, maps_[i].second, &o);
    for (auto& [n, m] : made_) {
        std::lock_guard<std::mutex> lk(m->mu);
        m->buf.reset();
        m->t.data = nullptr;
    }
    return o;
}

int SafeTensors::map_of(const void* p) const {
    for (size_t i = 0; i < maps_.size(); i++) {
        const char* b = (const char*)maps_[i].first;
        if ((const char*)p >= b && (const char*)p < b + maps_[i].second) return (int)i;
    }
    return -1;
}

size_t SafeTensors::mapped_bytes() const {
    size_t n = 0;
    for (auto& m : maps_) n += m.second;
    return n;
}

size_t SafeTensors::drop_prefix(const std::string& prefix, const std::vector<std::string>& keep) const {
    const uintptr_t pg = (uintptr_t)fc_os::mem_page();
    std::vector<std::vector<std::pair<uintptr_t, uintptr_t>>> rs(maps_.size());  // per mapping: page ranges
    for (auto it = tensors_.lower_bound(prefix); it != tensors_.end() && it->first.compare(0, prefix.size(), prefix) == 0; ++it) {
        const int m = map_of(it->second.data);
        if (m < 0 || !it->second.nbytes) continue;
        bool kept = false;
        for (auto& k : keep) kept |= it->first.find(k) != std::string::npos;
        if (kept) continue;
        const uintptr_t a = ((uintptr_t)it->second.data + pg - 1) / pg * pg, e = ((uintptr_t)it->second.data + it->second.nbytes) / pg * pg;
        if (e > a) rs[m].push_back({a, e});
    }
    for (auto it = made_.lower_bound(prefix); it != made_.end() && it->first.compare(0, prefix.size(), prefix) == 0; ++it) {
        std::lock_guard<std::mutex> lk(it->second->mu);
        it->second->buf.reset();
        it->second->t.data = nullptr;
    }
    size_t asked = 0;
    for (size_t m = 0; m < maps_.size(); m++) {
        if (rs[m].empty()) continue;
        auto& v = rs[m];
        std::sort(v.begin(), v.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> mg;  // merged (a layer's tensors are mostly adjacent)
        for (auto& r : v)
            if (!mg.empty() && r.first <= mg.back().second) mg.back().second = std::max(mg.back().second, r.second);
            else mg.push_back(r);
        const int fd = fc_os::file_open(paths_[m], fc_os::kRead);
        const uintptr_t base = (uintptr_t)maps_[m].first;
        for (auto& [a, e] : mg) {
            fc_os::map_forget((void*)a, e - a);  // (clean read-only shared mapping: no data lost)
            if (fd >= 0) fc_os::file_forget(fd, (int64_t)(a - base), (int64_t)(e - a));
            asked += e - a;
        }
        if (fd >= 0) fc_os::file_close(fd);
    }
    return asked;
}

void LoadDrop::begin(int loaders, bool on, std::vector<std::string> keep) {
    std::lock_guard<std::mutex> lk(mu_);
    on_ = on;
    keep_ = std::move(keep);
    loaders_ = loaders;
    ready_ = 0;
    g_.clear();
    bytes_ = 0;
}

void LoadDrop::expect(const SafeTensors* st, const std::string& prefix) {
    std::lock_guard<std::mutex> lk(mu_);
    if (on_) g_[{st, prefix}].first++;
}

void LoadDrop::ready() {
    std::vector<std::pair<const SafeTensors*, std::string>> go;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ready_++;
        sweep(&go);
    }
    drop(go);
}

void LoadDrop::done(const SafeTensors* st, const std::string& prefix) {
    std::vector<std::pair<const SafeTensors*, std::string>> go;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = g_.find({st, prefix});
        if (it == g_.end()) return;
        it->second.second++;
        sweep(&go);
    }
    drop(go);
}

void LoadDrop::sweep(std::vector<std::pair<const SafeTensors*, std::string>>* go) {
    if (!on_ || ready_ < loaders_) return;
    for (auto it = g_.begin(); it != g_.end();)
        if (it->second.second >= it->second.first) {
            go->push_back(it->first);
            it = g_.erase(it);
        } else {
            ++it;
        }
}

void LoadDrop::drop(const std::vector<std::pair<const SafeTensors*, std::string>>& go) {
    // (outside the lock: the other loaders' done() calls do not wait for the madvise / fadvise work)
    if (go.empty()) return;
    std::vector<std::string> keep;
    {
        std::lock_guard<std::mutex> lk(mu_);
        keep = keep_;
    }
    size_t n = 0;
    for (auto& [st, prefix] : go) n += st->drop_prefix(prefix, keep);
    std::lock_guard<std::mutex> lk(mu_);
    bytes_ += n;
}

size_t LoadDrop::dropped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bytes_;
}

SafeTensors::~SafeTensors() {
    for (auto& [p, n] : maps_) fc_os::map_release(p, n);
}

const TensorInfo& SafeTensors::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("tensor not found: " + name);
    if (const auto md = made_.find(name); md != made_.end()) {
        Made& m = *md->second;
        std::lock_guard<std::mutex> lk(m.mu);
        if (!m.buf) {
            m.buf.reset(new char[m.t.nbytes]);
            m.make(m.buf.get());
            m.t.data = m.buf.get();
        }
        return m.t;
    }
    return it->second;
}
