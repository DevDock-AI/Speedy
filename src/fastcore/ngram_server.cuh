// src/fastcore/ngram_server.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// N-gram rows for a card that cannot read the table itself, because it is not pinned: the card writes the row numbers it
// needs into mapped memory, a host thread answers with the rows.

// The rows through a cache and parallel file reads instead of page faults one after another (disk tier). Two cards that
// share the layers ask for the same rows every step, so they share one reader.
struct NgramFile {
    std::mutex one_at_a_time;
    std::string path;
    std::unique_ptr<fc_ngram::RowReader> reader;
};

static std::shared_ptr<NgramFile> open_ngram_file(const HostTables& table, int device, int rows, bool share) {
    static std::mutex mu;
    static std::weak_ptr<NgramFile> shared;
    std::lock_guard<std::mutex> lock(mu);
    if (share)
        if (auto f = shared.lock(); f && f->path == table.ngram8_path) {
            fprintf(stderr, "[fastcore] GPU%d n-gram rows (disk tier): the other card's row cache and readers (one per process)\n", device);
            return f;
        }
    const Options& o = options();
    if (!o.ngram_row_cache || table.ngram8_path.empty() || table.ngram8_off.size() != table.ngram8.size()) return nullptr;
    bool direct = false;
    const int fd = dt_open(table.ngram8_path, fc_os::kRead, &direct), buffered = fc_os::file_open(table.ngram8_path, fc_os::kRead);
    fc_os::FileInfo info;
    if (fd < 0 || !fc_os::file_info(fd, &info)) {
        for (const int x : {fd, buffered})
            if (x >= 0) fc_os::file_close(x);
        return nullptr;
    }
    const int threads = std::clamp(o.ngram_read_threads, 1, 64);
    auto f = std::make_shared<NgramFile>();
    f->path = table.ngram8_path;
    f->reader = std::make_unique<fc_ngram::RowReader>(fd, buffered, table.ngram8_path, table.ngram8_off, (long long)NGRAM_ROWS, table.ngrb,
                                                       (size_t)std::max(0, o.ngram_row_cache_mb) << 20, threads, rows, (uint64_t)info.size);
    if (!f->reader->ok()) return nullptr;
    if (share) shared = f;
    const auto& cache = f->reader->cache();
    fprintf(stderr, "[fastcore] GPU%d n-gram rows (disk tier): row cache %.0f MB (%zu rows; in the host plan's n-gram share), %s page reads, "
            "%d threads, from %s%s\n", device, cache.bytes() / 1048576.0, cache.rows(), direct ? "O_DIRECT" : "buffered", threads,
            table.ngram8_path.c_str(), share ? " (shared by both cards)" : "");
    return f;
}

class NgramServer {
public:
    NgramServer(const HostTables& table, int rank, int rows) : table_(table), rank_(rank), rows_(rows) {
        const auto get = [this](Mapped& m, size_t bytes) {
            return cudaHostAlloc(&m.host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                   cudaHostGetDevicePointer(&m.card, m.host, 0) == cudaSuccess;
        };
        ok_ = get(wanted_, rows * sizeof(long long)) && get(answer_, (size_t)rows * NGRAM_Q8_ROW) && get(flags_, kFlags * sizeof(unsigned));
        if (ok_) memset(flags_.host, 0, kFlags * sizeof(unsigned));
        else (void)cudaGetLastError();
    }
    NgramServer(const NgramServer&) = delete;
    ~NgramServer() {
        stop_ = true;
        if (thread_.joinable()) thread_.join();
        for (const Mapped& m : {wanted_, answer_, flags_})
            if (m.host) (void)cudaFreeHost(m.host);
        (void)cudaGetLastError();
    }
    bool ok() const { return ok_; }
    void start(std::shared_ptr<NgramFile> file) {
        file_ = std::move(file);
        thread_ = std::thread([this] { serve(); });
    }
    // what the kernels get instead of the table; they must never touch the mapped file
    void connect(NgramDev& dev) const {
        dev.req = (long long*)wanted_.card;
        dev.stage = (const uint8_t*)answer_.card;
        dev.flags = (unsigned*)flags_.card;
        std::fill(std::begin(dev.q8), std::end(dev.q8), nullptr);
        std::fill(std::begin(dev.shard), std::end(dev.shard), nullptr);
    }

private:
    struct Mapped { void *host = nullptr, *card = nullptr; };
    enum Flag { kAsked, kAnswered, kCount, kFlags = 4 };  // two counters and the number of rows (NgramDev::flags)
    volatile unsigned& flag(Flag f) const { return ((volatile unsigned*)flags_.host)[f]; }

    // The card cannot wake a thread, so this one looks. Within a reply it looks all the time: the card stands still until the
    // rows are there. Without a request for a while it naps, first 50 us, after a second 1 ms, so an idle server costs next
    // to nothing.
    unsigned next_request(unsigned last) {
        using clock = std::chrono::steady_clock;
        using namespace std::chrono_literals;
        const auto since = clock::now();
        const int spin_ms = options().ngram_spin_ms;
        bool nap = false;
        for (unsigned looks = 1; !stop_.load(std::memory_order_relaxed); looks++) {
            if (const unsigned now = flag(kAsked); now != last) return now;
            if (nap) {
                std::this_thread::sleep_for(clock::now() - since < 1s ? 50us : 1000us);
            } else {
                fc_os::cpu_pause();
                if (looks % 1024 == 0) nap = spin_ms >= 0 && clock::now() - since >= std::chrono::milliseconds(spin_ms);
            }
        }
        return last;
    }

    void serve() {
        for (unsigned seen = 0;;) {
            const unsigned asked = next_request(seen);
            if (asked == seen) return;
            seen = asked;
            fc_os::fence();
            const int n = (int)flag(kCount);
            if (file_ && n <= rows_) from_file(n);
            else from_memory(n);
            fc_os::fence();
            flag(kAnswered) = asked;
        }
    }
    void from_memory(int n) const {
        const volatile long long* const wanted = (const long long*)wanted_.host;
        uint8_t* to = (uint8_t*)answer_.host;
        for (int i = 0; i < n; i++, to += table_.ngrb) {
            const long long row = wanted[i];
            memcpy(to, table_.ngram8[row / NGRAM_ROWS] + (size_t)(row % NGRAM_ROWS) * table_.ngrb, table_.ngrb);
        }
    }
    // A row that cannot be read arrives as not-a-number and fails the requests that use it, not the process
    void from_file(int n) {
        const volatile long long* const wanted = (const long long*)wanted_.host;
        numbers_.assign(wanted, wanted + n);
        bad_.resize(n);
        std::lock_guard<std::mutex> lock(file_->one_at_a_time);
        fc_ngram::RowReader& r = *file_->reader;
        const long long before = r.failed;
        r.fetch(numbers_.data(), n, (uint8_t*)answer_.host, bad_.data());
        static std::atomic<int> said{0};
        if (r.failed > before && said++ < 5)
            fprintf(stderr, "[fastcore] n-gram rows rank %d: %lld rows could not be read from %s (%s): the requests that use them fail (the rows are "
                    "tried again after 10 s)\n", rank_, r.failed - before, table_.ngram8_path.c_str(), r.pool().err().c_str());
    }

    const HostTables& table_;
    const int rank_, rows_;
    Mapped wanted_, answer_, flags_;
    bool ok_ = false;
    std::shared_ptr<NgramFile> file_;
    std::vector<long long> numbers_;
    std::vector<char> bad_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

// The steps' rows from a thread instead of the pinned table. soft: called while the host runs short of memory; without
// room for the buffers everything stays as it was and the answer is false
bool CardCore::start_ngram_stage(const HostTables* ht, bool soft) {
    CUDA_CHECK(cudaSetDevice(dev_));
    CHECK(!ht->ngram8.empty(), "SPEEDY_FC_NGRAM_PIN=0 needs a quantized n-gram table (int8, q6, q5, %s)", "q4g32");
    if (ngram_server_) return true;
    const int rows = MAXM * PLE_HEADS;
    auto server = std::make_shared<NgramServer>(*ht, p_.rank, rows);
    if (!server->ok()) {
        CHECK(soft, "fastcore: no host memory for %d n-gram rows per step", rows);
        return false;
    }
    server->connect(ngp_);
    server->start(dt_ ? open_ngram_file(*ht, dev_, rows, p_.ngpu == 2 && !p_.pp() && !views()) : nullptr);
    ngram_server_ = std::move(server);
    return true;
}
// after the card's last step (dt_stop waits for it): nobody asks any more
void CardCore::ngram_stop() {
    if (!ngram_server_) return;
    ngram_server_.reset();
    ngp_.req = nullptr;
    ngp_.stage = nullptr;
    ngp_.flags = nullptr;
}
