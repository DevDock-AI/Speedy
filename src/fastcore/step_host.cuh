// src/fastcore/step_host.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// SPEEDY_FC_HOST_EXPERTS: the processor computes a part of the expert groups that are not on the card (host_experts.hpp).
__device__ __forceinline__ unsigned long long host_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#include "kernels_host.cuh"

struct HostExperts {
    fc_host::HostExchange *host = nullptr, *card = nullptr;  // the same memory, as each side sees it
    HostWords* words = nullptr;                              // on the card
    std::unique_ptr<fc_host::Pool> pool;
    const fc_host::Form* form = nullptr;
    std::unique_ptr<fc_host::Shares> shares;
    std::unique_ptr<fc_host::Crew> crew;                     // not with a fixed number of workers
    uint64_t reports[fc_host::kReports] = {};               // the last ones read
    double at = 0;                                          // the last step (us)
    long long steps = 0, hosted = 0, missed = 0, taken = 0;  // since the last line in the log
    fc_host::PoolStats look, reset;                         // the pool's numbers at the last step, and when the statistics were last set to zero
    FILE* timeline = nullptr;                                // SPEEDY_FC_HOST_TIMELINE: records of 128 bytes
    unsigned timed[fc_host::kTimedSteps][64] = {};
    long long laps[4] = {};                                  // of the thread that launches: the step before seen to end, the launch entered, its bookkeeping done, launched
    void write_times();
    ~HostExperts() {
        if (timeline) fclose(timeline);
        pool.reset();
        if (host) (void)cudaFreeHost(host);
    }
};

// What arrived since the last step: per layer the card's times and those of the workers behind the same post
void HostExperts::write_times() {
    for (int s = 0; s < fc_host::kTimedSteps; s++)
        for (int li = 0; li < 64; li++) {
            if (li == 62) continue;  // (used for the laps)
            fc_host::CardTimes& from = host->times[s][li];
            const unsigned stamp = std::atomic_ref<unsigned>(from.stamp).load(std::memory_order_acquire);
            if (stamp == timed[s][li]) continue;
            timed[s][li] = stamp;
            struct { fc_host::CardTimes card; int layer, pad; fc_host::PoolTimes pool; int more[6]; } r{from, li, 0, {}, {}};
            static_assert(sizeof r == 128);
            if (from.taken > 0) r.pool = pool->times(from.number);
            if (li == 63) r.pool = {0, 0, laps[0], laps[1], laps[2], laps[3]};
            fwrite(&r, sizeof r, 1, timeline);
        }
}

// At the end of the load. Whatever does not fit the setting is said once and leaves everything as it is without it
void CardCore::host_experts_start() {
    host_experts_.reset();
    const std::string how = options().host_experts ? options().host_experts : "0";
    if (how == "0" || options().host_share == 0) return;
    const auto off = [&](const char* why) { fprintf(stderr, "[fastcore] GPU%d experts on the processor (SPEEDY_FC_HOST_EXPERTS=%s): off, %s\n", dev_, how.c_str(), why); };
    if (how != "1" && how != "auto") return off("the setting is 0, 1 or auto");
    if (!ec_n_) return off("every expert is on the card");
    if (!ec_on_) return off("not without the expert cache");
    if (p_.ngpu != 1 || p_.pp() || card_workers_ != 1) return off("only for one card");
    if (dt_) return off("not together with experts on the disk");
    auto x = std::make_shared<HostExperts>();
    int trial_layer = 0;
    std::vector<int> trial;  // groups for the first timing
    for (const Layer& L : L_) {
        if (!L.ncold) continue;
        if (!L.csrc.empty()) return off("the experts in host memory are not in one piece");
        const fc_host::Form* f = fc_host::form_for(L.wf);
        if (!f || (x->form && f != x->form)) return off("the processor has no kernel for this form of the experts");
        if (!x->form) {
            trial_layer = (int)(&L - L_.data());
            for (int j = 0; j < std::min(L.ncold, 256); j++) trial.push_back(j);  // (more than the processor's caches hold)
        }
        x->form = f;
    }
    CHECK(x->form->bytes(H) == GRP_BYTES && fc_host::kSlice == GRP && H <= fc_host::kMaxWidth, "experts on the processor: groups of %zu bytes, the kernel knows %zu",
          (size_t)GRP_BYTES, x->form->bytes(H));
    // cores stay free for the thread that launches the steps, the server and other programs; settle() below frees more
    const int cores = fc_os::processor_cores();
    if (cores < 6 && how == "auto") return off("fewer than 6 processor cores");
    if ((double)fc_hostmem::total() < 40.0 * (1ull << 30) && how == "auto") return off("less than 40 GB of main memory");
    const auto& asked = options().host_threads;
    const int workers = asked.set ? std::clamp(asked.or_(1), 1, 256) : std::max(1, cores - (cores <= 4 ? 1 : std::max(2, cores / 8)));
    if (cudaHostAlloc((void**)&x->host, sizeof *x->host, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        x->host = nullptr;
        return off("no host memory for the exchange");
    }
    memset((void*)x->host, 0, sizeof *x->host);
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&x->card, x->host, 0));
    x->words = (HostWords*)dalloc(sizeof(HostWords));
    x->pool = std::make_unique<fc_host::Pool>(*x->form, H, x->host, workers, [this](int layer, int j) { return ec_src_[L_[layer].coff + j]; });
    // 5 ms a round: enough groups to come from main memory where the processor is fast, no long start where it is slow
    const double first = x->pool->measure(trial_layer, {trial.begin(), trial.begin() + std::min<size_t>(8, trial.size())}, 3, 2);
    trial.resize(std::min(trial.size(), (size_t)std::clamp(5000 / std::max(first, 1.0), 8.0, 256.0)));
    const double link_us = (double)GRP_BYTES / (1e3 * (ec_st_.seed_gbs > 0 ? ec_st_.seed_gbs : 26.0));
    const double pool_us = asked.set ? x->pool->measure(trial_layer, trial, 3, 3) : x->pool->settle(trial_layer, trial);
    x->shares = std::make_unique<fc_host::Shares>(pool_us, link_us, LAYERS, how == "1", options().host_share);
    if (!asked.set) {
        x->crew = std::make_unique<fc_host::Crew>(workers, x->pool->workers());
        x->pool->use(x->crew->workers());
    }
    x->look = x->reset = x->pool->stats();
    HostWords w{};
    w.post = x->host->posted;
    if (options().host_timeline) {
        x->timeline = fopen(options().host_timeline, "wb");
        if (!x->timeline) fprintf(stderr, "[fastcore] SPEEDY_FC_HOST_TIMELINE: %s cannot be written, no timeline\n", (const char*)options().host_timeline);
        w.timeline = x->timeline != nullptr;
    }
    CUDA_CHECK(cudaMemcpy(x->words, &w, sizeof w, cudaMemcpyHostToDevice));
    host_experts_ = std::move(x);
    // The workers take steps of at most kRows rows, and the long lookup steps (9 or 17 rows) brought every missing group
    // over the link: 12 GB, 7 instead of 8 or 16 lookup drafts: prose / code / 10K 121.3 -> 127.0 tok/s (without lookup
    // 128.9), code written out again 116 -> 153 (without lookup 136)
    ec_order_ = options().admit_late.or_(2);  // the cache's copies behind the launch: +5 % at 12 GB
    if (!env_set("SPEEDY_FC_LK_MIN")) lk_mmin_ = 12;  // shorter matches fail too often for what their rows bring from host memory
    if (!env_set("SPEEDY_FC_LK_LMAX")) {
        lk_lmax_ = std::min(lk_lmax_, fc_host::kRows - 1);
        lk_llo_ = std::min(lk_llo_, lk_lmax_);
    }
    // the way of working in a word: a start value, steps go on by what they measure
    const double forced = options().host_share, part = forced > 0 ? std::min(forced, 1.0) : link_us / (link_us + pool_us);
    char way[160];
    snprintf(way, sizeof way, "%s, about %.0f %% of the missing groups to the processor%s", part >= 0.8 ? "mostly the processor" : part >= 0.3 ? "both together" : "mostly the link", part * 100,
             forced > 0 ? " (SPEEDY_FC_HOST_SHARE)" : how == "1" ? " at first" : " at first, none where that saves no time");
    fprintf(stderr, "[fastcore] GPU%d experts on the processor (SPEEDY_FC_HOST_EXPERTS=%s): %d of %d workers, %s, %.1f us per group (%.0f GB/s) against %.1f over the link (%.0f GB/s): %s\n", dev_, how.c_str(),
            host_experts_->pool->workers(), workers, host_experts_->form->name, pool_us, GRP_BYTES / pool_us / 1e3, link_us, GRP_BYTES / link_us / 1e3, way);
}
// Before every written step: what the card reported since, and whether the host takes part (host_step_)
void CardCore::host_experts_tick() {
    HostExperts& x = *host_experts_;
    for (int li = 0; li < fc_host::kReports; li++) {
        const uint64_t w = *(volatile uint64_t*)&x.host->report[li];
        if (w == x.reports[li]) continue;
        x.reports[li] = w;
        const fc_host::Report r = fc_host::Report::of(w);
        x.shares->seen(r);
        x.missed += r.missed;
        x.taken += r.taken;
    }
    if (x.timeline) x.write_times();
    const double now = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(), step_us = x.at ? now - x.at : 0;
    x.at = now;
    const fc_host::PoolStats p = x.pool->stats();
    const long long groups = p.groups - x.look.groups;
    const bool was = x.shares->on();
    host_step_ = x.shares->step(step_us, groups > 0 ? (p.busy_us - x.look.busy_us) / (double)groups : 0);
    x.look = p;
    if (x.crew && x.crew->step(x.shares->with_us(), x.shares->without_us())) x.pool->use(x.crew->workers());
    x.hosted += host_step_;
    if (host_step_) {
        CUDA_CHECK(cudaMemcpyAsync(&x.words->rule, &x.shares->rule(), sizeof(fc_host::Rule), cudaMemcpyHostToDevice, st_));
        x.pool->stir();
    }
    if (++x.steps < 1024 && was == x.shares->on()) return;
    if (x.steps >= 64) {  // (not a line for every change)
        fprintf(stderr, "[fastcore] GPU%d experts on the processor: %s, in %lld of %lld steps, %lld of %lld missing groups in them, %.1f us per group, %.1f over the link, %d workers\n", dev_,
                x.shares->on() ? "on" : "off", x.hosted, x.steps, x.taken, x.missed, x.shares->pool_us(), x.shares->link_us(), x.pool->workers());
        x.steps = x.hosted = x.taken = x.missed = 0;
    }
}
// after the last step, with the stream drained
void CardCore::host_experts_stop() {
    host_experts_.reset();
    host_step_ = false;
}

bool CardCore::host_takes(const Layer& L, int m) const { return host_step_ && m <= fc_host::kRows && L.ncold > 0 && &L != &mtp_; }
void CardCore::host_lap(int i) {
    if (host_experts_ && host_experts_->timeline)
        host_experts_->laps[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void CardCore::host_mark(int mark) {
    if (host_step_ && host_experts_->timeline) k_host_mark<<<1, 1, 0, st_>>>(host_experts_->words, mark, host_experts_->card);
}
void CardCore::host_post(Layer& L, int m) {
    const HostExperts& x = *host_experts_;
    k_host_post<<<1, kHostPostThreads, 0, st_>>>(jobs_, njobs_, jw_, xh_, m, L.hgroups, L.ncold, GRP_BYTES, (int)(&L - L_.data()), x.words, x.card);
}
void CardCore::host_join(Layer& L, int m) {
    k_host_join<<<m, kHostJoinThreads, 0, st_>>>(part_, host_experts_->words, (int)(&L - L_.data()), host_experts_->card);
}

void CardCore::host_stats(EcStats& s) const {
    if (!host_experts_) return;
    const fc_host::PoolStats now = host_experts_->pool->stats(), &z = host_experts_->reset;
    s.host_groups = now.groups - z.groups;
    s.host_us = now.busy_us - z.busy_us;
}
void CardCore::host_stats_reset() {
    if (!host_experts_) return;
    host_experts_->reset = host_experts_->pool->stats();
}
