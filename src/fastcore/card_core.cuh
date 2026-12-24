// src/fastcore/card_core.cuh - part of core.cu
// One card's worker: what is set for the whole process before the first is made, its construction, its streams.
#pragma once

namespace speedy::fastcore { inline namespace FC_MODEL {

static void pp_link_emul(size_t bytes, cudaStream_t st);
static size_t pp_lend_want(int dev);
static bool pp_lend_res();

std::atomic<bool> g_lookup_off{false};

// Two small cards that load at the same time: when one runs out, the other stops between two steps of its own load, as if
// an allocation had failed there
static void small_abort_point() {
    if (tl_load_throws && g_small_abort().load(std::memory_order_relaxed)) throw QeLoadAbort();
}

// ---- set before the workers are made

static double g_yarn_req = 0, g_host_reg_plan = 0, g_host_link_gbps = 0;  // the last: 0 = not measured
void set_yarn_factor(double f) { g_yarn_req = f; }
void set_host_reg_plan(double bytes) { g_host_reg_plan = bytes; }
void set_host_link_gbps(double gbps) { g_host_link_gbps = gbps; }
double host_link_gbps() { return g_host_link_gbps; }
long long cp_ctx_of(long long ctx) { return std::min(ctx, std::max<long long>(8192, env_ll("SPEEDY_FC_CP_MAX_CTX", 262144))); }

// A slow link between host and card, for trying out what the engine chooses on one (SPEEDY_FC_TEST_LINK_GBPS). Only copies
// can be slowed, not what kernels read from the host
static bool link_host_emul() {
    static const bool on = env_int("SPEEDY_FC_TEST_LINK_HOST", 0) && env_double("SPEEDY_FC_TEST_LINK_GBPS", 0.0) > 0;
    return on;
}

// GB/s from the host to the slowest of the cards, 0: could not be measured
double probe_host_link(const std::vector<int>& devices) {
    constexpr size_t kBytes = (size_t)64 << 20;
    constexpr int kCopies = 4;
    void* host = nullptr;
    if (cudaHostAlloc(&host, kBytes, cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    memset(host, 1, kBytes);
    double slowest = 0;
    for (const int d : devices) {
        void* card = nullptr;
        CUDA_CHECK(cudaSetDevice(d));
        if (cudaMalloc(&card, kBytes) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        const auto copies = [&](int n) { while (n-- > 0) CUDA_CHECK(cudaMemcpyAsync(card, host, kBytes, cudaMemcpyHostToDevice, 0)); };
        cudaEvent_t begin, end;
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));
        copies(1);  // wakes the link up
        CUDA_CHECK(cudaEventRecord(begin, 0));
        copies(kCopies);
        CUDA_CHECK(cudaEventRecord(end, 0));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        const double gbps = ms > 0 ? kCopies * (double)kBytes / (ms * 1e6) : 0;
        slowest = slowest > 0 ? std::min(slowest, gbps) : gbps;
        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaEventDestroy(end));
        CUDA_CHECK(cudaFree(card));
    }
    cudaFreeHost(host);
    if (!link_host_emul()) return slowest;
    const double pretended = env_double("SPEEDY_FC_TEST_LINK_GBPS", 0.0);
    return slowest > 0 ? std::min(slowest, pretended) : pretended;
}

// Cards taken for smaller ones, for trying out the rules for little memory (SPEEDY_FC_TEST_VRAM_GB, one size or one per card)
static const fc_stages::VramList& test_vram_list() {
    static const fc_stages::VramList l = fc_stages::parse_vram_list(env_str("SPEEDY_FC_TEST_VRAM_GB"));
    return l;
}
double test_vram_gb(int card) { return fc_stages::vram_list_at(test_vram_list(), card); }
bool test_vram_any() { return fc_stages::vram_list_any(test_vram_list()); }
void test_vram_log(const char* tag, FILE* f) {
    const fc_stages::VramList& l = test_vram_list();
    if (l.gb.empty()) return;
    std::ostringstream m;
    m << tag << "SPEEDY_FC_TEST_VRAM_GB=" << env_str("SPEEDY_FC_TEST_VRAM_GB") << ": ";
    if (test_vram_any()) {
        m << "cards count as smaller ones, for tests only:";
        for (const double gb : l.gb) gb > 0 ? m << " " << gb << " GiB" : m << " own size";
        if (l.gb.size() > 1) m << " (in device order, the last for all further cards)";
    }
    if (!l.bad.empty()) {
        m << (test_vram_any() ? "; " : "") << "ignored, not a number above 0: entry";
        for (const int at : l.bad) m << " " << at;
    }
    fprintf(f, "%s\n", m.str().c_str());
}

// ---- positions beyond those the model was trained on

double yarn_factor() {
    const double f = env_set("SPEEDY_FC_YARN") ? env_double("SPEEDY_FC_YARN", 0) : g_yarn_req;
    return f > 1 ? f : 0;
}
// Turning speeds of the rotary pairs, slowed by `factor` for the slow pairs and unchanged for the fast ones (those that turn
// more than 32 times over the trained context), a ramp between (down to one turn)
static YarnTab yarn_table(double factor) {
    YarnTab t;
    if (factor <= 1) return t;
    const auto pair_with_turns = [](double turns) {
        return ROT * std::log(MODEL_CTX / (turns * 2 * std::numbers::pi)) / (2 * std::log(THETA));
    };
    const double first = std::max(0.0, std::floor(pair_with_turns(32)));
    double last = std::min(ROT - 1.0, std::ceil(pair_with_turns(1)));
    if (last == first) last += 0.001;
    for (int i = 0; i < ROT / 2; i++) {
        const float period = (float)std::pow(THETA, (double)(2 * i) / ROT);
        const float plain = 1.f / period, slowed = 1.f / ((float)factor * period);
        const float keep = 1.f - (float)std::clamp((i - first) / (last - first), 0.0, 1.0);
        t.inv[i] = slowed * (1.f - keep) + plain * keep;
    }
    t.m = (float)(0.1 * std::log(factor) + 1.0);
    t.on = 1;
    return t;
}
bool exact_positions(int max_ctx) { return yarn_factor() == 0 && max_ctx > NATIVE_CTX && options().exact_far_positions; }
// The card's table. Without one the kernels compute the speeds themselves: exact enough up to NATIVE_CTX
void CardCore::rope_init() {
    const auto give = [](const YarnTab& t) { CUDA_CHECK(cudaMemcpyToSymbol(g_yarn, &t, sizeof t)); };
    if (const double factor = yarn_factor(); factor > 0) {
        const YarnTab t = yarn_table(factor);
        give(t);
        if (p_.rank == 0)
            fprintf(stderr, "[fastcore] YaRN RoPE: factor %.3f (original %d), attention factor %.4f, context %d\n", factor, MODEL_CTX, t.m, max_ctx_);
    } else if (exact_positions(max_ctx_)) {
        YarnTab t;
        for (int i = 0; i < ROT / 2; i++) t.inv[i] = (float)std::pow(THETA, -2.0 * i / ROT);
        t.m = 1.f;
        t.on = 1;
        give(t);
        if (p_.rank == 0) fprintf(stderr, "[fastcore] RoPE: context %d > %d: frequencies and sin / cos in double (SPEEDY_FC_ROPE_ACC=0: off)\n", max_ctx_, NATIVE_CTX);
    } else if (g_small_card()) {
        // a load tried again with a shorter context: the table of the first try must go. Only there: a worker for prompts with a
        // shorter context shares its card with one that needs the table
        YarnTab t{};
        t.on = 0;
        give(t);
    }
}

// ---- workers on a card

// Every worker's card, and those that give memory back when a matrix kernel needs a workspace. Never destroyed: workers may
// still be released while the process ends
static std::mutex& card_workers_mu() { static std::mutex* const m = new std::mutex; return *m; }
static std::vector<int>& card_workers() { static auto* const v = new std::vector<int>; return *v; }
static std::mutex& gemm_hook_mu() { static std::mutex* const m = new std::mutex; return *m; }
static std::map<int, std::vector<CardCore*>>& gemm_hook_card() { static auto* const v = new std::map<int, std::vector<CardCore*>>; return *v; }

// What exists once per card belongs to its first worker. The watchdog names a worker by its rank, or by its number in a
// pipeline; a further one that only reads prompts gets a number of its own, or its waits would be reported as the first's
void CardCore::join_card() {
    {
        std::lock_guard<std::mutex> hold(card_workers_mu());
        std::vector<int>& cards = card_workers();
        dev_first_ = std::count(cards.begin(), cards.end(), dev_) == 0;
        cards.push_back(dev_);
    }
    if (p_.pp()) wdid_ = p_.wid >= 0 ? p_.wid : p_.stage;
    else wdid_ = dev_first_ ? p_.rank : kWdCrumbCp + (dev_ & 7);
    if (dev_first_) fc_wd_init(wdid_, dev_);
    else if (!p_.pp()) fc_wd_cp_alias(dev_);
    fc_wd_stream(wdid_, dev_, (void*)st_);
}

int CardCore::s_tp_st_prio = 0;
int CardCore::s_cp_res = 0;

CardCore::CardCore(const Plan& p, int device, const Comm& comm, int max_ctx) : p_(p), dev_(device), max_ctx_(max_ctx), comm_(comm) {
    CHECK(max_ctx_ <= MODEL_CTX || kv_ram_mode(), "fastcore: a context of %d (> %d) needs SPEEDY_FC_KV=ram", max_ctx_, MODEL_CTX);
    const bool split = p_.ngpu > 1;
    CUDA_CHECK(cudaSetDevice(dev_));
    share_ = share_for_rank(dev_);
    if (!share_ && s_cp_res > 0) part_share_ = share_for_prompts(dev_, s_cp_res);
    mkstream(&st_, cudaStreamNonBlocking, split ? s_tp_st_prio : 0);
    cp_part_init();
    rope_init();
    kv4_ = kv4_mode();
    // Every card can compute a prompt's queries for the other cards' heads itself, from the rows it gathers anyway, instead
    // of receiving them (6 to 8 KB per token and layer): the same products, so the same bits. Costs 8 to 11 MB per layer;
    // pays where the cards cannot write to each other directly
    const bool far = comm_.xfer == kXferCE || comm_.xfer == kXferHost;
    qx_on_ = split && NQ % p_.ngpu == 0 && options().queries_on_every_card.or_(far);
    agq_on_ = split && !env_str("SPEEDY_FC_STATS");  // the experts' input travels quantized; the routing counts read it as it was
    join_card();
    gemv_workspace_init();
    ::dn_chunk_init();
    const auto shared = [](auto kernel, size_t bytes) { CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes)); };
    shared(k_qsa_attn_tc2<2, true>, TB_SMEM);
    shared(k_qsa_attn_tc2<2, true, true>, TB_SMEM);
    shared(k_dn_rec, (128 * 128 + 256) * 4);

    const auto words = [&](auto*& p, size_t n) { p = (std::remove_reference_t<decltype(p)>)dalloc(n * 4); };
    words(ctr_.seq, 1);
    words(ctr_.done, 2);
    words(ctr_.go, 1);
    words(ctr_.bar, 2);
    words(ctr_.ss, kCommBlocks * kMaxBatchRows);
    words(ctr_.epoch, 1);
    comm_bind_ll_scrub(ctr_, comm_, p_.rank);
    words(ctr_.ready, 4096);
}

// ---- streams

void CardCore::mkstream(cudaStream_t* s, unsigned flags, int priority) {
    if (share_) {
        *s = share_.stream(flags, priority);
        comm_stream_sms(*s, share_.processors);  // sums between the cards launch no more blocks than run at once
    } else {
        CUDA_CHECK(cudaStreamCreateWithPriority(s, flags, priority));
    }
    mk_streams_.push_back(*s);
}

// A worker that reads prompts beside one that decodes: streams in its part of the card, made now so that nothing has to be
// made while serving. Without them it keeps using the whole card
void CardCore::cp_part_init() {
    if (!part_share_) return;
    try {
        st_part_ = part_share_.stream(cudaStreamNonBlocking, 0);
        cpst_part_ = part_share_.stream(cudaStreamNonBlocking, 0);
        if (cudaEventCreateWithFlags(&part_ev_, cudaEventDisableTiming) != cudaSuccess) throw std::runtime_error("no event");
    } catch (const std::exception&) {
        (void)cudaGetLastError();
        fprintf(stderr, "[fastcore] D3: GPU%d: the partition's streams could not be made: the C worker keeps every SM (SPEEDY_FC_CP_SMRES ignored)\n", dev_);
        part_share_ = {};
        st_part_ = cpst_part_ = nullptr;  // one that was made stays unused
        part_ev_ = nullptr;
        return;
    }
    comm_stream_sms(st_part_, part_share_.processors);
    comm_stream_sms(cpst_part_, part_share_.processors);
    st_main_ = st_;
    g_cp_part_live.store(true, std::memory_order_relaxed);
}

// Its work goes on in that part of the card, or on all of it, behind what is already queued. If the driver refuses, it stays
// where it was
void CardCore::cp_part(bool on) {
    on = on && part_share_ && st_part_;
    if (on == part_on_) return;
    const auto move = [&](cudaStream_t& now, cudaStream_t to) {
        if (cudaEventRecord(part_ev_, now) != cudaSuccess || cudaStreamWaitEvent(to, part_ev_, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        now = to;
        return true;
    };
    if (cudaSetDevice(dev_) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (!move(st_, on ? st_part_ : st_main_)) return;
    part_on_ = on;
    if (!cpst_) return;  // the stream that hands K / V to the decoding worker
    if (!cpst_main_) cpst_main_ = cpst_;
    move(cpst_, on ? cpst_part_ : cpst_main_);
}

}}  // namespace speedy::fastcore::FC_MODEL
