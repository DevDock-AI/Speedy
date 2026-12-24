unsigned CardCore::nf_check(const char* what, int pos) {
    if (!nf_h_) return 0;
    static const bool inject = env_int("SPEEDY_FC_GUARD_TEST", 0);  // test: as if it fired
    // SPEEDY_FC_GUARD_TEST_AT=a,b,...: only the a-th, b-th, ... check of each card fires (unset: every check, as before)
    static const std::vector<int> inject_at = [] {
        std::vector<int> v;
        if (const char* e = env_str("SPEEDY_FC_GUARD_TEST_AT"))
            for (const char* q = e; *q;) {
                v.push_back(atoi(q));
                while (*q && *q != ',') q++;
                if (*q) q++;
            }
        return v;
    }();
    const bool inj = inject && (inject_at.empty() || std::find(inject_at.begin(), inject_at.end(), nf_calls_) != inject_at.end());
    nf_calls_++;
    const unsigned real = *(volatile unsigned*)nf_h_, c = real + (inj ? 1u : 0u);
    if (c == nf_seen_) return 0;
    unsigned mask = 0;
    for (int r = 0; r < MAXM; r++)
        if (((volatile unsigned*)nfr_h_)[r]) {
            mask |= 1u << r;
            nfr_h_[r] = 0;
        }
    if (inj && !mask) mask = 1;
    char lay[96] = "";
    fprintf(stderr, "[fastcore] GUARD GPU%d rank %d of %d, stage %d of %d (layers %d-%d): non-finite lm_head input in %s at position %d, "
            "rows 0x%x, check %d (%u launch blocks so far)%s\n", dev_, p_.rank, p_.ngpu, p_.stage, p_.nstage, p_.l0, p_.l1 - 1, what, pos,
            mask, nf_calls_, c, lay);
    fflush(stderr);
    nf_seen_ = real;  // (an injected fault does not shift the count)
    static const int mode = env_int("SPEEDY_FC_GUARD", 1);
    if (mode == 3) {
        static std::atomic<int> once{0};
        if (once.exchange(1)) fc_os::wait_forever();  // one card reports and aborts (one stack dump in the log)
        fprintf(stderr, "[fastcore] FATAL: the forward produced non-finite values (%s, position %d); exiting instead of "
                        "emitting garbage tokens (SPEEDY_FC_GUARD=3)\n", what, pos);
        fflush(stderr);
        fflush(stdout);
        fc_log::drain();
        abort();
    }
    if (mode != 1) return 0;
    nf_pending_ |= mask;
    return mask;
}

// slow-link emulation of a pipeline hop (SPEEDY_FC_TEST_LINK_GBPS, test only): the stream waits until the emulated link
// carried the bytes, minus what the real copy already took at SPEEDY_FC_PP_REAL_GBPS (default 24)
__global__ void k_pp_spin(unsigned long long ns) {  // wall-clock wait (global timer), not SM clocks
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { __nanosleep(1000); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
static void pp_link_emul(size_t bytes, cudaStream_t st) {
    static const double gbps = env_double("SPEEDY_FC_TEST_LINK_GBPS", 0.0), real = env_double("SPEEDY_FC_PP_REAL_GBPS", 24.0);
    if (gbps <= 0 || !bytes) return;
    const double ns = bytes / gbps - (real > 0 ? bytes / real : 0.0);
    if (ns > 1000) k_pp_spin<<<1, 1, 0, st>>>((unsigned long long)ns);
}
bool CardCore::pp_hop16() {
    static const bool on = env_int("SPEEDY_FC_PP_HOP16", 0) != 0;
    return on;
}
__global__ void k_pp_pack16(const float* __restrict__ x, bf16* __restrict__ y, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __float2bfloat16(x[i]);
}
__global__ void k_pp_unpack16(const bf16* __restrict__ x, float* __restrict__ y, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __bfloat162float(x[i]);
}
