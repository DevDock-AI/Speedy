// src/fastcore/kernels_host.cuh - the card's side of the experts on the processor (host_experts.hpp): included by step_host.cuh and,
// compiled as C++, by tests/fastcore/host_kernels_test.cpp. Both bring host_clock(), the time in ns.

// what the two kernels keep on the card
struct HostWords {
    fc_host::Rule rule;  // written before every step with these kernels
    unsigned post;       // number of the last post (HostExchange::posted)
    int missed, taken;   // of the running layer
    unsigned long long at;  // when it was posted, ns
    unsigned long long begin, marks[4];  // of a timeline: before the layer's router, the step's own
    int jobs, timeline;                  // of the running layer; timeline: is there one
};
constexpr int kHostPostThreads = 512;

// Only with a timeline: the time at this place of the step. mark < 0: a layer begins; 3: the last of the step, all go to the host
__global__ void k_host_mark(HostWords* __restrict__ words, int mark, fc_host::HostExchange* __restrict__ e) {
    const unsigned long long now = host_clock();
    if (mark < 0) {
        words->begin = now;
        return;
    }
    words->marks[mark] = now;
    if (mark != 3) return;
    fc_host::CardTimes& t = e->times[words->rule.stamp % fc_host::kTimedSteps][63];
    t.begin = words->marks[0], t.post = words->marks[1], t.own = words->marks[2], t.end = now;
    t.jobs = t.missed = t.taken = 0, t.number = words->post;
    __threadfence_system();
    fc_st_release_sys(&t.stamp, words->rule.stamp + 1);
}

// After the job list of a step with m <= fc_host::kRows rows: of the jobs that read their group from this layer's host memory
// [cold, cold + ncold groups) the first ones stay with the card, the others leave the list for the host, which gets them with the
// input rows. The order of the jobs that stay does not change. One block.
__global__ void __launch_bounds__(kHostPostThreads) k_host_post(MoeJob* __restrict__ jobs, int* __restrict__ njobs, float* __restrict__ jw,
                                                                const __half* __restrict__ xh, int m, const char* cold, int ncold, size_t group_bytes,
                                                                int layer, HostWords* __restrict__ words, fc_host::HostExchange* __restrict__ e) {
    __shared__ unsigned from_host[kHostPostThreads / 32];
    __shared__ int nj, stay, take;
    const int i = threadIdx.x, warp = i >> 5, lane = i & 31;
    if (i == 0) nj = *njobs;
    __syncthreads();
    MoeJob job;
    float w[fc_host::kRows];
    int number = -1;
    if (i < nj) {
        job = jobs[i];
        const uintptr_t at = reinterpret_cast<uintptr_t>(job.gq), first = reinterpret_cast<uintptr_t>(cold);
        if (at >= first && at < first + (size_t)ncold * group_bytes) number = (int)((at - first) / group_bytes);
#pragma unroll
        for (int r = 0; r < fc_host::kRows; r++) w[r] = r < m ? jw[(size_t)i * MAXM + r] : 0.f;
    }
    const unsigned mine = __ballot_sync(0xffffffffu, number >= 0);
    if (lane == 0) from_host[warp] = mine;
    __syncthreads();
    int before = __popc(mine & ((1u << lane) - 1u)), missed = 0;  // groups from host memory before this job, and in all
#pragma unroll
    for (int k = 0; k < kHostPostThreads / 32; k++) {
        const int n = __popc(from_host[k]);
        missed += n;
        if (k < warp) before += n;
    }
    if (i == 0) {
        const fc_host::Rule& rule = words->rule;
        int t = (int)(rule.base + rule.slope * (float)missed);
        if (t > missed) t = missed;
        if (t < rule.at_least || !(rule.layers >> (layer & 63) & 1) || nj > kHostPostThreads) t = 0;  // (more jobs than threads: never with 8 rows)
        take = t < fc_host::kMaxGroups ? t : fc_host::kMaxGroups;
        stay = missed - take;
        words->missed = missed;
        words->taken = take;
        words->jobs = nj;
        words->at = host_clock();
        if (take) *njobs = nj - take;
    }
    __syncthreads();
    if (take == 0) return;
    // the host's: the last ones
    const bool host = number >= 0 && before >= stay;
    const int k = before - stay;  // its place in the host's list
    if (i < nj && !host && k > 0) {
        jobs[i - k] = job;  // (every thread has read its job)
#pragma unroll
        for (int r = 0; r < fc_host::kRows; r++) if (r < m) jw[(size_t)(i - k) * MAXM + r] = w[r];
    }
    if (host) {
        e->group[k] = number;
#pragma unroll
        for (int r = 0; r < fc_host::kRows; r++) e->weight[k][r] = w[r];
    }
    const uint4* row = reinterpret_cast<const uint4*>(xh);
    for (int p = i; p < m * (H / 8); p += kHostPostThreads) {
        const int r = p / (H / 8), at = p % (H / 8);
        reinterpret_cast<uint4*>(e->x[r])[at] = row[(size_t)r * (H / 8) + at];
    }
    __syncthreads();
    if (i != 0) return;
    e->groups = take;
    e->rows = m;
    e->layer = layer;
    words->post++;
    __threadfence_system();
    fc_st_release_sys(&e->posted, words->post);
}

// After the card's own jobs: waits for the host's sums and adds them, and reports the times. One block per row
constexpr int kHostJoinThreads = 256;
__global__ void __launch_bounds__(kHostJoinThreads) k_host_join(float* __restrict__ part, HostWords* __restrict__ words, int layer, fc_host::HostExchange* __restrict__ e) {
    const bool sums = words->taken > 0;
    if (!sums && (blockIdx.x > 0 || threadIdx.x > 0)) return;
    if (threadIdx.x == 0) {
        const unsigned long long own = host_clock();
        const unsigned want = words->post;
        if (sums) for (unsigned ws = 0; (int)(fc_ld_acquire_sys(&e->done) - want) < 0;) FC_WD_POLL(ws, kWdHostExperts, -1, want, fc_ld_acquire_sys(&e->done));
        if (blockIdx.x == 0) {  // fc_host::Report
            const unsigned long long end = sums ? host_clock() : own;
            const auto units = [&](unsigned long long t) { t = (t - words->at) >> 6; return t < 0x3ffffull ? t : 0x3ffffull; };
            const auto count = [](int n) { return (unsigned long long)(n < 1023 ? n : 1023); };
            *(volatile unsigned long long*)&e->report[layer & 63] = (unsigned long long)(words->rule.stamp & 255u) << 56 | count(words->missed) << 46 |
                count(words->taken) << 36 | units(own) << 18 | units(end);
            if (words->timeline) {
                fc_host::CardTimes& t = e->times[words->rule.stamp % fc_host::kTimedSteps][layer & 63];
                t.begin = words->begin, t.post = words->at, t.own = own, t.end = end;
                t.jobs = words->jobs, t.missed = words->missed, t.taken = words->taken, t.number = want;
                __threadfence_system();
                fc_st_release_sys(&t.stamp, words->rule.stamp + 1);
            }
        }
    }
    if (!sums) return;
    __syncthreads();
    const float4* sum = reinterpret_cast<const float4*>(e->sum[blockIdx.x]);
    float4* to = reinterpret_cast<float4*>(part + (size_t)blockIdx.x * H);
    for (int c = threadIdx.x; c < H / 4; c += kHostJoinThreads) {
        const float4 s = __ldcg(sum + c), p = to[c];  // (past the first-level cache, as nothing else may be there)
        to[c] = make_float4(p.x + s.x, p.y + s.y, p.z + s.z, p.w + s.w);
    }
}
