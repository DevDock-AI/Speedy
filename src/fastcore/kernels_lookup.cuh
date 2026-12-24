// src/fastcore/kernels_lookup.cuh - part of core_kernels.cuh (included there, inside namespace speedy::fastcore)
__global__ void k_hist_add(int* __restrict__ hd, int* __restrict__ hn, const int* __restrict__ em, int* __restrict__ rg) {
    if (threadIdx.x != 0) return;
    const int n = *hn, c = em[0];
    for (int i = 0; i < c; i++) { hd[n + i] = em[1 + i]; lk_region_tok(em[1 + i], rg); }
    *hn = n + c;
}
// candidate end position j < n - 1: match length of hd[.. j] with the suffix hd[.. n - 1] -> max (len, j)
__global__ void k_lk_scan(const int* __restrict__ hd, const int* __restrict__ hn, unsigned long long* __restrict__ best) {
    const int n = *hn;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long key = 0ull;
    if (j < n - 1 && hd[j] == hd[n - 1]) {
        int s = 1;
        while (s < 32 && j - s >= 0 && hd[j - s] == hd[n - 1 - s]) s++;
        key = ((unsigned long long)s << 32) | (unsigned)j;
    }
    // block max, one atomic per block
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o); key = t > key ? t : key; }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(best, b);
    }
}
// global answer corpus (SuffixDecoding style, fc_lookup_corpus): earlier answers separated by -1; candidate end j of
// the corpus: match length with the history's suffix (<= 32, never across a separator) -> max (len, j). Grid-stride
// over the filled part (cn), so the cost follows the corpus size
__global__ void k_lk_scan_c(const int* __restrict__ cd, const int* __restrict__ cn, const int* __restrict__ hd,
                            const int* __restrict__ hn, unsigned long long* __restrict__ best) {
    const int n = *hn, nc = cn[1] > 0 ? cn[1] : cn[0];
    if (n < 1) return;
    const int last = hd[n - 1];
    unsigned long long key = 0ull;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nc - 1; j += gridDim.x * blockDim.x)
        if (cd[j] == last && cd[j + 1] >= 0) {
            int s = 1;
            while (s < 32 && j - s >= 0 && n - 1 - s >= 0 && cd[j - s] == hd[n - 1 - s]) s++;
            const unsigned long long k2 = ((unsigned long long)s << 32) | (unsigned)j;
            key = k2 > key ? k2 : key;
        }
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long t = __shfl_xor_sync(0xffffffffu, key, o); key = t > key ? t : key; }
    __shared__ unsigned long long wmax[8];
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0ull;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) b = wmax[w] > b ? wmax[w] : b;
        if (b) atomicMax(best, b);
    }
}
// drafts: L tokens after the match: lmax when the match has >= hi tokens, llo when >= mmin, else 0 (an MTP step);
// out (host-mapped): [L, drafts...]; lk (device): the same for the next step's verify rows. best is reset.
// cd (corpus, may be null): its match (bestc) is taken when strictly longer than the history's and >= cmin tokens
// (another request's text: a short match there rarely continues); the drafts stop at the answer's end
__global__ void k_lk_emit(const int* __restrict__ hd, const int* __restrict__ hn, unsigned long long* __restrict__ best,
                          int mmin, int llo, int hi, int lmax, int* __restrict__ lk, int* __restrict__ out,
                          const int* __restrict__ rg, const int* __restrict__ rp, const int* __restrict__ cd = nullptr,
                          unsigned long long* __restrict__ bestc = nullptr, int cmin = 12) {
    if (threadIdx.x != 0) return;
    const unsigned long long b = *best;
    *best = 0ull;
    int s = (int)(b >> 32), j = (int)(b & 0xffffffffu), n = *hn;
    if (cd) {
        const unsigned long long bc = *bestc;
        *bestc = 0ull;
        const int sc = (int)(bc >> 32);
        if (sc > s && sc >= cmin) {  // drafts from the corpus: point hd at it, n - 1 - j = the tokens before the separator
            const int jc = (int)(bc & 0xffffffffu);
            int run = 0;
            while (run < 32 && cd[jc + 1 + run] >= 0) run++;
            hd = cd;
            s = sc;
            j = jc;
            n = jc + 1 + run;
        }
    }
    int L = 0;
    if (rp) {  // region policy rp = {code: nmin, beta x4, lmin, lmax; text: nmin, beta x4, lmin, lmax}
        const int* q = rp + ((rg[0] || rg[1]) ? 0 : 4);
        if (s >= q[0]) L = min(min(max(s * q[1] / 4, q[2]), q[3]), n - 1 - j);
    } else if (s >= mmin) L = min(s >= hi ? lmax : llo, n - 1 - j);
    lk[0] = L;
    out[0] = L;
    out[31] = s;  // raw match length (statistics / policy tuning)
    for (int i = 0; i < L; i++) { lk[1 + i] = hd[j + 1 + i]; out[1 + i] = hd[j + 1 + i]; }
}
// MTP draft chain after a lookup step only when the next step is an MTP step (no lookup drafts)
__global__ void k_lk_cond(cudaGraphConditionalHandle h, const int* __restrict__ lk) {
    if (threadIdx.x == 0) cudaGraphSetConditional(h, lk[0] == 0 ? 1u : 0u);
}
// next verify rows = [last emitted token, the L lookup drafts]
__global__ void k_vtok_lk(int* __restrict__ vtok, const int* __restrict__ lk, int L) {
    const int i = threadIdx.x;
    if (i < L) vtok[1 + i] = lk[1 + i];
}
