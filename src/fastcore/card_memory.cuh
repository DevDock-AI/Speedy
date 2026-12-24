// src/fastcore/card_memory.cuh - part of core.cu
// Memory on the card that stays: plain allocations, and address ranges put together from pieces that several users share.
#pragma once

namespace speedy::fastcore { inline namespace FC_MODEL {

static CUmemAllocationProp vmm_here(CUdevice card) {
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = card;
    return p;
}

size_t CardCore::free_bytes() const {
    size_t free, all;
    CUDA_CHECK(cudaSetDevice(dev_));
    CUDA_CHECK(cudaMemGetInfo(&free, &all));
    return free;
}

void CardCore::set_load_oom_throw(bool on) {
    tl_load_throws = on;
    fc_ws_oom_throw(on);  // the workspaces of the matrix kernels, reserved during the same load
}
bool CardCore::load_oom_throw_on() { return tl_load_throws; }

// Zeros on the work stream, waited for: a plain cudaMemset runs on another stream and could land after the first kernel that
// fills the memory
void CardCore::dalloc_note(void* p, size_t bytes) {
    CUDA_CHECK(cudaMemsetAsync(p, 0, bytes, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    allocs_.push_back({p, bytes});
}

// null: no room, or nothing was asked for
void* CardCore::dalloc_try(size_t bytes) {
    void* p = nullptr;
    if (!bytes) return p;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return nullptr;
    }
    CUDA_CHECK(e);
    dalloc_note(p, bytes);
    wbytes_ += bytes;
    return p;
}

// Pretends that a load ran out of memory once this much is on the card, to try what happens then on computers that have enough:
// SPEEDY_FC_TEST_TP_LOAD_OOM (GB, where another layout of the cards is prepared), SPEEDY_FC_TEST_CP_LOAD_OOM (MB, a worker
// whose load throws)
static bool test_load_is_full(size_t loaded) {
    static const double layout = env_int("SPEEDY_FC_TEST_TP_LOAD_OOM", 0) * 1e9, worker = (double)env_ll("SPEEDY_FC_TEST_CP_LOAD_OOM", 0) * 1048576;
    return (layout > 0 && loaded >= layout && fc_load_oom_fallback_armed()) || (worker > 0 && loaded >= worker && tl_load_throws);
}

void* CardCore::dalloc(size_t bytes) {
    if (!bytes) return nullptr;
    void* p = dalloc_try(bytes);
    if (p && !vready_ && test_load_is_full(wbytes_)) {
        allocs_.pop_back();
        wbytes_ -= bytes;
        cudaFree(p);
        p = nullptr;
    }
    if (!p && vready_) {  // serving: the recorded graphs go first, then expert groups move to the host until it fits
        if (drop_all_graphs(nullptr) > 0) p = dalloc_try(bytes);
        for (int round = 0; !p && round < 64 && vram_reclaim(bytes + ((size_t)64 << 20), "a buffer allocated while serving"); round++)
            if (free_bytes() >= bytes) p = dalloc_try(bytes);
    }
    if (!p) dalloc_oom(bytes);
    return p;
}

// Says what to change, then ends the load (or throws, or starts again with less) or, while serving, the process
void CardCore::dalloc_oom(size_t bytes) {
    const int slots = num_slots() ? num_slots() : std::clamp(max_seqs_env(), 1, kMaxSlots);
    std::ostringstream m;
    m << std::fixed << std::setprecision(1) << "[fastcore] GPU" << dev_ << ": out of device memory " << (vready_ ? "while serving" : "at load") << ": "
      << bytes / 1048576.0 << " MB requested, " << free_bytes() / 1048576.0 << " MB free, " << std::setprecision(2) << wbytes_ / 1e9
      << " GB loaded so far. The settings need more VRAM than this card has: ";
    if (slots > 1) m << "lower SPEEDY_FC_MAX_SEQS (" << slots << " slots, ~103 MB of state per slot and card on 2 GPUs), ";
    m << "the context (--max-ctx)";
    if (!kv_ram_mode()) m << ", or use SPEEDY_FC_KV=ram (KV in host RAM)";
    m << "; SPEEDY_FC_EC_MARGIN_MB applies only to the expert cache";
    if (!vready_ && (options().biggest_prompt_batch.set || env_set("SPEEDY_FC_PFB")))
        m << "; SPEEDY_FC_PFB / SPEEDY_FC_PFB_BIG are set (prefill batches of " << pfbn_ << " rows, ~79 KB per row): lower them";
    fprintf(stderr, "%s\n", m.str().c_str());
    fflush(stderr);
    CHECK(!vready_, "fastcore: out of device memory while serving (see above)");
    if (tl_load_throws) throw QeDevOom();
    fc_load_oom_fallback();  // another layout of the cards or a smaller context, where one is prepared (does not return then)
    fc_load_oom_exit("out of device memory at load");
}

// ---- ranges of pieces (the driver's virtual memory)

// n pieces of physical memory of al_gran_ bytes each, at the end of a pool. Their handles stay: a piece may be mapped again
// into another range
bool CardCore::vmm_pieces(size_t n, std::vector<unsigned long long>& pool) {
    CUdevice card;
    if (cuDeviceGet(&card, dev_) != CUDA_SUCCESS) return false;
    const CUmemAllocationProp kind = vmm_here(card);
    for (size_t i = 0; i < n; i++) {
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, al_gran_, &kind, 0) != CUDA_SUCCESS) return false;
        pool.push_back((unsigned long long)h);
    }
    wbytes_ += n * al_gran_;
    return true;
}

// One range: `own` bytes of its own (rounded up to whole pieces), then the given pieces. The other cards of the split may
// write into it too: rows are sent between them directly. Null when the driver refuses any part of it
char* CardCore::vmm_range(size_t own, const std::vector<unsigned long long>& pieces) {
    const size_t g = al_gran_;
    own = (own + g - 1) / g * g;
    const size_t all = own + pieces.size() * g;
    CUdevice card;
    CUdeviceptr at = 0;
    if (cuDeviceGet(&card, dev_) != CUDA_SUCCESS || cuMemAddressReserve(&at, all, g, 0, 0) != CUDA_SUCCESS) return nullptr;
    std::vector<size_t> sizes;
    size_t end = 0;
    const auto map = [&](size_t bytes, CUmemGenericAllocationHandle h) {
        if (cuMemMap(at + end, bytes, 0, h, 0) != CUDA_SUCCESS) return false;
        sizes.push_back(bytes);
        end += bytes;
        return true;
    };
    if (own) {
        const CUmemAllocationProp kind = vmm_here(card);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, own, &kind, 0) != CUDA_SUCCESS || !map(own, h)) return nullptr;
        cuMemRelease(h);  // the mapping holds it
        wbytes_ += own;
    }
    for (const unsigned long long h : pieces)
        if (!map(g, (CUmemGenericAllocationHandle)h)) return nullptr;
    std::vector<CUmemAccessDesc> who(al_ndev_);
    for (int i = 0; i < al_ndev_; i++) {
        who[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        who[i].location.id = al_devs_[i];
        who[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if (cuMemSetAccess(at, all, who.data(), who.size()) != CUDA_SUCCESS) return nullptr;
    dalloc_note((void*)(uintptr_t)at, all);
    vmm_ranges_.push_back({(uintptr_t)at, std::move(sizes)});  // to unmap piece by piece
    return (char*)(uintptr_t)at;
}

// A K / V array whose end a biggest prompt batch may use as buffer rows (fresh: the pieces are made and put into al_pool_), or
// such a buffer (its pieces are the next ones of the pool)
char* CardCore::vmm_map(size_t own, size_t pieces, bool fresh) {
    if (fresh) {
        const size_t before = al_pool_.size();
        if (!vmm_pieces(pieces, al_pool_)) return nullptr;
        return vmm_range(own, {al_pool_.begin() + before, al_pool_.end()});
    }
    if (al_next_ + pieces > al_pool_.size()) return nullptr;
    const auto from = al_pool_.begin() + al_next_;
    al_next_ += pieces;
    return vmm_range(own, {from, from + pieces});
}

// A K / V array with two shared parts behind its own: first what a pipeline stage on this card may use (lend_pool_), then what
// the biggest prompt batches may (al_pool_)
char* CardCore::vmm_map3(size_t own, size_t lent, size_t batch) {
    const size_t a = lend_pool_.size(), b = al_pool_.size();
    if (!vmm_pieces(lent, lend_pool_) || !vmm_pieces(batch, al_pool_)) return nullptr;
    std::vector<unsigned long long> pieces(lend_pool_.begin() + a, lend_pool_.end());
    pieces.insert(pieces.end(), al_pool_.begin() + b, al_pool_.end());
    return vmm_range(own, pieces);
}

// ---- how much of the K / V arrays is in use

// Rows up to position `end` of the pool, with a margin. Not limited by one conversation's context: the pool may hold several,
// and a row left out here would be given to expert groups or prompt buffers while it still holds K / V
size_t CardCore::kv_bound_rows(long long end) const {
    const long long c = std::max<long long>(end, options().keep_rows_for);
    return (size_t)std::min<long long>(srows_, (c + p_.period - 1) / p_.period * p_.own + options().kv_margin_rows);
}
// may a biggest prompt batch use the arrays' ends now?
bool CardCore::al_room(long long end) const {
    return al_arr_ && kv_bound_rows(std::max<long long>(end, kv_top_)) * NKV * kv_hb() <= al_off_;
}

// ---- checks

// SPEEDY_FC_TEST_VRAM_HOG_MB: everything but this much is taken and kept, to see what serving does on a full card
void CardCore::test_hog(long long keep_mb) {
    const size_t keep = (size_t)keep_mb << 20;
    size_t taken = 0;
    for (const size_t piece : {(size_t)256 << 20, (size_t)16 << 20, (size_t)1 << 20})
        while (free_bytes() > keep + piece) {
            void* p = nullptr;
            if (cudaMalloc(&p, piece) != cudaSuccess) {
                (void)cudaGetLastError();
                break;
            }
            hog_.push_back(p);
            taken += piece;
        }
    fprintf(stderr, "[fastcore] GPU%d: SPEEDY_FC_TEST_VRAM_HOG_MB=%lld: %.0f MB taken, %.1f MB left free\n", dev_, keep_mb, taken / 1048576.0,
            free_bytes() / 1048576.0);
}

__global__ void k_csum(const uint32_t* p, size_t n, unsigned long long* out) {
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        s += (unsigned long long)p[i] * (1 + (i & 255));
    atomicAdd(out, s);
}
// over the allocations [first, last), e.g. to see that two loads gave the same weights
unsigned long long CardCore::checksum(int first, int last) {
    CUDA_CHECK(cudaSetDevice(dev_));
    unsigned long long *d, sum;
    CUDA_CHECK(cudaMalloc(&d, sizeof sum));
    CUDA_CHECK(cudaMemsetAsync(d, 0, sizeof sum, st_));
    last = std::min(last, (int)allocs_.size());
    for (int i = first; i < last; i++) k_csum<<<256, 256, 0, st_>>>((const uint32_t*)allocs_[i].first, allocs_[i].second / 4, d);
    CUDA_CHECK(cudaMemcpyAsync(&sum, d, sizeof sum, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    CUDA_CHECK(cudaFree(d));
    return sum;
}

}}  // namespace speedy::fastcore::FC_MODEL
