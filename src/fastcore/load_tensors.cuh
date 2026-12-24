// src/fastcore/load_tensors.cuh - part of core.cu
// A matrix from the checkpoint into the layout of its kernels: gathered on the host, sent, converted on the card.
#pragma once

namespace speedy::fastcore { inline namespace FC_MODEL {

LoadDrop g_load_drop;

namespace {

// ---- staging memory of a loading thread, kept from one tensor to the next

struct Scratch {  // on the card
    void* p = nullptr;
    size_t n = 0;
    bool reserve(size_t bytes) {  // after this get(bytes) does not allocate
        if (bytes <= n) return true;
        release();
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e == cudaSuccess) { n = bytes; return true; }
        p = nullptr;
        if (e != cudaErrorMemoryAllocation) CUDA_CHECK(e);
        (void)cudaGetLastError();
        return false;
    }
    void* get(size_t bytes) {
        if (!reserve(bytes)) none_left(bytes);
        return p;
    }
    void release() {
        if (p) CUDA_CHECK(cudaFree(p));
        p = nullptr;
        n = 0;
    }

private:
    [[noreturn]] static void none_left(size_t bytes) {
        if (tl_load_throws) throw QeDevOom();
        size_t free = 0, all = 0;
        (void)cudaMemGetInfo(&free, &all);
        fprintf(stderr, "[fastcore] out of device memory at load: %.1f MB of load scratch requested, %.1f MB free. The settings need more VRAM "
                        "than this card has: %sthe context (--max-ctx)%s\n", bytes / 1048576.0, free / 1048576.0,
                std::clamp(max_seqs_env(), 1, kMaxSlots) > 1 ? "lower SPEEDY_FC_MAX_SEQS, " : "", kv_ram_mode() ? "" : ", or use SPEEDY_FC_KV=ram (KV in host RAM)");
        fflush(stderr);
        fc_load_oom_fallback();  // another layout of the cards or a smaller context, where one is prepared (does not return then)
        fc_load_oom_exit("out of device memory at load (load scratch)");
    }
};
struct HostScratch {  // pinned
    char* p = nullptr;
    size_t n = 0;
    char* get(size_t bytes) {
        if (bytes <= n) return p;
        release();
        CUDA_CHECK(cudaHostAlloc((void**)&p, bytes, cudaHostAllocPortable));
        n = bytes;
        return p;
    }
    void release() {
        if (p) CUDA_CHECK(cudaFreeHost(p));
        p = nullptr;
        n = 0;
    }
};
thread_local Scratch g_s1, g_s2, g_s3;
thread_local HostScratch g_hs;
thread_local double g_tg = 0, g_tw = 0, g_tl = 0;  // seconds of the experts' load: gather, wait for a buffer, launch
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

const std::string P = "model.language_model.";  // what the names in the checkpoint begin with
const TensorInfo& T(const SafeTensors& st, const std::string& name) { return st.get(name); }
const bf16* B(const SafeTensors& st, const std::string& name) { return (const bf16*)T(st, name).data; }

// On the stream of the conversion that reads it: a plain copy runs on another stream, may return before the bytes have
// landed, and the conversion would read the tensor before it
template <class E>
E* send(Scratch& to, const std::vector<E>& from, cudaStream_t st) {
    E* const d = (E*)to.get(from.size() * sizeof(E));
    CUDA_CHECK(cudaMemcpyAsync(d, from.data(), from.size() * sizeof(E), cudaMemcpyHostToDevice, st));
    return d;
}

// an n x k matrix out of blocks; what no block covers is zero
std::vector<bf16> gather(int n, int k, const std::vector<BfBlock>& blocks) {
    std::vector<bf16> m((size_t)n * k, __float2bfloat16(0.f));
    for (const BfBlock& b : blocks)
        for (int i = 0; i < b.rows; i++) std::copy_n(b.src + (size_t)i * b.ld, b.cols, m.begin() + (size_t)(b.dr + i) * k + b.dc);
    return m;
}
}  // namespace

// ---- matrices

// INT4 as the checkpoint has it (a scale per 128 columns): rows of several tensors below each other, columns [c0, c1)
W4 CardCore::load_w4(const SafeTensors& st, const std::vector<PackedRows>& rows, int c0, int c1, Owner who) {
    const auto packed = [&](const PackedRows& r) -> const TensorInfo& { return T(st, r.name + ".weight_packed"); };
    const int width = (int)packed(rows[0]).shape[1] * 8;
    if (c1 < 0) c0 = 0, c1 = width;
    W4 out;
    out.k = c1 - c0;
    for (const PackedRows& r : rows) out.n += r.r1 - r.r0;
    CHECK(out.n % 16 == 0 && out.k % 128 == 0 && c0 % 128 == 0, "load_w4 %s: %d x %d", rows[0].name.c_str(), out.n, out.k);
    const size_t code_bytes = (size_t)out.k / 2, scale_bytes = (size_t)out.k / 128 * 2;
    std::vector<int32_t> codes(out.n * code_bytes / 4);
    std::vector<uint16_t> scales(out.n * scale_bytes / 2);
    char *c = (char*)codes.data(), *s = (char*)scales.data();
    for (const PackedRows& r : rows) {
        const TensorInfo &q = packed(r), &f = T(st, r.name + ".weight_scale");
        CHECK((int)q.shape[1] * 8 == width, "load_w4 %s: another width", r.name.c_str());
        for (size_t i = r.r0; i < (size_t)r.r1; i++, c += code_bytes, s += scale_bytes) {
            memcpy(c, q.data + i * (width / 2) + c0 / 2, code_bytes);
            memcpy(s, f.data + i * (width / 128 * 2) + c0 / 128 * 2, scale_bytes);
        }
    }
    int32_t* const dc = send(g_s1, codes, st_);
    bf16* const ds = (bf16*)send(g_s2, scales, st_);
    uint4* const q = (uint4*)keep(who, w4_qbytes(out.n, out.k));
    bf16* const f = (bf16*)keep(who, w4_sbytes(out.n, out.k));
    repack_w4(dc, ds, out.n, out.k, q, f, st_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    out.q = q;
    out.s = f;
    return out;
}

// bf16 rounded to INT8 on the card
W8 CardCore::load_w8(int n, int k, const std::vector<BfBlock>& blocks, Owner who) {
    const std::vector<bf16> host = gather(n, k, blocks);
    bf16* const d = send(g_s1, host, st_);
    uint4* const q = (uint4*)keep(who, w8_qbytes(n, k));
    bf16* const s = (bf16*)keep(who, (size_t)n * (k / 128) * 2);
    quantize_w8(d, n, k, q, s, st_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    W8 out;
    out.q = q; out.s = s; out.n = n; out.k = k;
    return out;
}

// INT8 as the checkpoint has it
W8 CardCore::load_w8i(int n, int k, const std::vector<I8Block>& blocks, Owner who) {
    std::vector<int8_t> codes((size_t)n * k, 0);
    std::vector<bf16> scales((size_t)n * (k / 128), __float2bfloat16(0.f));
    for (const I8Block& b : blocks) {
        CHECK(b.ld % 128 == 0 && b.cols % 128 == 0 && b.dc % 128 == 0, "load_w8i: block not aligned to 128");
        for (int i = 0; i < b.rows; i++) {
            std::copy_n(b.q + (size_t)i * b.ld, b.cols, codes.begin() + (size_t)(b.dr + i) * k + b.dc);
            std::copy_n(b.s + (size_t)i * (b.ld / 128), b.cols / 128, scales.begin() + (size_t)(b.dr + i) * (k / 128) + b.dc / 128);
        }
    }
    const int8_t* const dc = send(g_s1, codes, st_);
    const bf16* const ds = send(g_s2, scales, st_);
    uint4* const q = (uint4*)keep(who, w8_qbytes(n, k));
    bf16* const s = (bf16*)keep(who, (size_t)n * (k / 128) * 2);
    tile_w8(dc, ds, n, k, q, s, st_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    W8 out;
    out.q = q; out.s = s; out.n = n; out.k = k;
    return out;
}

W16 CardCore::load_w16(int n, int k, const std::vector<BfBlock>& blocks, Owner who) {
    const std::vector<bf16> host = gather(n, k, blocks);
    bf16* const d = send(g_s1, host, st_);
    uint4* const w = (uint4*)keep(who, w16_bytes(n, k));
    repack_w16(d, n, k, w, st_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    W16 out;
    out.w = w; out.n = n; out.k = k;
    return out;
}

}}  // namespace speedy::fastcore::FC_MODEL
