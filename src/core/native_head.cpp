#include "strata/core/native_head.hpp"
#include "strata/core/lora.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"
#ifdef STRATA_NATIVE_EXPERTS
#include "ggml.h"
#endif

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>
#include <vector>

namespace strata::core {
namespace {

bool dequant_rows_f32(int ggml_type_id, const void* src_void, int64_t ne0, int64_t nrows,
                      std::vector<float>& out, std::string& err, const char* what) {
    const uint64_t elems = (uint64_t) ne0 * (uint64_t) nrows;
    out.resize((size_t) elems);
    const uint8_t* src = static_cast<const uint8_t*>(src_void);
    if (ggml_type_id == 0) {
        std::memcpy(out.data(), src, (size_t) (elems * 4));
        return true;
    }
    if (ggml_type_id == 1) {
        for (uint64_t i = 0; i < elems; ++i) {
            uint16_t h; std::memcpy(&h, src + i * 2, 2);
            out[(size_t) i] = strata::kernels::f32_from_f16(h);
        }
        return true;
    }
    if (ggml_type_id == 30) {
        for (uint64_t i = 0; i < elems; ++i) {
            uint16_t h; std::memcpy(&h, src + i * 2, 2);
            out[(size_t) i] = strata::kernels::f32_from_bf16(h);
        }
        return true;
    }
    if (ggml_type_id == 42) {
        if (ne0 % 64 != 0) { err = std::string(what) + ": Q2_0 ne0 not multiple of 64"; return false; }
        for (uint64_t b = 0; b < elems / 64; ++b) strata::dequantize_q2_0(src + b * 18, out.data() + b * 64);
        return true;
    }
#ifdef STRATA_NATIVE_EXPERTS
    const auto* tt = ggml_get_type_traits((ggml_type) ggml_type_id);
    if (tt == nullptr || tt->to_float == nullptr || tt->blck_size <= 0 || ne0 % tt->blck_size != 0) {
        err = std::string(what) + ": unsupported base weight type " +
              strata::ggml_type_name((uint32_t) ggml_type_id);
        return false;
    }
    const size_t row_bytes = (size_t) (ne0 / tt->blck_size) * tt->type_size;
    auto work = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            tt->to_float(src + (size_t) r * row_bytes, out.data() + (size_t) r * (size_t) ne0, ne0);
        }
    };
    const unsigned nt = nrows >= 256 ? (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency())) : 1u;
    if (nt <= 1u) {
        work(0, nrows);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (unsigned i = 0; i < nt; ++i)
            pool.emplace_back(work, nrows * (int64_t) i / (int64_t) nt, nrows * (int64_t) (i + 1) / (int64_t) nt);
        for (auto& th : pool) th.join();
    }
    return true;
#else
    err = std::string(what) + ": LoRA dequantization requires STRATA_NATIVE_EXPERTS";
    return false;
#endif
}

std::vector<uint8_t> quantize_q8_0_rows(const float* x, uint64_t elems) {
    const uint64_t nb = elems / 32;
    std::vector<uint8_t> out((size_t) (nb * 34));
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = strata::kernels::f16_from_f32(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) {
                const long v = std::lround(x[b * 32 + j] * id);
                o[2 + j] = (uint8_t) (int8_t) (v > 127 ? 127 : v < -127 ? -127 : v);
            }
        }
    };
    const unsigned nt = nb >= 4096 ? (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency())) : 1u;
    if (nt <= 1u) {
        work(0, nb);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
        for (auto& th : pool) th.join();
    }
    return out;
}

}  // namespace

NativeHead::~NativeHead() {
    unload();
}

void NativeHead::unload() {
    // #5990: every buffer below is read by the GPU (`weights_` by the head GEMV).  Freeing one while a
    // kernel can still be reading it leaves the card chasing a dead address, and nothing in this class prevented it:
    // unload() also runs mid-serve, before the workspace is rebuilt (generate.cpp's --prefill-head-alias transition).
    // One device-wide sync makes the free safe on its own terms instead of relying on every caller having drained.
    // Its error is ignored: on a device that has already left the bus nothing is reading the memory any more, and the
    // cudaFreeHost below is the call that reports that state.  Skipped when there is nothing to free (the destructor of
    // a head that was never loaded must not make a driver call).
    if (weights_ || scratch_) (void) cudaDeviceSynchronize();
    if (weights_) strata::kernels::native_q6_k_unpack(weights_);
    if (weights_) strata::kernels::native_q8_0_sm60_release(weights_);
    if (scratch_) cudaFree(scratch_);
    if (weights_) cudaFree(weights_);
    scratch_ = nullptr;
    weights_ = nullptr;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err,
                      LoraSet* lora) {
    return load_rows(shards, n_in, n_out, 0, n_out, err, lora);
}

bool NativeHead::load_rows(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, int64_t row0, int64_t row1,
                           std::string& err, LoraSet* lora) {
    if (row0 < 0 || row1 > n_out || row0 >= row1) { err = "native head: an empty or out-of-range row slice"; return false; }
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t full = strata::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || full > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        const uint64_t row_b = full / (uint64_t) n_out;   // GGUF blocks are row-major: a row slice is contiguous
        uint64_t bytes = row_b * (uint64_t) (row1 - row0);
        const uint8_t* src = static_cast<const uint8_t*>(gguf.tensor_data(*tensor)) + row_b * (uint64_t) row0;
        int out_type = (int) tensor->type;
        std::vector<uint8_t> merged_host;
        const bool lora_hit = (lora != nullptr && lora->has("output.weight"));
        const bool lora_nz = (lora_hit && lora->has_nonzero("output.weight"));
        if (lora_hit && !lora_nz) lora->mark_applied("output.weight");
        if (lora_nz) {
            const int64_t nrows = row1 - row0;
            std::vector<float> f32;
            if (!dequant_rows_f32((int) tensor->type, src, n_in, nrows, f32, err, "native head LoRA")) return false;
            if (!lora->apply_2d_rows_f32("output.weight", f32.data(), n_in, row0, row1, err)) return false;
            out_type = (tensor->type == 0 || tensor->type == 1 || tensor->type == 30) ? (int) tensor->type : 8;
            const uint64_t elems = (uint64_t) n_in * (uint64_t) nrows;
            if (out_type == 8) {
                merged_host = quantize_q8_0_rows(f32.data(), elems);
            } else if (out_type == 0) {
                merged_host.resize((size_t) (elems * 4));
                std::memcpy(merged_host.data(), f32.data(), merged_host.size());
            } else if (out_type == 1) {
                merged_host.resize((size_t) (elems * 2));
                for (uint64_t i = 0; i < elems; ++i) {
                    const uint16_t h = strata::kernels::f16_from_f32(f32[(size_t) i]);
                    std::memcpy(merged_host.data() + i * 2, &h, 2);
                }
            } else if (out_type == 30) {
                merged_host.resize((size_t) (elems * 2));
                for (uint64_t i = 0; i < elems; ++i) {
                    const uint16_t h = strata::kernels::bf16_from_f32(f32[(size_t) i]);
                    std::memcpy(merged_host.data() + i * 2, &h, 2);
                }
            }
            src = merged_host.data();
            bytes = merged_host.size();
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, 1));
        if (!lora_nz) strata::platform::advise_willneed(src, bytes);
        if (status == cudaSuccess)
            status = cudaMemcpy(weights, src, bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        weights_ = weights;
        { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) (row1 - row0);
        row0_ = row0;
        type_ = out_type;
        if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
            strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        if (type_ == 8)   // STRATA_Q8_SM60=1 (a no-op otherwise); the MTP draft head reads the same matrix
            strata::kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head");
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err,
                       bool layer_split, LoraSet* lora) {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        const void* embed_src = gguf.tensor_data(*t);
        int out_type = (int) t->type;
        std::vector<uint8_t> merged_host;
        const bool lora_hit = (lora != nullptr && lora->has("token_embd.weight"));
        const bool lora_nz = (lora_hit && lora->has_nonzero("token_embd.weight"));
        if (lora_hit && !lora_nz) lora->mark_applied("token_embd.weight");
        if (lora_nz) {
            std::vector<float> f32;
            if (!dequant_rows_f32((int) t->type, embed_src, n_embd, n_vocab, f32, err, "native embedding LoRA")) {
                bytes_ = 0;
                return false;
            }
            if (!lora->apply_2d_f32("token_embd.weight", f32.data(), n_embd, n_vocab, err)) {
                bytes_ = 0;
                return false;
            }
            out_type = strata::kernels::embed_type_supported(8) ? 8 : 30;
            const uint64_t elems = (uint64_t) n_embd * (uint64_t) n_vocab;
            if (out_type == 8) {
                merged_host = quantize_q8_0_rows(f32.data(), elems);
            } else {
                merged_host.resize((size_t) (elems * 2));
                for (uint64_t i = 0; i < elems; ++i) {
                    const uint16_t h = strata::kernels::bf16_from_f32(f32[(size_t) i]);
                    std::memcpy(merged_host.data() + i * 2, &h, 2);
                }
            }
            row_ = strata::kernels::iq_row_bytes(out_type, n_embd);
            bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
            embed_src = merged_host.data();
        } else {
            strata::platform::advise_willneed(embed_src, bytes_);   // copied out of the mapping below
        }
        // STRATA_EMBED_VRAM=1: the table in the current device's VRAM instead of mapped host memory. The same
        // bytes, read by the same gather kernels through dev_ (bitwise the same rows); what changes is where a
        // prompt's scattered row reads go: over a PCIe Gen2 x4 link they cost more than the table's size in VRAM
        // is worth. Taken only with the table plus 512 MiB free; otherwise, or when the upload fails, the mapped
        // placement below is used as before (and the fallback is said).
        // On a layer split the table must be readable from every card: one card's VRAM is not (the draft layer on
        // the last card gathered card 0's pointer: illegal memory access; edge0 2a84e52b), so the flag is ignored.
        const char* ev = std::getenv("STRATA_EMBED_VRAM");
        if (ev != nullptr && ev[0] == '1' && layer_split) {
            std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1 ignored on a layer split (every "
                                 "stage's card reads the table): kept in mapped host memory\n");
            ev = nullptr;
        }
        if (ev != nullptr && ev[0] == '1') {
            size_t free_b = 0, total_b = 0;
            const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            void* d = nullptr;
            if (have_free && (uint64_t) free_b > bytes_ + ((uint64_t) 512 << 20) &&
                cudaMalloc(&d, bytes_) == cudaSuccess) {
                if (cudaMemcpy(d, embed_src, bytes_, cudaMemcpyHostToDevice) == cudaSuccess) {
                    std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1: %llu MiB placed in VRAM "
                                         "(%llu MiB were free)\n",
                                 (unsigned long long) (bytes_ >> 20), (unsigned long long) (free_b >> 20));
                    dev_ = d;   // host_ stays null: the destructor frees dev_
                    type_ = out_type;
                    n_embd_ = n_embd;
                    n_vocab_ = n_vocab;
                    return true;
                }
                (void) cudaFree(d);
            }
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1 not taken (%llu MiB free, the table "
                                 "needs %llu MiB plus 512 MiB): kept in mapped host memory\n",
                         (unsigned long long) (have_free ? free_b >> 20 : 0), (unsigned long long) (bytes_ >> 20));
        }
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                cudaMemcpy(d, embed_src, bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            std::memcpy(host_, embed_src, bytes_);
            void* d = nullptr;
#if defined(STRATA_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
            // one, it is the host address itself - unified addressing; kernels read it correctly there, a
            // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
            // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                cudaGetLastError();
                d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, embed_src, bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    return false;
                }
                cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                host_ = nullptr;
                std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
#endif
            dev_ = d;
        }
        type_ = out_type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace strata::core
