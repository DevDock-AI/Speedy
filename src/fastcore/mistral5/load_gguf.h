// The model from GGUF files: every dense tensor under its name in the maker's checkpoint, the routed experts where they lie in the files.
// Host only. Dense Q8_0 tensors are read as bf16 (made when the loader asks for them, freed when it is done); the loader rounds them on into its own formats.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "speedy/fastcore/safetensors.h"

namespace m5 {

// MXFP4 as a GGUF holds it: 32 values = a scale byte, then 16 bytes of codes, value j in the low and value 16 + j in the high half of byte j
constexpr int GB4 = 17;
struct ExpertBlocks { const uint8_t *w1 = nullptr, *w2 = nullptr; };   // expert e: w1 [4096][768] at e * 4096 * 24 * GB4, w2 [768][4096] at e * 768 * 128 * GB4
constexpr size_t EXP_BYTES = (size_t)4096 * 24 * GB4;                  // of either

struct GgufCkpt {
    std::map<std::string, ExpertBlocks> experts;   // by the prefix of their MoE layer ("layers.5.", "mtp_layers.0.")
    std::shared_ptr<void> files;                   // keeps the files' directories
    std::map<std::string, std::function<void(size_t, float*)>> dense;   // for the check: row of a tensor that is made here, as the file has it
};
bool is_gguf(const std::string& path);             // a .gguf file, or a folder that holds one
// Lists the model at `path` (any part of a split GGUF, or its folder) in st; mtp: the file of the MTP layer, empty: none. Throws with the first tensor that does not fit.
// The values of the residual mixing are stored ready to use there (no logits), and exp(A_log) with a minus sign: `baked` of the loader
// Every expert block back from the codes and scales that the packing kernels get, byte by byte; the rounding error of the dense formats. A report; ok: all experts equal
std::string check_gguf(const std::string& path, const std::string& mtp, bool& ok);
GgufCkpt open_gguf(SafeTensors& st, const std::string& path, const std::string& mtp);

// n blocks from src: 16 bytes of codes each, low half = even value, and a scale byte each, as the checkpoint and the packing kernels have them
void unblock4(const uint8_t* src, int n, uint8_t* codes, uint8_t* scales);
void q8_row(const uint8_t* src, int n, float* out);               // n values of Q8_0
uint16_t to_bf16(float v);                                        // nearest, ties to even
float fp8_scale_of(const uint16_t* bf16, int n);                  // the smallest power of two s with max |w| / s <= 448 (E4M3's largest value); 1 for zeros

}  // namespace m5
