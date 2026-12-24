// Key of the persisted GEMM tuning table (gemm.cu TuneStore): the setup text that heads the file and names it.
// Pure host code (no CUDA), unit-tested in tests/gemm_tune_key_unit.cpp.
//
// Version 3 (2.2.1+): no CUDA runtime version in the key. The runtime number a process reports depends on which
// libcudart.so.13 loads first (the 27B server with --vision 1 loads the vision stack's 13.0 before the engine's 13.1, a plain
// start reports 13.1), while the GEMM kernels are the same machine code either way (nvcc version + archs are in the key), so
// those starts kept two tables and tuned twice. The driver version stays in the key.
// Version 2 (2.2.0): the same lines plus "cuda runtime <rt> driver <drv>". A version-3 table that does not exist yet is
// seeded from this process's version-2 table (same everything, runtime as reported now), so existing setups do not retune.
#pragma once
#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

namespace fc_tune {

struct KeyParts {
    std::string src;    // first line without '\n': "gemm src <hash>" (CMake) or the per-build fallback
    std::string nvcc;   // "nvcc 13.1.115" or empty
    std::string archs;  // "archs 86" or empty
    std::string cands;  // "cands ..." line without '\n'
    int rt = 0, drv = 0;
    std::string model;  // the engine's model fingerprint
    std::string env;    // "env A=x B=- ..." line without '\n'
};

constexpr int kVersion = 3;


inline std::string header(const std::string& setup_text, bool legacy) {
    return std::string("fastcore-gemm-tune ") + (legacy ? "2" : std::to_string(kVersion)) + "\n" + setup_text;
}


}  // namespace fc_tune
