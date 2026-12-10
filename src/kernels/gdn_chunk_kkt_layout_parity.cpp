// src/kernels/gdn_chunk_kkt_layout_parity.cpp - the GDN chunk KKT kernel's Turing tile layout (unpadded, columns
// XOR-swizzled by row, 64 KiB) against the padded layout every other CUDA card runs, bitwise, on this card.
// The two differ only in where a value sits in shared memory, not in the order of any sum, so A and P must be
// identical; a wrong swizzle (a lost or aliased column) shows as a difference.
#include "strata/prefill/gdn_chunk.hpp"

#include <cuda_runtime.h>

#include <cstdio>

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("gdn_chunk_kkt_layout_parity: no CUDA device, skipped\n");
        return 77;
    }
    const int rc = strata::prefill::gdn_chunk_kkt_layout_selftest(3);
    std::printf("gdn_chunk_kkt_layout_parity: %s\n", rc == 0 ? "padded and swizzled tiles bitwise equal"
                                                     : rc == 1 ? "FAIL: the layouts differ" : "FAIL: CUDA error");
    return rc == 0 ? 0 : 1;
}
