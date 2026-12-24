// How the cards reach each other: peer access where the driver offers it between all of them, else pinned host memory that every card maps at one address.
#include "exchange_comm.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "speedy/fastcore/env.h"

namespace m5 {
LinkPick link_pick(int ng, int) {
    bool p2p = env_int("SPEEDY_FC_P2P", 1) != 0;                // 0: peer access is not even enabled
    for (int a = 0; a < ng && p2p; a++) for (int b = 0; b < ng && p2p; b++) {
        int can = 0;
        if (a != b && (cudaDeviceCanAccessPeer(&can, a, b) != cudaSuccess || !can)) p2p = false;
    }
    for (int a = 0; a < ng && p2p; a++) for (int b = 0; b < ng && p2p; b++) {
        if (a == b) continue;
        cudaSetDevice(a);
        const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p = false;
    }
    cudaGetLastError();
    fprintf(stderr, "mistral5: the cards exchange through %s\n", p2p ? "peer access" : "pinned host memory");
    return {p2p, !p2p};
}
void* link_alloc(size_t bytes, int card) {
    void* p = nullptr;
    cudaSetDevice(card);
    const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped);   // the same address on every card
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5: no pinned host memory for an exchange: ") + cudaGetErrorString(e));
    memset(p, 0, bytes);
    return p;
}
void link_free(void* p) { cudaFreeHost(p); }
}  // namespace m5
