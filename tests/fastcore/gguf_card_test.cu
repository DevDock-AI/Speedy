// The card's reading of a GGUF against the host's, bit for bit: n-gram rows (first, last and middle rows of every shard) and the
// kf codes and scales made from expert blocks. Built for one model (FC_MODEL).   gguf_card_test MODEL.gguf
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "speedy/fastcore/common.h"
#include "speedy/fastcore/ngram_fmt.h"
#include "speedy/fastcore/weights_gguf.h"
#include "speedy/fastcore/kernels/kf4.hpp"

[[noreturn]] void fc_fatal_check() { exit(1); }
[[noreturn]] void fc_fatal_cuda(int e, const char* f, int l) { printf("cuda error %d at %s:%d\n", e, f, l); exit(1); }

namespace card_test {
constexpr int H = speedy::fastcore::shape::kBuilt.hidden, NE = speedy::fastcore::shape::kBuilt.experts, INTER = speedy::fastcore::shape::kBuilt.expert_width, GRP = 128;
static const TensorInfo& T(const SafeTensors& st, const std::string& n) { return st.get(n); }
#include "../../src/fastcore/weights_gguf.cuh"

__global__ void k_rows(const uint8_t* q, int n, bf16* out) {  // 16 threads a row, as the step's gather
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * 16) ngram_dec(q + (size_t)(i / 16) * ngram_row_bytes(NG_IQ4NL), NG_IQ4NL, i % 16, out + (size_t)(i / 16) * NGRAM_DIM);
}
static void ck(cudaError_t e) { if (e != cudaSuccess) { printf("cuda: %s\n", cudaGetErrorString(e)); exit(1); } }

static int rows(const SafeTensors& st) {
    const int rb = ngram_row_bytes(NG_IQ4NL);
    static const int iq[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    std::vector<uint8_t> q;
    std::mt19937 r(7);
    for (int s = 0; s < 128; s++) {
        const TensorInfo& t = st.get("model.language_model.layers.1.ple.ple_embedding." + ngram_tensor(NG_IQ4NL, s));
        for (int k = 0; k < 34; k++) {
            const long long row = k == 0 ? 0 : k == 1 ? t.shape[0] - 1 : (long long)(r() % (unsigned)t.shape[0]);
            q.insert(q.end(), (const uint8_t*)t.data + row * rb, (const uint8_t*)t.data + (row + 1) * rb);
        }
    }
    const int n = (int)(q.size() / rb);
    uint8_t* dq; bf16* dx;
    ck(cudaMalloc(&dq, q.size())); ck(cudaMalloc(&dx, (size_t)n * NGRAM_DIM * 2));
    ck(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice));
    k_rows<<<(n * 16 + 255) / 256, 256>>>(dq, n, dx);
    std::vector<bf16> c((size_t)n * NGRAM_DIM), h(NGRAM_DIM);
    ck(cudaMemcpy(c.data(), dx, c.size() * 2, cudaMemcpyDeviceToHost));
    long long bh = 0, bc = 0;
    for (int i = 0; i < n; i++) {
        const uint8_t* a = q.data() + (size_t)i * rb;
        ngram_row_dec(a, NG_IQ4NL, h.data());
        for (int v = 0; v < NGRAM_DIM; v++) {  // the plain GGUF reading
            const uint8_t* b = a + v / 32 * 18;
            const int j = v % 32, code = j < 16 ? b[2 + j] & 15 : b[2 + j - 16] >> 4;
            const bf16 w = __float2bfloat16((float)iq[code] * speedy::kernels::fc::kf4::from_half(b[0] | (uint32_t)b[1] << 8));
            bh += memcmp(&w, &h[v], 2) != 0;
            bc += memcmp(&w, &c[(size_t)i * NGRAM_DIM + v], 2) != 0;
        }
    }
    printf("n-gram: %d rows, host wrong %lld, card wrong %lld values\n", n, bh, bc);
    return bh || bc;
}
static int experts(const SafeTensors& st) {
    namespace kf = speedy::kernels::fc::kf4;
    constexpr size_t gq = (size_t)2 * GRP * (H / 8), gs = (size_t)2 * GRP * (H / 128), dq = (size_t)H * (GRP / 8), ds = H, B = gq * 4 + gs * 2 + dq * 4 + ds * 2;
    char *d; uint8_t* raw;
    ck(cudaMalloc(&d, B)); ck(cudaMalloc(&raw, 1 << 20));
    std::vector<char> h(B), c(B);
    std::vector<uint8_t> o(1 << 20);
    long long bad[4] = {}, n = 0;
    for (int l = 0; l < speedy::fastcore::shape::kBuilt.layers; l++) {
        const GgufExperts x = gguf_experts(st, "model.language_model.layers." + std::to_string(l) + ".mlp.experts.");
        for (int e : {0, 97, NE - 1}) for (int g = 0; g < INTER / GRP; g++, n++) {
            x.gather(e, g, o.data());
            ck(cudaMemcpy(raw, o.data(), x.group_bytes(), cudaMemcpyHostToDevice));
            x.make_record(raw, g, (uint32_t*)d, (uint16_t*)(d + gq * 4), (uint32_t*)(d + gq * 4 + gs * 2), (uint16_t*)(d + gq * 4 + gs * 2 + dq * 4), nullptr, 0);
            ck(cudaMemcpy(c.data(), d, B, cudaMemcpyDeviceToHost));
            memset(h.data(), 0, B);
            uint32_t *hq = (uint32_t*)h.data(), *hd = (uint32_t*)(h.data() + gq * 4 + gs * 2);
            uint16_t *hs = (uint16_t*)(h.data() + gq * 4), *he = (uint16_t*)(h.data() + gq * 4 + gs * 2 + dq * 4);
            for (int part = 0; part < 3; part++)   // straight from the file's blocks
                for (int r = 0; r < (part < 2 ? GRP : H); r++) for (int run = 0; run < (part < 2 ? H / 128 : 1); run++) {
                    const size_t row = part < 2 ? (size_t)e * INTER + g * GRP + r : (size_t)e * H + r;
                    const int k = part < 2 ? run : g, in = kf::gguf_block_runs(x.type[part]);
                    float v[128]; uint8_t code[128];
                    kf::gguf128(x.type[part], x.part[part] + row * x.row(part) + k / in * x.bb(part), k % in, v);
                    const uint32_t s = kf::quantize128(v, code);
                    const size_t ro = part == 1 ? GRP + r : r;
                    uint32_t* q = part < 2 ? hq + ro * (H / 8) + run * 16 : hd + ro * 16;
                    (part < 2 ? hs[ro * (H / 128) + run] : he[ro]) = (uint16_t)s;
                    for (int i = 0; i < 128; i++) q[i / 8] |= (uint32_t)code[i] << (4 * (i % 8));
                }
            const size_t at[5] = {0, gq * 4, gq * 4 + gs * 2, gq * 4 + gs * 2 + dq * 4, B};
            for (int p = 0; p < 4; p++) for (size_t i = at[p]; i < at[p + 1]; i += 2) bad[p] += memcmp(&h[i], &c[i], 2) != 0;
        }
    }
    printf("experts: %lld groups, wrong half-words: gate/up codes %lld, scales %lld; down codes %lld, scales %lld\n", n, bad[0], bad[1], bad[2], bad[3]);
    return bad[0] || bad[1] || bad[2] || bad[3];
}
}  // namespace card_test
int main(int c, char** v) {
    if (c < 2) return 2;
    SafeTensors st;
    open_gguf(st, v[1]);
    const int a = card_test::rows(st), b = card_test::experts(st);
    puts(a || b ? "FAIL" : "PASS");
    return a || b;
}
