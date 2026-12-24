// src/fastcore/weights_gguf.cuh - a GGUF's expert blocks -> the loader's staging record of one group: kf codes and fp16 scales
// in source order (gate rows, up rows; down rows), then the same steps as for a ready kf file.

// raw: gate rows, up rows (GRP rows of H weights each), then the half of the down rows' blocks that lies in this group
// (the whole block, which may be 256 wide). One thread per 128 weights.
__global__ void k_gguf_record(const uint8_t* __restrict__ raw, int tg, int tu, int td, int g, uint32_t* __restrict__ gq, uint16_t* __restrict__ gs,
                              uint32_t* __restrict__ dq, uint16_t* __restrict__ ds, uint32_t* __restrict__ hi) {
    // hi: 6 bits (code = w + 32: the low nibble in q, the high 2 bits here; gate and up rows interleaved by 8 as the loader
    // does with the low rows), nullptr: kf codes
    namespace kf = speedy::kernels::fc::kf4;
    constexpr int RUN = H / 128, GU = 2 * GRP * RUN;
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= GU + H) return;
    const size_t bg = kf::gguf_block_bytes(tg), bu = kf::gguf_block_bytes(tu), bd = kf::gguf_block_bytes(td);
    const int rg = kf::gguf_block_runs(tg), ru = kf::gguf_block_runs(tu), rd = kf::gguf_block_runs(td);
    const size_t ou = (size_t)GRP * (RUN / rg) * bg, od = ou + (size_t)GRP * (RUN / ru) * bu;
    float x[128];
    uint8_t code[128];
    uint32_t *q, *h = nullptr;
    uint16_t* s;
    if (u < GU) {
        const int row = u / RUN, run = u % RUN, up = row >= GRP, r = row - (up ? GRP : 0);
        const int n = up ? ru : rg;
        const size_t b = (size_t)r * (RUN / n) + run / n;
        kf::gguf128(up ? tu : tg, raw + (up ? ou + b * bu : b * bg), run % n, x);
        q = gq + (size_t)row * (H / 8) + run * 16;
        s = gs + (size_t)row * RUN + run;
        if (hi) h = hi + (size_t)(16 * (r / 8) + (up ? 8 : 0) + r % 8) * (H / 16) + run * 8;
    } else {
        const int row = u - GU;
        kf::gguf128(td, raw + od + (size_t)row * bd, g % rd, x);
        q = dq + (size_t)row * (GRP / 8);
        s = ds + row;
        if (hi) h = hi + (size_t)2 * GRP * (H / 16) + (size_t)row * (GRP / 16);
    }
    if (hi) {
        *s = (uint16_t)kf::quantize128_i6(x, code);
        for (int w = 0; w < 8; w++) {
            uint32_t v = 0;
            for (int i = 0; i < 16; i++) v |= (uint32_t)(code[16 * w + i] >> 4) << (2 * i);
            h[w] = v;
        }
    } else {
        *s = (uint16_t)kf::quantize128(x, code);
    }
    for (int w = 0; w < 16; w++) {
        uint32_t v = 0;
        for (int i = 0; i < 8; i++) v |= (uint32_t)(code[8 * w + i] & 15) << (4 * i);
        q[w] = v;
    }
}

struct GgufExperts {
    const uint8_t* part[3] = {};  // gate, up, down: [NE][rows] rows of blocks
    int type[3] = {};
    size_t bb(int p) const { return (size_t)speedy::kernels::fc::kf4::gguf_block_bytes(type[p]); }
    int runs(int p) const { return speedy::kernels::fc::kf4::gguf_block_runs(type[p]); }
    size_t row(int p) const { return (size_t)((p < 2 ? H : INTER) / 128 / runs(p)) * bb(p); }  // bytes of a row
    size_t half(int p) const { return (size_t)GRP * row(p); }  // a group's gate (up) rows
    size_t group_bytes() const { return (half(0) + half(1) + (size_t)H * bb(2) + 255) / 256 * 256; }
    void gather(int e, int g, uint8_t* o) const {
        for (int p = 0; p < 2; p++, o += half(p - 1)) memcpy(o, part[p] + ((size_t)e * INTER + g * GRP) * row(p), half(p));
        const size_t b = bb(2), w = row(2);
        const uint8_t* d = part[2] + (size_t)e * H * w + g / runs(2) * b;
        for (int r = 0; r < H; r++) memcpy(o + r * b, d + r * w, b);
    }
    void make_record(const uint8_t* raw, int g, uint32_t* gq, uint16_t* gs, uint32_t* dq, uint16_t* ds, uint32_t* hi, cudaStream_t st) const {
        k_gguf_record<<<(2 * GRP * (H / 128) + H) / 256, 256, 0, st>>>(raw, type[0], type[1], type[2], g, gq, gs, dq, ds, hi);
    }
};
static GgufExperts gguf_experts(const SafeTensors& st, const std::string& ep) {
    static_assert(GRP == 128 && INTER % 128 == 0 && H % 256 == 0);
    GgufExperts x;
    const char* n[3] = {"gguf_gate", "gguf_up", "gguf_down"};
    for (int p = 0; p < 3; p++) {
        const TensorInfo& t = T(st, ep + n[p]);
        x.part[p] = (const uint8_t*)t.data;
        x.type[p] = speedy::kernels::fc::kf4::gguf_type(t.dtype.c_str());
        CHECK(x.type[p] && (p < 2 ? H : INTER) / 128 % x.runs(p) == 0 && t.nbytes == (size_t)NE * (p < 2 ? INTER : H) * x.row(p), "fastcore: %s%s: wrong type or size", ep.c_str(), n[p]);
    }
    return x;
}
