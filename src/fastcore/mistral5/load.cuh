// Loader: checkpoint (mmap) -> pinned staging -> repack on the card. Host RAM holds the embedding and the staging buffers
// only; the files stay in the page cache. Piece of engine.cu.
struct Stager {   // one per card: two staging buffers used in turn
    static constexpr u64 CAP = 96ull << 20;
    Card& c;
    char *host[2], *dev[2]; bf16* gs; cudaEvent_t ev[2]; int k = 0;
    explicit Stager(Card& c_) : c(c_) {
        for (int i = 0; i < 2; i++) {
            CU(cudaHostAlloc((void**)&host[i], CAP, 0));
            CU(cudaMalloc((void**)&dev[i], CAP));
            CU(cudaEventCreate(&ev[i]));
        }
        CU(cudaMalloc((void**)&gs, CAP / 64));
    }
    ~Stager() {
        cudaStreamSynchronize(c.s);
        for (int i = 0; i < 2; i++) cudaFreeHost(host[i]), cudaFree(dev[i]), cudaEventDestroy(ev[i]);
        cudaFree(gs);
    }
    struct Src { const char* p; u64 stride; u64 width; };                 // rows of a tensor slice
    // n copies (experts) or one: rows x width bytes of codes and of scales, packed into dst
    void pack(int fmt, int tc, int nb, int rows, int n, char* dst, u64 dstr, const std::function<Src(int)>& w, const std::function<Src(int)>& sc) {
        fill(fmt, tc, nb, rows, n, dst, dstr, w(0).width, sc ? sc(0).width : 0, [&](int x, int r, char* codes, char* scales) {
            const Src a = w(x);
            memcpy(codes, a.p + r * a.stride, a.width);
            if (sc) { const Src b = sc(x); memcpy(scales, b.p + r * b.stride, b.width); }
        });
    }
    // the same from row(copy, row, codes, scales), which writes ww and sw bytes; called by several threads
    void fill(int fmt, int tc, int nb, int rows, int n, char* dst, u64 dstr, u64 ww, u64 sw, const std::function<void(int, int, char*, char*)>& row) {
        const u64 wb = ww * rows, sb = (sw * rows + 255) & ~255ull, one = wb + sb;
        MCHECK(one * n <= CAP, "staging buffer too small: %llu bytes", one * n);
        k ^= 1;
        CU(cudaEventSynchronize(ev[k]));
        char* h = host[k];
        const int parts = std::min<u64>(6, one * n / (2 << 20) + 1);
        par(parts, [&](int t) {
            const int tot = n * rows;
            for (int i = (int)((long long)tot * t / parts), e = (int)((long long)tot * (t + 1) / parts); i < e; i++) {
                const int x = i / rows, r = i % rows;
                row(x, r, h + x * one + r * ww, h + x * one + wb + r * sw);
            }
        });
        CU(cudaMemcpyAsync(dev[k], h, one * n, cudaMemcpyHostToDevice, c.s));
        PackP p{};
        p.src = (unsigned char*)dev[k], p.sc = p.src + wb, p.dst = dst, p.gs = gs, p.fmt = fmt, p.tc = tc, p.rows = rows, p.nb = nb;
        p.rstr = ww, p.sstr = sw, p.cstr = p.scstr = one, p.dstr = dstr;
        if (fmt == I8) k_pack_steps<<<(rows * (nb / 4) + 255) / 256, 256, 0, c.s>>>(p);
        Mat m; m.rows = rows, m.nb = nb, m.fmt = fmt, m.tc = tc;
        const u64 words = m.bytes() / 4;
        k_pack<<<(unsigned)((words * n + 255) / 256), 256, 0, c.s>>>(p, words, n);
        CU(cudaGetLastError());
        CU(cudaEventRecord(ev[k], c.s));
    }
};

struct Ckpt {
    const SafeTensors& st;
    const GgufCkpt& gg;
    bool baked() const { return !gg.experts.empty(); }                    // the mixing values are stored ready to use (load_gguf.h)
    const TensorInfo& get(const std::string& n, const char* dtype, std::vector<long long> shape) const {
        MCHECK(st.has(n), "the checkpoint has no tensor %s", n.c_str());
        const TensorInfo& t = st.get(n);
        MCHECK(t.dtype == dtype && t.shape == shape, "tensor %s: unexpected type %s or shape", n.c_str(), t.dtype.c_str());
        return t;
    }
    std::vector<float> f32(const std::string& n, long long count) const {   // a small bf16 vector, from a GGUF also fp32
        std::vector<float> v(count);
        if (baked() && st.has(n) && st.get(n).dtype == "F32") { memcpy(v.data(), get(n, "F32", {count}).data, count * 4); return v; }
        const TensorInfo& t = get(n, "BF16", {count});
        for (long long i = 0; i < count; i++) { uint16_t u; memcpy(&u, t.data + 2 * i, 2); const uint32_t w = (uint32_t)u << 16; memcpy(&v[i], &w, 4); }
        return v;
    }
};
// perm: slot -> expert of the checkpoint (moe_heat.h, nullptr: the same order); xr: nullptr: cudaMalloc, else a VMM range per tensor whose first `hot` experts are VRAM and the rest host memory
static void load_experts(Stager& sg, const Ckpt& ck, Layer& l, const std::string& f, int r, bool exp8, const unsigned short* perm, std::vector<fc_vmm::Range>* xr, int hot, int numa);
#include "load_basis.cuh"
static void will_need(const void* p, u64 n) {                               // the files' pages are read ahead in order: the experts are asked for in the order of moe_heat.h
#ifndef _WIN32
    const u64 a = (u64)p & ~4095ull;
    madvise((void*)a, (u64)p + n - a, MADV_WILLNEED);
#else
    (void)p, (void)n;
#endif
}
static float sigmoidf(double x) { return (float)(1 / (1 + std::exp(-x))); }

// Everything but the routed experts of the main layers (load_cold)
void Engine::Impl::load_card(int r) {
    Card& k = c[r];
    k.use();
    Stager sg(k);
    const Ckpt ck{*ckpt, gg};
    const int Er = SER[r], Eb = Er / 32, nh = NHQ[r], hfmt = cfg.gdp8 ? I8 : BF;
    auto mat = [&](int fmt, int tc, int rows, int nb, int copies = 1) {
        Mat m; m.rows = rows, m.nb = nb, m.fmt = fmt, m.tc = tc;
        MCHECK(rows % (tc ? 16 : 4) == 0 && m.tile() % 16 == 0, "bad tile: %d rows, %d blocks", rows, nb);
        m.p = k.mal<char>(m.bytes() * copies);
        return m;
    };
    // rows [r0, r0 + rows) and columns [c0, c0 + 32 nb) of a bf16 matrix of C columns at `data` (F8: its scales at `qd`) into the rows of m from `at` on
    auto put_at = [&](Mat& m, int at, const char* data, const char* qd, long long C, int r0, int rows, int c0) {
        const int tr = m.tc ? 16 : 4, w = m.nb * 64, step = (int)std::min<u64>(rows, (Stager::CAP - 4096) / (w + m.nb * 4) / tr * tr);
        for (int a = 0; a < rows; a += step) {
            const int n = std::min(step, rows - a);
            std::function<Stager::Src(int)> sc;
            if (qd) sc = [=](int) { return Stager::Src{qd + ((size_t)(r0 + a) * (C / 32) + c0 / 32) * 4, (u64)C / 32 * 4, (u64)m.nb * 4}; };
            sg.pack(m.fmt, m.tc, m.nb, n, 1, m.p + (u64)(at + a) / tr * m.tile(), 0, [=](int) { return Stager::Src{data + ((size_t)(r0 + a) * C + c0) * 2, (u64)C * 2, (u64)w}; }, sc);
        }
    };
    auto put = [&](Mat& m, int at, const std::string& name, long long R, long long C, int r0, int rows, int c0) {
        const TensorInfo& t = ck.get(name + ".weight", "BF16", {R, C});
        const TensorInfo* q = m.fmt == F8 ? &ck.get(name + ".qscale_weight", "F32", {R, C / 32}) : nullptr;
        put_at(m, at, t.data, q ? q->data : nullptr, C, r0, rows, c0);
    };
    // Cold experts (Config::cold, moe_heat.h): the routed experts of each MoE layer in the order of moe_heat.h, the least routed last; the gate rows and the bias in the same order,
    // so the router's ids are places in that order. The experts are loaded last: what the other weights leave free decides how many stay in VRAM (cold_hot)
    const bool heat = by_heat();
    int nmoe = 0;
    auto up = [&](const void* p, u64 b, u64 cap) { char* d = k.mal<char>(cap, true); CU(cudaMemcpy(d, p, b, cudaMemcpyHostToDevice)); return d; };
    auto vec = [&](const std::string& n, int len, int from = 0, int cnt = -1) { return (bf16*)up(ck.get(n, "BF16", {len}).data + from * 2, (cnt < 0 ? len : cnt) * 2, len == H && cnt < 0 ? RS * 2 : (cnt < 0 ? len : cnt) * 2); };
    auto read = [&](const std::string& logit, const std::string& norm) {
        Read q;
        const auto v = ck.f32(logit, 3);
        for (int i = 0; i < 3; i++) q.c[i] = ck.baked() ? v[i] : sigmoidf(v[i]);
        q.nw = vec(norm, H);
        return q;
    };
    auto write = [&](const std::string& conn) {
        Write w;
        const auto a = ck.f32(conn + ".writer.discount.retention_logit", 3), b = ck.f32(conn + ".writer.write_logit", 3);
        for (int i = 0; i < 3; i++) w.ret[i] = ck.baked() ? a[i] : 1 - 0.1f * sigmoidf(-a[i]), w.wc[i] = ck.baked() ? b[i] : 2 * sigmoidf(b[i]);
        return w;
    };
    auto by_col = [&](Mat& m, int halves) {                            // the column halves of m, side by side again
        const int rows = m.rows / halves;
        const u64 b = (u64)rows / 128 * m.nb * halves * cpiece(F8);
        char* d = k.mal<char>(b);
        k_colpack8<<<(unsigned)((b / 2 + 255) / 256), 256, 0, k.s>>>(m.p, rows, m.nb, halves, d);
        CU(cudaGetLastError());
        return d;
    };
    float bmin = 1e30f, bmax = -1e30f;
    auto mqa = [&](Layer& l, const std::string& a) {                   // the matrices and caches of a sparse MQA mixer
        l.gdp = mat(F8, 1, nh * 256 + 512, 96);
        put(l.gdp, 0, a + "wq", 4096, H, NHQ0[r] * 256, nh * 256, 0);
        put(l.gdp, nh * 256, a + "wk", 256, H, 0, 256, 0);
        put(l.gdp, nh * 256 + 256, a + "wv", 256, H, 0, 256, 0);
        l.iq = mat(F8, 1, 512, 96);
        put(l.iq, 0, a + "indexer.wq_b", 512, H, 0, 512, 0);
        l.db = mat(BF, 0, 132, 96);
        put(l.db, 0, a + "indexer.wk", 128, H, 0, 128, 0);
        put(l.db, 128, a + "indexer.weights_proj", 4, H, 0, 4, 0);
        l.wo = mat(F8, 1, H, nh * 8);
        put(l.wo, 0, a + "wo", H, 4096, 0, H, NHQ0[r] * 256);
        l.qw = vec(a + "indexer.q_input_norm.weight", H), l.qb = vec(a + "indexer.q_input_norm.bias", H);
        l.kw = vec(a + "indexer.k_norm.weight", 128), l.kb = vec(a + "indexer.k_norm.bias", 128);
    };
    auto moe = [&](Layer& l, const std::string& f, bool low, int li) {   // those of an MoE FFN; low: also what the INT8 prefill needs; li: its layer, -1: the MTP layer's
        const int mi = li < 0 ? -1 : nmoe++;
        const unsigned short* pm = heat && mi >= 0 ? HEAT[mi] : nullptr;
        MCHECK(mi < HEAT_LAYERS, "MoE layer %d: moe_heat.h has %d", mi, HEAT_LAYERS);
        if (r == 0 && li >= 0) { MCHECK(li < 64, "block %d", li); heat_ids[li] = pm; }
        l.rd = mat(BF, 0, RTR[r] + LATR, 96);
        if (!pm) put(l.rd, 0, f + "gate", NEXP, H, RTR0[r], RTR[r], 0);
        else {                                                         // the gate rows of this card's places
            const TensorInfo& t = ck.get(f + "gate.weight", "BF16", {NEXP, H});
            std::vector<char> g((size_t)RTR[r] * H * 2);
            for (int i = 0; i < RTR[r]; i++) memcpy(g.data() + (size_t)i * H * 2, t.data + (size_t)pm[RTR0[r] + i] * H * 2, (size_t)H * 2);
            put_at(l.rd, 0, g.data(), nullptr, H, 0, RTR[r], 0);
        }
        put(l.rd, RTR[r], f + "routed_expert_down_proj", LAT, H, r * LATR, LATR, 0);
        l.up = mat(BF, 0, H, LATR / 32);
        put(l.up, 0, f + "routed_expert_up_proj", H, LAT, 0, H, r * LATR);
        l.s1 = mat(F8, 1, Er, 96);
        put(l.s1, 0, f + "shared_experts.w1", 4096, H, SER0[r], Er, 0);
        l.s2 = mat(F8, 1, H, Eb);
        put(l.s2, 0, f + "shared_experts.w2", H, 4096, 0, H, SER0[r]);
        l.s2c = by_col(l.s2, 1);
        const TensorInfo& bi = ck.get(f + "router_biases", "F32", {NEXP});
        std::vector<float> bv(NEXP);
        for (int i = 0; i < NEXP; i++) memcpy(&bv[i], bi.data + 4 * (pm ? pm[i] : i), 4);
        l.bias = (float*)up(bv.data(), NEXP * 4, NEXP * 4);
        for (int i = 0; i < NEXP; i++) bmin = std::min(bmin, bv[i]), bmax = std::max(bmax, bv[i]);
        l.lnw = vec(f + "routed_expert_norm.weight", LAT);
        later[r].push_back({li, mi, f, low});
    };
    for (const Block& b : blocks) {
        k.L.emplace_back();
        Layer& l = k.L.back();
        const std::string p = "layers." + std::to_string(b.L) + ".", a = p + "attention.", f = "layers." + std::to_string(b.F) + ".";
        l.mix = read(p + "attention_connection.reader.read_logit", p + "attention_norm.weight");
        l.wmix = write(p + "attention_connection");
        if (!b.mqa) {
            l.gdp = mat(hfmt, 1, 4 * GQR + 4 * GOR, 96);          // q, k x 3, v x 3, gate: GQR, 3 GQR, 3 GOR, GOR rows (3 cards: 1024, 3072, 1536, 512)
            put(l.gdp, 0, a + "wq", 3072, H, r * GQR, GQR, 0);
            put(l.gdp, GQR, a + "wk", 9216, H, r * 3 * GQR, 3 * GQR, 0);
            put(l.gdp, 4 * GQR, a + "wv", 4608, H, r * 3 * GOR, 3 * GOR, 0);
            put(l.gdp, 4 * GQR + 3 * GOR, a + "wo_gate", 1536, H, r * GOR, GOR, 0);
            l.wo = mat(hfmt, 1, H, GOR / 32);
            put(l.wo, 0, a + "wo", H, 1536, 0, H, r * GOR);
            l.db = mat(BF, 0, 4 * GHC, 96);
            put(l.db, 0, a + "w_decay", 24, H, r * GHC, GHC, 0);
            put(l.db, GHC, a + "w_beta", 72, H, r * 3 * GHC, 3 * GHC, 0);
            std::vector<float> cw;
            auto conv = [&](const char* n, int R, int r0, int rows) {
                const uint16_t* t = (const uint16_t*)ck.get(a + n, "BF16", {R, 4}).data;
                for (int i = r0; i < r0 + rows; i++) for (int j = 3; j >= 0; j--) {   // tap 3 is the current token: stored first
                    uint16_t u; memcpy(&u, t + i * 4 + j, 2);
                    const uint32_t w = (uint32_t)u << 16; float v; memcpy(&v, &w, 4); cw.push_back(v);
                }
            };
            conv("q_conv1d.weight", 3072, r * GQR, GQR), conv("k_conv1d.weight", 9216, r * 3 * GQR, 3 * GQR), conv("v_conv1d.weight", 4608, r * 3 * GOR, 3 * GOR);
            l.cw = (float4*)up(cw.data(), cw.size() * 4, cw.size() * 4);
            auto A = ck.f32(a + "decay.A_log", 24), d = ck.f32(a + "decay.dt_bias", 24);
            for (float& v : A) v = ck.baked() ? -v : std::exp(v);
            l.ea = (float*)up(&A[r * GHC], GHC * 4, 256), l.dt = (float*)up(&d[r * GHC], GHC * 4, 256);
            l.onw = vec(a + "o_norm.weight", 1536, r * GOR, GOR);
            if (k.rows > 1) l.y = k.mal<float>((u64)k.rows * YS), l.ydb = k.mal<float>((u64)k.rows * DBS);
        } else {
            mqa(l, a);
        }
        if (!b.ffn) continue;
        l.ffn = read(f + "ffn_connection.reader.read_logit", f + "ffn_norm.weight");
        l.wffn = write(f + "ffn_connection");
        if (b.ffn == '-') {
            l.s1 = mat(F8, 1, DFR, 96);
            put(l.s1, 0, f + "ffn.ffn.w1", 12288, H, r * DFR, DFR, 0);
            l.s2 = mat(F8, 1, 2 * H, DFR / 64);   // two column halves, one below the other
            for (int h = 0; h < 2; h++) put(l.s2, h * H, f + "ffn.ffn.w2", H, 12288, 0, H, r * DFR + h * DFR / 2);
            l.s2c = by_col(l.s2, 2);
            continue;
        }
        l.sc = read(f + "shortcut_moe_reader.read_logit", f + "shortcut_moe_pre_norm.weight");
        moe(l, f, cfg.chunk && cfg.exp8, (int)k.L.size() - 1);
    }
    if (NG == 2 && by_heat() && cfg.chunk) for (Layer& l : k.L) if (l.s2.p) {   // only the prefill reads s2 by rows
        void* h = nullptr;
        CU(cudaHostAlloc(&h, l.s2.bytes(), 0));
        CU(cudaMemcpyAsync(h, l.s2.p, l.s2.bytes(), cudaMemcpyDeviceToHost, k.s));
        CU(cudaStreamSynchronize(k.s));
        k.drop(l.s2.p, l.s2.bytes()), l.s2.p = (char*)h, l.s2h = true;
        std::lock_guard<std::mutex> g(pins.mu);
        s2host.push_back(h);
    }
    k.out = read("wide_residual_readout.read_logit", "norm.weight");
    k.kmin = bmin, k.kscale = 8388607.f / (bmax - bmin + 1.f);
    if (cfg.mtp) {                                                     // one *+E layer on a single residual, kept in stream 0
        Card& d = mt[r]; Layer& l = d.L[0]; Mtp& q = mx[r];
        const std::string p = "mtp_layers.0.";
        auto one = [&](const std::string& norm) { Read x; x.c[0] = 1.f, x.nw = vec(norm, H); return x; };
        bmin = 1e30f, bmax = -1e30f;
        l.mix = one(p + "attention_norm.weight"), l.sc = one(p + "shortcut_moe_pre_norm.weight"), l.ffn = one(p + "ffn_norm.weight"), d.out = one("mtp_norm.weight");
        mqa(l, p + "attention."), moe(l, p, false, -1);
        CU(cudaStreamSynchronize(k.s));
        k.drop(l.s2.p, l.s2.bytes()), l.s2.p = nullptr;                // the passes read it by column
        d.kmin = bmin, d.kscale = 8388607.f / (bmax - bmin + 1.f);
        l.wmix.wc[0] = 1.f;                                            // prefill: mtp_linear's output in place of what stream 0 holds
        q.ne = vec("mtp_norm_e.weight", H), q.nh = vec("mtp_norm_h.weight", H);
        q.lin = mat(F8, 1, H, MTC / 32);
        put(q.lin, 0, "mtp_linear", H, 2 * H, 0, H, r * MTC);
    }
    k.head = mat(BF, 0, VR[r], 96);
    put(k.head, 0, "output", VOCAB, H, VR0[r], VR[r], 0);
    k.head4 = k.mal<char>((u64)VR[r] / 4 * HT4);
    k_pack_head4<<<VR[r] / 4, 96, 0, k.s>>>((const bf16*)k.head.p, k.head4, VR[r]);
    CU(cudaGetLastError());
    if (!dirs.empty()) {
        const auto& u = dirs;
        mx[r].u = (bf16*)up(u.data(), u.size() * 2, u.size() * 2), mx[r].low = k.mal<char>((u64)(VR[r] + 7) / 8 * DT8, true);
        k_pack_draft<<<VR[r], DR, 0, k.s>>>((const bf16*)k.head.p, mx[r].u, mx[r].low, VR[r]);
        CU(cudaGetLastError());
    }
    for (const Later& x : later[r]) if (x.li < 0) load_experts(sg, ck, mt[r].L[0], x.f, r, x.low, nullptr, nullptr, NEXP, 0);   // the MTP layer's experts
    CU(cudaStreamSynchronize(k.s));
}

// The routed experts of the main layers, the least routed of each layer in host memory as far as VRAM is short. last: every buffer of the engine exists already but the graphs,
// so the experts may have what is free up to M5_COLD_SPARE_GB; else M5_COLD_KEEP_GB and pool_spare stay free for them
void Engine::Impl::load_cold(int r, bool last) {
    Card& k = c[r];
    k.use();
    Stager sg(k);
    const Ckpt ck{*ckpt, gg};
    const bool heat = by_heat();
    int nmoe = 0;
    for (const Later& x : later[r]) nmoe += x.li >= 0;
    const u64 per = (u64)ER[r] * (LAT / 2 + LAT / 32) + (u64)LAT * (ER[r] / 2 + ER[r] / 32);   // bytes of one expert's w1 and w2 slices (MXFP4 + scales)
    int hot = NEXP;
    if (heat) {
        size_t fr = 0, tot = 0;
        CU(cudaMemGetInfo(&fr, &tot));
        const double keep = last ? env_double("M5_COLD_SPARE_GB", COLD_SPARE_GB) * 1073741824. - 2. * Stager::CAP : env_double("M5_COLD_KEEP_GB", COLD_KEEP_GB) * 1073741824. + pool_spare(r) * 1073741824.;   // GiB a card keeps free after the experts (4): more: a longer context, more experts in host RAM
        u64 fixed = 0;                                                 // INT8 row scales of the prefill, a 2 MB chunk per range at most from rounding
        for (const Later& x : later[r]) if (x.li >= 0) fixed += (x.low ? (u64)NEXP * (ER[r] + LAT) : 0) + (4ull << 20);
        hot = cfg.cold >= 0 ? NEXP - std::min(cfg.cold_card[r] ? cfg.cold_card[r] : cfg.cold, NEXP) : (int)std::clamp(((double)fr - keep - fixed) / ((double)per * nmoe), 0., (double)NEXP);
    }
    CUdevice cd; int numa = 0;
    if (cuDeviceGet(&cd, r) != CUDA_SUCCESS || cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd) != CUDA_SUCCESS || numa < 0) numa = 0;
    ExpertCache* x = nullptr;                                          // all experts pinned in host memory, and VRAM slots for as many as there is room
    if (cfg.expert_cache && env_int("M5_EC", 1) && hot > 0 && hot < NEXP && !cfg.taps && fc_vmm::supported_host(r)) {
        if (pins.take((double)NEXP * per * nmoe, 4e9)) {
            ec[r].reset(x = new ExpertCache(k, nmoe, eclog, moe_at));
            x->init(hot, numa, cfg.chunk && cfg.exp8, pfr[r].empty() ? nullptr : &pfr[r]);
            for (const Later& y : later[r]) if (y.li >= 0) {
                Layer& l = k.L[y.li];
                x->place(l, y.mi, true);
                load_experts(sg, ck, l, y.f, r, y.low, HEAT[y.mi], nullptr, NEXP, 0);
                x->place(l, y.mi, false);
            }
            CU(cudaStreamSynchronize(k.s));
            x->start();
            ncold[r] = NEXP - hot, coldb[r] = (u64)NEXP * per * nmoe;
            fprintf(stderr, "mistral5: card %d: expert cache, %d of %d routed experts in VRAM (%.2f GiB), all of them in host RAM (%.2f GiB pinned)\n", r, x->n, x->nx, (double)x->n * per / 1073741824., (double)coldb[r] / 1073741824.);
            return;
        }
        fprintf(stderr, "mistral5: card %d: host RAM is too short for all experts (%.1f GB more): no expert cache, the most routed ones of moe_heat.h stay in VRAM\n", r, (double)NEXP * per * nmoe / 1e9);
    }
    MCHECK(hot == NEXP || fc_vmm::supported_host(r), "card %d: experts in host memory need host-located VMM (CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)", r);
    if (hot < NEXP) {
        const double hb = (double)(NEXP - hot) * per * nmoe;
        MCHECK(pins.take(hb, 4e9), "card %d: %d of %d experts per layer would go to host memory (%.1f GB pinned; the cards together: %.1f GB before it, host RAM headroom %.1f GB "
               "at the start, MemAvailable %.1f GB now): not enough host memory", r, NEXP - hot, NEXP, hb / 1e9, pins.taken / 1e9, pins.room / 1e9, fc_hostmem::available() / 1e9);
    }
    for (const Later& x : later[r]) if (x.li >= 0) load_experts(sg, ck, k.L[x.li], x.f, r, x.low, heat ? HEAT[x.mi] : nullptr, hot < NEXP ? &xr[r] : nullptr, hot, numa);
    CU(cudaStreamSynchronize(k.s));
    ncold[r] = NEXP - hot, coldb[r] = (u64)(NEXP - hot) * per * nmoe;
    if (heat) fprintf(stderr, "mistral5: card %d: %d of %d routed experts per layer in host RAM (%.2f GiB pinned; the least routed by moe_heat.h; M5_COLD, M5_COLD_KEEP_GB)\n", r, NEXP - hot, NEXP,
                      (double)(NEXP - hot) * per * nmoe / 1073741824.);
}

// Routed experts. The one place that knows how w1 and w2 are stored (with the expert jobs of step_launch.cuh and PfW<F4C>):
// w1 in fragment order by rows, w2 by column, 512 copies side by side.
static void load_experts(Stager& sg, const Ckpt& ck, Layer& l, const std::string& f, int r, bool exp8, const unsigned short* perm, std::vector<fc_vmm::Range>* xr, int hot, int numa) {
    Card& k = sg.c;
    const int Er = ER[r], Eb = Er / 32;
    l.ew1.rows = Er, l.ew1.nb = LAT / 32, l.ew2.rows = LAT, l.ew2.nb = Eb;
    for (Mat* m : {&l.ew1, &l.ew2}) {
        m->fmt = F4, m->tc = m == &l.ew2 ? 2 : 1;
        if (m->p) continue;                                            // the expert cache has given it a place
        if (!xr) { m->p = k.mal<char>(m->bytes() * NEXP); continue; }
        xr->emplace_back();                                            // the first `hot` experts in VRAM (whole 2 MB chunks), the rest host memory mapped for this card
        fc_vmm::Range& g = xr->back();
        MCHECK(g.reserve(r, m->bytes() * NEXP, 2u << 20, "mistral5 experts"), "card %d: cannot reserve an address range for the experts", r);
        const size_t nd = std::min(g.ch.size(), (size_t)((m->bytes() * hot + g.chunk - 1) / g.chunk));
        MCHECK(g.map_chunks(0, nd, k.s, nullptr, false), "card %d: no VRAM for %d experts per layer; set M5_COLD (experts per layer in host RAM) higher", r, hot);
        MCHECK(g.map_chunks(nd, g.ch.size(), k.s, nullptr, false, numa), "card %d: no host memory (NUMA node %d) for %d experts per layer", r, numa, NEXP - hot);
        m->p = g.base;
    }
    if (exp8 && !l.lo1) l.lo1 = k.mal<unsigned char>((u64)NEXP * Er), l.lo2 = k.mal<unsigned char>((u64)NEXP * LAT);
    const int N = 32;                                                  // fits the staging buffer also with ERMAX rows
    const ExpertBlocks* gb = ck.baked() ? &ck.gg.experts.at(f) : nullptr;
    if (gb) will_need(gb->w1, EXP_BYTES * NEXP), will_need(gb->w2, EXP_BYTES * NEXP);
    for (int e0 = 0; e0 < NEXP; e0 += N) {
        auto id = [&](int e) { return perm ? perm[e0 + e] : e0 + e; };
        char *d1 = l.ew1.p + e0 * l.ew1.bytes(), *d2 = l.ew2.p + e0 * l.ew2.bytes();
        if (gb) {
            sg.fill(F4, 1, LAT / 32, Er, N, d1, l.ew1.bytes(), 384, 24, [&](int e, int i, char* q, char* s) { unblock4(gb->w1 + id(e) * EXP_BYTES + (size_t)(ER0[r] + i) * 24 * GB4, 24, (uint8_t*)q, (uint8_t*)s); });
            sg.fill(F4, 2, Eb, LAT, N, d2, l.ew2.bytes(), Er / 2, Eb, [&](int e, int i, char* q, char* s) { unblock4(gb->w2 + id(e) * EXP_BYTES + ((size_t)i * 128 + ER0[r] / 32) * GB4, Eb, (uint8_t*)q, (uint8_t*)s); });
            continue;
        }
        auto T = [&](int e, const char* w, const char* what, long long a, long long b) { return ck.get(f + "experts." + std::to_string(id(e)) + "." + w + "." + what, "U8", {a, b}).data; };
        std::vector<std::array<const char*, 4>> t(N);
        for (int e = 0; e < N; e++) t[e] = {T(e, "w1", "weight", 4096, 384), T(e, "w1", "weight_scale", 4096, 24), T(e, "w2", "weight", 768, 2048), T(e, "w2", "weight_scale", 768, 128)};
        sg.pack(F4, 1, LAT / 32, Er, N, d1, l.ew1.bytes(),
                [&](int e) { return Stager::Src{t[e][0] + (size_t)ER0[r] * 384, 384, 384}; }, [&](int e) { return Stager::Src{t[e][1] + (size_t)ER0[r] * 24, 24, 24}; });
        sg.pack(F4, 2, Eb, LAT, N, d2, l.ew2.bytes(),
                [&](int e) { return Stager::Src{t[e][2] + ER0[r] / 2, 2048, (u64)Er / 2}; }, [&](int e) { return Stager::Src{t[e][3] + ER0[r] / 32, 128, (u64)Eb}; });
    }
    if (!exp8) return;
    k_pf_low<<<(NEXP * Er + 255) / 256, 256, 0, k.s>>>(l.ew1.p, l.ew1.bytes(), F4, Er, LAT / 32, l.lo1);
    k_pf_low<<<(NEXP * LAT + 255) / 256, 256, 0, k.s>>>(l.ew2.p, l.ew2.bytes(), F4C, LAT, Eb, l.lo2);
    CU(cudaGetLastError());
}

void Engine::Impl::load() {
    ckpt.reset(new SafeTensors);
    SafeTensors& st = *ckpt;
    if (is_gguf(cfg.model)) {
        MCHECK(!cfg.mtp || !cfg.mtp_model.empty(), "drafts need the GGUF of the MTP layer (Config::mtp_model, --mtp-model)");
        gg = open_gguf(st, cfg.model, cfg.mtp ? cfg.mtp_model : "");
    } else {
    std::vector<std::string> files;
    for (const auto& e : std::filesystem::directory_iterator(cfg.model)) if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    MCHECK(!files.empty(), "no .safetensors file in %s", cfg.model.c_str());
    for (auto& f : files) st.open(f);
    }
    const TensorInfo& t = Ckpt{st, gg}.get("tok_embeddings.weight", "BF16", {VOCAB, H});
    CU(cudaHostAlloc((void**)&emb, t.nbytes, cudaHostAllocPortable | cudaHostAllocMapped));
    par(8, [&](int i) { const size_t a = t.nbytes / 8 * i; memcpy((char*)emb + a, t.data + a, i == 7 ? t.nbytes - a : t.nbytes / 8); });
    if (cfg.mtp && cfg.mtp_basis == "weights") c[0].use(), dirs = mtp_directions(Ckpt{st, gg});
    else if (cfg.mtp && cfg.mtp_basis != "full") {
        std::ifstream f(cfg.mtp_basis, std::ios::binary);
        dirs.resize((size_t)DR * H);
        f.read((char*)dirs.data(), dirs.size() * 2);
        MCHECK(f.good() && f.peek() == EOF, "%s: expected %zu bytes, %d directions in bf16", cfg.mtp_basis.c_str(), dirs.size() * 2, DR);
    }
    for (int i = 0; i < (int)blocks.size(); i++) if (blocks[i].ffn == 'E') moe_at.push_back(i);
    CU(cudaHostAlloc((void**)&eclog, EcLog::words * 4, cudaHostAllocPortable | cudaHostAllocMapped));
    memset(eclog, 0, EcLog::words * 4);
    pins.room = (double)fc_hostmem::headroom(true), pins.taken = 0;   // once for all cards: they pin at once (load_pins.h)
    par(NG, [&](int r) { load_card(r); });
    st.drop_prefix("");                                             // the dense tensors made from a GGUF: host memory again before the experts are pinned
}
