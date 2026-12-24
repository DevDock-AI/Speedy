// src/fastcore/weights_load.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
void CardCore::load(const SafeTensors& st, const HostTables& ht, const SafeTensors* mst) {
    // dynamic expert budget (default with the expert cache): device-resident groups = what fits after everything else
    ec_defer_ = !(env_int("SPEEDY_FC_EC", 1) == 0) && !(env_int("SPEEDY_FC_EC_BUDGET", 1) == 0);
    CUDA_CHECK(cudaSetDevice(dev_));
    embed_ = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&embed_, (void*)ht.embed, 0));
    auto bf_dev = [&](const bf16* src, size_t n) {
        bf16* d = (bf16*)dalloc(n * 2);
        CUDA_CHECK(cudaMemcpy(d, src, n * 2, cudaMemcpyHostToDevice));
        return d;
    };
    auto f32_dev = [&](std::vector<float> v) {
        float* d = (float*)dalloc(v.size() * 4);
        CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    auto hc_from = [&](const SafeTensors& st, const std::string& pre, bool inject) {
        HcW w;
        w.norm = bf_dev(B(st, pre + "hc_norm.weight"), RW);
        {
            const bf16* nw = B(st, pre + "hc_norm.weight");
            std::vector<bf16> dh((size_t)HCD_ROWS * RW, __float2bfloat16(0.f));
            const bf16* dsrc = B(st, pre + "input_mix_weight_down.weight");
            const bf16* isrc = inject ? B(st, pre + "block_inject_weight.weight") : nullptr;
            for (int j = 0; j < LOWRANK + (inject ? HC : 0); j++) {
                const bf16* row = j < LOWRANK ? dsrc + (size_t)j * RW : isrc + (size_t)(j - LOWRANK) * RW;
                for (int k = 0; k < RW; k++)
                    dh[(size_t)j * RW + k] = __float2bfloat16(__bfloat162float(row[k]) * (1.f + __bfloat162float(nw[k])));
            }
            w.fd = load_w8(HCD_ROWS, RW, {{dh.data(), RW, HCD_ROWS, RW, 0, 0}});
            // up: rows permuted (tile T, row dd * 4 + i <-> U row i * 2560 + 4T + dd), INT8 g64, fragment order
            const bf16* us = B(st, pre + "input_mix_weight_up.weight");
            constexpr int KS = LOWRANK / 16, NG = LOWRANK / 64, TILES = RW / 16;
            std::vector<uint8_t> qb((size_t)TILES * (KS / 2) * 32 * 16);
            std::vector<__half> sb((size_t)TILES * NG * 16);
            for (int T = 0; T < TILES; T++)
                for (int rr = 0; rr < 16; rr++) {
                    const int dd = rr / 4, i = rr % 4;
                    const bf16* row = us + ((size_t)i * H + 4 * T + dd) * LOWRANK;
                    for (int gi = 0; gi < NG; gi++) {
                        float mx = 0.f;
                        for (int k = 0; k < 64; k++) mx = std::max(mx, fabsf(__bfloat162float(row[gi * 64 + k])));
                        const __half sh = __float2half(mx / 127.f);
                        const float sc = __half2float(sh), inv = sc > 0.f ? 1.f / sc : 0.f;
                        sb[((size_t)T * NG + gi) * 16 + rr] = sh;
                        for (int k = gi * 64; k < gi * 64 + 64; k++) {
                            const int qi = std::max(-127, std::min(127, (int)lrintf(__bfloat162float(row[k]) * inv)));
                            const int ks = k >> 4, col = k & 15;
                            const int tq = (col & 7) >> 1, half = col >> 3, odd = col & 1;
                            const int ln = (rr & 7) * 4 + tq;
                            const int ai = (half * 2 + (rr >> 3)) * 2 + odd;
                            qb[(((size_t)T * (KS / 2) + (ks >> 1)) * 32 + ln) * 16 + (ks & 1) * 8 + ai] = (uint8_t)(int8_t)qi;
                        }
                    }
                }
            w.uq = (uint4*)dalloc(qb.size());
            w.us = (__half*)dalloc(sb.size() * 2);
            CUDA_CHECK(cudaMemcpy(w.uq, qb.data(), qb.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w.us, sb.data(), sb.size() * 2, cudaMemcpyHostToDevice));
        }
        return w;
    };
    const int vl = p_.v1 - p_.v0, kl = p_.k1 - p_.k0, ql = p_.q1 - p_.q0;
    // one decoder layer (trunk layer li, or the MTP block with li = -1) from tensors under `pre`
    auto load_layer = [&](const SafeTensors& st, Layer& L, const std::string& pre, int li) {
        L.full = st.has(pre + "self_attn.q_proj.weight") || st.has(pre + "self_attn.q_proj.weight_packed");  // (packed: )
        L.hca = hc_from(st, pre + "attn_hyper_connection.", true);
        L.hcm = hc_from(st, pre + "mlp_hyper_connection.", true);
        if (!L.full) {
            const std::string d = pre + "linear_attn.";
            // a checkpoint may carry the GDN projections in BF16 (then INT8 g128 at load, like QSA) or packed INT4
            // a checkpoint may carry the GDN projections as INT8 g128 (int8 ".weight" + bf16 ".weight_scale", the values
            // quantize_w8 computes: loaded as they are), as BF16 (INT8 g128 at load, the same values) or packed INT4
            const bool in8 = st.has(d + "in_proj_qkv.weight"), out8 = st.has(d + "out_proj.weight");
            const long long NQKV = 2LL * LNK * DK + LNV * DV, NZ = (long long)LNV * DV;
            auto chk = [&](const std::string& nm, long long r, long long c) {  // BF16 [r, c] or I8 [r, c] + BF16 scales [r, c/128]
                const TensorInfo& t = T(st, nm + ".weight");
                if (t.dtype == "I8") {
                    CHECK(t.shape == std::vector<long long>({r, c}) && t.nbytes == (size_t)(r * c) && st.has(nm + ".weight_scale"),
                          "fastcore: %s: expected I8 [%lld, %lld] + weight_scale", nm.c_str(), r, c);
                    const TensorInfo& ts = T(st, nm + ".weight_scale");
                    CHECK(ts.dtype == "BF16" && ts.shape == std::vector<long long>({r, c / 128}) && ts.nbytes == (size_t)(r * (c / 128) * 2),
                          "fastcore: %s.weight_scale: expected BF16 [%lld, %lld]", nm.c_str(), r, c / 128);
                    return true;
                }
                CHECK(t.dtype == "BF16" && t.shape == std::vector<long long>({r, c}) && t.nbytes == (size_t)(r * c * 2),
                      "fastcore: %s: expected BF16 or I8 [%lld, %lld]", nm.c_str(), r, c);
                if (st.has(nm + ".weight_scale")) fprintf(stderr, "[fastcore] warning: %s.weight_scale ignored (BF16 weight)\n", nm.c_str());
                return false;
            };
            bool in_i8 = false, out_i8 = false;
            if (in8 || st.has(d + "in_proj_z.weight")) {
                CHECK(in8 && st.has(d + "in_proj_z.weight"), "fastcore: %s carries only one of in_proj_qkv / in_proj_z unpacked", d.c_str());
                in_i8 = chk(d + "in_proj_qkv", NQKV, H);
                CHECK(chk(d + "in_proj_z", NZ, H) == in_i8, "fastcore: %s in_proj_qkv / in_proj_z: mixed BF16 / INT8", d.c_str());
            }
            if (out8) out_i8 = chk(d + "out_proj", H, NZ);
            if (in8 && in_i8) {
                const int8_t* qkv = (const int8_t*)T(st, d + "in_proj_qkv.weight").data;
                const int8_t* z = (const int8_t*)T(st, d + "in_proj_z.weight").data;
                const bf16* sq = B(st, d + "in_proj_qkv.weight_scale");
                const bf16* sz = B(st, d + "in_proj_z.weight_scale");
                const int G = H / 128;
                L.dn_in8 = load_w8i(2 * kl * DK + 2 * vl * DV, H,
                                    {{qkv + (size_t)p_.k0 * DK * H, sq + (size_t)p_.k0 * DK * G, H, kl * DK, H, 0, 0},
                                     {qkv + (size_t)(LNK * DK + p_.k0 * DK) * H, sq + (size_t)(LNK * DK + p_.k0 * DK) * G, H, kl * DK, H, kl * DK, 0},
                                     {qkv + (size_t)(2 * LNK * DK + p_.v0 * DV) * H, sq + (size_t)(2 * LNK * DK + p_.v0 * DV) * G, H, vl * DV, H, 2 * kl * DK, 0},
                                     {z + (size_t)p_.v0 * DV * H, sz + (size_t)p_.v0 * DV * G, H, vl * DV, H, 2 * kl * DK + vl * DV, 0}});
            } else if (in8) {
                const bf16* qkv = B(st, d + "in_proj_qkv.weight");
                const bf16* z = B(st, d + "in_proj_z.weight");
                L.dn_in8 = load_w8(2 * kl * DK + 2 * vl * DV, H,
                                   {{qkv + (size_t)p_.k0 * DK * H, H, kl * DK, H, 0, 0},
                                    {qkv + (size_t)(LNK * DK + p_.k0 * DK) * H, H, kl * DK, H, kl * DK, 0},
                                    {qkv + (size_t)(2 * LNK * DK + p_.v0 * DV) * H, H, vl * DV, H, 2 * kl * DK, 0},
                                    {z + (size_t)p_.v0 * DV * H, H, vl * DV, H, 2 * kl * DK + vl * DV, 0}});
            } else {
            CHECK(st.has(d + "in_proj_qkv.weight_packed"), "fastcore: %s: no in_proj_qkv weights (neither INT4 packed nor INT8 / BF16): "
                  "a checkpoint for another fastcore version?", d.c_str());
            L.dn_in = load_w4(st, {{d + "in_proj_qkv", p_.k0 * DK, p_.k1 * DK},
                                   {d + "in_proj_qkv", LNK * DK + p_.k0 * DK, LNK * DK + p_.k1 * DK},
                                   {d + "in_proj_qkv", 2 * LNK * DK + p_.v0 * DV, 2 * LNK * DK + p_.v1 * DV},
                                   {d + "in_proj_z", p_.v0 * DV, p_.v1 * DV}},
                              0, -1);
            }
            static_assert(DV % 128 == 0, "out_proj column slices must start on a 128 group");
            if (out8 && out_i8)  // columns v0*DV .. v1*DV of [H, LNV*DV]: the scale columns start at v0*DV/128
                L.dn_out8 = load_w8i(H, vl * DV, {{(const int8_t*)T(st, d + "out_proj.weight").data + (size_t)p_.v0 * DV,
                                                   B(st, d + "out_proj.weight_scale") + (size_t)p_.v0 * DV / 128, LNV * DV, H, vl * DV, 0, 0}});
            else if (out8)
                L.dn_out8 = load_w8(H, vl * DV, {{B(st, d + "out_proj.weight") + (size_t)p_.v0 * DV, LNV * DV, H, vl * DV, 0, 0}});
            else
            L.dn_out = load_w4(st, {{d + "out_proj", 0, H}}, p_.v0 * DV, p_.v1 * DV);
            L.dn_ab = load_w16(dn_ab_ld(vl), H, {{B(st, d + "in_proj_b.weight") + (size_t)p_.v0 * H, H, vl, H, 0, 0},
                                       {B(st, d + "in_proj_a.weight") + (size_t)p_.v0 * H, H, vl, H, vl, 0}});
            const int ch = 2 * kl * DK + vl * DV;
            std::vector<bf16> cw((size_t)ch * 4);
            const bf16* c = B(st, d + "conv1d.weight");
            int o = 0;
            for (int i = p_.k0 * DK; i < p_.k1 * DK; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            for (int i = LNK * DK + p_.k0 * DK; i < LNK * DK + p_.k1 * DK; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            for (int i = 2 * LNK * DK + p_.v0 * DV; i < 2 * LNK * DK + p_.v1 * DV; i++, o++) memcpy(&cw[o * 4], c + (size_t)i * 4, 8);
            L.conv_w = bf_dev(cw.data(), cw.size());
            std::vector<float> Av(vl), dt(vl);
            const bf16* al = B(st, d + "A_log");
            const bf16* db = B(st, d + "dt_bias");
            for (int i = 0; i < vl; i++) {
                Av[i] = -expf(__bfloat162float(al[p_.v0 + i]));
                dt[i] = __bfloat162float(db[p_.v0 + i]);
            }
            L.A = f32_dev(Av);
            L.dtb = f32_dev(dt);
            L.dn_norm = bf_dev(B(st, d + "norm.weight"), DV);
        } else {
            const std::string a = pre + "self_attn.";
            // INT4 checkpoint: no BF16 q/k/v/o. BF16 wins when both are present: the MTP block's
            // mtp-int4.safetensors also carries packed q/o next to mtp.safetensors' BF16 ones (QFN and Qwen4 alike), and
            // taking the packed ones moved the MTP drafts (QFN det md5 27dcfe53 -> e4cf80e1, Qwen4 29a8d575 -> d6deb7ed)
            const bool q4 = !st.has(a + "q_proj.weight") && st.has(a + "q_proj.weight_packed");
            const bf16* q = q4 ? nullptr : B(st, a + "q_proj.weight");
            // rows [q of nqp heads][gate of the local heads][k 2][v 2]: variant B (default) q only of the local heads
            // (exchanged between the cards)
            const int nqp = ql, qh0 = p_.q0;
            std::vector<BfBlock> qb;
            if (!q4) {
            for (int h = 0; h < nqp; h++) qb.push_back({q + (size_t)(qh0 + h) * 2 * HD * H, H, HD, H, h * HD, 0});
            for (int h = p_.q0; h < p_.q1; h++) qb.push_back({q + ((size_t)h * 2 * HD + HD) * H, H, HD, H, nqp * HD + (h - p_.q0) * HD, 0});
            qb.push_back({B(st, a + "k_proj.weight"), H, NKV * HD, H, nqp * HD + ql * HD, 0});
            qb.push_back({B(st, a + "v_proj.weight"), H, NKV * HD, H, nqp * HD + ql * HD + NKV * HD, 0});
            }
            if (q4) {  // INT4 g128 checkpoint (opt-in): the same rows, packed
                CHECK(st.has(a + "k_proj.weight_packed") && st.has(a + "v_proj.weight_packed") && st.has(a + "o_proj.weight_packed"),
                      "fastcore: %s: q_proj packed INT4 but k / v / o_proj not", a.c_str());
                std::vector<PackedRows> qr;
                for (int h = 0; h < nqp; h++) qr.push_back({a + "q_proj", (qh0 + h) * 2 * HD, (qh0 + h) * 2 * HD + HD});
                for (int h = p_.q0; h < p_.q1; h++) qr.push_back({a + "q_proj", h * 2 * HD + HD, h * 2 * HD + 2 * HD});
                qr.push_back({a + "k_proj", 0, NKV * HD});
                qr.push_back({a + "v_proj", 0, NKV * HD});
                L.qkv4 = load_w4(st, qr, 0, -1);
                L.qkv.n = L.qkv4.n; L.qkv.k = H;
                if (qx_on_) {
                    std::vector<PackedRows> xr;
                    for (int g = 0; g < p_.ngpu; g++)
                        if (g != p_.rank)
                            for (int h = g * QPC(p_); h < (g + 1) * QPC(p_); h++) xr.push_back({a + "q_proj", h * 2 * HD, h * 2 * HD + HD});
                    L.qx4 = load_w4(st, xr, 0, -1);
                    L.qx.n = L.qx4.n; L.qx.k = H;
                    if (!qxb_) qxb_ = (float*)dalloc((size_t)PFM * L.qx4.n * 4);
                }
                L.o4 = load_w4(st, {{a + "o_proj", 0, H}}, p_.q0 * HD, p_.q1 * HD);
                L.o.n = H; L.o.k = ql * HD;
            } else {
            L.qkv = load_w8(nqp * HD + ql * HD + 2 * NKV * HD, H, qb);
            if (qx_on_) {
                std::vector<BfBlock> xb;
                int j = 0;
                for (int g = 0; g < p_.ngpu; g++)
                    if (g != p_.rank)
                        for (int h = g * QPC(p_); h < (g + 1) * QPC(p_); h++, j++)
                            xb.push_back({q + (size_t)h * 2 * HD * H, H, HD, H, j * HD, 0});
                L.qx = load_w8(j * HD, H, xb);
                if (!qxb_) qxb_ = (float*)dalloc((size_t)PFM * j * HD * 4);
            }
            L.o = load_w8(H, ql * HD, {{B(st, a + "o_proj.weight") + p_.q0 * HD, NQ * HD, H, ql * HD, 0, 0}});
            }
            L.idx = load_w16((IDX_NH + 1) * IDX_HD, H, {{B(st, a + "indexer.index_qk_proj.weight"), H, (IDX_NH + 1) * IDX_HD, H, 0, 0}});
            L.q_norm = bf_dev(B(st, a + "q_norm.weight"), HD);
            L.k_norm = bf_dev(B(st, a + "k_norm.weight"), HD);
            L.iq_norm = bf_dev(B(st, a + "indexer.q_layernorm.weight"), IDX_HD);
            L.ik_norm = bf_dev(B(st, a + "indexer.k_layernorm.weight"), IDX_HD);
        }
        // MoE
        L.router8 = load_w8(RROWS, H, {{B(st, pre + "mlp.gate.weight"), H, NE, H, 0, 0}, {B(st, pre + "mlp.shared_expert_gate.weight"), H, 1, H, NE, 0}});
        if (views() && li >= 0) {
            // mode A shared expert views: no trunk expert weights of its own (the MTP block keeps its own groups: the
            // expert-cache table covers the trunk layers only)
            view_groups(L, li, st, pre);
        } else if (li >= 0 && ec_defer_) {
            // trunk expert groups are loaded last (CardCore::load_deferred_groups, from alloc_state): the groups that fit
            // the memory left after every other allocation stay on the device, the rest is host-backed
            ec_defer_l_.push_back({&st, pre, li});
        } else {
            std::vector<char> isc((NE + 1) * NGRP, 0);
            if (li >= 0 && li < (int)cold_.size())
                for (int e : cold_[li]) for (int g = 0; e >= 0 && e < NE && g < NGRP; g++) isc[e * NGRP + g] = 1;
            load_groups(st, L, pre, isc);
        }
        if (li == PLE_LAYER) {
            const std::string pl = pre + "ple.";
            if (st.has(pl + "key_proj.weight")) {  // BF16 key / value (A-NF4): INT8 g128 at load (quantize_w8)
                for (auto [n, r] : {std::pair<const char*, int>{"key_proj.weight", RW}, std::pair<const char*, int>{"value_proj.weight", H}}) {  // 
                    const TensorInfo& t = st.get(pl + n);
                    CHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == r && t.shape[1] == H,
                          "fastcore: %s%s: BF16 [%d x %d] expected", pl.c_str(), n, r, H);
                }
                L.ple_key8 = load_w8(RW, H, {{B(st, pl + "key_proj.weight"), H, RW, H, 0, 0}});
                L.ple_val8 = load_w8(H, H, {{B(st, pl + "value_proj.weight"), H, H, H, 0, 0}});
            } else
            {
            L.ple_key = load_w4(st, {{pl + "key_proj", 0, RW}}, 0, -1);
            L.ple_val = load_w4(st, {{pl + "value_proj", 0, H}}, 0, -1);
            }
            L.ple_nk = bf_dev(B(st, pl + "norm_key.weight"), RW);
            L.ple_nq = bf_dev(B(st, pl + "norm_query.weight"), RW);
            L.ple_nc = bf_dev(B(st, pl + "norm_conv.weight"), RW);
            L.ple_conv = bf_dev(B(st, pl + "conv1d.weight"), (size_t)RW * 4);
        }
    };
    L_.resize(LAYERS);
    for (int li = 0; li < LAYERS; li++) {
        if (!layer_here(li)) { L_[li].here = false; continue; }  // pipeline stage: another stage's layer
        small_abort_point();  // (review L1)
        load_layer(st, L_[li], P + "layers." + std::to_string(li) + ".", li);
    }
    if (p_.last()) mixer_ = hc_from(st, P + "hyper_connection_mixer.", false);
    {  // prefill: dense INT4 matrices (GDN in / out, QSA) expanded to INT8 per use, W8A8 row GEMMs
        static const bool on = env_int("SPEEDY_FC_W4PF8", 1);
        size_t mx = 0;
        for (auto& L : L_)
            for (const W4* w : {&L.dn_in, &L.dn_out, &L.qkv4, &L.o4, &L.qx4})
                if (w->q && !w->glu && w->bits == 4) mx = std::max(mx, w8_qbytes(w->n, w->k));
        if (on && mx) {
            w48_ = (uint4*)dalloc(mx);
            if (p_.rank == 0) fprintf(stderr, "[fastcore] dense INT4: prefill expands each matrix to INT8 (%.1f MB scratch; SPEEDY_FC_W4PF8=0: INT4 GEMM)\n", mx / 1e6);
        }
    }
    if (mst && p_.last()) {  // MTP block: one QSA layer + MoE + hyper-connections, its own head mixer; embed / lm_head shared
        const SafeTensors& ms = *mst;
        load_layer(ms, mtp_, "mtp.layers.0.", -1);
        mtp_mixer_ = hc_from(ms, "mtp.hyper_connection_mixer.", false);
        mtp_fce_ = load_w8(H, H, {{B(ms, "mtp.fc_embedding.weight"), H, H, H, 0, 0}});
        mtp_fch_ = load_w8(H, H, {{B(ms, "mtp.fc_hidden.weight"), H, H, H, 0, 0}});
        mtp_pre_e_ = bf_dev(B(ms, "mtp.pre_fc_norm_embedding.weight"), H);
        mtp_pre_h_ = bf_dev(B(ms, "mtp.pre_fc_norm_hidden.weight"), RW);
        has_mtp_ = true;
    }
    if (p_.last()) {  // (pipeline: the head lives on the last stage only)
        const bf16* lm = B(st, "lm_head.weight");
        const int nv = p_.voc1 - p_.voc0;
        // rows permuted: the draft vocabulary of this slice first (its first ndraft_ rows are the draft head), map_ =
        // local row -> token id
        std::vector<int> rows;
        std::vector<char> in(nv, 0);
        for (int t : draft_ids_)
            if (t >= p_.voc0 && t < p_.voc1 && !in[t - p_.voc0]) { in[t - p_.voc0] = 1; rows.push_back(t); }
        ndraft_ = ((int)rows.size() + 15) / 16 * 16;
        for (int t = p_.voc0; t < p_.voc1; t++) if (!in[t - p_.voc0]) rows.push_back(t);
        std::vector<BfBlock> bl;
        for (int i = 0; i < nv; i++) bl.push_back({lm + (size_t)rows[i] * H, H, 1, H, i, 0});
        lmap_ = (int*)dalloc((size_t)nv * 4);
        CUDA_CHECK(cudaMemcpy(lmap_, rows.data(), (size_t)nv * 4, cudaMemcpyHostToDevice));
        h4r_ = std::max(0, std::min(options().int4_head_candidates, kH4MaxR));
        if (h4r_ > 0 && nv % 16 == 0) {
            const size_t hb = (size_t)nv * H * 2;
            // within the host's headroom (else the INT8 head), freed by fc_destroy (free_head_host)
            if ((size_t)std::max<long long>(0, (long long)fc_hostmem::headroom(true)) < hb ||
                cudaHostAlloc((void**)&h4host_, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                h4host_ = nullptr;
                h4r_ = 0;
                fprintf(stderr, "[fastcore] verify head: no pinned memory for the bf16 rescore rows: INT8 head\n");
            } else {
                for (int i = 0; i < nv; i++) memcpy(h4host_ + (size_t)i * H, lm + (size_t)rows[i] * H, (size_t)H * 2);
                int32_t* tq = nullptr;
                bf16* ts = nullptr;
                {  // a D3 C worker's load: out of memory here falls back to plain TP2 like dalloc (nothing kept)
                    cudaError_t r = cudaMalloc(&tq, w4_qbytes(nv, H));
                    if (r == cudaSuccess) {
                        r = cudaMalloc(&ts, w4_sbytes(nv, H));
                        if (r != cudaSuccess) { cudaFree(tq); tq = nullptr; }
                    }
                    if (r == cudaErrorMemoryAllocation && tl_load_throws) {
                        (void)cudaGetLastError();
                        throw QeDevOom();
                    }
                    CUDA_CHECK(r);
                }
                quantize_w4_rtn(h4host_, nv, H, tq, ts, st_);  // (reads the mapped pinned rows over the bus, once)
                lm4_.n = nv;
                lm4_.k = H;
                try {
                    lm4_.q = (const uint4*)dalloc(w4_qbytes(nv, H));
                    lm4_.s = (const bf16*)dalloc(w4_sbytes(nv, H));
                } catch (const std::bad_alloc&) {  // (the temporaries back first)
                    (void)cudaStreamSynchronize(st_);
                    cudaFree(tq);
                    cudaFree(ts);
                    throw;
                }
                repack_w4(tq, ts, nv, H, (uint4*)lm4_.q, (bf16*)lm4_.s, st_);
                CUDA_CHECK(cudaStreamSynchronize(st_));
                CUDA_CHECK(cudaFree(tq));
                CUDA_CHECK(cudaFree(ts));
                h4ws_ = h4_ws(dalloc(h4_ws_bytes(kH4MaxRows)), kH4MaxRows);
                if (p_.rank == 0)
                    fprintf(stderr, "[fastcore] verify head: INT4 screen (%.2f GB) + exact bf16 rescore of the top %d from %.2f GB "
                            "pinned host rows (SPEEDY_FC_HEAD4R=0: INT8 head)\n",
                            (w4_qbytes(nv, H) + w4_sbytes(nv, H)) / 1e9, h4r_, hb / 1e9);
            }
        }
        // the INT8 head (0.51 GB) only when something reads it: no two-stage head, SPEEDY_FC_HEAD_INT8=1, or
        // drafts from its leading rows (no balanced draft head: SPEEDY_FC_DRAFT_BAL=0 or no token_rank.bin)
        static const bool keep8 = env_int("SPEEDY_FC_HEAD_INT8", 0) != 0;
        static const bool bal0 = env_int("SPEEDY_FC_DRAFT_BAL", 1);
        if (keep8 || h4r_ <= 0 || !h4host_ || !bal0 || draft_ids_.empty()) lm_ = load_w8(nv, H, bl);
        else if (p_.rank == 0)
            fprintf(stderr, "[fastcore] verify head: no INT8 head (%.2f GB free for experts / KV): every head row takes the two-stage "
                    "head (SPEEDY_FC_HEAD_INT8=1 keeps it)\n", (double)nv * H / 1e9);
        if (ndraft_ == 0) ndraft_ = nv;
        // balanced draft head (SPEEDY_FC_DRAFT_BAL, default on): the draft vocabulary's frequent tokens sit mostly in the
        // first vocabulary slice (GPU0 had 52.9K of 65.5K rows, the others ~6K): every card instead holds every
        // ngpu-th draft token by rank, its own copy of those rows (all cards then read the same bytes)
        static const bool bal = env_int("SPEEDY_FC_DRAFT_BAL", 1);
        if (bal && !draft_ids_.empty()) {
            std::vector<int> mine;
            for (size_t i = p_.rank; i < draft_ids_.size(); i += p_.ngpu) mine.push_back(draft_ids_[i]);
            const int nd = ((int)mine.size() + 15) / 16 * 16;
            dlm_real_ = (int)mine.size();  // (rows before the padding)
            while ((int)mine.size() < nd) mine.push_back(mine.back());  // padding rows repeat a token (ties: same id)
            std::vector<BfBlock> db;
            for (int i = 0; i < nd; i++) db.push_back({lm + (size_t)mine[i] * H, H, 1, H, i, 0});
            dlm_ = load_w8(nd, H, db);
            dmap_ = (int*)dalloc((size_t)nd * 4);
            CUDA_CHECK(cudaMemcpy(dmap_, mine.data(), (size_t)nd * 4, cudaMemcpyHostToDevice));
        }
    }
    // SPEEDY_FC_DFLASH=1: the DFlash2 block drafter, loaded before the expert budget (start-up fit).
    // lookup: SPEEDY_FC_DFLASH_MODEL, else <model dir>/dflash2/model.safetensors (Docker mounts only the model
    // dir), else the sibling <models>/Qwen4-35B-A3B-DFlash2/model.safetensors, else none (MTP drafts)
    // (one small card: off, SPEEDY_FC_DFLASH=1 keeps it. Its 6-row verify blocks touch more experts than MTP's
    // 3 rows and every miss crosses PCIe: MTP only, c=1 code / narrative A-KF 12 GB 157.3 / 121.9 -> 153.2 / 136.0 tok/s,
    // 8 GB 92.5 / 70.3 -> 93.2 / 78.5, B 8 GB 95.4 / 81.0 -> 102.3 / 83.8)
    // (two small cards: MTP below 9.0 GiB free (2 x 8 GB), DFlash2 from it (2 x 12 GB; fc_stages::small_dfl); one small card: the same rule with a 16 GiB free line, MTP on 8 / 12 / 16 GB: dfl_default)
    const int dfl_def = dfl_default();  // user decision 2026-12-05: DFlash2 is the Qwen4 drafter (MTP: SPEEDY_FC_DFLASH=0 / fallback)
    // (not in a D3 context-parallel worker (views of a TP rank's groups): it only prefills; its block-input
    // rows go to the TP ranks' drafters, cp_tap_set)
    if (env_int("SPEEDY_FC_DFLASH", dfl_def) && p_.last() && mst && !views() && !dfl_skip_) {
        std::string f = env_str("SPEEDY_FC_DFLASH_MODEL") ? env_str("SPEEDY_FC_DFLASH_MODEL") : "";
        std::string md;  // <model dir>
        const bool env_set = !f.empty();
        if (!env_set) {
            size_t off = 0;
            md = st.file_of(st.get("lm_head.weight").data, &off);  // <model dir>/<file>
            const size_t s1 = md.rfind('/');
            md = s1 == std::string::npos ? std::string(".") : md.substr(0, s1);
            const size_t s2 = md.rfind('/');
            const std::string par = s2 == std::string::npos ? std::string(".") : md.substr(0, s2);
            for (const std::string& c : {md + "/dflash2/model.safetensors", par + "/Qwen4-35B-A3B-DFlash2/model.safetensors"})
                if (fc_os::file_readable(c)) { f = c; break; }
        }
        if (FILE* t = f.empty() ? nullptr : fopen(f.c_str(), "rb")) {
            fclose(t);
            dfl_want_ = true;  // 
            if (p_.rank == 0) fprintf(stderr, "[fastcore] DFlash2 drafter: %s\n", f.c_str());
            // a truncated / foreign file: a log line, MTP (dfl_load catches its own errors)
            try {
                SafeTensors dst;
                dst.open(f);
                dst.read_now(p_.rank == 0 ? "DFlash2 drafter" : nullptr);
                dfl_load(dst);
            } catch (const std::exception& e) {
                fprintf(stderr, "[fastcore] WARNING: GPU%d: DFlash2 drafter %s not usable (%s): MTP drafts only\n", dev_, f.c_str(), e.what());
            }
        } else if (p_.rank == 0) {
            if (env_set)
                fprintf(stderr, "[fastcore] WARNING: DFlash2 drafter %s (SPEEDY_FC_DFLASH_MODEL) not found: MTP drafts only "
                        "(slower single-conversation decode)\n", f.c_str());
            else
                fprintf(stderr, "[fastcore] WARNING: DFlash2 drafter not found (%s/dflash2/model.safetensors, sibling "
                        "Qwen4-35B-A3B-DFlash2): MTP drafts only (slower single-conversation decode); download "
                        "RadixArk/Qwen4-35B-A3B-Dflash2 into %s/dflash2 or set SPEEDY_FC_DFLASH_MODEL\n",
                        md.c_str(), md.c_str());
        }
    }
    // every load-time copy and conversion done before the scratch goes and inference starts (plain cudaMemcpy from
    // pageable memory may return before its DMA lands; the work streams are non-blocking)
    CUDA_CHECK(cudaDeviceSynchronize());
    g_s1.release();
    g_s2.release();
    g_s3.release();
    g_hs.release();
}

// one layer's local expert groups; isc[e * NGRP + g]: host-backed (cold) group
// the mapped expert tensors of a layer: read ahead (async) or faulted in (sync, sequential reads at the disk rate;
// the per-group row gather alone reads the file in strided 4 KB pieces, ~1.4 GB/s when it is not cached)
static bool gguf_layer(const SafeTensors& st, const std::string& pre) { return st.has(pre + "mlp.experts.gguf_gate"); }
static void prefetch_experts(const SafeTensors& st, const std::string& pre, bool sync) {
    for (const char* n : {"mlp.experts.gate_up_proj.weight_packed", "mlp.experts.gate_up_proj.weight_scale",
                          "mlp.experts.down_proj.weight_packed", "mlp.experts.down_proj.weight_scale",
                          "mlp.experts.gate_up_proj.weight_hi", "mlp.experts.down_proj.weight_hi",  // (INT6 high bits)
                          "mlp.experts.gguf_gate", "mlp.experts.gguf_up", "mlp.experts.gguf_down"}) {
        if (!st.has(pre + n)) continue;
        const TensorInfo& t = st.get(pre + n);
        const uintptr_t a = (uintptr_t)t.data & ~(uintptr_t)4095, e = (uintptr_t)t.data + t.nbytes;
        fc_os::map_ahead((void*)a, e - a, sync ? fc_os::Ahead::Now : fc_os::Ahead::Soon);
    }
}

// Shared expert views (mode A stage on the card of TP rank vown_, core.hpp set_views): the stage's layer li (-1: the MTP
// block) uses the TP rank's resident groups in place (its groups array, ndev and gmap indices), and every other group
// as a cold group of the stage: the TP ranks' cold groups from their pinned host copies (in each rank's cold order:
// contiguous sources, few large ring copies), then the other ranks' resident groups (in their order) from peer VRAM when
// this card has peer access to theirs, else from one pinned host copy per (rank, layer) shared by every stage.
static void set_grp_bytes_dev();
void CardCore::view_groups(Layer& L, int li, const SafeTensors& st, const std::string& pre) {
    const int LI = li < 0 ? LAYERS : li, nt = (int)vtp_.size(), own = vown_;
    CHECK(own >= 0 && own < nt && vtp_[own]->device() == dev_, "fastcore: shared expert views: TP rank %d is not on GPU%d", own, dev_);
    std::vector<std::vector<int>> gm(nt, std::vector<int>((NE + 1) * NGRP, -1));
    for (int r = 0; r < nt; r++) {
        const Layer* T = vtp_[r]->layer_ptr(LI);
        CHECK(T->gmap, "fastcore: shared expert views: TP rank %d has no expert map of layer %d", r, LI);
        CUDA_CHECK(cudaMemcpy(gm[r].data(), T->gmap, gm[r].size() * 4, cudaMemcpyDeviceToHost));
    }
    const Layer& O = *vtp_[own]->layer_ptr(LI);
    L.groups = O.groups;
    L.ndev = O.ndev;
    L.wf = O.wf;  // (the INT8 shared-expert records: below)
    L.shr = O.shr;
    set_grp_bytes_dev();  // 
    // INT8 shared expert: every shared group is local by its record (below), with no slot and no cold
    // entry: the other ranks' shared groups are not staged, cached or touched
    auto shrec = [&](int k) { return O.shr && k >= NE * NGRP; };
    std::vector<int> g((NE + 1) * NGRP, -1);
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        if (shrec(k)) g[k] = 0;
        else if (gm[own][k] >= 0 && gm[own][k] < O.ndev) g[k] = gm[own][k];
    L.csrc.clear();
    L.csrc_h.clear();
    L.cdev.clear();
    L.cexp.clear();
    L.hgroups = L.hgroups_h = nullptr;
    // peer access to the TP ranks' cards (kernels read peer groups zero-copy, the ring copies them peer-to-peer)
    static const bool peer_ok = env_int("SPEEDY_FC_PP_VIEW_PEER", 1) != 0;
    static std::mutex hmu;
    static std::map<const char*, char*> hcopy;  // a TP rank's resident groups of a layer -> their shared host copy
    std::vector<int> order = {own};
    for (int r = 0; r < nt; r++) if (r != own) order.push_back(r);
    int nc = 0;
    for (int r : order) {
        const Layer& T = *vtp_[r]->layer_ptr(LI);
        std::vector<std::pair<int, int>> cold, res;  // (rank's local index, group)
        for (int k = 0; k < (NE + 1) * NGRP; k++) {
            const int x = gm[r][k];
            if (x < 0 || shrec(k)) continue;
            if (x >= T.ndev) cold.push_back({x, k});
            else if (r != own) res.push_back({x, k});
        }
        std::sort(cold.begin(), cold.end());
        std::sort(res.begin(), res.end());
        for (auto& [x, k] : cold) {
            const int j = x - T.ndev;
            g[k] = O.ndev + nc++;
            L.csrc.push_back(T.csrc.empty() ? T.hgroups + (size_t)j * GRP_BYTES : T.csrc[j]);
            L.csrc_h.push_back(T.csrc_h.empty() ? T.hgroups_h + (size_t)j * GRP_BYTES : T.csrc_h[j]);
            L.cdev.push_back(0);
            L.cexp.push_back(k / NGRP);
        }
        if (res.empty()) continue;
        const int rd = vtp_[r]->device();
        int can = 0;
        bool peer = peer_ok && cudaDeviceCanAccessPeer(&can, dev_, rd) == cudaSuccess && can;
        if (peer) {
            const cudaError_t e = cudaDeviceEnablePeerAccess(rd, 0);
            peer = e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
            (void)cudaGetLastError();
        }
        const char* hbase = nullptr;
        if (!peer) {
            std::lock_guard<std::mutex> lk(hmu);
            char*& h = hcopy[T.groups];
            if (!h) {
                const size_t b = (size_t)T.ndev * GRP_BYTES;
                // (no peer access: these copies are new pinned host memory, ~2/3 of the TP experts on 3 cards; never past
                // the host's margin: the archive and the page cache need the rest)
                if (fc_hostmem::headroom(true) < b + ((size_t)4 << 30)) {  // (a clear stop, no abort)
                    fprintf(stderr, "fastcore: mode A shared expert views without peer access need a pinned host copy of the other "
                            "cards' resident experts (%.1f GB more for GPU%d's layer %d), MemAvailable %.1f GB, margin %.1f GB: not "
                            "enough host memory. Use SPEEDY_FC_PAR=tp, or enable P2P\n", b / 1e9, rd, LI, fc_hostmem::available() / 1e9,
                            fc_hostmem::margin() / 1e9);
                    fflush(stderr);
                    fc_log::drain();
                    fc_os::leave(3);
                }
                h = pin_host(nullptr, b, 4, false, {gpu_numa_node(rd)});
                // [win] [d3-nop2p-fix] a device-to-host copy of another card's memory runs on that card: without peer
                // access the copy from the C worker's card fails with invalid argument (WDDM, and Linux without P2P)
                {
                    int cur = 0;
                    CUDA_CHECK(cudaGetDevice(&cur));
                    CUDA_CHECK(cudaSetDevice(rd));
                    CUDA_CHECK(cudaMemcpy(h, T.groups, b, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaSetDevice(cur));
                }
                host_bytes_ += b;
            }
            hbase = h;
        }
        // the kernels read a host copy through its device address: the host address only where the driver maps
        // registered memory there (Linux); under WDDM / WSL2 they differ (cudaDevAttrCanUseHostPointerForRegisteredMem 0)
        const char* hdev = nullptr;
        if (!peer) {
            void* d = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&d, (void*)hbase, 0));
            hdev = (const char*)d;
        }
        for (auto& [x, k] : res) {
            g[k] = O.ndev + nc++;
            const char* a = peer ? T.groups + (size_t)x * GRP_BYTES : hbase + (size_t)x * GRP_BYTES;
            L.csrc.push_back(peer ? a : hdev + (size_t)x * GRP_BYTES);
            L.csrc_h.push_back(a);
            L.cdev.push_back(peer);
            L.cexp.push_back(k / NGRP);
        }
    }
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        CHECK(g[k] >= 0, "fastcore: shared expert views: group %d of layer %d is on no TP rank", k, LI);
    L.ncold = nc;
    L.gmap = (int*)dalloc(kGmapBytes);
    CUDA_CHECK(cudaMemset(L.gmap, 0, kGmapBytes));
    CUDA_CHECK(cudaMemcpy(L.gmap, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
    if (O.shr) {  // INT8 shared-expert records: the same-card TP rank's own, else a copy of this stage's
        const char* ptr[NGRP] = {};
        for (int gi = 0; gi < NGRP; gi++) {
            ptr[gi] = O.sh8[gi];
            if (!ptr[gi]) ptr[gi] = L.sh8[gi] = load_sh8(st, pre, gi);
        }
        CUDA_CHECK(cudaMemcpy(L.gmap + kSh8Off, ptr, sizeof ptr, cudaMemcpyHostToDevice));
    }
}

// INT4-order expert words (repack_w4: nibble j = fragment slot j / j + 4) -> the NF4 order of the WF 1 kernels
// (byte j = slot j | slot j + 4 << 4: one byte per fragment register; gemv_h16.cuh xh_dequant_nf4, prompt_kernels.cuh
// q_dequant_nf4)
__global__ void k_nf4_order(uint32_t* __restrict__ w, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t v = w[i];
        uint32_t o = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) o |= (((v >> (4 * j)) & 15u) | (((v >> (4 * j + 16)) & 15u) << 4)) << (8 * j);
        w[i] = o;
    }
}
// the 16 kf levels x 8 in code order (fp16 bits) from the decode kernels' own byte-plane constants
// (gemv_h16.cuh kKf*): the tag of a kf layer must equal them bit for bit
static void kf_levels16(uint16_t out[16]) {
    const uint32_t lo[2] = {kKfLo0, kKfLo1}, hi[2] = {kKfHi0, kKfHi1};
    for (int m = 0; m < 8; m++) {
        const uint16_t h = (uint16_t)(((lo[m / 4] >> (8 * (m % 4))) & 0xFFu) | (((hi[m / 4] >> (8 * (m % 4))) & 0xFFu) << 8));
        out[8 + m] = h;
        out[7 - m] = (uint16_t)(h | 0x8000u);
    }
}
// the group size on this worker's card (device code reads c_grp_bytes)
static void set_grp_bytes_dev() { CUDA_CHECK(cudaMemcpyToSymbol(c_grp_bytes, &g_grp_bytes, sizeof(size_t))); }
// the layer's routed-expert format from its tag tensor (tools/q35_nf4_build.py): 1 = NF4 (the stored levels
// must equal the kernels' table bit for bit), 0 = INT4 (no tag); and whether its shared expert comes as BF16 tensors
// (INT8 g128 at load). The WF 1 kernels read every non-INT8 group as NF4: an NF4 layer's shared expert is either BF16
// (INT8 records, A-NF4) or NF4 codes in A's INT4 container (, groups in slots like A's); INT4 layers
// need the INT4 shared expert. 5 = kf (tag mlp.experts.kf_levels, tools/q35_nf4_build.py --kf): the WF 5 kernels,
// BF16 shared expert required (no kf-lite build exists; review L2)
// 4 = INT6 (tag: the high-bit tensors `weight_hi`, tools/q35_int6_build.py; needs the INT6 group size,
// ckpt_format_init). One expert format per checkpoint for the group size: INT6 layers need an INT6 checkpoint (layer 0),
// NF4 / kf layers an INT4-size one (INT4 layers of an INT6 checkpoint load as INT6 codes)
static int nf4_layer_format(const SafeTensors& st, const std::string& pre, bool& sh8) {
    const std::string tag = pre + "mlp.experts.nf4_levels", tkf = pre + "mlp.experts.kf_levels", sp = pre + "mlp.shared_expert.";
    sh8 = !st.has(sp + "gate_up_proj.weight_packed") && st.has(sp + "gate_proj.weight");
    int wf = 0;
    const bool i6 = st.has(pre + "mlp.experts.gate_up_proj.weight_hi") || st.has(pre + "mlp.experts.down_proj.weight_hi");
    CHECK(!(st.has(tag) && st.has(tkf)), "fastcore: %smlp.experts: both nf4_levels and kf_levels tags", pre.c_str());
    CHECK(!(i6 && (st.has(tag) || st.has(tkf))), "fastcore: %s: both NF4 / kf levels and INT6 high bits", pre.c_str());
    if (i6) {
        CHECK(g_grp_bytes == GRP_BYTES6, "fastcore: %s: INT6 experts, but the checkpoint's layer 0 is not INT6 (one expert format "
              "per checkpoint)", pre.c_str());
        wf = 4;
        const std::string ep = pre + "mlp.experts.";
        for (int i = 0; i < 6; i++) {  // packed low nibbles, high bits, fp16 scales: gate_up [NE, 2 INTER, H / 8 | 16 | 128], down
            const bool gu = i < 3;
            const int kind = i % 3;    // 0 packed, 1 hi, 2 scale
            const std::string n = ep + (gu ? "gate_up_proj" : "down_proj") + (kind == 0 ? ".weight_packed" : kind == 1 ? ".weight_hi" : ".weight_scale");
            const long long r = gu ? 2 * INTER : H, c = (gu ? H : INTER) / (kind == 0 ? 8 : kind == 1 ? 16 : 128);
            const char* dt = kind == 2 ? "F16" : "I32";
            const TensorInfo& x = st.get(n);
            CHECK(x.dtype == dt && x.shape.size() == 3 && x.shape[0] == NE && x.shape[1] == r && x.shape[2] == c,
                  "fastcore: %s: %s [%d x %lld x %lld] expected", n.c_str(), dt, NE, r, c);
        }
    } else if (gguf_layer(st, pre) && g_grp_bytes == GRP_BYTES6) {  // (a GGUF's blocks, stored with 6 bits)
        wf = 4;
    } else if (st.has(tag) || st.has(tkf)) {
        CHECK(g_grp_bytes == GRP_BYTES4, "fastcore: %s: %s experts in an INT6 checkpoint (one expert format per checkpoint)",
              pre.c_str(), st.has(tag) ? "NF4" : "kf");
        static const uint16_t want[16] = {0xc800, 0xc592, 0xc433, 0xc252, 0xc08d, 0xbdea, 0xb9d4, 0x0000,
                                          0x3918, 0x3d26, 0x3fe0, 0x4168, 0x430d, 0x4480, 0x45c9, 0x4800};
        if (st.has(tag)) {
            const TensorInfo& t = st.get(tag);
            CHECK(t.dtype == "F16" && t.nbytes == 32 && memcmp(t.data, want, 32) == 0,
                  "fastcore: %s: NF4 level table differs from this build's (F16 [16] = 8 x the NF4 levels expected)", tag.c_str());
            wf = 1;
        } else {
            uint16_t wkf[16];
            kf_levels16(wkf);
            const TensorInfo& t = st.get(tkf);
            CHECK(t.dtype == "F16" && t.nbytes == 32 && memcmp(t.data, wkf, 32) == 0,
                  "fastcore: %s: kf level table differs from this build's (F16 [16] = 8 x the kf levels, ascending, expected)", tkf.c_str());
            wf = 5;
        }
        // the expert tensors' dtype and shape (a transposed or regrouped tensor of the same bytes would load
        // as garbage): gate_up [NE, 2 INTER, H / 8 | H / 128], down [NE, H, INTER / 8 | INTER / 128]
        const std::string ep = pre + "mlp.experts.";
        for (int i = 0; i < 4 && !gguf_layer(st, pre); i++) {  // (a GGUF's blocks: checked by weights_gguf.cpp)
            const bool gu = i < 2, pk = (i & 1) == 0;
            const std::string n = ep + (gu ? "gate_up_proj" : "down_proj") + (pk ? ".weight_packed" : ".weight_scale");
            const long long r = gu ? 2 * INTER : H, c = (gu ? H : INTER) / (pk ? 8 : 128);
            const TensorInfo& x = st.get(n);
            CHECK(x.dtype == (pk ? "I32" : "F16") && x.shape.size() == 3 && x.shape[0] == NE && x.shape[1] == r && x.shape[2] == c,
                  "fastcore: %s: %s [%d x %lld x %lld] expected", n.c_str(), pk ? "I32" : "F16", NE, r, c);
        }
    }
    CHECK(wf != 0 || !sh8, "fastcore: %s: a BF16 shared expert (INT8 at load) needs this layer's experts as NF4 / kf / INT6 "
          "(they are INT4; [q35-int6-rev L8] also in an INT6 checkpoint)", pre.c_str());
    // no converter makes kf-coded shared experts: a packed (INT4) shared expert next to kf experts would be
    // decoded through the kf table (silent quality loss), so a kf layer needs the BF16 shared expert
    CHECK(wf != 5 || sh8, "fastcore: %s: kf experts need the BF16 shared expert (%sgate_proj.weight; a packed shared expert would be "
          "read as kf codes)", pre.c_str(), sp.c_str());
    CHECK(sh8 || st.has(sp + "gate_up_proj.weight_packed"), "fastcore: %s: no shared expert (%sgate_up_proj.weight_packed or "
          "gate_proj.weight)", pre.c_str(), sp.c_str());
    if (sh8)
        for (const char* n : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            const TensorInfo& t = st.get(sp + n);
            const long long r = n[0] == 'd' ? H : INTER, c = n[0] == 'd' ? INTER : H;  // (shape, not only bytes)
            CHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == r && t.shape[1] == c, "fastcore: %s%s: BF16 [%lld x %lld] expected",
                  sp.c_str(), n, r, c);
        }
    return wf;
}
// one INT8 shared-expert record (core.hpp SH8_*) of group g from the layer's BF16 tensors: gate rows / up rows
// [128 g, 128 g + 128) GLU-interleaved per 16-row tile (8 gate, then the 8 matching up rows), down columns [128 g, +128);
// quantize_w8 (RTN g128, bf16 scale absmax / 127) into the W8 layout
char* CardCore::load_sh8(const SafeTensors& st, const std::string& pre, int g) {
    const std::string sp = pre + "mlp.shared_expert.";
    const bf16* gp = B(st, sp + "gate_proj.weight");
    const bf16* up = B(st, sp + "up_proj.weight");
    const bf16* dp = B(st, sp + "down_proj.weight");
    std::vector<bf16> hg((size_t)2 * GRP * H), hd((size_t)H * GRP);
    for (int t = 0; t < 2 * GRP / 16; t++)
        for (int i = 0; i < 8; i++) {
            memcpy(&hg[(size_t)(16 * t + i) * H], gp + (size_t)(g * GRP + 8 * t + i) * H, (size_t)H * 2);
            memcpy(&hg[(size_t)(16 * t + 8 + i) * H], up + (size_t)(g * GRP + 8 * t + i) * H, (size_t)H * 2);
        }
    for (int r = 0; r < H; r++) memcpy(&hd[(size_t)r * GRP], dp + (size_t)r * INTER + g * GRP, (size_t)GRP * 2);
    char* rec = (char*)dalloc(SH8_BYTES);
    bf16* d = (bf16*)g_s1.get(hg.size() * 2 + hd.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(d + hg.size(), hd.data(), hd.size() * 2, cudaMemcpyHostToDevice, st_));
    quantize_w8(d, 2 * GRP, H, (uint4*)rec, (bf16*)(rec + SH8_GQ), st_);
    quantize_w8(d + hg.size(), H, GRP, (uint4*)(rec + SH8_GQ + SH8_GS), (bf16*)(rec + SH8_GQ + SH8_GS + SH8_DQ), st_);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    return rec;
}
void CardCore::load_groups(const SafeTensors& st, Layer& L, const std::string& pre, const std::vector<char>& isc) {
    prefetch_experts(st, pre, true);
    bool sh8 = false;  // the shared expert as INT8 records (its group slots stay unused)
    L.wf = nf4_layer_format(st, pre, sh8);
    L.shr = sh8;
    set_grp_bytes_dev();
    // INT6 groups in this process: an INT4 layer (the MTP block) or INT4 shared expert is stored as INT6 codes
    // c = w + 32 (lossless codes; prefill products are the INT4 kernel's exactly, decode's fp16 MMA partial sums are 4x
    // smaller, so they match the INT4 kernel's except where those partials fall into the fp16 subnormal range)
    const bool i6 = g_grp_bytes == GRP_BYTES6;
    CHECK(!i6 || L.wf == 0 || L.wf == 4, "fastcore: %s: NF4 / kf experts in an INT6 checkpoint", pre.c_str());
    if (i6) L.wf = 4;
    // local expert groups: gate rows [128g, 128g + 128) + up rows [640 + 128g, ...) GLU-interleaved, down
    // columns [128g, 128g + 128); the shared expert (512) from its own tensors (same layout, 1 expert)
    // cold experts (routing statistics, --cold): their groups in pinned host memory, read over PCIe
    // an INT8 shared expert: its local groups get no slot (no INT4 bytes, not cold, not in the VMM chunks);
    // their gmap entry 0 only marks them local, the job builders take the record (core.hpp grp_job)
    // (src/cold_groups.h, unit-tested: the cold list leaves the INT8 shared-expert records out, also with nl = 0)
    fc_cold::Lists cl = fc_cold::build(NE, NGRP, sh8, [&](int k) { return p_.gcard[k] == p_.rank; }, [&](int k) { return isc[k] != 0; });
    std::vector<int>& gm = cl.gm;
    const int nl = cl.nl, nh = cl.nh;
    L.cexp = cl.cexp;
    L.ncold = nh;
    L.cgk = cl.cgk;  // 
    const bool dt = dt_ && &L != &mtp_;  // cold groups live in the group file (+ the RAM tier), not pinned here
    bool dt_write = dt && dt_wb_;  // the first start: this load writes them
    {  // the resident groups in VMM chunks (VRAM pressure while serving: vram_reclaim); hotness: the router prior
        const int li = &L == &mtp_ ? LAYERS : (int)(&L - L_.data());
        std::vector<double> hot;
        for (int k = 0; k < (NE + 1) * NGRP; k++)
            if (gm[k] >= 0 && gm[k] < nl && !(sh8 && k >= NE * NGRP)) {
                const int e = k / NGRP;
                hot.push_back(e == NE ? 1e30 : li < LAYERS && (int)ec_prior_.size() == LAYERS * NE ? ec_prior_[(size_t)li * NE + e] : 1.0);
            }
        L.groups = nl ? vmm_groups((size_t)nl * GRP_BYTES, hot) : nullptr;
        // nl = 0 (one small card, INT8 shared-expert records: no routed group of this layer resident) is no
        // allocation: cudaMalloc(0) gives a null pointer, which dalloc took for out of memory (A-KF on an 8 GB card: exit 3
        // at load with 2 GB free). No kernel reads L.groups without a resident group (gm < ndev = 0)
        if (!L.groups && nl) L.groups = (char*)dalloc((size_t)nl * GRP_BYTES);
    }
    L.ndev = nl;
    if (nh && !dt) {
        char* hp;
        hp = pin_host(nullptr, (size_t)nh * GRP_BYTES, 4, false, {gpu_numa_node(dev_)});  // the card's NUMA node
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&L.hgroups, hp, 0));
        L.hgroups_h = hp;
        host_bytes_ += (size_t)nh * GRP_BYTES;
    }
    L.gmap = (int*)dalloc(kGmapBytes);
    CUDA_CHECK(cudaMemset(L.gmap, 0, kGmapBytes));
    CUDA_CHECK(cudaMemcpy(L.gmap, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice));
    if (sh8) {  // this card's shared-expert groups as INT8 records; their pointers after the map
        // (load_sh8 stages in g_s1: sized here for the group staging below too, so it is allocated once per layer)
        const size_t SG8 = ((size_t)2 * GRP * (H / 8) * 4 + (size_t)2 * GRP * (H / 128) * 2 + (size_t)H * (GRP / 8) * 4 + (size_t)H * 2 +
                            (i6 ? (size_t)2 * GRP * (H / 16) * 4 + (size_t)H * (GRP / 16) * 4 : 0) + 255) / 256 * 256;
        g_s1.get(2 * 64 * SG8);
        const char* ptr[NGRP] = {};
        for (int g = 0; g < NGRP; g++)
            if (gm[NE * NGRP + g] >= 0) ptr[g] = L.sh8[g] = load_sh8(st, pre, g);
        CUDA_CHECK(cudaMemcpy(L.gmap + kSh8Off, ptr, sizeof ptr, cudaMemcpyHostToDevice));
    }
    const std::string ep = pre + "mlp.experts.", sp = pre + "mlp.shared_expert.";
    const bool gx = gguf_layer(st, pre);  // the experts as a GGUF's blocks: kf codes made on the card (weights_gguf.cuh)
    CHECK(!gx || (sh8 && (L.wf == 5 || L.wf == 4)), "fastcore: %s: GGUF experts load as kf or INT6 groups with a BF16 shared expert", pre.c_str());
    const GgufExperts gg = gx ? gguf_experts(st, ep) : GgufExperts{};
    const TensorInfo* q[2][4] = {{gx ? nullptr : &T(st, ep + "gate_up_proj.weight_packed"), gx ? nullptr : &T(st, ep + "gate_up_proj.weight_scale"),
                                  gx ? nullptr : &T(st, ep + "down_proj.weight_packed"), gx ? nullptr : &T(st, ep + "down_proj.weight_scale")},
                                 {sh8 ? nullptr : &T(st, sp + "gate_up_proj.weight_packed"), sh8 ? nullptr : &T(st, sp + "gate_up_proj.weight_scale"),
                                  sh8 ? nullptr : &T(st, sp + "down_proj.weight_packed"), sh8 ? nullptr : &T(st, sp + "down_proj.weight_scale")}};
    // staging of CH groups per batch, one record per group: gate_up rows [256][320] int32 + [256][20] f16, down
    // [2560][16] int32 + [2560][1] f16. Two pinned host + device buffers: the gather of batch j + 1 (SPEEDY_FC_LOAD_THREADS
    // threads, the small row copies out of the mapped file are the cost) overlaps the copy and repack of batch j
    const int CH = gx ? 32 : 64;  // (GGUF: the raw blocks lie beside the records, 0.7 - 0.9 MB a group)
    const size_t gqw = (size_t)2 * GRP * (H / 8), gsw = (size_t)2 * GRP * (H / 128);
    const size_t dqw = (size_t)H * (GRP / 8), dsw = (size_t)H;
    // + the high bits (2-bit fields, 16 per int32 in column order; gate_up rows already GLU-interleaved)
    const size_t ghw = i6 ? (size_t)2 * GRP * (H / 16) : 0, dhw = i6 ? (size_t)H * (GRP / 16) : 0;
    const size_t SG = (gqw * 4 + gsw * 2 + dqw * 4 + dsw * 2 + ghw * 4 + dhw * 4 + 255) / 256 * 256;
    // (2 x CH x SG device: 52 MB INT4, 77 MB INT6, freed at the end of each layer; in the deferred load it
    // sits in the still unallocated staging-ring room (pfs_resv_) or the load margin, >= 256 MB by default)
    const TensorInfo* qh[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};  // [routed / shared][gate_up / down] weight_hi
    if (i6)
        for (int sh = 0; sh < 2; sh++) {
            if (sh && sh8) continue;
            const std::string b = sh ? sp : ep;
            if (st.has(b + "gate_up_proj.weight_hi")) {
                qh[sh][0] = &T(st, b + "gate_up_proj.weight_hi");
                qh[sh][1] = &T(st, b + "down_proj.weight_hi");
                CHECK(!sh || (qh[1][0]->nbytes == (size_t)2 * INTER * (H / 16) * 4 && qh[1][1]->nbytes == (size_t)H * (INTER / 16) * 4),
                      "fastcore: %s: INT6 shared expert high bits: I32 [2 x %d x %d] / [%d x %d] expected", b.c_str(), INTER, H / 16, H, INTER / 16);
            }
        }
    static const int nth = env_set("SPEEDY_FC_LOAD_THREADS") ? std::max(1, env_int("SPEEDY_FC_LOAD_THREADS", 8)) : 8;
    std::vector<int> ks;
    for (int k = 0; k < (NE + 1) * NGRP; k++)
        if (gm[k] >= 0 && !(sh8 && k >= NE * NGRP) && !(dt && !dt_write && gm[k] >= nl))  // (a reused file: no
            ks.push_back(k);  // (INT8 shared expert: records above)                    // cold gather / repack)
    // (review M2) the first layer loaded with a reused group file: up to 3 of its cold groups (none: resident
    // ones) are re-derived first (gather + repack as below) and compared with the file; a stale file is rewritten by this load
    // (nothing was skipped before this layer)
    std::vector<int> probe;
    if (dt && !dt_write && dt_probe_due()) {
        const std::vector<int>& from = !L.cgk.empty() ? L.cgk : ks;
        if (!from.empty())
            for (size_t q : {(size_t)0, from.size() / 2, from.size() - 1})
                if (probe.empty() || probe.back() != from[q]) probe.push_back(from[q]);
    }
    if (ks.empty() && probe.empty()) { g_s1.release(); return; }
    const int dt_li = (int)(&L - L_.data());
    const size_t HG = gx ? gg.group_bytes() : SG;  // what the host sends per group
    char* hbuf = g_hs.get(2 * CH * HG);
    char* dbuf = (char*)g_s1.get(2 * CH * (SG + (gx ? HG : 0)));
    char* tmp = (char*)g_s2.get(gqw * 4 + gsw * 2);
    cudaEvent_t ev[2];
    for (auto& x : ev) CUDA_CHECK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    bool rec[2] = {false, false};
    auto gather = [&](int k, char* o) {  // one group's rows into its staging record
        if (gx) { gg.gather(k / NGRP, k % NGRP, (uint8_t*)o); return; }
        int32_t* hgq = (int32_t*)o;
        uint16_t* hgs = (uint16_t*)(hgq + gqw);
        int32_t* hdq = (int32_t*)(hgs + gsw);
        uint16_t* hds = (uint16_t*)(hdq + dqw);
        const int e = k / NGRP, g = k % NGRP, sh = e == NE, ee = sh ? 0 : e;
        const char* gq = q[sh][0]->data + (size_t)ee * 2 * INTER * (H / 8) * 4;
        const char* gs = q[sh][1]->data + (size_t)ee * 2 * INTER * (H / 128) * 2;
        for (int half = 0; half < 2; half++)  // gate rows, then up rows
            for (int i = 0; i < GRP; i++) {
                const int row = half * INTER + g * GRP + i;
                memcpy(&hgq[(size_t)(half * GRP + i) * (H / 8)], gq + (size_t)row * (H / 8) * 4, H / 2);
                memcpy(&hgs[(size_t)(half * GRP + i) * (H / 128)], gs + (size_t)row * (H / 128) * 2, H / 128 * 2);
            }
        const char* dq = q[sh][2]->data + (size_t)ee * H * (INTER / 8) * 4;
        const char* ds = q[sh][3]->data + (size_t)ee * H * (INTER / 128) * 2;
        for (int row = 0; row < H; row++) {
            memcpy(&hdq[(size_t)row * (GRP / 8)], dq + ((size_t)row * (INTER / 8) + g * (GRP / 8)) * 4, GRP / 2);
            hds[row] = *(const uint16_t*)(ds + ((size_t)row * (INTER / 128) + g) * 2);
        }
        if (!i6) return;
        // high bits: gate_up rows in the GLU-interleaved order of glu_interleave_rows (16-row tile t: gate rows
        // 8t.., then up rows 8t..), down columns [128 g, +128); an INT4 source (no weight_hi): codes w + 32 = u + 24, its
        // low nibbles rewritten in place
        uint32_t* hgh = (uint32_t*)(hds + dsw);
        uint32_t* hdh = hgh + ghw;
        if (qh[sh][0]) {
            const char* gh = qh[sh][0]->data + (size_t)ee * 2 * INTER * (H / 16) * 4;
            for (int dr = 0; dr < 2 * GRP; dr++) {
                const int t = dr / 16, j = dr % 16;
                const int row = (j < 8 ? 0 : INTER) + g * GRP + 8 * t + (j & 7);
                memcpy(&hgh[(size_t)dr * (H / 16)], gh + (size_t)row * (H / 16) * 4, H / 4);
            }
            const char* dh = qh[sh][1]->data + (size_t)ee * H * (INTER / 16) * 4;
            for (int row = 0; row < H; row++)
                memcpy(&hdh[(size_t)row * (GRP / 16)], dh + ((size_t)row * (INTER / 16) + g * (GRP / 16)) * 4, GRP / 4);
        } else {
            auto cvt = [](uint32_t* lo, uint32_t* hi, size_t nw) {  // nw low words (8 nibbles) -> nw / 2 high words
                for (size_t w = 0; w < nw; w++) {
                    uint32_t l = 0, h = 0;
                    for (int j = 0; j < 8; j++) {
                        const uint32_t c = ((lo[w] >> (4 * j)) & 15u) + 24u;
                        l |= (c & 15u) << (4 * j);
                        h |= (c >> 4) << (2 * (8 * (w & 1) + j));
                    }
                    lo[w] = l;
                    if (w & 1) hi[w / 2] |= h;
                    else hi[w / 2] = h;
                }
            };
            for (int dr = 0; dr < 2 * GRP; dr++) {  // (the low rows are in source order: GLU-interleave the high rows here)
                const int t = dr / 16, j = dr % 16;
                const int sr = (j < 8 ? 0 : GRP) + 8 * t + (j & 7);
                cvt((uint32_t*)&hgq[(size_t)sr * (H / 8)], &hgh[(size_t)dr * (H / 16)], H / 8);
            }
            for (int row = 0; row < H; row++) cvt((uint32_t*)&hdq[(size_t)row * (GRP / 8)], &hdh[(size_t)row * (GRP / 16)], GRP / 8);
        }
    };
    size_t bi = 0;
    // the groups kv in batches of CH; pdst (probe): cold groups go to pdst + b x GRP_BYTES, nothing is written
    auto batches = [&](const std::vector<int>& kv, char* pdst) {
    for (size_t j0 = 0; j0 < kv.size(); j0 += CH, bi ^= 1) {
        const int n = (int)std::min<size_t>(CH, kv.size() - j0);
        double ta = now_s();
        if (rec[bi]) CUDA_CHECK(cudaEventSynchronize(ev[bi]));  // the copy out of this host buffer is done
        g_tw += now_s() - ta, ta = now_s();
        char* hb = hbuf + bi * CH * HG;
        char* db = dbuf + bi * CH * SG;
        char* dr = gx ? dbuf + (2 * CH * SG + bi * CH * HG) : db;
        {
            std::vector<std::thread> th;
            const int t_n = std::min(nth, n);
            for (int t = 0; t < t_n; t++)
                th.emplace_back([&, t] {
                    for (int b = t; b < n; b += t_n) gather(kv[j0 + b], hb + (size_t)b * HG);
                });
            for (auto& x : th) x.join();
        }
        g_tg += now_s() - ta, ta = now_s();
        CUDA_CHECK(cudaMemcpyAsync(dr, hb, (size_t)n * HG, cudaMemcpyHostToDevice, st_));
        std::vector<std::pair<int, char*>> dt_kb;  // this batch's groups for the file
        std::vector<char> dt_cold;
        for (int b = 0; b < n; b++) {
            const int k = kv[j0 + b];
            char* dst = gm[k] < L.ndev ? L.groups + (size_t)gm[k] * GRP_BYTES
                        : pdst        ? pdst + (size_t)b * GRP_BYTES     // (the probe: a few cold groups of a reused file)
                        : dt_write    ? dt_wbd_ + (size_t)b * GRP_BYTES  // (the write bounce: CH <= 64 groups)
                                      : L.hgroups + (size_t)(gm[k] - L.ndev) * GRP_BYTES;
            if (dt_write && !pdst) { dt_kb.push_back({k, dst}); dt_cold.push_back(gm[k] >= L.ndev); }
            int32_t* dgq = (int32_t*)(db + (size_t)b * SG);
            uint16_t* dgs = (uint16_t*)(dgq + gqw);
            int32_t* ddq = (int32_t*)(dgs + gsw);
            uint16_t* dds = (uint16_t*)(ddq + dqw);
            if (gx) gg.make_record((const uint8_t*)dr + (size_t)b * HG, k % NGRP, (uint32_t*)dgq, dgs, (uint32_t*)ddq, dds, i6 ? (uint32_t*)(dds + dsw) : nullptr, st_);
            glu_interleave_rows(dgq, (const bf16*)dgs, 2 * GRP, H, (int32_t*)tmp, (bf16*)(tmp + gqw * 4), st_);
            repack_w4((const int32_t*)tmp, (const bf16*)(tmp + gqw * 4), 2 * GRP, H, (uint4*)dst, (bf16*)(dst + GG_Q), st_);
            repack_w4(ddq, (const bf16*)dds, H, GRP, (uint4*)(dst + GG_Q + GG_S), (bf16*)(dst + GG_Q + GG_S + GD_Q), st_);
            if (L.wf == 1) {  // the codes in the NF4 kernels' order
                k_nf4_order<<<64, 256, 0, st_>>>((uint32_t*)dst, GG_Q / 4);
                k_nf4_order<<<64, 256, 0, st_>>>((uint32_t*)(dst + GG_Q + GG_S), GD_Q / 4);
            } else if (L.wf == 5) {  // the kf word layout
                k_kf_order<<<64, 256, 0, st_>>>((uint32_t*)dst, GG_Q / 4);
                k_kf_order<<<64, 256, 0, st_>>>((uint32_t*)(dst + GG_Q + GG_S), GD_Q / 4);
            }
            if (i6) {  // the high-bit planes behind the INT4 group bytes
                const uint32_t* dgh = (const uint32_t*)(dds + dsw);
                k_i6_hi<<<(unsigned)((2 * GRP * H / 32 + 255) / 256), 256, 0, st_>>>(dgh, 2 * GRP, H, (uint2*)(dst + I6_GH_OFF));
                k_i6_hi<<<(unsigned)((H * GRP / 32 + 255) / 256), 256, 0, st_>>>(dgh + ghw, H, GRP, (uint2*)(dst + GRP_BYTES4 + GG_H));
            }
        }
        CUDA_CHECK(cudaEventRecord(ev[bi], st_));
        rec[bi] = true;
        if (dt_write && !pdst) dt_write_batch(dt_li, dt_kb, dt_cold);  // (syncs the stream: the bounce is reused by the next batch)
        g_tl += now_s() - ta;
    }
    };
    if (!probe.empty()) {
        char *ph = nullptr, *pd = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&ph, probe.size() * GRP_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&pd, ph, 0));
        batches(probe, pd);
        CUDA_CHECK(cudaStreamSynchronize(st_));
        std::vector<const char*> src;
        for (size_t b = 0; b < probe.size(); b++)
            src.push_back(gm[probe[b]] < L.ndev ? L.groups + (size_t)gm[probe[b]] * GRP_BYTES : pd + b * GRP_BYTES);
        const bool same = dt_probe(dt_li, probe, src);
        CUDA_CHECK(cudaFreeHost(ph));
        if (!same) {  // a new file from this layer on: every group of the layer through the write path
            dt_rewrite();
            dt_write = true;
            ks.clear();
            for (int k = 0; k < (NE + 1) * NGRP; k++)
                if (gm[k] >= 0 && !(sh8 && k >= NE * NGRP)) ks.push_back(k);
        }
    }
    batches(ks, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(st_));
    for (auto& x : ev) CUDA_CHECK(cudaEventDestroy(x));
    g_s1.release();
    g_s2.release();
}

// SPEEDY_FC_KV=ram (KV of the QSA layers in pinned host RAM, VRAM block cache) | vram (the pool in VRAM, as before);
// SPEEDY_FC_KV_STREAM=0/1 is the older spelling
bool kv_ram_mode() {
    if (const char* v = env_str("SPEEDY_FC_KV")) {
        if (!strcmp(v, "ram")) return true;
        if (!strcmp(v, "vram")) return false;
        fprintf(stderr, "[fastcore] SPEEDY_FC_KV=%s: expected ram or vram (default used)\n", v);
    }
    if (env_set("SPEEDY_FC_KV_STREAM")) return env_int("SPEEDY_FC_KV_STREAM", kKvRamDefault) != 0;
    return kKvRamDefault;
}
// SPEEDY_FC_KV_BITS=4 (8 or unset: 8 bits): keys and values in 4 bits. Prompt rows with a block list then attend one by one, the
// paired kernel reads 8 bits only (110K prompt 11.2 against 11.5 s). Read once, before any plan sizes the pool.
bool kv4_mode() {
    static const bool on = [] {
        const int b = env_int("SPEEDY_FC_KV_BITS", 8);
        if (b == 8) return false;
        if (b != 4) {
            fprintf(stderr, "[fastcore] SPEEDY_FC_KV_BITS=%d: expected 4 or 8; the KV cache stays FP8\n", b);
            return false;
        }
        fprintf(stderr, "[fastcore] SPEEDY_FC_KV_BITS=4: 4-bit K / V cache (Hadamard-rotated q / K / V, groups of 32 with fp16 scales; "
                "576 instead of 1,040 B per layer and token)\n");
        return true;
    }();
    static const bool set = (fc_stages::kv_layer_bytes() = on ? 576.0 : 1040.0, true);
    (void)set;
    return on;
}
// size of the RAM pool, all conversations together: SPEEDY_FC_KV_RAM_TOKENS (10000000, 10M, 1.5M, 500k; default
// kKvRamDefaultTokens). Host RAM per token: KV_LAYERS x 1,040 B (fp8 K / V + scales; 4-bit 576 B): Flash-Next 13 layers =
// 13,520 B, Qwen4 11 = 11,440 B for the whole machine (2 or 3 cards alike: each card holds its share of the positions).
constexpr long long kKvRamDefaultTokens = 1000000;
static long long g_kv_ram_plan = -1;
void set_kv_ram_plan(long long tokens) { g_kv_ram_plan = tokens; }
long long kv_ram_plan() { return g_kv_ram_plan; }
long long kv_ram_tokens() {
    // empty = unset (src/env.h); a value that does not parse (no number, junk after the k/M/G suffix): warning + default
    auto num = [](const char* v, double* x) {
        char* e = nullptr;
        *x = strtod(v, &e);
        if (!e || e == v) return false;
        if (*e == 'k' || *e == 'K') *x *= 1e3, ++e;
        else if (*e == 'm' || *e == 'M') *x *= 1e6, ++e;
        else if (*e == 'g' || *e == 'G') *x *= 1e9, ++e;
        return fc_env_detail::tail_ok(e);
    };
    const char* name = env_set("SPEEDY_FC_KV_RAM_TOKENS") ? "SPEEDY_FC_KV_RAM_TOKENS" : "SPEEDY_FC_KV_STREAM_CTX";
    const char* v = env_str(name);
    if (!v) return kKvRamDefaultTokens;
    double x = 0;
    if (!num(v, &x)) {
        fc_env_detail::warn(name, v, "a token count (10000000, 10M, 1.5M, 500k)");
        return kKvRamDefaultTokens;
    }
    return std::max(0LL, (long long)x);
}

