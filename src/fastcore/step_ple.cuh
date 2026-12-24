// src/fastcore/step_ple.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// The n-gram layer: keys and values from the rows' n-gram embeddings (pler_), gated by the residual streams, then a
// convolution over the last positions into the streams
void CardCore::ple(Layer& L, int m) {
    flush_y(m);
    float *const key = gates_, *const val = proj_, *const gated = proj2_, *const norms = yd_;
    if (L.ple_key8.q) {
        const auto project = [&](const W8& w, float* to, int width) {
            if (pf_) rows8(w, pler_, H, to, width, m, st_);
            else gemv_w8(w, pler_, H, to, width, m, st_);
        };
        project(L.ple_key8, key, RW);
        project(L.ple_val8, val, H);
    } else if (pf_) {
        gemm_w4(L.ple_key, pler_, H, key, RW, m, st_);
        gemm_w4(L.ple_val, pler_, H, val, H, m, st_);
    } else {
        xh_pack(pler_, H, H, m, pleh_, H, st_);
        gemv_w4h(L.ple_key, pleh_, H, key, RW, m, st_);
        gemv_w4h(L.ple_val, pleh_, H, val, H, m, st_);
    }
    k_ple_gate<<<dim3(HC, m), 256, 0, st_>>>(key, val, R_, L.ple_nk, L.ple_nq, L.ple_nc, gated, norms);
    k_ple_conv<<<RW / 256, 256, 0, st_>>>(gated, norms, L.ple_conv, L.ple_hist, L.ple_pend, posd_ + 1, R_, m, pf_);
}
