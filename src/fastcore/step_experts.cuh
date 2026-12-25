// src/fastcore/step_experts.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// The mixture of experts of one layer: the router picks TOPK experts per row, the picks become a list of jobs (a 128-wide group
// of an expert and the rows that want it), gate and up run job by job, down adds the jobs up. x_ / xh_ -> part_.
#include "disk.cuh"

// f.operator()<WF>() for the layer's weight format: 0 INT4, 1 NF4, 4 INT6, 5 the GGUF layout (the last three with an INT8 shared expert)
template <class F>
static void with_expert_format(int wf, F f) {
    switch (wf) {
        case 1: f.template operator()<1>(); break;
        case 4: f.template operator()<4>(); break;
        case 5: f.template operator()<5>(); break;
        default: f.template operator()<0>(); break;
    }
}

void CardCore::moe(Layer& L, int m) {
    if (pf_) moe_batch(L, m);
    else moe_step(L, m);
}

// Most groups of one expert that live on this card
int CardCore::most_groups_of_an_expert() {
    if (!maxloc_) {
        for (int e = 0; e <= NE; e++) {
            int n = 0;
            for (int g = 0; g < NGRP; g++) {
                const size_t at = (size_t)e * NGRP + g;
                n += at < p_.gcard.size() && p_.gcard[at] == p_.rank;
            }
            maxloc_ = std::max(maxloc_, n);
        }
        if (!maxloc_) maxloc_ = NGRP;
    }
    return maxloc_;
}

// Rows of a prompt batch. Each expert's weights are read once for all rows that picked it.
// The down products are kept apart, one slot per row and pick, and added in a fixed order, so that a result does not change from
// run to run. When the batch has more slots than the buffer, the slots are taken in windows; the windows end where an expert ends.
void CardCore::moe_batch(Layer& L, int m) {
    const int picks = TOPK + 1;  // with the shared expert
    if (!moe_pre_) {
        rows8(L.router8, x_, H, rlog_, RROWS, m, st_);
        k_topk_rows<<<m, NE, 0, st_>>>(rlog_, 1, gsel_, gw_, gsh_, L.stats, m FC_RP_NONE);
    }
    if (dt_ && pfs_use_) dt_pfpred(L, m);  // the disk tier guesses the next layer's experts while rlog_ is free

    enum { ONE_WINDOW, WINDOWS, ATOMIC, EXACT } sums;
    const size_t slots = (size_t)m * picks, window = (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2c_ : 0);
    const size_t buffer = (size_t)moe_slot_rows_ + (bt_taken_ ? moe_slot_rows2_ : 0);
    const int windows = (size_t)m < window ? (int)(slots / (window - m)) + 2 : 0;  // each but the last has more than window - m slots
    if (detpart_) sums = EXACT;  // fixed-point sums need no order
    else if (moe_slots_ && slots <= window) sums = ONE_WINDOW;
    else if (moe_slots_ && windows > 0 && windows < kSlotCutMax) sums = WINDOWS;
    else sums = ATOMIC;
    const bool in_slots = sums == ONE_WINDOW || sums == WINDOWS;
    static std::once_flag said_atomic, said_windows;
    if (sums == ATOMIC)
        std::call_once(said_atomic, [&] {
            fprintf(stderr, "[fastcore] GPU%d: expert sums of %d rows without a fixed order (%zu slot rows): greedy output may differ from run to run\n",
                    dev_, m, window);
        });
    if (sums == WINDOWS && p_.rank == 0)
        std::call_once(said_windows, [&] {
            fprintf(stderr, "[fastcore] expert sums in windows: %d rows x %d picks over %zu slot rows, at most %d windows (the same from run to run, "
                            "but a row's sum depends on its batch)\n", m, picks, window, windows);
        });

    k_jobs_pf<<<1, NE, 0, st_>>>(m, L.gmap, L.groups, pfs_use_ && &L != &mtp_ ? stab(L) : ctab(L), L.ndev, gsel_, gw_, gsh_, pfjobs_, pftl_, pfwl_,
                                 njobs_, in_slots ? pfinv_ : nullptr);
    if (dt_) {
        dt_gate(L, pfjobs_, (int)sizeof(PfJob), true, m);  // experts that are only on disk arrive before they are needed
        dt_xstage(L, m);
    }
    if (sums == ATOMIC) CUDA_CHECK(cudaMemsetAsync(part_, 0, (size_t)m * H * 4, st_));
    const int jobs = std::min(maxjob_pf_, maxjob_ + maxlg_ * ((m * picks + PF_SHJ - 1) / PF_SHJ));  // at most
    k_jobtrap<<<1, 1, 0, st_>>>(njobs_, jobs);

    // gate and up on 8-bit inputs. They replace the 16-bit rows in place: nobody reads those again
    int8_t* const xq = reinterpret_cast<int8_t*>(xh_);
    float2* const scales = reinterpret_cast<float2*>(xq + H);
    if (!moe_pre_) k_xh_to_q<64><<<m, H / 16, 0, st_>>>(xh_, xq, scales);
    lend_use(pfact_, slots * NGRP * GRP * 2, "MoE activations (pfact_)");
    with_expert_format(L.wf, [&]<int WF>() { k_moe_gu_q<WF><<<jobs, 256, 0, st_>>>(pfjobs_, njobs_, pftl_, pfwl_, xq, scales, pfact_); });

    if (!in_slots) {
        with_expert_format(L.wf, [&]<int WF>() {
            k_moe_dn_pf<2, WF><<<dim3(H / 16 / 8, jobs), 128, 0, st_>>>(pfjobs_, njobs_, pftl_, pfact_, part_, detpart_);
        });
        if (sums == EXACT) k_fx_to_f<<<256, 256, 0, st_>>>(detpart_, part_, (size_t)m * H);
        return;
    }
    const int act_rows = m * picks * most_groups_of_an_expert();  // at most
    k_act_to_q<<<(act_rows * 8 + 255) / 256, 256, 0, st_>>>(pfact_, act_rows);
    if (sums == WINDOWS) k_slot_cuts<<<1, NE, 0, st_>>>(m, gsel_, (int)window, windows, slcut_);
    auto down = [&](const SlotBuf& to) {
        with_expert_format(L.wf, [&]<int WF>() { k_moe_dn_q2<WF><<<jobs, 256, 0, st_>>>(pfjobs_, njobs_, pfact_, to); });
    };
    const SlotBuf all{moe_slots_, moe_slot_rows_, moe_slots2_};
    if (sums == WINDOWS && slots <= buffer) {  // every slot has its place: one launch, only the sum goes window by window
        down(all);
        k_moe_sum_w<<<m, H / 8, 0, st_>>>(all, slcut_, windows, pfinv_, m * TOPK, L.gmap, part_);
        return;
    }
    for (int w = 0; w < (sums == WINDOWS ? windows : 1); w++) {
        const SlotBuf part = sums == WINDOWS ? SlotBuf{moe_slots_, moe_slot_rows_, moe_slots2_, 0, slcut_, w} : all;
        down(part);
        k_moe_sum<<<m, H / 8, 0, st_>>>(part, pfinv_, m * TOPK, L.gmap, part_);
    }
}

// Rows of a step. Up to 8 rows: one kernel routes and lists the jobs, every job computes all rows. More rows (several sequences):
// a job computes only the rows that picked its expert.
void CardCore::moe_step(Layer& L, int m) {
    const bool few = m <= 8;
    if (host_step_ && few && host_takes(L, m)) host_mark(-1);
    if (few) {
        k_route_f<<<dim3((RF_TILES + 3) / 4, RF_SPLIT), 512, 0, st_>>>(L.router8.q, L.router8.s, x_, m, rfpart_, rfcnt_, rlog_, gsel_, gw_, gsh_, L.stats,
                                                                     L.gmap, L.groups, ctab(L), L.ndev, jobs_, jw_, njobs_, coldcnt_ FC_RP_ARG(L));
    } else {
        // the router has few rows, so in larger steps each is cut in two along its inputs to keep more processors busy. That
        // changes the order of the sums: not for one sequence, nor when results must not depend on the number of rows
        int cuts = 1;
        if (!dn_fx_ && in_batch_ && bnseg_ >= 2 && m >= kSplitRouterFrom && m <= MAXM) {
            cuts = 2;
            gemv_w8_ks(L.router8, x_, H, rlog_, RROWS, m, st_, cuts, (size_t)MAXM * RROWS);
        } else {
            gemv_w8(L.router8, x_, H, rlog_, RROWS, m, st_);
        }
        k_topk_rows<<<m, NE, 0, st_>>>(rlog_, cuts, gsel_, gw_, gsh_, L.stats, MAXM FC_RP_ARG(L));
        k_jobs_p<<<16, NE, 0, st_>>>(m, L.gmap, L.groups, ctab(L), L.ndev, gsel_, gw_, gsh_, jobs_, jw_, njobs_, coldcnt_, jrow_);
    }
    if (dt_) {
        dt_hint(L, m);                                        // reads the next layer's likely experts from disk
        dt_gate(L, jobs_, (int)sizeof(MoeJob), false, m);     // waits for this layer's
    }
    const bool by_host = few && host_takes(L, m);
    if (by_host) host_post(L, m);  // takes its part out of the job list
    const int jobs = std::min(maxjob_, NGRP * (m * TOPK + 1));  // at most; blocks without a job return
    with_expert_format(L.wf, [&]<int WF>() {
        const dim3 gate_up(2 * GRP / 16, few ? jobs : std::min(jobs, 320));
        if (few) {
            k_moe_gu<WF><<<gate_up, 128, 0, st_>>>(jobs_, njobs_, jw_, xh_, acth_, m);
            if (dn_fx_) k_moe_dn<true, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
            else k_moe_dn<false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, acth_, part_, m);
        } else {
            k_moe_gu_g<WF><<<gate_up, 128, 0, st_>>>(jobs_, njobs_, jrow_, jw_, xh_, acth_);
            if (dn_fx_) k_moe_dn_g<true, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
            else k_moe_dn_g<false, WF><<<H / 16, 256, 0, st_>>>(jobs_, njobs_, jrow_, acth_, part_, m);
        }
    });
    if (by_host) host_join(L, m);
}

// the table of experts that sit whole on the cards, the same on every card (each card routes by itself): taken once after
// the load; the few groups the cache moves later do not count. The draft block routes without it.
void CardCore::route_prior_init(CardCore* const* W, int n) {
#if FC_ROUTE_PRIOR
    const float b = (float)env_double("SPEEDY_FC_ROUTE_PRIOR", 0.0);
    if (!(b > 0.f) || n < 1) return;
    std::vector<unsigned char> whole((size_t)LAYERS * NE, 1);
    for (int r = 0; r < n; r++)
        for (int li = 0; li < LAYERS; li++) {
            CHECK(W[r]->L_[li].here, "fastcore: the route prior needs every layer on every card");
            for (int e : W[r]->L_[li].cexp) if (e < NE) whole[(size_t)li * NE + e] = 0;
        }
    long long nw = 0;
    double p = 0, t = 0;
    const std::vector<float>& pr = W[0]->ec_prior_;
    for (size_t i = 0; i < whole.size(); i++) {
        nw += whole[i];
        if (pr.size() == whole.size()) { t += pr[i]; p += whole[i] ? pr[i] : 0; }
    }
    for (int r = 0; r < n; r++) {
        CUDA_CHECK(cudaSetDevice(W[r]->dev_));
        unsigned char* d = (unsigned char*)W[r]->dalloc(whole.size());
        CUDA_CHECK(cudaMemcpy(d, whole.data(), whole.size(), cudaMemcpyHostToDevice));
        for (int li = 0; li < LAYERS; li++) W[r]->L_[li].whole = d + (size_t)li * NE;
        W[r]->route_bonus_ = b;
    }
    fprintf(stderr, "[fastcore] route prior %.2f: %lld of %zu experts sit whole on the cards (%.1f %% of the ranking file's uses)\n",
            b, nw, whole.size(), t > 0 ? 100 * p / t : 0.0);
#else
    (void)W; (void)n;
    if (env_double("SPEEDY_FC_ROUTE_PRIOR", 0.0) > 0) fprintf(stderr, "[fastcore] SPEEDY_FC_ROUTE_PRIOR ignored: not for this model\n");
#endif
}
