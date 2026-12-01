#pragma once
// InkDraftCtl: the DFlash 2 window (node count M of the one-slot chain) chosen from what this card measures, not from a constant tuned on another card.
//
// STRATA_INK_DRAFT_CTL = off (default: the static rule of draft_chain_tree_df2, unchanged) | det | meas
//   both modes: per-position acceptance calibration. The drafter's confidence of draft i (after conf_pow) is the predicted chance that draft i is kept
//     when every draft before it was kept; the controller keeps decayed sums of that prediction and of the outcome per position and scales the confidence
//     by their ratio, so a drafter that is over- or under-confident on this traffic gets windows that fit. Windows of 1 and 2 nodes compete at face value
//     (the T05 "--draft-plain 1.0" finding on sm_86: code +11.7 %).
//   det : the cost of a window is the static model 1 + R * (1 - (15/16)^M) (R = the draft cost, 4.2 unless set). Depends on token counts only, so the
//         steps of a run repeat exactly (use it for reproducible benchmarks and exactness gates).
//   meas: the cost of a window is the measured wall time of its verify (+ argmax) per width (EWMA 0.8 / 0.2, a width's first step is not counted:
//         it may capture the width's graph); widths not measured yet follow the prior shape scaled by the measured ones. The draft time is sunk when the
//         window is chosen. Pause rule: when the drafted rounds give fewer than 0.9x the tokens per second of a plain step over >= 6 rounds, the next
//         `hold` steps are plain steps with no draft at all (64 at first, doubling up to 2048 after each probe that loses; a probe that wins resets it).
//         Timing-based: the steps of a run vary from run to run (the output text does not, as long as the verify window is exact).
// Own code; the idea of sizing the window from measured per-width step times, per-position acceptance and a doubling pause follows Project Maya's
// SpecCtl and sumer's deterministic draft control (both MIT); no code was copied.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::ink {

struct InkDraftCtl {
    static constexpr int kW = 8;   // widest window of the chain (anchor + 7 drafts)
    int mode = 0;                  // 0 off, 1 det, 2 meas
    bool log = false;
    // per-position acceptance (index i = draft i, 1..7): decayed predicted / observed keeps given that the drafts before it were kept
    double pn[kW] = {}, pa[kW] = {};
    // measured costs (ms)
    double v[kW + 1] = {};         // verify + argmax per width
    int seen[kW + 1] = {};
    double d_ms = 0.0;             // the draft step
    int d_seen = 0;
    double plain_ms = 0.0;         // an undrafted plain step (pause)
    int plain_seen = 0;
    // pause state (meas)
    double rt = 0, rT = 0, rn = 0;   // decayed drafted rounds: tokens, ms, rounds
    int hold_left = 0, hold_len = 64;
    bool probing = false;
    long steps = 0, n_plain = 0, n_pauses = 0, emitted = 0, drafted = 0;
    long hist[kW + 1] = {};
    // the decision waiting for its outcome
    bool pend = false, pend_drafted = false;
    int pend_m = 0;
    double last_r = 4.2;
    double pend_conf[kW] = {};

    void init_from_env() {
        const char* e = std::getenv("STRATA_INK_DRAFT_CTL");
        mode = 0;
        if (e && *e) {
            if (!std::strcmp(e, "det")) mode = 1;
            else if (!std::strcmp(e, "meas") || !std::strcmp(e, "1")) mode = 2;
        }
        log = std::getenv("STRATA_INK_SPEC_LOG") != nullptr;
        for (int i = 0; i < kW; ++i) { pn[i] = 4.0; pa[i] = 3.0; }   // prior: the confidence is believed at 0.75 until steps say otherwise
        if (mode) std::fprintf(stderr, "[InkDraftCtl] DFlash 2 window controller: %s\n", mode == 1 ? "det (static cost, calibrated acceptance)" : "meas (measured cost, calibrated acceptance, pause rule)");
    }
    bool on() const noexcept { return mode != 0; }
    static double xof(int M) { return 1.0 - std::pow(15.0 / 16.0, (double)M); }
    double cal(int i) const { return std::min(1.5, std::max(0.25, pa[i] / std::max(1e-9, pn[i]))); }

    // the cost of a window of M nodes (ms in meas mode once a width is measured, else the static model's units)
    double cost(int M, double R) const {
        const double prior = 1.0 + R * xof(M);
        if (mode != 2) return prior;
        if (seen[M] >= 2) return v[M];
        double r = 0.0;
        int n = 0;
        for (int b = 1; b <= kW; ++b)
            if (seen[b] >= 2) { r += v[b] / (1.0 + R * xof(b)); ++n; }
        return n ? prior * r / n : prior;
    }

    // a plain step without a draft (pause): returns true and records the decision; the caller builds the 1-node tree
    bool take_hold() {
        if (mode != 2 || hold_left <= 0) return false;
        --hold_left;
        if (hold_left == 0) probing = true;
        pend = true; pend_drafted = false; pend_m = 1;
        return true;
    }

    // conf[0..6]: the drafter's confidences (after conf_pow); want: the widest allowed; R: the static draft cost. Returns M in 1..want.
    int choose(const float* conf, int want, double R) {
        want = std::max(1, std::min(kW, want));
        last_r = R;
        double e = 1.0, reach = 1.0, best_rate = -1.0;
        int best = 1;
        for (int M = 1; M <= want; ++M) {
            if (M >= 2) {
                const double q = std::min(0.98, std::max(0.0, (double)conf[M - 2]) * cal(M - 1));
                reach *= q;
                e += reach;
            }
            const double rate = e / cost(M, R);
            if (rate > best_rate) { best_rate = rate; best = M; }
        }
        ++steps;
        if (steps % 24 == 0) best = want;   // a full-width look now and then keeps the deep positions' acceptance and the wide widths' cost current
        pend = true; pend_drafted = true; pend_m = best;
        for (int i = 0; i < kW - 1; ++i) pend_conf[i] = conf[i];
        return best;
    }

    // the outcome of the pending decision: M nodes verified, the draft / verify (+ argmax) wall times, tokens emitted, the step's emit cap
    void observe(int M, double draft_ms, double ver_ms, int n_emit, int emit_cap) {
        if (!pend) return;
        pend = false;
        if (M != pend_m || M < 1 || M > kW || n_emit < 1) return;
        emitted += n_emit;
        ++hist[M];
        const bool timed = ver_ms > 0.0 && ver_ms < 2000.0;
        if (!pend_drafted) {
            ++n_plain;
            if (timed) {
                if (plain_seen++ == 0) return;
                plain_ms = plain_seen == 2 ? ver_ms : 0.8 * plain_ms + 0.2 * ver_ms;
            }
            return;
        }
        drafted += M - 1;
        // acceptance per position (not when the walk was cut by the emit cap)
        const int acc = n_emit - 1;
        if (!(n_emit >= emit_cap && n_emit < M)) {
            for (int i = 1; i <= M - 1 && i <= acc + 1; ++i) {
                pn[i] = 0.95 * pn[i] + std::max(0.0, std::min(1.0, pend_conf[i - 1]));
                pa[i] = 0.95 * pa[i] + (i <= acc ? 1.0 : 0.0);
            }
        }
        if (log && steps % 200 == 0) print();
        if (mode != 2 || !timed || draft_ms <= 0.0 || draft_ms > 2000.0) return;
        d_ms = d_seen++ == 0 ? draft_ms : 0.8 * d_ms + 0.2 * draft_ms;
        if (seen[M]++ >= 1) v[M] = seen[M] == 2 ? ver_ms : 0.8 * v[M] + 0.2 * ver_ms;
        // pause rule: a plain step's time from the pauses
        // (else from 1-node windows, the same verify without drafts, or the prior shape scaled by the measured widths)
        const double p = plain_seen >= 2 ? plain_ms : (seen[M] >= 2 ? cost(1, last_r) : 0.0);
        const double t = draft_ms + ver_ms;
        if (probing) {
            probing = false;
            if (p > 0.0 && (double)n_emit / t <= 0.9 / p) { hold_left = hold_len; hold_len = std::min(2048, hold_len * 2); ++n_pauses; return; }
            hold_len = 64;
            rt = rT = rn = 0.0;
        }
        rt = 0.9 * rt + n_emit; rT = 0.9 * rT + t; rn = 0.9 * rn + 1.0;   // 6 rounds: rn = (1 - 0.9^6) / 0.1 = 4.69
        if (p > 0.0 && rn >= 4.6 && rt / rT < 0.9 / p) {
            hold_left = hold_len; hold_len = std::min(2048, hold_len * 2); ++n_pauses;
            rt = rT = rn = 0.0;
        }
    }

    void print() const {
        std::fprintf(stderr, "[InkDraftCtl] steps %ld plain %ld pauses %ld | tok/step %.2f | draft %.2f ms plain %.2f ms | v[ms] 1:%.2f 2:%.2f 3:%.2f 4:%.2f 5:%.2f 6:%.2f 7:%.2f 8:%.2f | cal %.2f %.2f %.2f %.2f %.2f %.2f %.2f | M hist %ld %ld %ld %ld %ld %ld %ld %ld\n",
                     steps, n_plain, n_pauses, (steps + n_plain) ? (double)emitted / (double)(steps + n_plain) : 0.0, d_ms, plain_ms,
                     v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], cal(1), cal(2), cal(3), cal(4), cal(5), cal(6), cal(7),
                     hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7], hist[8]);
    }
};

}  // namespace strata::ink
