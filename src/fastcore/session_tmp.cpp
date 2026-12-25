// The session: all that lies between the server's calls (session_tmp.h) and the cards. Conversations have slots on the
// cards; the others wait in host memory as rows and states (SPEEDY_FC_KV_ARCHIVE_GB) and come back without computing
// their prompt again. A new prompt goes on from the longest beginning it shares with any of them: a conversation's end,
// or a checkpoint (the system part's end, every SPEEDY_FC_CKPT tokens, the last messages, the prompt's end).
// The end of each system part is also pinned in a budget of its own (SPEEDY_FC_PREFIX_GB), so even with a full archive
// no new conversation computes a known system part again.
#include "speedy/fastcore/weights_gguf.h"
#include "speedy/fastcore/env.h"
#include "speedy/fastcore/log.h"
#include "speedy/fastcore/os.hpp"
#include "speedy/fastcore/draft_counts.hpp"
#include "speedy/fastcore/drv_gate.h"
#include "speedy/fastcore/disk_tier.h"
#include "speedy/fastcore/ngram_ahead.h"
#include "speedy/fastcore/pool_order.h"
#include "speedy/fastcore/link_check.h"
#include "speedy/fastcore/lk_budget.h"
#include "speedy/fastcore/slot_policy.h"
#include "speedy/fastcore/kernels/watchdog.cuh"
#include <optional>
#include <cerrno>
#include <csignal>
#include <limits.h>
#include <cuda_profiler_api.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <future>
#include <unordered_set>
#include <vector>

#include "speedy/fastcore/json.h"
#include "speedy/fastcore/side_files.h"
#include "speedy/fastcore/core.hpp"
#include "speedy/fastcore/context_plan.h"
#include "speedy/fastcore/pp_plan.h"
#include "speedy/fastcore/choices.hpp"
#include "speedy/fastcore/stages.h"
#include "speedy/fastcore/kernels/comm_cache.h"
#include "speedy/fastcore/card_probe.h"
#include "speedy/fastcore/guard_rule.h"
#include "speedy/fastcore/kv_evict.h"
#include "speedy/fastcore/host_slabs.h"
#include "speedy/fastcore/kv_disk.h"
#include "speedy/fastcore/host_mem.h"
#include "speedy/fastcore/host_budget.h"
[[noreturn]] void fc_wd_host_timeout(const char* what);  // kernels/watchdog.cu: report + exit 75
#include "speedy/fastcore/gpu_guard.h"
#include "speedy/fastcore/gpu_lock.h"
#include "speedy/fastcore/host_pressure.h"
#include "speedy/fastcore/gpu_diag.h"
#include "speedy/fastcore/session_tmp.h"      // (their declarations: one that differs from what the server calls does not compile)

using namespace speedy::fastcore;

namespace {
std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> v;
    std::string cur;
    for (char ch : s) {
        if (ch == c) { v.push_back(cur); cur.clear(); }
        else cur += ch;
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}

void ngram_row(const HostTables& ht, const std::vector<int>& h, int t, bf16* out) {
    // the token s places back counts only when no end token lies between; looking at the two places before t is enough.
    // (Searching back to the last end token cost 60 ms and not 14 per batch of 4K at 100K.)
    // Picture rows count as <|image_pad|>, as the model was trained
    long long sh[3];
    sh[0] = dev_tok(h[t]);
    sh[1] = (t >= 1 && h[t - 1] != EOS) ? dev_tok(h[t - 1]) : EOS;
    sh[2] = (t >= 2 && h[t - 1] != EOS && h[t - 2] != EOS) ? dev_tok(h[t - 2]) : EOS;
    auto mul = [](long long a, long long b) { return (long long)((unsigned long long)a * (unsigned long long)b); };
    const long long big = mul(sh[0], ht.mult[0]) ^ mul(sh[1], ht.mult[1]);
    const long long tri = big ^ mul(sh[2], ht.mult[2]);
    for (int k = 0; k < PLE_HEADS; k++) {
        long long r = (k < 8 ? big : tri) % ht.vsz[k];
        if (r < 0) r += ht.vsz[k];
        const long long row = r + ht.voff[k];
        ht.row(row, out + k * PLE_DIM);
    }
}

// rows t0 .. t0 + m - 1 of the n-gram input: read from the table in host memory by threads that stay alive, because the
// cards wait for this between prompt batches
static void ngram_rows(const HostTables& ht, const std::vector<int>& h, int t0, int m, bf16* out,
                       const std::atomic<bool>* cancel = nullptr) {
    flash_ng::rows_par(h, t0, m, (unsigned short*)out, H, [&ht](const std::vector<int>& hh, int t, unsigned short* o) { ngram_row(ht, hh, t, (bf16*)o); },
                       cancel);
}

#include "session_host_memory.hpp"
#include "session_types.hpp"

#include "session_engine.hpp"
#include "session_jobs.hpp"
#include "session_pool.hpp"
#include "session_archive.hpp"
#include "session_pressure.hpp"
#include "session_disk.hpp"
// The biggest prompt batch all cards can take. Their KV pools differ a little, so one may have room where another has
// none; batches are planned once for all, so the smallest limit counts. ctx_end: the absolute end of the coming batches
// if known, 0: the top of the pool, which no region passes.
static int pf_batch_all(const std::vector<CardCore*>& W, long long ctx_end = 0) {
    int b = INT_MAX;
    for (CardCore* w : W) b = std::min(b, w->pf_batch(ctx_end));
    return b;
}


// the engine's n-gram rows helper (next batch's rows during the current batch)
static void make_row_helper(FE* e) {
    if (e->ra) return;
    const HostTables* ht = &e->ht;
    e->ra.reset(new flash_ng::RowsAhead((size_t)H * 2, [ht](const std::vector<int>& w, int t, int mm, unsigned short* o,
                                                            const std::atomic<bool>* cancel) { ngram_rows(*ht, w, t, mm, (bf16*)o, cancel); }));
}
}  // namespace

extern "C" {

#include "session_prompt_workers.hpp"
#include "session_pipeline.hpp"
#include "session_load.hpp"

int fc_max_context(void* p) { return ((FE*)p)->ctx; }
int fc_vocab(void*) { return VOCAB; }

void fc_set_sampling(void* p, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    FE* e = (FE*)p;
    e->drain();
    // for the bound slot (the server calls this right after fc_start_begin); every slot keeps its own values for batched
    // steps
    e->each([&](CardCore* w) { w->set_sampling(temperature, top_p, top_k, min_p, seed); }, "fc_set_sampling");
    if (e->cs >= 0) e->S().pen = false;
}

// presence / frequency penalty of the bound slot, after fc_set_sampling, which turns it off: the counts start with the
// seed tokens, one each, and follow the reply
void fc_set_penalty(void* p, float presence, float frequency, const int* seed, int n) {
    FE* e = (FE*)p;
    e->drain();
    e->each([&](CardCore* w) { w->set_penalty(presence, frequency, seed, n); }, "fc_set_penalty");
    if (e->cs >= 0) e->S().pen = presence != 0.f || frequency != 0.f;
}

// the next start's conversation: 0 = a one-shot request, nothing of it is kept but a checkpoint at its hint
void fc_set_keep(void* p, int keep) { ((FE*)p)->start_keep = keep != 0; }

// a bias per token ([vocab] or null; -inf: never) and penalties over the last last_n tokens from
// position `from` on; for this slot's reply only; after fc_start_begin, before the prompt ends. 0: this engine's head cannot
int fc_set_rules(void* p, int slot, int last_n, float repeat, float freq, float present, const float* bias, int from) {
    FE* e = (FE*)p;
    e->drain();
    const FE::Pf* pf = nullptr;
    for (auto& x : e->pfs) if (x.slot == slot) pf = &x;
    if (!pf || e->pipeline_engine) return 0;
    speedy::fastcore::LogitRule r;
    const int pos = pf->n - 1;
    r.last_n = speedy::fastcore::rule_penalises(last_n, repeat, freq, present) ? last_n : 0;
    r.repeat = repeat, r.freq = freq, r.present = present;
    r.from = std::clamp(from, 0, pos);
    std::atomic<int> bad{0};
    e->each([&](CardCore* w) { if (!w->set_rules(slot, &r, bias, pf->ids.data() + pos, pos - r.from + 1, pos)) bad++; }, "fc_set_rules");
    if (bad) e->each([&](CardCore* w) { w->set_rules(slot, nullptr, nullptr, nullptr, 0, 0); }, "fc_set_rules");
    return bad ? 0 : 1;
}

// lookup drafts off / on for the slot's reply (reset by the next start of the slot)
void fc_set_no_lookup(void* p, int slot, int off) {
    FE* e = (FE*)p;
    e->drain();
    if (slot < 0 || slot >= (int)e->sl.size()) return;
    e->sl[slot].nolk = off != 0;
    e->each([&](CardCore* w) { w->set_no_lookup(slot, off != 0); }, "fc_set_no_lookup");
}

#include "session_start.hpp"

#include "session_prompt.hpp"

#include "session_step.hpp"

#include "session_batch.hpp"

// counts of a slot since it was made: {steps, drafts of the draft layer, accepted, lookup drafts, accepted}; the server
// takes the difference over a request
void fc_draft_stats(void* p, int slot, long long* out) {
    FE* e = (FE*)p;
    const Slot& q = e->many_slots ? e->sl.at(slot) : e->S();
    for (int i = 0; i < 5; i++) out[i] = q.ds.sum[i];
}

// the same with the drafts by their place in the step
void fc_draft_counts(void* p, int slot, speedy::fastcore::DraftCounts* out) {
    FE* e = (FE*)p;
    *out = (e->many_slots ? e->sl.at(slot) : e->S()).ds;
    out->places = true;
}

// the expert cache since the last start, all cards: {steps, reads of rare experts, of them from host memory, copies,
// groups always there, rare groups, slots in use, slots, the same reads and misses for prompts, misses per step that 90
// % stay below}
void fc_expert_cache_stats(void* p, long long* out) {
    FE* e = (FE*)p;
    e->drain();
    long long v[11] = {};
    std::vector<int> per;
    for (int r = 0; r < e->ng; r++) {
        const CardCore::EcStats& s = e->W[r]->ec_stats();
        v[0] = std::max(v[0], s.dec_steps); v[1] += s.dec_touch; v[2] += s.dec_miss; v[3] += s.copies; v[4] += s.resident;
        v[5] += s.ncold; v[6] += s.live_slots; v[7] += s.slots; v[8] += s.pf_touch; v[9] += s.pf_miss;
        if (per.size() < s.step_miss.size()) per.resize(s.step_miss.size(), 0);
        for (size_t i = 0; i < s.step_miss.size(); i++) per[i] += s.step_miss[i];
    }
    std::sort(per.begin(), per.end());
    v[10] = per.empty() ? 0 : per[per.size() * 9 / 10];
    memcpy(out, v, sizeof v);
}

int fc_last_slot(void* p) { FE* e = (FE*)p; return e->many_slots ? e->last_prompt_slot : 0; }
#include "session_release.hpp"

// the reply may emit at most `tokens` more tokens: no step is launched ahead past it
void fc_set_limit(void* p, int slot, int tokens) {
    FE* e = (FE*)p;
    const int s = e->many_slots ? slot : e->cs;
    Slot& q = e->sl.at(s);
    // a step launched ahead is dropped when it could give more tokens than the new limit allows; with a higher limit, or
    // if it stays below, it is kept. SPEEDY_FC_STOP_AHEAD=0: dropped only for a slot with log-probabilities in the batch
    if (tokens >= 0 && tokens != q.remain && (stop_ahead() || q.logprobs_batched)) {
        int emit = -1;  // most tokens the launched step of the slot emits (-1: none launched)
        if (s == e->cs && e->inflight) emit = e->ahead_ks + 1;
        else if (e->bin) {
            const auto it = std::find(e->ahead_slots.begin(), e->ahead_slots.end(), s);
            if (it != e->ahead_slots.end()) emit = e->ahead_limits[it - e->ahead_slots.begin()] + 1;
        }
        if (emit > tokens) e->drain();
    }
    q.remain = tokens;
}
void fc_set_lookahead(void* p, int on) { ((FE*)p)->lookahead = on != 0; }
// a finished answer (token ids) into the global lookup corpus of every card (SPEEDY_FC_CORPUS; drafts across requests)
void fc_lookup_corpus(void* p, const int* ids, int n) {
    FE* e = (FE*)p;
    e->drain();
    e->each([&](CardCore* w) { w->corpus_add(ids, n); }, "corpus");
}
// steps and tokens since the start: MTP steps, their tokens, block drafter steps, their tokens
void fc_drafter_steps(void* p, long long* out) {
    FE* e = (FE*)p;
    for (int m = 0; m < 2; m++) { out[2 * m] = e->W[0]->dfl_steps(m); out[2 * m + 1] = e->W[0]->dfl_toks(m); }
}
void fc_set_no_ahead(void* p, int slot, int on) {
    FE* e = (FE*)p;
    e->hold_steps = on != 0;
    if (slot >= 0 && slot < (int)e->sl.size()) e->sl[slot].stop_risk = on != 0;  // (mode B: rounds per slot)
}
#include "session_masks.hpp"
void fc_reset(void* p) {
    FE* e = (FE*)p;
    e->drain();
    e->workers_drop();
    for (auto& x : e->pfs) e->pipeline_rest(x.slot, true);
    for (int s = 0; s < (int)e->sl.size(); s++) {
        e->job = [&](int r) { e->W[r]->reset_slot(s, true); };  // (a lent block keeps its groups)
        e->run("fc_reset");
        e->sl[s] = Slot{};
        for (CardCore* w : e->W) w->ss_release(s);  // (free again: e.g. after the decode calibration)
    }
    e->convs.clear();
    e->pins.clear();
    e->pinned_bytes = 0;
    e->update_top();
    e->rebind();
    e->pfs.clear();
    e->parked.clear();  // (their conversations are gone)
}

// ---- slots: SPEEDY_FC_MAX_SEQS resident sequences share the KV pool; the server sees one (no batched steps yet)
int fc_num_slots(void* p) { FE* e = (FE*)p; return e->many_slots ? (int)e->sl.size() : 1; }
// positions the KV pool holds for all slots together: on the cards max_context rounded up, in host memory as many of
// SPEEDY_FC_KV_RAM_TOKENS as could be page-locked
long long fc_pool_tokens(void* p) {
    FE* e = (FE*)p;
    // the pool that can hold conversations now: with SPEEDY_FC_KV_RAM_LAZY=1 what is locked and what the machine could
    // still lock, never below one whole context
    int v = e->W[0]->periods();
    for (int r = 0; r < e->ng; r++) v = std::min(v, e->W[r]->kv_ram_periods());
    return std::max<long long>(e->ctx, (long long)v * e->period);
}
int fc_can_admit(void* p, int n) {
    FE* e = (FE*)p;
    e->update_periods();
    if ((int)e->pfs.size() >= e->max_pf || n > e->ctx) return 0;
    int act = 0, used = 0;
    for (auto& q : e->sl)
        if (q.active) { act++; used += q.paused ? e->smallest_for(q) : q.cap; }
    if (!e->many_slots) return act == 0;
    // a slot that generates nothing, and room beside the running ones; idle ones can leave. The region is n + reserve
    // but at most the whole pool: otherwise a prompt almost as long as the pool would never fit and wait forever
    return act < (int)e->sl.size() && used + std::min(e->np, e->periods_of(n + e->reserve)) <= e->np;
}
// Makes room for a new sequence of n tokens: pauses running ones, the one admitted last first, never one whose prompt is
// in progress, and only if it then fits. Paused ones go on when room frees. 1: it fits now. `prio` is not used.
int fc_pause_for(void* p, int n, int /*prio*/) {
    FE* e = (FE*)p;
    e->update_periods();
    if (!e->many_slots || !e->budget || (int)e->pfs.size() >= e->max_pf || n > e->ctx) return 0;
    int act = 0, used = 0;
    std::vector<int> vs;
    for (int i = 0; i < (int)e->sl.size(); i++) {
        const Slot& q = e->sl[i];
        if (!q.active) continue;
        act++;
        if (q.paused) continue;
        used += q.cap;
        if (q.conv && q.cap && q.pending >= 0 && !e->prefilling(i)) vs.push_back(i);
    }
    if (act >= (int)e->sl.size()) return 0;  // every slot is taken: pausing frees no slot
    const int need = std::min(e->np, e->periods_of(n + e->reserve));  // as fc_can_admit / give_region
    if (used + need <= e->np) return 1;
    std::stable_sort(vs.begin(), vs.end(), [&](int a, int b) { return fc_pool::pauses_first(e->sl[a].admit, e->sl[b].admit); });
    size_t k = 0;
    int left = used;
    while (k < vs.size() && left + need > e->np) left -= e->sl[vs[k++]].cap;
    if (left + need > e->np) return 0;  // pausing all of them would not make it fit: pause none
    for (size_t i = 0; i < k; i++) {
        fprintf(stderr, "[fastcore] pool: pausing slot %d for a %d-token start\n", vs[i], n);
        if (!e->pause_one(vs[i])) return 0;
    }
    return 1;
}

// ---- cache tier: prompt-cache bookkeeping
void fc_set_prio(void* p, int slot, int prio) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(e->many_slots ? slot : e->cs);
    if (q.conv) q.conv->prio = prio;  // (for the log; no order reads it)
}

int fc_slot_fault(void* p, int slot, char* buf, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->fault_text.size() || e->fault_text[slot].empty()) return 0;
    if (buf && n > 0) snprintf(buf, n, "%s", e->fault_text[slot].c_str());
    e->fault_text[slot].clear();
    return 1;
}
// host memory pressure check (host_mem.h): the server calls it about once a second, also while idle
void fc_mem_guard(void* p) {  // (also the idle reclaim: the next request decodes with the whole expert cache)
    FE* e = (FE*)p;
    e->mem_guard();
    e->answer_shortage();
    if (!e->pipeline_engine) e->reclaim_idle();
    if (!e->pipeline_engine) e->pre_archive();
    if (e->dk) e->disk_collect();
}
int fc_archive_more(void* p, long long budget) {
    FE* e = (FE*)p;
    if (!e->pfs.empty()) return 1;
    if (e->dk && e->disk_each_reply)
        for (int s = 0; s < (int)e->sl.size(); s++)
            if (e->disk_save_direct(s)) return 0;
    if (!e->budget) return 1;
    e->mem_guard();
    // the machine is below its margin: no optional copies, they would fill what the guard is freeing. 2: not now, the
    // server asks again after a second
    e->answer_shortage();  // (the policy is stepped here too: the server archives while idle without calling fc_mem_guard)
    if (fc_hostmem::deficit() || fc_memp::holding()) return 2;  // (or host memory pressure: host_pressure.h stage >= 1)
    for (int s = 0; s < (int)e->sl.size(); s++) {
        Slot& q = e->sl[s];
        if (!q.conv || q.synced || q.active) continue;
        if (s == e->cs) e->drain();
        const int hn = q.hist.size();
        if (q.conv->kv_n < hn) {
            // positions per call from the KV bytes per position of the busiest card (a full period)
            size_t per = 0;
            for (int r = 0; r < e->ng; r++) {
                std::vector<CardCore::Piece> ps;
                e->W[r]->kv_pieces_at(0, 0, e->period, ps);
                per = std::max(per, FE::bytes_of(ps));
            }
            const long long np = std::max<long long>(1, budget / std::max<size_t>(per, 1));
            const int upto = (int)std::min<long long>(hn, ((long long)q.conv->kv_n / e->period + np) * e->period);
            if (!e->sync(s, upto, false, FE::ROOM_NONE)) continue;  // optional: it does not fit, it stays in VRAM
            if (upto < hn) return 0;
        }
        if (!e->sync(s, 1 << 30, true, FE::ROOM_NONE)) continue;
        // its copy is whole now: the file goes to the writer (off this thread; the slot keeps serving)
        if (e->dk && e->disk_each_reply && q.synced && !q.fault && q.conv) e->disk_queue(*q.conv, false, true);
        return 0;
    }
    return 1;
}
#include "session_files.hpp"

#include "session_exchange_timing.hpp"
}  // extern "C"
