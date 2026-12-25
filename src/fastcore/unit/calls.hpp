// The functions the server calls, over the unit's table kUnit (unit.hpp). Included once by a unit, behind the table.
#pragma once
#include <string>

#include "unit.hpp"

std::string unit_cards(const char* devices);     // cards.cpp: "" when the unit may start on them, else why not
bool unit_cards_refused();                       // the last answer was a refusal: another engine has the cards, so no other engine of ours should try them either

static_assert(kUnit.whole(), "the unit lacks a function that every one needs (unit.hpp, the first group)");

extern "C" {
void* fc_create(const char* model_dir, const char* devices, int max_t, const char* split) {
    const std::string busy = unit_cards(devices);
    if (!busy.empty()) { std::fprintf(stderr, "[fastcore] %s\n", busy.c_str()); return nullptr; }
    return kUnit.create(model_dir, devices, max_t, split);
}
void fc_destroy(void* e) { return kUnit.destroy(e); }
int fc_max_context(void* e) { return kUnit.max_context(e); }
int fc_vocab(void* e) { return kUnit.vocab(e); }
int fc_num_slots(void* e) { return kUnit.num_slots(e); }
long long fc_pool_tokens(void* e) { return kUnit.pool_tokens(e); }
void fc_reset(void* e) { return kUnit.reset(e); }
void fc_set_sampling(void* e, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) { return kUnit.set_sampling(e, temperature, top_p, top_k, min_p, seed); }
void fc_set_penalty(void* e, float presence, float frequency, const int* seed, int n) { return kUnit.set_penalty(e, presence, frequency, seed, n); }
int fc_set_rules(void* e, int slot, int last_n, float repeat, float freq, float present, const float* bias, int from) { return kUnit.set_rules(e, slot, last_n, repeat, freq, present, bias, from); }
void fc_set_no_lookup(void* e, int slot, int off) { return kUnit.set_no_lookup(e, slot, off); }
void fc_set_limit(void* e, int slot, int tokens) { return kUnit.set_limit(e, slot, tokens); }
void fc_set_prio(void* e, int slot, int prio) { return kUnit.set_prio(e, slot, prio); }
void fc_set_keep(void* e, int keep) { return kUnit.set_keep(e, keep); }
int fc_start3(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint) { return kUnit.start3(e, ids, n, k, affinity, hint); }
int fc_start_begin(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint, const void* img, int img_rows, const int* rope3, int delta) { return kUnit.start_begin(e, ids, n, k, affinity, hint, img, img_rows, rope3, delta); }
int fc_prefill_more_slot(void* e, int slot, int budget) { return kUnit.prefill_more_slot(e, slot, budget); }
int fc_start_finish_slot(void* e, int slot) { return kUnit.start_finish_slot(e, slot); }
int fc_last_slot(void* e) { return kUnit.last_slot(e); }
int fc_prefill_pos(void* e, int slot) { return kUnit.prefill_pos(e, slot); }
int fc_prefill_piped(void* e, int slot) { return kUnit.prefill_piped(e, slot); }
int fc_prefill_multi(void* e, const int* slots, int n, int budget, int* done) { return kUnit.prefill_multi(e, slots, n, budget, done); }
int fc_prefill_multi_caps(void* e, const int* slots, int nslots, int budget, int* done, const int* caps) { return kUnit.prefill_multi_caps(e, slots, nslots, budget, done, caps); }
int fc_prefill_pass_bound(void* e) { return kUnit.prefill_pass_bound(e); }
int fc_spec_step(void* e, int* out) { return kUnit.spec_step(e, out); }
void fc_step_batch(void* e, const int* slots, int n, int* out, int* cnt) { return kUnit.step_batch(e, slots, n, out, cnt); }
void fc_set_concurrent(void* e, int on) { return kUnit.set_concurrent(e, on); }
void fc_resume(void* e, int slot) { return kUnit.resume(e, slot); }
void fc_set_lookahead(void* e, int on) { return kUnit.set_lookahead(e, on); }
void fc_release(void* e, int slot) { return kUnit.release(e, slot); }
void fc_draft_stats(void* e, int slot, long long* out) { return kUnit.draft_stats(e, slot, out); }
int fc_can_admit(void* e, int n) { return kUnit.can_admit(e, n); }
int fc_pause_for(void* e, int n, int prio) { return kUnit.pause_for(e, n, prio); }
int fc_park(void* e, int slot) { return kUnit.park(e, slot); }
int fc_unpark(void* e, int h, int k, int* extra) { return kUnit.unpark(e, h, k, extra); }
void fc_park_drop(void* e, int h) { return kUnit.park_drop(e, h); }
int fc_archive_more(void* e, long long budget) { return kUnit.archive_more(e, budget); }
void fc_mem_guard(void* e) { return kUnit.mem_guard(e); }
void fc_persist(void* e) { return kUnit.persist(e); }
int fc_disk_flush(void* e, double seconds) { return kUnit.disk_flush(e, seconds); }
int fc_chats_on_disk_only(void* e) { return kUnit.chats_on_disk_only(e); }
int fc_session_save(void* e, const char* path, long long* bytes, char* why, int nwhy) { return kUnit.session_save(e, path, bytes, why, nwhy); }
int fc_session_restore(void* e, const char* path, long long* bytes, char* why, int nwhy) { return kUnit.session_restore(e, path, bytes, why, nwhy); }
void fc_vram_hold(void* e, long long bytes, long long* out) { return kUnit.vram_hold(e, bytes, out); }
void fc_watch_stops(void* e, int slot, int on) { return kUnit.watch_stops(e, slot, on); }
void fc_set_no_ahead(void* e, int slot, int on) { return kUnit.set_no_ahead(e, slot, on); }
int fc_drafts(void* e, int slot, int* out) { return kUnit.drafts(e, slot, out); }
int fc_trim(void* e, int slot, int pos) { return kUnit.trim(e, slot, pos); }
int fc_cut_after(void* e, int slot, int tok) { return kUnit.cut_after(e, slot, tok); }
unsigned* fc_mask_buffer(void* e, int slot) { return kUnit.mask_buffer(e, slot); }
int* fc_spec_io(void* e, int slot) { return kUnit.spec_io(e, slot); }
void fc_constrain(void* e, int slot, int on) { return kUnit.constrain(e, slot, on); }
int fc_force(void* e, int slot, const int* ids, int n) { return kUnit.force(e, slot, ids, n); }
void fc_ban_tokens(void* e, int slot, const int* ids, int n) { return kUnit.ban_tokens(e, slot, ids, n); }
void fc_logits_capture(void* e, int slot, int on) { return kUnit.logits_capture(e, slot, on); }
int fc_logits_read(void* e, int slot, int row, float* out) { return kUnit.logits_read(e, slot, row, out); }
int fc_logits_batched(void* e, int slot) { return kUnit.logits_batched(e, slot); }
int fc_logits_top(void* e, int slot, int row, int* ids, float* vals, double* lse) { return kUnit.logits_top(e, slot, row, ids, vals, lse); }
int fc_slot_fault(void* e, int slot, char* buf, int n) { return kUnit.slot_fault(e, slot, buf, n); }
void fc_log_drain() { return kUnit.log_drain(); }
void fc_lookup_corpus(void* e, const int* ids, int n) { return kUnit.lookup_corpus(e, ids, n); }
void fc_expert_cache_stats(void* e, long long* out) { return kUnit.expert_cache_stats(e, out); }
void fc_drafter_steps(void* e, long long* out) { return kUnit.drafter_steps(e, out); }
void fc_draft_counts(void* e, int slot, speedy::fastcore::DraftCounts* out) { return kUnit.draft_counts(e, slot, out); }
}
