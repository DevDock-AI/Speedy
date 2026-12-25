// The session's functions: everything the server may ask the engine to do. One thread calls them (the server's
// scheduler). Token ids are int32. A "slot" is one sequence's place: its KV region and its recurrent state.
// The names are plain C so that a tool can look them up at run time.
#pragma once
#ifdef __cplusplus
namespace speedy::fastcore { struct DraftCounts; }
extern "C" {
#endif

// ---- life of the engine
// devices: card numbers "0,1,2"; max_t: tokens wanted per sequence (the engine may give less, see fc_max_context);
// split: a weight per card "176,160,176", or "" for the engine's own choice. NULL on error.
void* fc_create(const char* model_dir, const char* devices, int max_t, const char* split);
void fc_destroy(void* e);
int fc_max_context(void* e);        // longest prompt + reply of one sequence
int fc_vocab(void* e);              // width of the logits
int fc_num_slots(void* e);
long long fc_pool_tokens(void* e);  // tokens the KV pool holds for all slots together
void fc_reset(void* e);             // forget every stored beginning

// ---- settings of one reply
// Sampling of the current sequence (temperature <= 0: the best token). Set it after fc_start_begin and before the first
// piece of the prompt: the values in force then also pick the first token.
void fc_set_sampling(void* e, float temperature, float top_p, int top_k, float min_p, unsigned long long seed);
// Presence / frequency penalty, after fc_set_sampling (which turns it off); sampled replies only:
// logit -= frequency * c + presence * (c > 0), c = how often the reply has the token so far. The counts start with the n
// distinct seed tokens, one each.
void fc_set_penalty(void* e, float presence, float frequency, const int* seed, int n);
int fc_set_rules(void* e, int slot, int last_n, float repeat, float freq, float present, const float* bias, int from);
void fc_set_no_lookup(void* e, int slot, int off);  // no drafts copied from earlier text for this reply
void fc_set_limit(void* e, int slot, int tokens);   // the reply ends after that many more tokens: no drafts past it
void fc_set_prio(void* e, int slot, int prio);      // 0 finished, 1 normal, 2 main agent
void fc_set_keep(void* e, int keep);

// ---- a prompt
// In one call: fills in ids[0, n) and returns the reply's first token (< 0: no room). The whole conversation comes again
// each turn; the longest stored beginning is reused. k: drafts per step of the draft head (0: none). affinity: a key of the
// conversation (the slot that had it is preferred); hint: where the system part ends, a good place for a checkpoint.
int fc_start3(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint);
// In pieces: begin returns the slot (< 0: refused), more runs until it returns 1, finish returns the first token. Several
// prompts can be under way. img / img_rows / rope3 / delta: picture rows, NULL / 0 for text.
int fc_start_begin(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint,
                   const void* img, int img_rows, const int* rope3, int delta);
int fc_prefill_more_slot(void* e, int slot, int budget);
int fc_start_finish_slot(void* e, int slot);
int fc_last_slot(void* e);                // slot of the last start
int fc_prefill_pos(void* e, int slot);    // prompt rows done, -1: no prompt under way
int fc_prefill_piped(void* e, int slot);  // 1: the prompt runs through the cards in turn, so steps may run beside it
// Prompts of several slots in one batch (slots[] in order of priority), up to budget rows; done[i] = 1: prompt i is complete.
// Returns how many prompts got rows; 0: no shared batch, run them one by one. caps[i] > 0: at most that many rows of prompt i.
int fc_prefill_multi(void* e, const int* slots, int n, int budget, int* done);
int fc_prefill_multi_caps(void* e, const int* slots, int nslots, int budget, int* done, const int* caps);
int fc_prefill_pass_bound(void* e);       // 1: each pass copies experts from host memory, so big batches pay

// ---- decoding
int fc_spec_step(void* e, int* out);      // one step of the current sequence: 1..k+1 tokens into out (room for 64)
void fc_step_batch(void* e, const int* slots, int n, int* out, int* cnt);  // n slots together: cnt[i] tokens at out[i * 64]
void fc_set_concurrent(void* e, int on);  // 1: a start leaves the other slots running
void fc_resume(void* e, int slot);        // makes the slot current for fc_spec_step
void fc_set_lookahead(void* e, int on);   // 0: no step queued ahead (pieces of another prompt run in between)
void fc_release(void* e, int slot);       // the reply is over; its tokens stay stored for the next turn
// draft counts of a slot: {steps, drafted by the head, accepted, drafted by lookup, accepted}
void fc_draft_stats(void* e, int slot, long long* out);

// ---- room for another sequence
int fc_can_admit(void* e, int n);         // a new sequence of n tokens fits now
// Pauses running sequences of lower priority until n more tokens fit. 1: they fit; nothing is paused if they cannot.
int fc_pause_for(void* e, int n, int prio);
// park copies a running sequence to host memory and frees its slot (a handle, or -1: refused); unpark puts it into any free
// slot with the same bits (the slot, -1: not now, -2: unknown handle; *extra: a token, only when a row had to run again);
// park_drop: the parked request has ended.
int fc_park(void* e, int slot);
int fc_unpark(void* e, int h, int k, int* extra);
void fc_park_drop(void* e, int h);

// ---- stored conversations
int fc_archive_more(void* e, long long budget);  // copies idle slots to the archive, about budget bytes per card; 1: none left
void fc_mem_guard(void* e);                      // gives host memory back when the machine runs short: call it about once a second
void fc_persist(void* e);
int fc_disk_flush(void* e, double seconds);      // waits for the queued disk files; 1: all written
int fc_chats_on_disk_only(void* e);              // 1: no host memory is set aside for copies of conversations, the disk cache holds them all
int fc_session_save(void* e, const char* path, long long* bytes, char* why, int nwhy);
int fc_session_restore(void* e, const char* path, long long* bytes, char* why, int nwhy);
void fc_vram_hold(void* e, long long bytes, long long* out);

// ---- where a reply ends
void fc_watch_stops(void* e, int slot, int on);   // keeps the next drafts and the undo of the last step
void fc_set_no_ahead(void* e, int slot, int on);  // no step queued ahead of the one that runs
int fc_drafts(void* e, int slot, int* out);       // the drafts the next step checks (up to 64)
int fc_trim(void* e, int slot, int pos);          // cuts the slot at pos, inside its last step; 1: done
// A step that gives tok ends there (rows checked past it are undone); forced tokens are never cut. tok < 0: off; a start and
// a release clear it. 0: refused, the caller keeps the slot on token masks.
int fc_cut_after(void* e, int slot, int tok);

// ---- which tokens are allowed
unsigned* fc_mask_buffer(void* e, int slot);   // [8][(vocab + 31) / 32] bits, 1 = allowed; memory the card reads
int* fc_spec_io(void* e, int slot);            // int[32]: [0] number of drafts, [1..] drafts; [16] number to check, [17..]
void fc_constrain(void* e, int slot, int on);  // the slot's steps follow the masks
// The slot's next n tokens are ids, whatever the model says (the end of a thinking limit). Ends by itself; n = 0 drops the
// rest. 0: refused, the caller uses masks.
int fc_force(void* e, int slot, const int* ids, int n);
// ids[0, n) are never chosen in this reply, on any decode path except under masks. n = 0, the next start and the release
// clear it. At most 7 ids (the room each card keeps); more are refused with a log line.
void fc_ban_tokens(void* e, int slot, const int* ids, int n);

// ---- probabilities of the tokens
// On for a slot under masks: the raw logits before the mask are kept. read: the row that emitted token i of the last step
// (after a start: row 0); returns the width, 0: no such row.
void fc_logits_capture(void* e, int slot, int on);
int fc_logits_read(void* e, int slot, int row, float* out);
// The same inside a batch, reduced on the card: the best n (<= 64) candidates, largest first, and lse = log of the sum of all
// exp(logit), so the log probability is val - lse. top returns 0: not a batched row (use read), -1: no such row.
int fc_logits_batched(void* e, int slot);
int fc_logits_top(void* e, int slot, int row, int* ids, float* vals, double* lse);

// ---- faults and counts
int fc_slot_fault(void* e, int slot, char* buf, int n);        // 1: the slot's reply cannot go on, buf says why; the others go on
void fc_log_drain();                                           // writes the log lines that wait
void fc_lookup_corpus(void* e, const int* ids, int n);         // the tokens of a reply that has ended: later drafts may copy from them
void fc_expert_cache_stats(void* e, long long* out);           // [11]
void fc_drafter_steps(void* e, long long* out);                // [4]
#ifdef __cplusplus
void fc_draft_counts(void* e, int slot, speedy::fastcore::DraftCounts* out);
}
#endif
