// A unit is the engine of one model (or family) behind the server: one table of the functions of include/speedy/fastcore/session_tmp.h. It fills in what it has, the rest answers "not here" in a
// way the server knows. A new model writes the needed ones, `constexpr Unit kUnit{.create = ..., ...};` and #include "../unit/calls.hpp" behind it: that makes the functions the server calls.
// The Qwen core has all of them under their own names and needs no table.
#pragma once
#include <algorithm>
#include <cstdio>

#include "speedy/fastcore/draft_counts.hpp"
#include "speedy/fastcore/session_tmp.h"

namespace speedy::fastcore {
struct Unit {
#define FC_NEEDED(name) decltype(&::fc_##name) name = nullptr
#define FC_OR(name) decltype(&::fc_##name) name
    // ---- needed: calls.hpp does not compile without them
    FC_NEEDED(create);
    FC_NEEDED(max_context);
    FC_NEEDED(vocab);
    FC_NEEDED(num_slots);
    FC_NEEDED(pool_tokens);
    FC_NEEDED(start_begin);
    FC_NEEDED(prefill_pos);
    FC_NEEDED(prefill_more_slot);
    FC_NEEDED(start_finish_slot);
    FC_NEEDED(slot_fault);
    FC_NEEDED(set_sampling);
    FC_NEEDED(spec_step);
    FC_NEEDED(step_batch);
    FC_NEEDED(resume);
    FC_NEEDED(release);
    FC_NEEDED(mask_buffer);
    FC_NEEDED(spec_io);
    FC_NEEDED(constrain);
    FC_NEEDED(cut_after);        // (the server counts on it: without the cut a tool's name could begin inside a step without masks)

    // ---- the engine's life
    FC_OR(destroy) = [](void*) {};                         // (the server ends the process instead)
    FC_OR(reset) = [](void*) {};
    FC_OR(log_drain) = [] { std::fflush(stderr); };
    // ---- a reply's settings: hints, and what the server counts itself
    FC_OR(set_penalty) = [](void*, float, float, const int*, int) {};
    FC_OR(set_rules) = [](void*, int, int, float, float, float, const float*, int) { return 0; };      // the server refuses the request
    FC_OR(set_no_lookup) = [](void*, int, int) {};
    FC_OR(set_limit) = [](void*, int, int) {};
    FC_OR(set_prio) = [](void*, int, int) {};
    FC_OR(set_keep) = [](void*, int) {};
    FC_OR(set_concurrent) = [](void*, int) {};
    FC_OR(set_lookahead) = [](void*, int) {};
    FC_OR(set_no_ahead) = [](void*, int, int) {};
    // ---- other ways to read a prompt
    FC_OR(start3) = [](void*, const int*, int, int, unsigned long long, int) { return -2; };
    FC_OR(last_slot) = [](void*) { return -1; };
    FC_OR(prefill_piped) = [](void*, int) { return 0; };
    FC_OR(prefill_multi) = [](void*, const int*, int, int, int*) { return 0; };
    FC_OR(prefill_multi_caps) = [](void*, const int*, int, int, int*, const int*) { return 0; };
    FC_OR(prefill_pass_bound) = [](void*) { return 0; };
    // ---- room for another sequence: start_begin says itself whether there is any
    FC_OR(can_admit) = [](void*, int) { return 1; };
    FC_OR(pause_for) = [](void*, int, int) { return 0; };
    FC_OR(park) = [](void*, int) { return -1; };
    FC_OR(unpark) = [](void*, int, int, int*) { return -2; };
    FC_OR(park_drop) = [](void*, int) {};
    // ---- stored conversations: none
    FC_OR(archive_more) = [](void*, long long) { return 1; };
    FC_OR(mem_guard) = [](void*) {};
    FC_OR(persist) = [](void*) {};
    FC_OR(disk_flush) = [](void*, double) { return 1; };
    FC_OR(chats_on_disk_only) = [](void*) { return 0; };
    FC_OR(session_save) = [](void*, const char*, long long*, char* why, int n) { if (n > 0) std::snprintf(why, (size_t) n, "this engine does not save conversations"); return -3; };
    FC_OR(session_restore) = [](void*, const char*, long long*, char* why, int n) { if (n > 0) std::snprintf(why, (size_t) n, "this engine does not restore conversations"); return -3; };
    FC_OR(vram_hold) = [](void*, long long, long long* o) { std::fill(o, o + 3, 0ll); };
    // ---- where a reply ends, and tokens that are set or banned
    FC_OR(watch_stops) = [](void*, int, int) {};
    FC_OR(drafts) = [](void*, int, int*) { return 0; };
    FC_OR(trim) = [](void*, int, int) { return 0; };
    FC_OR(force) = [](void*, int, const int*, int) { return 0; };
    FC_OR(ban_tokens) = [](void*, int, const int*, int n) { if (n > 0) std::fprintf(stderr, "[fastcore] this engine cannot ban tokens: they stay possible\n"); };
    // ---- probabilities of the tokens
    FC_OR(logits_capture) = [](void*, int, int) {};
    FC_OR(logits_read) = [](void*, int, int, float*) { return 0; };
    FC_OR(logits_batched) = [](void*, int) { return 0; };
    FC_OR(logits_top) = [](void*, int, int, int*, float*, double*) { return -1; };
    // ---- counts
    FC_OR(draft_stats) = [](void*, int, long long* o) { std::fill(o, o + 5, 0ll); };
    FC_OR(draft_counts) = [](void*, int, DraftCounts*) {};
    FC_OR(drafter_steps) = [](void*, long long* o) { std::fill(o, o + 4, 0ll); };
    FC_OR(expert_cache_stats) = [](void*, long long* o) { std::fill(o, o + 11, 0ll); };
    FC_OR(lookup_corpus) = [](void*, const int*, int) {};
#undef FC_NEEDED
#undef FC_OR

    constexpr bool whole() const {
        return create && max_context && vocab && num_slots && pool_tokens && start_begin && prefill_pos && prefill_more_slot && start_finish_slot && slot_fault && set_sampling && spec_step &&
               step_batch && resume && release && mask_buffer && spec_io && constrain && cut_after;
    }
};
}  // namespace speedy::fastcore
