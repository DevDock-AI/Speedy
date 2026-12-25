#pragma once
// What the host may ask of one card. No sizes and no CUDA here: the same code drives a card of any model in shape.hpp.
//
// All cards get the same calls in the same order, each on its own thread; a call that moves data between the cards returns
// when this card's part is done. Positions are absolute, a conversation lives in a slot.
#include <cstddef>
#include <vector>

#include "speedy/fastcore/shape.hpp"

namespace speedy::fastcore {

// the next rows of a prompt
struct PromptRows {
    const int* tokens = nullptr;
    int first = 0, count = 0;           // position of tokens[0], rows
    const void* ngram_rows = nullptr;   // the rows' n-gram embeddings (host memory)
    bool ngram_pinned = false;          // ... that the card can copy from directly
    const int* following = nullptr;     // the token after each row, -1 unknown; null: the model's own drafter is not used
    bool end = false;                   // the prompt ends here: the next token is wanted
};
struct PromptReply {
    static constexpr int kNoDraft = -2;  // draft_prompt() has to run
    int next = 0;
    int draft = kNoDraft;
};

// where writing starts
struct WriteStart {
    int pending = 0;                    // the token not yet run
    const int* drafts = nullptr;
    int draft_count = 0;
    int position = 0;                   // of the pending token
    int uncommitted = 0;                // rows of the last launch that are not part of the state yet
    int before[2] = {0, 0};             // the two tokens before the pending one, latest first
};
enum class DraftFrom { model, text };   // the drafter, or a repetition found in the conversation

struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f;  // temperature 0: the most likely token
    int top_k = 0;
    unsigned long long seed = 0;        // the same on every card
};

// a range of VRAM that belongs to a conversation
struct MemoryRange {
    char* at;
    size_t bytes;
};

struct CardMemory {
    double weights_gb = 0, host_gb = 0;  // on the card; expert slices kept in RAM
    size_t free = 0;                     // what the driver reports
    long long slices_on_card = 0, slices_in_ram = 0, slices_on_disk = 0;
};

class ICard {
public:
    virtual ~ICard() = default;
    virtual const shape::ModelShape& model() const = 0;
    virtual int device() const = 0;

    // --- prompt
    virtual int prompt_limit(long long context_end) const = 0;       // rows one launch takes while the context ends there
    virtual int prompt_cut(int rows_left, int limit) const = 0;      // rows the next launch should take
    virtual PromptReply run_prompt(const PromptRows& rows) = 0;
    virtual int draft_prompt(const PromptRows& rows) = 0;            // the model's own drafter over the rows just run

    // --- writing
    virtual void set_sampling(const Sampling& s) = 0;
    virtual void start_writing(const WriteStart& s) = 0;
    virtual void set_text(const int* tokens, int count, int drafts) = 0;  // the conversation, for drafts from repetitions
    virtual void add_known_text(const int* tokens, int count) = 0;   // a finished answer, also searched for repetitions
    virtual bool has_block_drafter() const = 0;
    virtual int block_size() const = 0;
    virtual void set_fallback_drafts(int count) = 0;                 // drafts of a step that does not use the block drafter
    virtual void draft_block(int token, int position, int* drafts) = 0;
    virtual bool finds_repetitions() const = 0;
    virtual int repeated_drafts() const = 0;                         // found for the next step, 0: none
    virtual int model_drafts(int wanted) const = 0;                  // worth checking in the next step
    virtual bool can_launch_ahead(int drafts) const = 0;             // before the step in flight has answered
    virtual void launch_step(int drafts, DraftFrom from) = 0;
    virtual int finish_step(int* tokens) = 0;                        // tokens written by the oldest step in flight
    virtual void drop_step() = 0;                                    // its tokens are not wanted

    // --- conversations
    virtual int slots() const = 0;
    virtual int region_positions() const = 0;                        // K / V is handed out in regions of so many positions
    virtual int regions() const = 0;
    virtual void use_slot(int slot, int first_region) = 0;
    virtual void clear_slot(int slot, bool keep_lent) = 0;
    virtual void clear_all() = 0;
    virtual void set_regions_in_use(int count) = 0;                  // the rest may hold experts
    virtual void claim_positions(int count) = 0;                     // take [0, count) back from the experts
    virtual void move_kv(int from_region, int to_region, int positions) = 0;
    virtual void kv_ranges(int first_region, int from, int to, std::vector<MemoryRange>& out) = 0;
    virtual void state_ranges(int slot, bool with_uncommitted, std::vector<MemoryRange>& out) = 0;
    virtual void state_sizes(int slot, bool with_uncommitted, std::vector<MemoryRange>& out) const = 0;
    virtual void save_writer(int slot, bool penalties, std::vector<char>& out) = 0;  // sampling, drafts, counters
    virtual void load_writer(int slot, bool penalties, const std::vector<char>& in) = 0;
    virtual void wait() = 0;                                         // everything launched on this card is done

    // --- memory and shutdown
    virtual CardMemory memory() const = 0;
    virtual size_t give_back(size_t bytes, const char* why) = 0;     // frees VRAM by moving experts to RAM
    virtual void stop() = 0;                                         // background threads
};

}  // namespace speedy::fastcore
