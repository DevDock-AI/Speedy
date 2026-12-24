#pragma once
// Which kernels an attention step uses, from numbers alone: rows, cards, segments, where the keys are. No card needed
// (tests/fastcore/attention_choice_test.cpp). The step code asks once per step and launches what the answer says.

namespace speedy::fastcore::attention {

constexpr int kStepRows = 32;    // up to here the per-row buffers of a decode step are used
constexpr int kTaggedRows = 8;   // up to here an exchange carries its tags in the data words

// ---- block selection: score every block of keys, keep each card's best, agree on a threshold, list the blocks above it

enum class Score {
    kMatrix,     // tensor cores, every prompt row: a position scores the same however the prompt was cut
    kTiles16,    // the keys read once per 16 / 8 / 4 rows
    kTiles8,
    kTiles4,
    kEachRow,
};
enum class Best {
    kWithList,      // one card, prompt: best keys and block list in one kernel
    kSegments,      // a row's keys split over several blocks
    kRowShared,     // one block per row, keys in shared memory
    kRowGlobal,     // the same for more keys than shared memory takes
};
enum class KeySend { kNone, kCopies, kPieces, kOneBlock };
enum class List { kDone, kSegments, kThresholdThenSegments, kRow };

struct SelectionCase {
    int rows = 1, cards = 1;
    int segments = 0;         // segments of a decode row; 0: this card cannot split a row
    int resident = 0;         // blocks of the segmented list kernel that are on the card at once (they wait for each other)
    bool prompt = false;
    bool slots = false;       // rows of several conversations, each with its own position
    bool keys_streamed = false;  // attention keys partly in host memory: the list also says what to fetch
    bool many_blocks = false;    // a row's keys do not fit shared memory
    bool staged = false;      // prompt exchanges go through a staging buffer
    bool by_copies = false;   // ... and these keys by the copy engine
    bool paced = false;       // test of a slow link
};

struct SelectionPlan {
    Score score;
    Best best;
    KeySend send;
    List list;
    // Threads of the one-block-per-row kernel. Prompt rows spend their time in the passes over the digits, where half as many
    // are faster (61,000 positions, 512 rows: 103 -> 86 us); up to 32 rows the full block is (16 rows: 10.1 against 12.2 us)
    int threads;
    bool keys_replaced;       // the scores were overwritten by their keys (kRowGlobal)
};

constexpr SelectionPlan plan_selection(const SelectionCase& c) {
    SelectionPlan p{Score::kEachRow, Best::kRowShared, KeySend::kNone, List::kRow, c.rows > kStepRows ? 512 : 1024, false};
    if (c.slots) p.score = Score::kEachRow;
    else if (c.prompt) p.score = Score::kMatrix;
    else if (c.rows > 8) p.score = Score::kTiles16;
    else if (c.rows > 4) p.score = Score::kTiles8;
    else if (c.rows > 1) p.score = Score::kTiles4;

    if (!c.slots && c.prompt && c.cards == 1 && c.rows > kStepRows && !c.keys_streamed && !c.staged) {
        p.best = Best::kWithList;
        p.list = List::kDone;
        return p;
    }
    const bool split = !c.prompt && c.segments > 0 && c.rows <= kStepRows && (!c.slots || (c.cards == 1 && !c.keys_streamed));
    p.best = split ? Best::kSegments : c.many_blocks ? Best::kRowGlobal : Best::kRowShared;
    p.keys_replaced = p.best == Best::kRowGlobal;

    if (c.cards > 1) p.send = c.slots ? KeySend::kOneBlock : c.by_copies ? KeySend::kCopies : c.paced ? KeySend::kOneBlock : KeySend::kPieces;

    if (split && !c.keys_streamed && c.segments * c.rows <= c.resident) {
        if (c.cards == 1) p.list = List::kSegments;
        else if (!c.by_copies) p.list = List::kThresholdThenSegments;
    }
    return p;
}

// ---- exchanges: every card holds some query heads and some keys. The queries go to all cards, each attends over its own keys,
// and the partial results go back to the card that owns the head.

enum class Route {
    kNone,       // one card
    kOwnRows,    // queries only: computed here from the rows, nothing is sent
    kTagged,     // written into the peer's memory, every word carries the exchange number
    kFlags,      // written into the peer's slot (its memory, or pinned memory without peer access), then a flag
    kHost,       // a step whose exchanges were measured faster through host memory
    kStaged,     // prompt rows through an outbox: copy engine or host staging
};

struct ExchangeCase {
    int rows = 1, cards = 1;
    bool prompt = false;
    bool peer_access = false;
    bool tags = false;          // tagged words are on
    bool tagged_cards = false;  // ... and run on this number of cards for this model
    bool host_slots = false;
    bool staging = false;
    bool own_rows = false;      // this card has the peers' query weights and the pass holds the whole chunk
};

constexpr Route query_route(const ExchangeCase& c) {
    if (c.cards < 2) return Route::kNone;
    if (c.prompt && c.own_rows && c.rows > kTaggedRows) return Route::kOwnRows;
    if (c.staging && c.rows > kTaggedRows) return Route::kStaged;
    if (c.prompt) return Route::kFlags;
    if (c.host_slots) return Route::kHost;
    return c.peer_access && c.tags && c.tagged_cards && c.rows <= kTaggedRows ? Route::kTagged : Route::kFlags;
}
constexpr Route partial_route(const ExchangeCase& c) {
    if (c.cards < 2) return Route::kNone;
    if (c.staging && c.rows > kTaggedRows) return Route::kStaged;
    if (!c.prompt && c.host_slots) return Route::kHost;
    return c.peer_access && c.tags && c.rows <= kTaggedRows ? Route::kTagged : Route::kFlags;
}
// 16-bit words on the way. The attention turns 32-bit queries into exactly these halves, so the result is the same; steps of
// more than 8 rows send 32 bits, as they always did.
constexpr bool half_queries(bool prompt, int rows) { return prompt || rows <= kTaggedRows; }
constexpr bool half_partials(bool prompt, int rows) { return prompt && rows > kTaggedRows; }

// ---- the attention itself

enum class Attend {
    kDense,        // prompt rows that see every key
    kRowGroups,    // prompt rows with a block list, 8 rows over the union of their blocks
    kRowPairs,     // ... two rows at a time
    kPerRow,       // steps, and prompt rows the others do not take
};
enum class Merge {
    kNone,         // the keys are not split
    kAlone,
    kAndSend,      // the merge writes the tagged words too
    kInCombine,    // one card: the combine adds the splits itself
};

struct AttendCase {
    int rows = 1, cards = 1;
    bool prompt = false;
    bool listed = false;         // block selection is on
    bool one_by_one = false;     // prompt rows from this position on attend per row
    bool two_per_processor = false;  // the dense layout is allowed on this card
    bool paired_heads = true;    // the model has 8 query heads per key head, what the paired kernel is cut for
    bool keys_4bit = false, keys_streamed = false;
    bool tagged_queries = false;
    int step_splits = 8;
};
struct AttendPlan {
    Attend kernel;
    int splits;
    bool dense_layout;           // two blocks per processor
    Merge merge;
};

constexpr AttendPlan plan_attention(const AttendCase& c) {
    if (c.prompt && !c.listed && c.rows > kTaggedRows) return {Attend::kDense, 1, false, Merge::kNone};
    if (c.prompt && c.listed && !c.one_by_one && c.rows > kStepRows) return {Attend::kRowGroups, 2, false, Merge::kAlone};
    const bool dense_layout = c.two_per_processor && c.rows > 16;
    if (c.rows > kStepRows) {
        const bool pairs = c.prompt && dense_layout && c.paired_heads && !c.keys_4bit && !c.keys_streamed;
        return {pairs ? Attend::kRowPairs : Attend::kPerRow, 1, dense_layout, Merge::kNone};
    }
    const Merge merge = c.step_splits < 2 ? Merge::kNone : c.cards == 1 && !c.prompt ? Merge::kInCombine : c.tagged_queries ? Merge::kAndSend : Merge::kAlone;
    return {Attend::kPerRow, c.step_splits, dense_layout, merge};
}

}  // namespace speedy::fastcore::attention
