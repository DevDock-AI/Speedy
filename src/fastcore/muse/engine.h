// The engine of Muse as the server part (../muse_serve) sees it. The cards' side implements it; tests/fastcore/muse_fake_engine.cpp does without cards.
#pragma once
#include <array>
#include <map>
#include <memory>

#include "repeat.h"
#include "seats.h"

namespace muse {
constexpr int PICTURE = 1 << 30;                // ids of a prompt from here on: rows of a picture, each picture row its own id
constexpr int MAX_DRAFTS = DBLOCK - 1, MAX_ROWS = 32, PIECE = 2048;     // drafts of a row; rows of a step; rows of a prompt piece
struct Config {
    std::string model, drafter, devices;       // devices: "0,1", the larger card first; empty: cards("")
    Setting set;
    bool trees = false;                        // steps with trees of drafts (tree.h): their buffers, 3 MB
    std::vector<int> only;                     // checks: just these layers are loaded and run; empty: all
};
struct Sampling {
    float temp = 0, top_p = 1, min_p = 0, presence = 0, frequency = 0;
    int top_k = 0;
    unsigned long long seed = 0;
    std::map<int, float> bias;
    std::map<int, int> seen;                   // how often the reply (and what the request counts in) has a token
};
struct Pace { std::array<float, MAX_ROWS + 1> with{}, without{}; };     // milliseconds of a step by its rows, with the drafter's pass and without it
struct Job {                                   // a seat's part of a step: rows at its position for `tok` and the drafts behind it
    int seat = -1, tok = 0;
    std::vector<int> drafts;
    std::vector<int> parent;                   // of each draft: the row it follows, 0 = tok, i + 1 = drafts[i], always one before it. Empty: one after the other. Not together with masks
    const unsigned* masks = nullptr;           // [1 + drafts][(VOCAB + 31) / 32] bits, 1 = allowed
    int next = 0;                              // drafts wanted for the step after this one; with a tree: places that the drafter fills, so the longest way
    float tree = 0;                            // above 0: as a tree (tree.h); how many of its hoped-for drafts were right so far, 1 at the start
    Repeat* rep = nullptr;                     // the chat's text with tok: gets the new tokens, and a tree looks there for what comes again
};
struct Out {
    std::vector<int> toks;                     // the drafts that equal the sampled token, and the token after them: the text never depends on the drafts
    std::vector<int> drafts;                   // for the next step, at most Job::next
    std::vector<int> parent, plain;            // a tree's: Job::parent of the next step; what of it a line of drafts would have
    float hope = 0;                            // drafts that a tree should bring
    bool pass = false;                         // the drafter ran (for any seat)
    bool bad = false;                          // a number was not finite: the reply ends
};
struct Engine : Machine {
    virtual int pool_pages() const = 0;           // of the pool
    virtual void sampling(int seat, const Sampling& s) = 0;
    // rows of a prompt, from the seat's position; n <= PIECE. pictures: [H] fp16 numbers for each id >= PICTURE among them, normed as rows of tokens are
    virtual void read(int seat, const int* ids, int n, const uint16_t* pictures = nullptr) = 0;
    virtual void step(const std::vector<Job>& in, std::vector<Out>& out) = 0;      // each seat's position goes on by the tokens it gave
    virtual void pace(const Pace&) {}          // how large trees get, and when the drafter is not asked
    virtual bool logits(int seat, int row, float* to) = 0;              // of a row of the seat's last step
    virtual bool broken() const = 0;           // a card stopped: only a new process helps
    virtual long long free_bytes(int card) const = 0;
};
struct Card { int id = 0; std::string name; double gb = 0; };
std::vector<Card> cards(const std::string& ids);          // those of the list "0,1", all for an empty one; the larger one first
std::unique_ptr<Engine> open(const Config& c);            // throws with the reason

struct Probe : Engine {                        // the same engine, opened up for the checks on the cards (muse_check.cpp)
    virtual void put_x(const float* x, int n) = 0;                      // the running sum of n rows
    virtual void get_x(float* x, int n) = 0;
    virtual void put_kv(int layer, int seat, int p0, int n, const float* k, const float* v) = 0;     // [2 heads][n][128], as a cache gives them back
    virtual void layer(int layer, int seat, int p0, int n, bool piece) = 0;                          // x of rows p0 .. p0 + n - 1 through one layer; piece: as a prompt, else as a step (n <= 32)
    virtual void head(const float* h, int n, float* z) = 0;             // normed final rows -> values of the head, capped; n <= 32
    virtual void draft_logits(int seat, int row, float* z) = 0;         // of the last draft pass: values before the selector
    virtual void context(int seat, const float* taps, int p0, int n) = 0;       // the drafter's context from given sums of the text model, [5][n][H]; n <= PIECE
    virtual void draft_block(int seat, int start, int tok, int rows, float* z, float* g) = 0;       // tok at position start and rows - 1 places after it: values of the head and of the selector's projection, every row
    virtual void profile(bool on) = 0;         // off: prints the time of every kernel since on
    virtual bool peer() const = 0;
    double grow_ms = 0;                        // of the last step: the host's time to shape the trees
    double queue_ms[2] = {0, 0};               // of the last step: the host's time to put it on the cards' queues, and the drafter's pass
};
std::unique_ptr<Probe> open_probe(const Config& c);
}  // namespace muse
