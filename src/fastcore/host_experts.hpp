#pragma once
// SPEEDY_FC_HOST_EXPERTS: the processor computes expert groups that are not on the card, while the card computes the others,
// instead of the card reading them over the link. Per layer the card posts the step's input rows and the groups it leaves to the
// host into HostExchange (k_host_post), goes on with its own, and adds the host's sums to its own (k_host_join).
// No CUDA here: tests/fastcore/host_experts_test.cpp runs all of it without a card.
//
// The arithmetic: the card's rows (16-bit floats) as 16-bit whole numbers with a scale per 128 columns, whole-number products,
// floats after that. What an output's sum adds up, and in which order, does not depend on the workers.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace fc_host {

constexpr int kSlice = 128;          // hidden units of a group (GRP in core.hpp)
constexpr int kRows = 8;             // rows of a step at most: larger steps stay as they are
constexpr int kMaxWidth = 2560;      // columns of a row
constexpr int kMaxGroups = 384;      // of a layer that the host can take; more stay with the card

// What a timeline notes of a layer (SPEEDY_FC_HOST_TIMELINE). The card's clock, ns; stamp is written last. A step's own: begin, post, own,
// end are its start, the end of its layers, the token taken, the drafts made
constexpr int kTimedSteps = 4;
struct CardTimes {
    unsigned long long begin, post, own, end;  // before the router, at the post, the card's part done, the sums there
    int jobs, missed, taken;                   // jobs: groups of the layer, wherever they are
    unsigned number;                           // of the post
    unsigned stamp;                            // Rule::stamp + 1
};
// and the workers, their clock
struct PoolTimes { unsigned number; int groups; long long seen, ready, up, done; };  // the post, the job published, gate and up finished, the sums there
constexpr int kTimedPosts = 256;

// Mapped host memory both sides see. One is enough: the card posts a layer only after it has taken the answer to the one before.
struct HostExchange {
    // the card writes
    alignas(64) unsigned posted;     // counts up with every post, last of all
    int groups, rows, layer;
    alignas(64) int group[kMaxGroups];              // number in its layer's list of groups in host memory
    float weight[kMaxGroups][kRows];                // 0: the row did not pick the expert
    alignas(64) uint16_t x[kRows][kMaxWidth];       // as the card has them: 16-bit floats of value / 16, column k at card_place(k)
    // the host writes
    alignas(64) unsigned done;       // = posted once sum is there
    alignas(64) float sum[kRows][kMaxWidth];        // columns in their natural order
    // the card writes: a Report per layer
    alignas(64) uint64_t report[64];
    // only with a timeline (HostWords::timeline)
    alignas(64) CardTimes times[kTimedSteps][64];   // [stamp % kTimedSteps][layer], 63: the step's own marks
};
// xh_pos in gemv_h16.cuh
constexpr int card_place(int k) { return (k & ~63) | (k & 1) | ((k >> 2) & 14) | ((k & 6) << 3); }
// where the kernels want column k (or hidden unit k): 16 at a time those that meet the same bits of the weights
constexpr int place(int k) { return (k & ~63) + 32 * ((k >> 2) & 1) + 16 * ((k >> 3) & 1) + 8 * ((k >> 1) & 1) + 2 * ((k >> 4) & 3) + (k & 1); }
constexpr float kFull = 32767.f;            // the largest of 128 columns
constexpr float kMostActivation = 2047.f * 16.f;  // (kXhClamp and kXhScale on the card)

// ---- where the kernel of an expert form goes in
struct Rows16 {        // value of column k = x[row * stride + place(k)] * scale[row * parts + k / 128]
    const int16_t* x;
    int stride;
    const float* scale;
    const int* total;  // of the 128 numbers a scale belongs to
    int parts;
};
// A group is 2 x 128 rows of gate and up over `width` columns, and `width` rows of down over 128 columns. The functions may be called from
// many threads, for different parts of one group.
struct Form {
    const char* name;
    size_t (*bytes)(int width);
    // a row of HostExchange::x as Rows16
    void (*rows_in)(const uint16_t* card, int width, int16_t* x, float* scale, int* total);
    // gate and up of the hidden units [u0, u1), whole eights, for the n rows named in `rows`: the gate of row rows[i] goes to
    // out[i * 2 * kSlice + u], its up kSlice further
    void (*gate_up)(const char* group, int width, const Rows16& in, const int* rows, int n, int u0, int u1, float* out);
    // SiLU(gate) * up * weight of the kSlice units as one row of Rows16
    void (*activations)(const float* gate, const float* up, float weight, int16_t* x, float* scale, int* total);
    // down for the outputs [c0, c1), whole sixteens: adds to sum[i][c - c0] for the rows 0 to n - 1 of act
    void (*down)(const char* group, int width, const Rows16& act, int n, int c0, int c1, float* const* sum);
};
// the layer's weight format (Layer::wf), with the best kernel this processor can run; nullptr: none for the format
const Form* form_for(int weight_format);
extern const Form kForm6Reference;         // 6 bits as low nibbles and high-bit planes; plain code: any processor, and the tests' measure
extern const Form kForm6Avx2;              // only if has_avx2()
bool has_avx2();
// the 6-bit form's parts: the bytes of the 4-bit form (low nibbles in the order of the card's 16 x 8 products, scales as 16-bit floats,
// one per 128 columns), then the high two bits of all weights (k_i6_hi in kernels_experts.cuh). Weight = (code - 32) * scale
struct Six {
    size_t gate_scales, down, down_scales, gate_high, down_high, bytes;
    explicit constexpr Six(int width)
        : gate_scales((size_t)kSlice * width), down(gate_scales + (size_t)2 * kSlice * (width / 128) * 2), down_scales(down + (size_t)width * kSlice / 2),
          gate_high(down_scales + (size_t)width * 2), down_high(gate_high + gate_scales / 2), bytes(down_high + (size_t)width * kSlice / 4) {}
};

// ---- the workers
struct PoolStats {
    long long layers = 0, groups = 0;  // answered
    double busy_us = 0;                // from a post seen to its answer
};
class Pool {
public:
    // source(layer, number): the group's bytes. The workers are not tied to processors: beside other programs that made them two to four
    // times slower, alone it gained nothing
    using Source = std::function<const char*(int layer, int number)>;
    Pool(const Form& form, int width, HostExchange* exchange, int workers, Source source);
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    int workers() const { return active_; }
    // the fewest workers that are within 5 % of the best on these groups: more only take memory bandwidth and cores from others. Returns
    // their time per group (us). Only while nothing is posted
    double settle(int layer, const std::vector<int>& groups);
    void use(int workers);  // from now on so many, at most those it was made with
    void stir();   // a step is about to post: whoever sleeps gets up
    PoolStats stats() const;
    const PoolTimes& times(unsigned number) const { return times_[number % kTimedPosts]; }  // of a post whose sums are there
    // the pool's time per group (us) on these groups with made-up rows, before any card is asked. Only while nothing is posted
    double measure(int layer, const std::vector<int>& groups, int rows, int rounds);

private:
    void work(int index);
    unsigned wait_for_post(unsigned last);   // the first worker looks for the card's posts
    uint32_t wait_for_job(uint32_t last, int index);    // the others for its jobs
    void publish(uint32_t job);
    void run_pieces(uint32_t job);
    void gate_up_piece(int piece);
    void activations(int g);
    void down_piece(int piece);
    void add_up(int slice);

    const Form& form_;
    const int width_;
    HostExchange* const ex_;
    const Source source_;
    // the job in hand: written by the first worker before it is published, read after a piece of it was claimed
    int groups_ = 0, rows_ = 0, cuts_ = 1, cuts_down_ = 1, slices_ = 0;   // a group's pieces of gate and up, and of down; the sum's
    std::vector<const char*> from_;
    std::vector<int> row_, row_n_;            // per group the rows that want it
    std::vector<int16_t> x_;                  // the rows, as Rows16
    std::vector<float> x_scale_;
    std::vector<int> x_total_;
    std::vector<float> scratch_;              // gate and up [group][row][2][unit]
    std::vector<int16_t> act_;                // [group][row][unit], as Rows16
    std::vector<float> act_scale_;
    std::vector<int> act_total_;
    std::unique_ptr<float[]> down_out_;       // [group][row][column]: added up in the groups' order, so that no bit depends on the workers
    std::unique_ptr<std::atomic<int>[]> open_;  // per group: gate and up pieces not done yet
    std::unique_ptr<std::atomic<int>[]> ready_;  // the groups with activations, in the order they came; -1: not yet
    alignas(64) std::atomic<uint64_t> up_{0};     // job << 32 | pieces << 16 | next
    alignas(64) std::atomic<uint64_t> down_{0};   // (its pieces: those of the groups that are ready)
    alignas(64) std::atomic<uint64_t> add_{0};
    alignas(64) std::atomic<int> up_left_{0};
    alignas(64) std::atomic<int> down_left_{0};
    alignas(64) std::atomic<int> add_left_{0};
    alignas(64) std::atomic<int> ready_n_{0};
    alignas(64) std::atomic<uint32_t> job_{0};
    std::atomic<uint32_t> answered_{0};  // the last job whose sums are there
    std::atomic<int> asleep_{0}, active_{1};
    std::atomic<uint32_t> bell_{0};
    std::atomic<bool> stop_{false};
    std::atomic<long long> layers_{0}, groups_done_{0}, busy_ns_{0};
    long long since_ns_ = 0;
    PoolTimes times_[kTimedPosts] = {};
    std::vector<std::thread> threads_;
};

// ---- who takes how many
// Written to the card before every step in which the host takes part
struct Rule {
    float base = 0, slope = 0;   // of a layer's H missing groups the host takes base + slope * H, rounded down
    int at_least = 1;            // fewer than this: the card reads them all
    unsigned stamp = 0;          // of the step, comes back in the reports
    uint64_t layers = 0;         // bit li % 64: in this layer the host may take some
};
// What the card saw in one layer: missing groups, those the host took, and the time from the post to the end of the card's own part and
// to the sums' arrival. One word, so that it is never half there: stamp 8 bits, groups 10 and 10, times 18 and 18 in units of 64 ns
constexpr int kReports = 64;
struct Report {
    unsigned stamp = 0;
    int missed = 0, taken = 0;
    double card_us = 0, all_us = 0;
    static Report of(uint64_t w) {
        return {(unsigned)(w >> 56), (int)(w >> 46 & 1023), (int)(w >> 36 & 1023), (double)(w >> 18 & 0x3ffff) * 0.064, (double)(w & 0x3ffff) * 0.064};
    }
};
// Decides from the card's own times, not from what a processor should be able to do. In a few layers of every step the card reads
// all: they show what a layer costs without the host, under whatever else the computer does. Against that the others' gains and losses go
// into an account. It gets 1 % of the time written and never holds more than kMost: when it is empty the host stops at once, and
// tries again, in a quarter of the layers of one step, when the account can pay for it and after a pause that doubles with every failure.
class Shares {
public:
    // forced: this share of a layer's missing groups goes to the host, whatever is measured (< 0: by measurement)
    Shares(double pool_us, double link_us, int layers, bool always, double forced = -1);
    void seen(const Report& r);
    // before a written step: does the host take part? step_us: since the last one; pool_us: the workers' time per group since then (0: none)
    bool step(double step_us, double pool_us);
    const Rule& rule() const { return rule_; }
    bool on() const { return on_; }
    double link_us() const { return link_; }    // per group, as measured
    double pool_us() const { return pool_; }
    // of the last step's layers with the host: their time, and what it would have been without
    double with_us() const { return with_; }
    double without_us() const { return without_; }
    static constexpr double kMost = 30000, kLaunches = 8, kAnswer = 8;  // us; the second: two more launches per layer (an estimate); the third: from the post to the workers and back

private:
    double without(int missed) const { return time_ + link_ * (missed - missed_); }
    void set_rule(bool probe);
    const int layers_;
    const bool always_;
    const double forced_;
    const double link_guess_;
    double pool_, link_;
    double n_ = 0, missed_ = 0, time_ = 0, var_ = 0, cov_ = 0;  // layers without the host, the last hundred or so
    double account_ = 10000, gain_ = 0, share_ = 0;             // gain_: of the reports since the last step; share_: of the step's time, smoothed
    int reports_ = 0, taken_ = 0;
    double card_sum_ = 0, taken_groups_ = 0;                    // of the layers with the host since the last step
    double with_ = 0, without_ = 0, sum_with_ = 0, sum_without_ = 0;
    double shift_ = 0;                                          // groups more for the host than rule_ would say by link_ and pool_
    bool on_ = false;
    int waiting_ = 0, pause_ = 16, since_ = 0;                  // steps: until a probe is given up, between probes, since the last change
    unsigned long long steps_ = 0, probes_ = 0;
    Rule rule_;
};

// How many workers? What is fastest for them alone (settle()) need not be so beside the link, which reads the same memory: few leave it the
// bandwidth, many win where most of the work is theirs. So the numbers next to the present one are tried now and then in real
// steps, a block of steps each, and judged by the layers' time against that without the host
class Crew {
public:
    Crew(int most, int start);
    int workers() const { return size_[at_]; }
    // after a step with the host; true: workers() changed
    bool step(double with_us, double without_us);
    static constexpr int kBlock = 24;     // steps
    static constexpr double kBetter = 0.98;

private:
    std::vector<int> size_;
    std::vector<double> cost_;            // time with the host / without, smoothed; 0: not known
    int home_ = 0, at_ = 0, side_ = 1, rest_ = 1, blocks_ = 0, steps_ = 0;  // rest_: blocks at home before the next try
    double with_ = 0, without_ = 0;
};

}  // namespace fc_host
