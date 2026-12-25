// The processor's part of the experts: the plain kernel of the 6-bit form, the workers, the share rule (host_experts.hpp).
#include "host_experts.hpp"

#include "speedy/fastcore/os.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace fc_host {
namespace {

long long now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

float from_half(uint16_t h) {
    const uint32_t e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? (float)m * 0x1p-24f : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float)(m | 1024), (int)e - 25);
    return h & 0x8000 ? -v : v;
}
// 64 weights, at place(), of the rows g and g + 8 of a 16-row tile; at: the tile's 64 columns, in 128 words
void six_bits(const uint32_t* low, const uint32_t* high, size_t at, int g, int8_t w[2][64]) {
    for (int t = 0; t < 4; t++)
        for (int j = 0; j < 4; j++) {
            const size_t u = at * 32 + (size_t)g * 4 + t;
            const uint32_t lo = low[4 * u + j], hi = high[2 * u + (j >> 1)];
            for (int n = 0; n < 8; n++) {
                static constexpr int odd[4] = {0, 2, 12, 14};
                const int bit = j & 1 ? odd[n & 3] + 16 * (n >> 2) : n < 4 ? 4 + 2 * n : 20 + 2 * (n - 4);
                w[n & 1][place(16 * j + 2 * t + (n >> 2) + 8 * ((n >> 1) & 1))] = (int8_t)(((lo >> (4 * n)) & 15u) + (((hi >> bit) & 3u) << 4)) - 32;
            }
        }
}
int product(const int16_t* a, const int8_t* b) {
    int s = 0;
    for (int i = 0; i < 64; i++) s += a[i] * b[i];
    return s;
}
void six_gate_up(const char* group, int width, const Rows16& in, const int* rows, int n, int u0, int u1, float* out) {
    const Six at(width);
    const uint32_t *low = (const uint32_t*)group, *high = (const uint32_t*)(group + at.gate_high);
    const uint16_t* scales = (const uint16_t*)(group + at.gate_scales);
    const int parts = width / 128;
    for (int u = u0; u < u1; u++) {
        const int tile = u >> 3, g = u & 7;
        for (int i = 0; i < n; i++) out[i * 2 * kSlice + u] = out[(i * 2 + 1) * kSlice + u] = 0.f;
        for (int q = 0; q < parts; q++) {
            int8_t w[2][2][64];
            for (int c = 0; c < 2; c++) six_bits(low, high, ((size_t)tile * parts + q) * 2 + c, g, w[c]);
            const uint16_t* s = scales + ((size_t)tile * parts + q) * 16 + g;
            for (int i = 0; i < n; i++) {
                const int16_t* x = in.x + (size_t)rows[i] * in.stride + (size_t)q * 128;
                for (int k = 0; k < 2; k++) {
                    float& o = out[(size_t)(i * 2 + k) * kSlice + u];
                    o = std::fma((float)(product(x, w[0][k]) + product(x + 64, w[1][k])) * in.scale[rows[i] * in.parts + q], from_half(s[8 * k]), o);
                }
            }
        }
    }
}
void six_down(const char* group, int width, const Rows16& act, int n, int c0, int c1, float* const* sum) {
    const Six at(width);
    const uint32_t *low = (const uint32_t*)(group + at.down), *high = (const uint32_t*)(group + at.down_high);
    const uint16_t* scales = (const uint16_t*)(group + at.down_scales);
    for (int tile = c0 / 16; tile < c1 / 16; tile++)
        for (int g = 0; g < 8; g++) {
            int8_t w[2][2][64];
            for (int c = 0; c < 2; c++) six_bits(low, high, (size_t)tile * 2 + c, g, w[c]);
            for (int k = 0; k < 2; k++) {
                const int row = tile * 16 + g + 8 * k;
                for (int i = 0; i < n; i++) {
                    const int16_t* x = act.x + (size_t)i * act.stride;
                    float& o = sum[i][row - c0];
                    o = std::fma((float)(product(x, w[0][k]) + product(x + 64, w[1][k])) * act.scale[i], from_half(scales[row]), o);
                }
            }
        }
}
// 128 numbers as whole ones; at(k): where number k goes
template <class At>
void whole(const float* v, int16_t* x, float* scale, int* total, At at) {
    float largest = 0.f;
    for (int k = 0; k < 128; k++) largest = std::max(largest, std::fabs(v[k]));
    const float inverse = largest > 0.f ? kFull / largest : 0.f;
    *scale = largest > 0.f ? largest / kFull : 1.f;
    *total = 0;
    for (int k = 0; k < 128; k++) *total += x[at(k)] = (int16_t)std::lrint(v[k] * inverse);
}
void plain_rows_in(const uint16_t* card, int width, int16_t* x, float* scale, int* total) {
    for (int q = 0; q < width / 128; q++) {
        float v[128];
        for (int k = 0; k < 128; k++) v[k] = from_half(card[q * 128 + card_place(k)]);
        whole(v, x + q * 128, scale + q, total + q, place);
        scale[q] *= 16.f;
    }
}
void plain_activations(const float* gate, const float* up, float weight, int16_t* x, float* scale, int* total) {
    float v[kSlice];
    for (int u = 0; u < kSlice; u++) v[u] = std::clamp(gate[u] / (1.f + std::exp(-gate[u])) * up[u] * weight, -kMostActivation, kMostActivation);
    whole(v, x, scale, total, place);
}

constexpr uint64_t head(uint32_t job, int pieces) { return (uint64_t)job << 32 | (uint64_t)pieces << 16; }
// the next piece of this job, -1: none left, or another job already
int claim(std::atomic<uint64_t>& h, uint32_t job) {
    uint64_t v = h.load(std::memory_order_acquire);
    while ((uint32_t)(v >> 32) == job && (v & 0xffff) < ((v >> 16) & 0xffff))
        if (h.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return (int)(v & 0xffff);
    return -1;
}
size_t six_group_bytes(int width) { return Six(width).bytes; }   // a name of its own: MSVC takes no lambda in a constinit table
// the two flags the card shares: what was written before one is set is there for whoever has seen it
unsigned read_flag(unsigned& f) { return std::atomic_ref<unsigned>(f).load(std::memory_order_acquire); }
void set_flag(unsigned& f, unsigned v) { std::atomic_ref<unsigned>(f).store(v, std::memory_order_release); }
}  // namespace

constinit const Form kForm6Reference = {"6 bits, plain code", six_group_bytes, plain_rows_in, six_gate_up, plain_activations, six_down};
const Form* form_for(int weight_format) { return weight_format != 4 ? nullptr : has_avx2() ? &kForm6Avx2 : &kForm6Reference; }

Pool::Pool(const Form& form, int width, HostExchange* exchange, int workers, Source source)
    : form_(form), width_(width), ex_(exchange), source_(std::move(source)), from_(kMaxGroups), row_((size_t)kMaxGroups * kRows), row_n_(kMaxGroups),
      x_((size_t)kRows * width), x_scale_((size_t)kRows * (width / 128)), x_total_(x_scale_.size()), scratch_((size_t)kMaxGroups * kRows * kSlice * 2),
      act_((size_t)kMaxGroups * kRows * kSlice), act_scale_((size_t)kMaxGroups * kRows), act_total_(act_scale_.size()),
      down_out_(new float[(size_t)kMaxGroups * kRows * width]), open_(new std::atomic<int>[kMaxGroups]), ready_(new std::atomic<int>[kMaxGroups]) {
    workers = std::max(workers, 1);
    job_ = answered_ = read_flag(ex_->posted);
    active_ = workers;
    threads_.reserve(workers);
    for (int i = 0; i < workers; i++) threads_.emplace_back([this, i] { work(i); });
}
Pool::~Pool() {
    stop_ = true;
    active_ = 1 << 30;
    active_.notify_all();
    bell_.fetch_add(1);
    bell_.notify_all();
    for (std::thread& t : threads_) t.join();
}

void Pool::work(int index) {
    uint32_t job = job_.load();
    while (!stop_) {
        if (index == 0) {
            const unsigned post = wait_for_post(job);
            if (stop_) return;
            publish(job = post);
        } else {
            job = wait_for_job(job, index);
            if (stop_) return;
        }
        run_pieces(job);
    }
}
constexpr long long kLookNs = 3000000;  // so long after work or a bell a worker looks without a break: longer than between two layers
// The card cannot wake a thread. Within a step this one looks all the time: the card stands still until the sums are there. After
// that it naps 50 us at a time, after a second 1 ms, or until the bell of the next step
unsigned Pool::wait_for_post(unsigned last) {
    long long since = now_ns();
    uint32_t bell = bell_.load();
    for (unsigned looks = 1; !stop_.load(std::memory_order_relaxed); looks++) {
        if (const unsigned now = read_flag(ex_->posted); now != last && answered_.load(std::memory_order_acquire) == last) return now;
        fc_os::cpu_pause();
        if (looks % 256) continue;
        const long long now = now_ns();
        if (const uint32_t b = bell_.load(std::memory_order_relaxed); b != bell) bell = b, since = now;
        if (now - since > kLookNs) std::this_thread::sleep_for(std::chrono::microseconds(now - since < 1000000000 ? 50 : 1000)), looks = 255;
    }
    return last;
}
uint32_t Pool::wait_for_job(uint32_t last, int index) {
    for (;;) {
        const uint32_t bell = bell_.load();
        const long long since = now_ns();
        for (int n; index >= (n = active_.load()); active_.wait(n)) {}  // not needed (settle())
        for (unsigned looks = 1;; looks++) {
            if (const uint32_t now = job_.load(std::memory_order_acquire); now != last) return now;
            fc_os::cpu_pause();
            if (looks % 256 == 0 && now_ns() - since > kLookNs) break;
        }
        asleep_.fetch_add(1);
        if (stop_ || job_.load() != last) {
            asleep_.fetch_sub(1);
            return job_.load();
        }
        bell_.wait(bell);
        asleep_.fetch_sub(1);
        if (stop_) return last;
    }
}
void Pool::use(int workers) {
    active_ = std::clamp(workers, 1, (int)threads_.size());
    active_.notify_all();
}
void Pool::stir() {
    bell_.fetch_add(1);
    if (asleep_.load()) bell_.notify_all();
}

void Pool::publish(uint32_t job) {
    since_ns_ = now_ns();
    groups_ = std::clamp(ex_->groups, 0, kMaxGroups);
    rows_ = std::clamp(ex_->rows, 1, kRows);
    for (int r = 0; r < rows_; r++) form_.rows_in(ex_->x[r], width_, &x_[(size_t)r * width_], &x_scale_[(size_t)r * (width_ / 128)], &x_total_[(size_t)r * (width_ / 128)]);
    for (int g = 0; g < groups_; g++) {
        from_[g] = source_(ex_->layer, ex_->group[g]);
        int n = 0;
        for (int r = 0; r < rows_; r++) if (ex_->weight[g][r] != 0.f) row_[(size_t)g * kRows + n++] = r;
        row_n_[g] = n;
    }
    // Pieces as large as possible: each is read front to back, and what is read ahead over its end is lost. Four per worker, so that the
    // last ones end together. Down has half the bytes of gate and up
    for (cuts_ = 1; cuts_ < kSlice / 8 && groups_ * cuts_ * 3 / 2 < 4 * workers(); cuts_ *= 2) {}
    cuts_down_ = std::max(1, cuts_ / 2);
    slices_ = groups_ ? std::clamp(groups_ * rows_ / 8, 1, std::min(workers(), width_ / 128)) : 1;
    for (int g = 0; g < groups_; g++) open_[g].store(cuts_, std::memory_order_relaxed), ready_[g].store(-1, std::memory_order_relaxed);
    ready_n_.store(0, std::memory_order_relaxed);
    up_left_.store(groups_ * cuts_, std::memory_order_relaxed);
    down_left_.store(groups_ * cuts_down_, std::memory_order_relaxed);
    add_left_.store(slices_, std::memory_order_relaxed);
    times_[job % kTimedPosts] = {job, groups_, since_ns_, now_ns(), 0, 0};
    add_.store(head(job, groups_ ? 0 : slices_), std::memory_order_release);
    down_.store(head(job, 0), std::memory_order_release);
    up_.store(head(job, groups_ * cuts_), std::memory_order_release);
    job_.store(job);
    if (asleep_.load()) stir();
}

// Down of a group as soon as its activations are there, without waiting for the other groups; then the sums
void Pool::run_pieces(uint32_t job) {
    for (;;) {
        if (int p = claim(down_, job); p >= 0) {
            down_piece(p);
            if (down_left_.fetch_sub(1, std::memory_order_acq_rel) == 1) add_.store(head(job, slices_), std::memory_order_release);
        } else if ((p = claim(up_, job)) >= 0) {
            gate_up_piece(p);
            const int g = p / cuts_;
            if (open_[g].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                activations(g);
                ready_[ready_n_.fetch_add(1, std::memory_order_relaxed)].store(g, std::memory_order_release);
                down_.fetch_add((uint64_t)cuts_down_ << 16, std::memory_order_acq_rel);
            }
            if (up_left_.fetch_sub(1, std::memory_order_acq_rel) == 1) times_[job % kTimedPosts].up = now_ns();
        } else if ((p = claim(add_, job)) >= 0) {
            add_up(p);
            if (add_left_.fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            const long long now = now_ns();
            times_[job % kTimedPosts].done = now;
            layers_.fetch_add(1, std::memory_order_relaxed);
            groups_done_.fetch_add(groups_, std::memory_order_relaxed);
            busy_ns_.fetch_add(now - since_ns_, std::memory_order_relaxed);
            answered_.store(job, std::memory_order_release);
            set_flag(ex_->done, job);
            return;
        } else {
            const uint64_t a = add_.load(std::memory_order_acquire);
            if ((uint32_t)(a >> 32) != job || (a >> 16 & 0xffff) || job_.load(std::memory_order_relaxed) != job) return;  // nothing left to claim
            fc_os::cpu_pause();
        }
    }
}

void Pool::gate_up_piece(int piece) {
    const int g = piece / cuts_, units = kSlice / cuts_, u0 = piece % cuts_ * units, n = row_n_[g];
    const Rows16 in{x_.data(), width_, x_scale_.data(), x_total_.data(), width_ / 128};
    if (n) form_.gate_up(from_[g], width_, in, &row_[(size_t)g * kRows], n, u0, u0 + units, &scratch_[(size_t)g * kRows * kSlice * 2]);
}
void Pool::activations(int g) {
    for (int i = 0; i < row_n_[g]; i++) {
        const size_t at = (size_t)g * kRows + i;
        const float* gate = &scratch_[at * kSlice * 2];
        form_.activations(gate, gate + kSlice, ex_->weight[g][row_[at]], &act_[at * kSlice], &act_scale_[at], &act_total_[at]);
    }
}
void Pool::down_piece(int piece) {
    int g;
    while ((g = ready_[piece / cuts_down_].load(std::memory_order_acquire)) < 0) fc_os::cpu_pause();  // (its number is given out, about to be written)
    const int tiles = width_ / 16, part = piece % cuts_down_, c0 = part * tiles / cuts_down_ * 16, c1 = (part + 1) * tiles / cuts_down_ * 16;
    const size_t at = (size_t)g * kRows;
    float* to[kRows];
    for (int i = 0; i < row_n_[g]; i++) std::fill_n(to[i] = &down_out_[(at + i) * width_ + c0], c1 - c0, 0.f);
    const Rows16 act{&act_[at * kSlice], kSlice, &act_scale_[at], &act_total_[at], 1};
    if (row_n_[g]) form_.down(from_[g], width_, act, row_n_[g], c0, c1, to);
}
void Pool::add_up(int slice) {
    const int tiles = width_ / 16, c0 = slice * tiles / slices_ * 16, n = (slice + 1) * tiles / slices_ * 16 - c0;
    float sum[kRows][kMaxWidth];
    for (int r = 0; r < rows_; r++) std::fill_n(sum[r], n, 0.f);
    for (int g = 0; g < groups_; g++)
        for (int i = 0; i < row_n_[g]; i++) {
            const size_t at = (size_t)g * kRows + i;
            const float* from = &down_out_[at * width_ + c0];
            float* to = sum[row_[at]];
            for (int c = 0; c < n; c++) to[c] += from[c];
        }
    for (int r = 0; r < rows_; r++) memcpy(&ex_->sum[r][c0], sum[r], (size_t)n * 4);
}

PoolStats Pool::stats() const { return {layers_.load(), groups_done_.load(), (double)busy_ns_.load() / 1000}; }

double Pool::measure(int layer, const std::vector<int>& groups, int rows, int rounds) {
    ex_->layer = layer;
    ex_->groups = (int)std::min<size_t>(groups.size(), kMaxGroups);
    ex_->rows = rows = std::clamp(rows, 1, kRows);
    for (int g = 0; g < ex_->groups; g++) {
        ex_->group[g] = groups[g];
        for (int r = 0; r < kRows; r++) ex_->weight[g][r] = r < rows ? 0.1f : 0.f;
    }
    for (int r = 0; r < rows; r++)
        for (int k = 0; k < width_; k++) ex_->x[r][k] = (uint16_t)((k * 37 + r * 11) % 1024 | 8 << 10 | (k & 1) << 15);
    const PoolStats before = stats();
    for (int i = 0; i < rounds; i++) {
        const unsigned post = read_flag(ex_->posted) + 1;
        set_flag(ex_->posted, post);
        while (read_flag(ex_->done) != post) fc_os::cpu_pause();
    }
    const PoolStats after = stats();
    return (after.busy_us - before.busy_us) / (double)std::max(1LL, after.groups - before.groups);
}

double Pool::settle(int layer, const std::vector<int>& groups) {
    const int all = (int)threads_.size();
    int best = all;
    double least = 0;
    for (int n = all;; n = std::max(1, n - std::max(1, all / 6))) {
        active_ = n;
        double us = 0;
        for (int i = 0; i < 5; i++) {  // the median would need more: the best of five, as others disturb one or the other
            const double t = measure(layer, groups, 3, 2);
            us = i ? std::min(us, t) : t;
        }
        if (!least || us < 0.95 * least || (us <= 1.05 * least && n < best)) best = n;
        least = least ? std::min(least, us) : us;
        if (n == 1 || us > 1.5 * least) break;
    }
    active_ = best;
    active_.notify_all();
    return measure(layer, groups, 3, 4);
}

Shares::Shares(double pool_us, double link_us, int layers, bool always, double forced)
    : layers_(layers), always_(always || forced > 0), forced_(std::min(forced, 1.0)), link_guess_(link_us), pool_(std::max(pool_us, 0.1)), link_(link_us) {
    n_ = 8, missed_ = 10, time_ = 60 + 10 * link_us;  // a start, soon forgotten
    set_rule(false);
    on_ = always_;
    if (pool_ < 4 * link_) since_ = pause_;  // promising: the first step tries it
}
// Every second probe believes the workers fast, else slow ones would never be measured again. Both end at the same time when time_ - link_ * missed_ (the card's groups that are there) + link_ * card = pool_ * host
void Shares::set_rule(bool probe) {
    const double both = link_ + (probe && probes_ % 2 ? std::min(pool_, link_) : pool_), there = std::clamp(time_ - link_ * missed_, 0.0, 200.0);
    rule_.slope = (float)(link_ / both);
    rule_.base = (float)(there / both + shift_);
    if (always_) rule_.slope = std::max(rule_.slope, 0.125f);
    rule_.at_least = always_ ? 1 : (int)std::ceil(1.5 * kLaunches / link_);
    if (forced_ > 0) rule_.slope = (float)forced_, rule_.base = 0, rule_.at_least = 1;
    rule_.stamp = (unsigned)(steps_ & 255);
    rule_.layers = 0;
    const int every = probe ? 4 : 20;
    for (int li = 0; li < 64; li++) if (((li + steps_) % every == 0) == probe) rule_.layers |= 1ull << li;
}
void Shares::seen(const Report& r) {
    reports_++;
    if (r.taken > 0) {
        gain_ += without(r.missed) - r.all_us - kLaunches;
        sum_with_ += r.all_us, sum_without_ += std::max(without(r.missed), 1.0);
        taken_++;
        card_sum_ += r.card_us, taken_groups_ += r.taken;
        return;
    }
    gain_ -= kLaunches;
    n_ = std::min(n_ + 1, 100.0);
    const double d = r.missed - missed_, t = std::min(r.all_us, 20 * without(r.missed) + 1000) - time_, k = 1 / n_;
    missed_ += k * d;
    time_ += k * t;
    var_ = (1 - k) * (var_ + k * d * d);
    cov_ = (1 - k) * (cov_ + k * d * t);
    link_ = std::clamp((cov_ + 2 * link_guess_) / (var_ + 2), link_guess_ / 4, link_guess_ * 8);  // (all layers alike say nothing about a group)
}
bool Shares::step(double step_us, double pool_us) {
    steps_++, since_++;
    with_ = sum_with_, without_ = sum_without_;
    sum_with_ = sum_without_ = 0;
    step_us = std::clamp(step_us, 0.0, 200000.0);
    // Both share the memory: beside the workers the link is slower than alone, and link_ comes from layers without them. So the
    // share also follows who is done first
    if (on_ && pool_us > 0 && taken_ >= layers_ / 4) {
        const double ahead = (card_sum_ - pool_us * taken_groups_) / taken_ - kAnswer;  // us the host waits for the card, in the mean layer
        shift_ = std::clamp(shift_ + 0.1 * std::clamp(ahead, -100.0, 100.0) / (link_ + pool_), -8.0, 8.0);
    }
    card_sum_ = taken_groups_ = 0;
    if (pool_us > 0) pool_ += (on_ ? 0.2 : 1) * (std::min(pool_us, 50 * link_) - pool_);
    account_ = std::min(account_ + 0.01 * step_us + gain_, kMost);
    const double gain = gain_;
    const int reports = reports_, taken = taken_;
    gain_ = 0, reports_ = taken_ = 0;
    bool probe = false;
    if (always_) on_ = true;
    else if (on_) {
        if (reports && step_us > 0) share_ += 0.1 * (gain * layers_ / reports / step_us - share_);
        if (since_ == 1) share_ = 0.05;
        if (since_ > 256) pause_ = 16;
        if (account_ < 0 || share_ < 0.005) on_ = false, since_ = 0;
    } else if (waiting_) {
        if (taken || --waiting_ == 0) {
            waiting_ = 0;
            // the probe's layers against its time: worth 1.5 % of the step if all did it
            on_ = taken && (gain + (reports - taken) * kLaunches) / taken * layers_ > 0.015 * step_us;
            since_ = 0;
            if (!on_) pause_ = std::min(2 * pause_, 512);
        }
    } else if (since_ >= pause_ && account_ > 1000) probe = true, waiting_ = 4, probes_++;
    if (on_ || probe) set_rule(probe && !on_);
    return on_ || probe;
}

Crew::Crew(int most, int start) {
    for (const int n : {2, 4, 6, 8, 12, 16, 24, 32, 48, 64}) if (n < most) size_.push_back(n);
    size_.push_back(std::max(most, 1));
    cost_.assign(size_.size(), 0);
    while (home_ + 1 < (int)size_.size() && size_[home_] < start) home_++;
    at_ = home_;
}
bool Crew::step(double with_us, double without_us) {
    if (without_us <= 0 || size_.size() < 2) return false;
    with_ += with_us, without_ += without_us;
    if (++steps_ < kBlock) return false;
    const double c = with_ / without_;
    cost_[at_] = cost_[at_] ? 0.6 * cost_[at_] + 0.4 * c : c;
    with_ = without_ = steps_ = 0;
    const int was = at_;
    if (at_ != home_) {
        if (cost_[at_] < kBetter * cost_[home_]) home_ = at_, rest_ = 1;  // and on in this direction
        else side_ = -side_, rest_ = std::min(2 * rest_, 32);
        at_ = home_, blocks_ = 0;
    } else if (++blocks_ >= rest_) {
        if (home_ + side_ < 0 || home_ + side_ >= (int)size_.size()) side_ = -side_;
        at_ = home_ + side_;
    }
    return at_ != was;
}

}  // namespace fc_host
