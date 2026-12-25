// The processor's part of the experts (host_experts.hpp) without a card: this program plays the card's side of HostExchange.
//   the 6-bit kernels against weights in the open: groups packed here by the card's own order (repack_w4, k_i6_hi)
//   the fast kernel's whole numbers and products bit for bit the plain ones'
//   the same sums with 1, 2, 5 and more workers, for every number of groups and rows; nothing written outside
//   long runs of posts, also after pauses in which the workers fall asleep
//   the share rule
// host_experts_test --time [FILE] [plain]: how long a group takes here with its bytes from main memory, no checks
#include "../../src/fastcore/host_experts.hpp"

#include "speedy/fastcore/os.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

static int bad = 0;
#define EXPECT(c) do { if (!(c)) { if (bad++ < 20) printf("line %d: %s\n", __LINE__, #c); } } while (0)

using namespace fc_host;

// 0.5 to 1 times 2^-power, as a 16-bit float and as its value
static uint16_t half(std::mt19937& rng, int power, float& value) {
    const uint32_t m = rng() % 1024;
    value = std::ldexp((float)(1024 + m), -11 - power);
    return (uint16_t)((14 - power) << 10 | m);
}

// one group: weights in the open and the bytes the card's loader makes of them
struct Group {
    int width;
    std::vector<int8_t> gate, up, down;       // [unit][column], [unit][column], [output][unit]: -32 to 31
    std::vector<float> gate_s, up_s, down_s;  // [unit][column / 128] twice, [output]
    std::vector<uint32_t> bytes;

    // a matrix of rows x columns to low nibbles and high bits. tile rows g and g + 8 share a byte
    template <class At>
    static void pack(int rows, int columns, uint32_t* low, uint32_t* high, At at) {
        const int chunks = columns / 64;
        for (int r = 0; r < rows / 16; r++)
            for (int c = 0; c < chunks; c++)
                for (int lane = 0; lane < 32; lane++)
                    for (int j = 0; j < 4; j++) {
                        const int g = lane >> 2, t = lane & 3, row = r * 16 + g, k = c * 64 + j * 16 + 2 * t;
                        const int code[8] = {at(row, k), at(row + 8, k), at(row, k + 8), at(row + 8, k + 8), at(row, k + 1), at(row + 8, k + 1), at(row, k + 9), at(row + 8, k + 9)};
                        const size_t u = ((size_t)r * chunks + c) * 32 + lane;
                        static constexpr int pb[4] = {0, 2, 12, 14};
                        for (int n = 0; n < 8; n++) {
                            low[4 * u + j] |= (uint32_t)(code[n] & 15) << (4 * n);
                            high[2 * u + (j >> 1)] |= (uint32_t)(code[n] >> 4) << ((j & 1) == 0 ? (n < 4 ? 4 + 2 * n : 20 + 2 * (n - 4)) : pb[n & 3] + 16 * (n >> 2));
                        }
                    }
    }
    Group(int w, std::mt19937& rng) : width(w) {
        const auto fill = [&](std::vector<int8_t>& v, size_t n) { v.resize(n); for (auto& x : v) x = (int8_t)((int)(rng() % 64) - 32); };
        fill(gate, (size_t)kSlice * w), fill(up, (size_t)kSlice * w), fill(down, (size_t)kSlice * w);
        const size_t gq = (size_t)kSlice * w, gs = (size_t)2 * kSlice * (w / 128) * 2, dq = (size_t)w * kSlice / 2, ds = (size_t)w * 2;
        bytes.assign(kForm6Reference.bytes(w) / 4, 0);
        char* b = (char*)bytes.data();
        EXPECT(gq + gs + dq + ds + gq / 2 + dq / 2 == bytes.size() * 4);
        // gate and up: 16-row tiles of 8 gate and 8 up rows
        pack(2 * kSlice, w, (uint32_t*)b, (uint32_t*)(b + gq + gs + dq + ds), [&](int row, int k) {
            const int unit = row / 16 * 8 + row % 8;
            return (row % 16 < 8 ? gate : up)[(size_t)unit * w + k] + 32;
        });
        pack(w, kSlice, (uint32_t*)(b + gq + gs), (uint32_t*)(b + gq + gs + dq + ds + gq / 2), [&](int row, int k) { return down[(size_t)row * kSlice + k] + 32; });
        gate_s.resize((size_t)kSlice * w / 128), up_s.resize(gate_s.size()), down_s.resize(w);
        uint16_t* s = (uint16_t*)(b + gq);
        for (int row = 0; row < 2 * kSlice; row++)
            for (int q = 0; q < w / 128; q++) {
                float v;
                s[(size_t)(row / 16 * (w / 128) + q) * 16 + row % 16] = half(rng, 7, v);
                (row % 16 < 8 ? gate_s : up_s)[(size_t)(row / 16 * 8 + row % 8) * (w / 128) + q] = v;
            }
        s = (uint16_t*)(b + gq + gs + dq);
        for (int row = 0; row < w; row++) s[row] = half(rng, 6, down_s[row]);
    }
};

// what the pool must give, in doubles, straight from the weights and the card's rows
static double value(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1024.0 + m, e - 25) : std::ldexp((double)m, -24);
    return h & 0x8000 ? -v : v;
}
static void in_the_open(const std::vector<const Group*>& groups, const HostExchange& e, int width, std::vector<double>& sum) {
    sum.assign((size_t)kRows * width, 0);
    std::vector<double> x((size_t)kRows * width);
    for (int r = 0; r < e.rows; r++) for (int k = 0; k < width; k++) x[(size_t)r * width + k] = value(e.x[r][card_place(k)]) * 16;
    for (size_t g = 0; g < groups.size(); g++)
        for (int r = 0; r < e.rows; r++) {
            if (e.weight[g][r] == 0.f) continue;
            const Group& G = *groups[g];
            double act[kSlice];
            for (int u = 0; u < kSlice; u++) {
                double a[2] = {0, 0};
                for (int k = 0; k < width; k++) {
                    a[0] += x[(size_t)r * width + k] * G.gate[(size_t)u * width + k] * G.gate_s[(size_t)u * (width / 128) + k / 128];
                    a[1] += x[(size_t)r * width + k] * G.up[(size_t)u * width + k] * G.up_s[(size_t)u * (width / 128) + k / 128];
                }
                act[u] = a[0] / (1 + std::exp(-a[0])) * a[1] * e.weight[g][r];
            }
            for (int c = 0; c < width; c++) {
                double v = 0;
                for (int u = 0; u < kSlice; u++) v += act[u] * G.down[(size_t)c * kSlice + u] * G.down_s[c];
                sum[(size_t)r * width + c] += v;
            }
        }
}
// both kernels on the same numbers
static void kernels(int width) {
    std::mt19937 rng(11);
    const Group group(width, rng);
    const char* from = (const char*)group.bytes.data();
    const int parts = width / 128;
    std::vector<uint16_t> card((size_t)kRows * width);
    for (auto& v : card) v = (uint16_t)((rng() & 0x83ff) | (rng() % 14) << 10);
    std::fill_n(card.begin() + 128, 128, (uint16_t)0);
    struct Side {
        std::vector<int16_t> x, act;
        std::vector<float> scale, gate_up, act_scale, sum;
        std::vector<int> total, act_total;
    } side[2];
    const int rows[kRows] = {0, 2, 3, 5, 7, 1, 4, 6};
    for (int n = 1; n <= kRows; n++) {
        for (int s = 0; s < 2; s++) {
            const Form& f = s ? kForm6Avx2 : kForm6Reference;
            Side& a = side[s];
            a.x.assign((size_t)kRows * width, 0), a.scale.assign((size_t)kRows * parts, 0), a.total.assign((size_t)kRows * parts, 0);
            a.gate_up.assign((size_t)kRows * 2 * kSlice, 7.f), a.act.assign((size_t)kRows * kSlice, 0), a.act_scale.assign(kRows, 0), a.act_total.assign(kRows, 0);
            a.sum.assign((size_t)kRows * width, 0.5f);
            for (int r = 0; r < kRows; r++) f.rows_in(&card[(size_t)r * width], width, &a.x[(size_t)r * width], &a.scale[(size_t)r * parts], &a.total[(size_t)r * parts]);
            f.gate_up(from, width, {a.x.data(), width, a.scale.data(), a.total.data(), parts}, rows, n, 8, 120, a.gate_up.data());
        }
        EXPECT(side[0].x == side[1].x && side[0].scale == side[1].scale && side[0].total == side[1].total && side[0].gate_up == side[1].gate_up);
        const std::vector<float> in = side[0].gate_up;
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < n; i++)
                (s ? kForm6Avx2 : kForm6Reference).activations(&in[(size_t)i * 2 * kSlice], &in[(size_t)i * 2 * kSlice + kSlice], 0.3f, &side[s].act[(size_t)i * kSlice], &side[s].act_scale[i], &side[s].act_total[i]);
        for (int i = 0; i < n; i++) EXPECT(std::fabs(side[0].act_scale[i] / side[1].act_scale[i] - 1) < 1e-6f);
        for (int i = 0; i < n * kSlice; i++) EXPECT(std::abs(side[0].act[i] - side[1].act[i]) <= 1);
        side[1].act = side[0].act, side[1].act_scale = side[0].act_scale, side[1].act_total = side[0].act_total;
        for (int s = 0; s < 2; s++) {
            Side& a = side[s];
            float* to[kRows];
            for (int i = 0; i < n; i++) to[i] = &a.sum[(size_t)i * width + 32];
            (s ? kForm6Avx2 : kForm6Reference).down(from, width, {a.act.data(), kSlice, a.act_scale.data(), a.act_total.data(), 1}, n, 32, width - 16, to);
        }
        EXPECT(side[0].sum == side[1].sum && side[0].sum[31] == 0.5f && side[0].sum[width - 16] == 0.5f);
    }
}

static void fill(HostExchange& e, int width, int groups, int rows, int in_store, std::mt19937& rng) {
    e.groups = groups, e.rows = rows, e.layer = 3;
    for (int r = 0; r < rows; r++) {
        for (int k = 0; k < width; k++) e.x[r][k] = (uint16_t)((rng() & 0x83ff) | (3 + rng() % 5) << 10);
    }
    for (int g = 0; g < groups; g++) {
        e.group[g] = (int)(rng() % in_store);
        for (int r = 0; r < kRows; r++) e.weight[g][r] = r < rows && rng() % 3 ? (float)(1 + rng() % 100) / 200 : 0.f;
        e.weight[g][rng() % rows] = 0.25f;
    }
}
static void post_and_wait(HostExchange& e) {
    const unsigned q = e.posted + 1;
    std::atomic_ref<unsigned>(e.posted).store(q, std::memory_order_release);
    while (std::atomic_ref<unsigned>(e.done).load(std::memory_order_acquire) != q) std::this_thread::yield();
}

static void sums(const Form& form, int width) {
    std::mt19937 rng(5);
    std::vector<std::unique_ptr<Group>> store;
    for (int i = 0; i < 6; i++) store.push_back(std::make_unique<Group>(width, rng));
    const auto source = [&](int layer, int n) { EXPECT(layer == 3); return (const char*)store[n]->bytes.data(); };
    std::vector<std::unique_ptr<HostExchange>> sides;
    std::vector<std::unique_ptr<Pool>> pools;
    for (int workers : {1, 2, 5, 13}) {
        sides.push_back(std::make_unique<HostExchange>());
        memset((void*)sides.back().get(), 0, sizeof(HostExchange));
        pools.push_back(std::make_unique<Pool>(form, width, sides.back().get(), workers, source));
    }
    double worst = 0;
    for (int round = 0; round < 14; round++) {
        static constexpr int counts[14] = {1, 2, 3, 4, 5, 7, 8, 11, 16, 1, 6, 4, 20, 0};
        const int groups = counts[round], rows = 1 + round % kRows;
        HostExchange& a = *sides[0];
        fill(a, width, groups, rows, (int)store.size(), rng);
        std::vector<double> want;
        for (size_t p = 0; p < pools.size(); p++) {
            HostExchange& e = *sides[p];
            if (p) memcpy(e.group, a.group, sizeof a.group), memcpy(e.weight, a.weight, sizeof a.weight), memcpy(e.x, a.x, sizeof a.x),
                   e.groups = a.groups, e.rows = a.rows, e.layer = a.layer;
            for (auto& r : e.sum) std::fill(std::begin(r), std::end(r), 1234.f);
            post_and_wait(e);
            if (p) EXPECT(!memcmp(e.sum, a.sum, sizeof a.sum));  // bit for bit, whoever did the work
        }
        for (int r = 0; r < kRows; r++)
            for (int c = r < rows ? width : 0; c < kMaxWidth; c++) EXPECT(a.sum[r][c] == 1234.f);
        std::vector<const Group*> used;
        for (int g = 0; g < groups; g++) used.push_back(store[a.group[g]].get());
        in_the_open(used, a, width, want);
        double top = 0, off = 0;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < width; c++) top = std::max(top, std::fabs(want[(size_t)r * width + c])), off = std::max(off, std::fabs(want[(size_t)r * width + c] - a.sum[r][c]));
        if (groups) worst = std::max(worst, off / top);
        else EXPECT(off == 0);
    }
    printf("%s, width %d: at most %.2g of the largest sum away from the open computation\n", form.name, width, worst);
    EXPECT(worst < 1e-4);
}

static void many_posts() {
    std::mt19937 rng(9);
    const int width = 256;
    std::vector<std::unique_ptr<Group>> store;
    for (int i = 0; i < 4; i++) store.push_back(std::make_unique<Group>(width, rng));
    auto e = std::make_unique<HostExchange>();
    memset((void*)e.get(), 0, sizeof *e);
    e->posted = e->done = 0xfffffc00u;  // the counter goes over its end on the way
    Pool pool(*form_for(4), width, e.get(), 6, [&](int, int n) { return (const char*)store[n]->bytes.data(); });
    const auto look = [&] { return std::vector<float>(&e->sum[0][0], &e->sum[0][0] + (size_t)kRows * kMaxWidth); };
    fill(*e, width, 5, 3, 4, rng);
    post_and_wait(*e);
    const std::vector<float> first = look();
    long long groups = 5;
    for (int i = 0; i < 4000; i++) {
        e->groups = i % 5 == 4 ? 5 : i % 5;
        groups += e->groups;
        post_and_wait(*e);
        if (i % 5 == 4) EXPECT(look() == first);
        if (i % 1000 == 999) fc_os::nap_ms(80);  // everybody asleep
    }
    EXPECT(pool.stats().layers == 4001 && pool.stats().groups == groups && pool.stats().busy_us > 0);
    // fewer workers afterwards, same sums
    EXPECT(pool.settle(0, {0, 1, 2, 3}) > 0 && pool.workers() >= 1 && pool.workers() <= 6);
    fill(*e, width, 5, 3, 4, rng);
    post_and_wait(*e);
    const std::vector<float> few = look();
    for (int i = 0; i < 200; i++) {
        if (i % 50 == 0) fc_os::nap_ms(10), pool.stir();
        pool.use(1 + i * 7 % 6);  // as Crew changes them between steps
        post_and_wait(*e);
        EXPECT(look() == few);
    }
}

// A computer as the share rule sees it: what its layers and steps take with and without the host
struct Computer {
    const char* name;
    double link, pool, fixed, rest;      // us: per group over the link, per group of the pool, a layer's card part, a step's other work
    double stall = 0;                    // chance that another program holds up a layer's answer, by stall_us
    double stall_us = 0;
    int busy_from = 0, busy_to = 0;      // steps in which the pool takes ten times as long
    double missed = 25;                  // groups of a layer
};
// time written with the rule against without the host at all; on: share of the steps with the host
static double run(const Computer& c, int steps, bool always, double told_pool, double& on, int late = 1, int from = 0) {
    std::mt19937 rng(21);
    std::normal_distribution<double> noise(1, 0.04);
    constexpr int kLayers = 40;
    Shares s(told_pool, c.link, kLayers, always);
    double with = 0, without = 0, last = 0;
    std::vector<std::vector<Report>> waiting;  // a step's reports come one or more steps later
    long long hosted = 0;
    double pool_us = 0;
    for (int i = 0; i < steps; i++) {
        if ((int)waiting.size() >= late) {
            for (const Report& r : waiting.front()) s.seen(r);
            waiting.erase(waiting.begin());
        }
        const bool host = s.step(last, pool_us);
        const Rule rule = s.rule();
        const double pool = c.pool * (i >= c.busy_from && i < c.busy_to ? 10 : 1);
        const double factor = std::uniform_real_distribution<double>(0.3, 2)(rng);  // some steps miss much, others little
        double a = c.rest, b = c.rest;
        pool_us = 0;
        std::vector<Report> reports;
        double groups = 0;
        for (int li = 0; li < kLayers; li++) {
            const int missed = (int)std::poisson_distribution<int>(c.missed * factor)(rng);
            const double alone = (c.fixed + c.link * missed) * noise(rng);
            b += alone;
            if (!host) { a += alone; continue; }
            int take = rule.layers >> li & 1 ? std::min(missed, (int)(rule.base + rule.slope * (float)missed)) : 0;
            if (take < rule.at_least) take = 0;
            Report r{rule.stamp, missed, take, alone, alone};
            if (take) {
                const double answer = 3 + pool * take + (std::uniform_real_distribution<double>(0, 1)(rng) < c.stall ? c.stall_us : 0);
                r.card_us = (c.fixed + c.link * (missed - take)) * noise(rng);
                r.all_us = std::max(r.card_us, answer) + 2;
                pool_us += pool * take, groups += take;
            }
            a += r.all_us + 8;
            reports.push_back(r);
        }
        if (groups > 0) pool_us /= groups;
        waiting.push_back(reports);
        last = a;
        hosted += host;
        if (i >= from) with += a, without += b;
    }
    on = (double)hosted / steps;
    return with / without;
}
static void shares() {
    const Report r = Report::of(7ull << 56 | 500ull << 46 | 200ull << 36 | 1000ull << 18 | 2000ull);
    EXPECT(r.stamp == 7 && r.missed == 500 && r.taken == 200 && r.card_us == 64 && r.all_us == 128);
    const Computer good[] = {{"this one", 22.4, 11, 80, 8000}, {"8 cores", 22.4, 20, 80, 8000}, {"slow link", 45, 20, 80, 8000}, {"few misses", 22.4, 11, 60, 8000, 0, 0, 0, 0, 5}};
    const Computer poor[] = {{"4 slow cores", 22.4, 150, 80, 8000}, {"plain kernel", 22.4, 1000, 80, 8000}, {"nothing missed", 22.4, 11, 60, 8000, 0, 0, 0, 0, 0.4},
                             {"held up now and then", 22.4, 11, 80, 8000, 0.05, 6000}, {"held up seldom", 22.4, 20, 80, 8000, 0.01, 20000}, {"fast link", 6, 40, 80, 8000}};
    double on = 0;
    for (const Computer& c : good) {
        const double t = run(c, 4000, false, c.pool, on), always = run(c, 4000, true, c.pool, on), wrong = run(c, 4000, false, 40 * c.pool, on, 2);
        printf("  %-22s auto %.3f of the time without the host, always %.3f, told the workers are slow %.3f\n", c.name, t, always, wrong);
        EXPECT(t < 0.97 && t < always + 0.02 && wrong < 0.98);
    }
    for (const Computer& c : poor)
        for (const double told : {c.pool, c.pool / 20}) {  // (also when the trial at the start saw a quiet computer)
            const double t = run(c, 4000, false, told, on), reply = run(c, 400, false, told, on), late = run(c, 4000, false, told, on, 3);
            printf("  %-22s auto %.3f, in the first 400 steps %.3f, reports late %.3f, with the host %.0f %%\n", c.name, t, reply, late, 100 * on);
            EXPECT(t < 1.02 && reply < 1.02 && late < 1.02);
        }
    // another program takes the processor for a while: given way at once, and back afterwards
    Computer c{"busy for a while", 22.4, 11, 80, 8000, 0, 0, 1000, 3000};
    const double whole = run(c, 3000, false, 11, on, 1, 1000), after = run(c, 5000, false, 11, on, 1, 4000);
    printf("  busy for 2,000 steps: %.3f during it, %.3f after it\n", whole, after);
    EXPECT(whole < 1.02 && after < 0.8);
}

static void timing(const char* file, const char* which) {
    std::mt19937 rng(1);
    const size_t bytes = kForm6Reference.bytes(2048);
    // 3,000 groups, 1.8 GB: far more than any cache. From FILE if there is one (its bytes as they come), else made up
    const int n = 3000;
    char* memory = (char*)fc_os::mem_aligned((size_t)2 << 20, (size_t)n * bytes);
    if (const char* e = getenv("BIG_PAGES")) fc_os::mem_big_pages(memory, (size_t)n * bytes, atoi(e) != 0);  // (the engine has small ones)
    if (FILE* f = file ? fopen(file, "rb") : nullptr) {
        if (fread(memory, 1, n * bytes, f) != n * bytes) return (void)printf("%s is too short\n", file);
        fclose(f);
    } else for (size_t i = 0; i < n * bytes / 4; i++) ((uint32_t*)memory)[i] = rng();
    const Form& form = which && !strcmp(which, "plain") ? kForm6Reference : *form_for(4);
    for (int workers : {1, 8, 16, 31}) {
        auto e = std::make_unique<HostExchange>();
        memset((void*)e.get(), 0, sizeof *e);
        if (fc_os::processor_cores() <= workers) break;
        Pool pool(form, 2048, e.get(), workers, [&](int, int g) { return memory + (size_t)g * bytes; });
        printf("%s, %2d workers:", form.name, workers);
        for (int groups : {6, 12, 24})
            for (int rows : {1, 3}) {
                fill(*e, 2048, groups, 3, n, rng);
                double us = 0;
                const int rounds = workers == 1 ? 20 : 150;
                post_and_wait(*e);
                for (int i = 0; i < rounds; i++) {
                    for (int g = 0; g < groups; g++) {
                        e->group[g] = (int)(rng() % n);
                        for (int r = 0; r < kRows; r++) e->weight[g][r] = rows == 3 ? r < 3 : r == g % 3;
                    }
                    const double before = pool.stats().busy_us;
                    post_and_wait(*e);
                    us += pool.stats().busy_us - before;
                }
                us /= rounds * groups;
                printf("  %d groups %d rows %.1f us %.0f GB/s", groups, rows, us, (double)bytes / us / 1e3);
            }
        printf("\n");
    }
}

// Finds the best number of workers in noisy steps, stays there most of the time, and follows when the best one changes
static void crew() {
    std::mt19937 rng(5);
    std::normal_distribution<double> noise(0, 0.08);
    for (const int start : {2, 12, 28}) {
        Crew c(28, start);
        const auto cost = [](int n, int best) { return 0.5 * (1 + 0.12 * std::abs(std::log2((double)n / best))); };
        for (const int best : {8, 24}) {
            double sum = 0;
            for (int i = 0; i < 12000; i++) {
                const double v = cost(c.workers(), best);
                if (i >= 4000) sum += v / 8000;
                c.step(v * (1 + noise(rng)) * 10000, 10000);
            }
            if (sum > 1.03 * cost(best, best)) bad++, printf("crew from %d, best %d: %.3f of the best time\n", start, best, sum / cost(best, best));
        }
    }
    Crew one(1, 1);
    for (int i = 0; i < 100; i++) EXPECT(!one.step(1, 2) && one.workers() == 1);
    Shares forced(10, 20, 40, false, 0.88);
    EXPECT(forced.on() && forced.step(10000, 10) && std::fabs(forced.rule().slope - 0.88f) < 1e-6 && forced.rule().base == 0);
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "--time")) return timing(argc > 2 ? argv[2] : nullptr, argc > 3 ? argv[3] : nullptr), 0;
    std::vector<char> seen(64, 0);
    for (int k = 0; k < 64; k++) { EXPECT(place(k + 128) == 128 + place(k) && card_place(k + 64) == 64 + card_place(k)); seen[place(k)]++; }
    EXPECT(std::count(seen.begin(), seen.end(), 1) == 64);
    EXPECT(kForm6Reference.bytes(2048) == 602112 && form_for(4) == (has_avx2() ? &kForm6Avx2 : &kForm6Reference) && !form_for(0) && !form_for(5));
    sums(kForm6Reference, 2048);
    if (has_avx2()) {
        kernels(2048), kernels(2560);
        sums(kForm6Avx2, 2048), sums(kForm6Avx2, 2560);
    } else printf("no AVX2 here: the fast kernel is not tested\n");
    many_posts();
    shares();
    crew();
    EXPECT(fc_os::processor_cores() >= 1 && fc_os::processor_cores() <= (int)std::max(1u, std::thread::hardware_concurrency()));
    printf(bad ? "%d errors\n" : "ok\n", bad);
    return bad ? 1 : 0;
}
