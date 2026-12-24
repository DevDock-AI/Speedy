// Where every value lies on the cards: weights, INT8 inputs, K/V, queries, all in the order in which the tensor cores take them. No CUDA: tests/fastcore/muse_kernels_test.cpp compiles it.
//
// Products run on INT8 tensor cores (mma m16n8k32): 16 rows of inputs times 8 rows of weights over 32 columns. Of 32 lanes, lane 4 r + q has
//   inputs  a[0], a[2]: row r, a[1], a[3]: row r + 8; bytes 4 q .. 4 q + 3 of the first 16 columns (a[0], a[1]) and of the last 16 (a[2], a[3])
//   weights b[0], b[1]: row r of the 8, bytes 4 q .. of the first and the last 16 columns;   result c[0], c[1]: input row r, weight rows 2 q, 2 q + 1; c[2], c[3]: input row r + 8
// Attention uses fp16 (mma m16n8k16): the same with 16 columns, two per register.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "arith.h"
#include "kv_plan.h"

namespace muse {
// ---- 4-bit weights: 8 rows by 64 columns are 256 bytes, row after row of 32 bytes as in the file. A lane takes 8 of them: columns 16 q .. 16 q + 15 of a row. The even columns of 4 bytes
// (low nibbles) and the odd ones (high) become a register each, so "the first 16 columns" of a product are the even ones. Scales: 8 rows of a group, {scale, offset} fp16
constexpr size_t w_bytes(long long N, int K) { return (size_t) N * (size_t) K / 2; }
constexpr size_t s_bytes(long long N, int K) { return (size_t) N * (size_t) (K / WGRP) * 4; }
// rows [r0, r1) of a part of a matrix (row strides of the file in bytes, the part's first column already added) -> rows from n0 of a matrix of K columns
inline void pack_rows(uint8_t* W, uint16_t* S, int n0, int K, const uint8_t* w, size_t wrow, const uint16_t* s, const uint16_t* o, size_t srow, int r0, int r1) {
    const int KB = K / 64, G = K / WGRP;
    for (int r = r0; r < r1; r++) {
        const size_t n = (size_t) (n0 + r - r0), t = n / 8, l = n % 8;
        for (int b = 0; b < KB; b++) std::memcpy(W + (t * (size_t) KB + (size_t) b) * 256 + l * 32, w + (size_t) r * wrow + (size_t) b * 32, 32);
        for (int g = 0; g < G; g++) S[((t * (size_t) G + (size_t) g) * 8 + l) * 2] = s[(size_t) r * srow + (size_t) g], S[((t * (size_t) G + (size_t) g) * 8 + l) * 2 + 1] = o[(size_t) r * srow + (size_t) g];
    }
}
// ---- INT8 inputs: slices of 512 rows, each with its codes, a scale per row, sums of the codes per group. 16 rows by 64 columns are 1,024 bytes, 32 per lane: {a[0..3]} of the first product, of the second
constexpr int SL = 512;
// The order that keeps the places between the cards safe (two sets in turn, no tags): B may fill the set of number t only when A has emptied it, which was with number t - 2. B knows it from codes that A
// sent in a kernel after that one. A program that breaks this is stopped here, before anything is launched
struct GiveOrder {
    unsigned given = 0, read = 0, empty = 0;
    unsigned give() {
        if (given != read) throw std::logic_error("two sums of card 2 without an add on card 1 between them");
        if (given > empty + 1) throw std::logic_error("card 2 would write sums before it knows that card 1 took the older ones");
        return ++given;
    }
    void add(unsigned t, bool reads, bool codes) {      // a k_add: reads the sums of number t; codes: B has a k_take for what it sends
        if (codes) empty = read;
        if (reads) { if (t != given || t == read) throw std::logic_error("card 1 reads other sums than card 2 sent"); read = t; }
    }
};
struct Stopped : std::runtime_error { using std::runtime_error::runtime_error; };
// An engine is dead after an error that leaves kernels running or numbers between the cards: the next step could take an old number for a new one. busy: something was launched and the cards were not seen idle since
struct Fault {
    bool dead = false, busy = false;
    template <class F> auto guard(const F& f) {
        try { return f(); }
        catch (const Stopped&) { dead = true; throw; }
        catch (...) { if (busy) dead = true; throw; }
    }
};
struct Q {
    char* p = nullptr; int K = 0;
    MUSE_HD static size_t slice_bytes(int K) { return (size_t) SL * (size_t) (K + 4 + K / WGRP * 4); }
    MUSE_HD Q slice(int i) const { return Q{p + (size_t) i * slice_bytes(K), K}; }
    MUSE_HD char* at(int row) const { return p + (size_t) (row / SL) * slice_bytes(K); }
    MUSE_HD signed char* codes(int row) const { return (signed char*) at(row); }
    MUSE_HD float* sx(int row) const { return (float*) (at(row) + (size_t) SL * (size_t) K) + row % SL; }
    MUSE_HD float* gs(int row) const { return (float*) (at(row) + (size_t) SL * (size_t) (K + 4)) + (size_t) (row % SL) * (size_t) (K / WGRP); }
};
MUSE_HD size_t code_at(int row, int k, int K) {             // row of the slice
    const int c = k % 64, q = c / 16, step = c / 8 % 2, odd = c & 1, j = c % 8 / 2;
    return ((size_t) (row / 16) * (size_t) (K / 64) + (size_t) (k / 64)) * 1024 + (size_t) (((row % 8) * 4 + q) * 32 + (step * 4 + odd * 2 + row % 16 / 8) * 4 + j);
}
// ---- attention. A page of 64 positions: keys in tiles of 8 positions by 16 values, values in tiles of 16 positions by 8, 4 numbers per lane. 16 positions are 2,048 numbers in one piece in both
MUSE_HD int k_at(int t, int d) { return (t / 8 * 8 + d / 16) * 128 + ((t % 8) * 4 + d % 8 / 2) * 4 + d / 8 % 2 * 2 + d % 2; }
MUSE_HD int v_at(int t, int d) { return (t / 16 * 16 + d / 8) * 128 + ((d % 8) * 4 + t % 8 / 2) * 4 + t / 8 % 2 * 2 + t % 2; }
MUSE_HD int q_at(int h, int d) { return d / 16 * 256 + ((h % 8) * 4 + d % 8 / 2) * 8 + (d / 8 % 2 * 2 + h / 8) * 2 + d % 2; }      // the 16 queries of a K/V head: 2,048 numbers
constexpr int QN = 16 * HD;                    // numbers of the 16 queries
// parts of a sum over positions: always the same positions, whatever the step. Global: 8 pages, from 32,768 on 16, from 262,144 on 64 (a chat of 1M has 480 parts); window layers: 4
MUSE_HD int part_of(int page, bool window) { return window ? page / 4 : page < 512 ? page / 8 : page < 4096 ? 64 + (page - 512) / 16 : 288 + (page - 4096) / 64; }
MUSE_HD int part_page(int c, bool window) { return window ? c * 4 : c < 64 ? c * 8 : c < 288 ? 512 + (c - 64) * 16 : 4096 + (c - 288) * 64; }
constexpr int SLOT = 16 * (HD + 4);            // numbers of a part's result: 16 queries by 128 sums and their weight
// a page of the pool: [global layer][head][K, V] {codes [64][64 bytes], {scale, offset} [64][4]}
constexpr int KV_PART = PAGE * (HD / 2 + 4 * 4);
static_assert(2 * KV_PART == PAGE * KV_ROW, "a page's size");
// rings: [seat][window layer][head][K, V][130 pieces of 16 positions][2,048 bf16]
constexpr int CHAT_LAYOUT = 2;                 // number of the order in which a chat's copy holds its K/V: raised with every change, copies of another number are read again. 2: the drafter's values in tiles
constexpr int PIECES = RING / 16;
static_assert(RING % 16 == 0 && RING >= WIN + 31, "rows of a step do not overwrite what they read");
constexpr int SIDE_W = HD * 2, SIDE_G = HD / 2 + 4 * 4;      // K or V of a head for a row of a tree of drafts, as it lies beside the chats
constexpr size_t SIDE_BYTES(int heads) { return (size_t) 32 * (size_t) heads * 2 * (size_t) (NLOC * SIDE_W + NGLOB * SIDE_G); }     // window layers first
constexpr int LINP = (WIN + 2048) / 16 + 8;    // the same for a prompt piece: a straight buffer from a multiple of 64 on
constexpr size_t LIN_BYTES(int heads) { return (size_t) heads * 2 * LINP * 2048 * 2; }
MUSE_HD int loc_of(int l) { return l - (l + 1) / 4; }       // number of a window layer among them
}  // namespace muse
