// metal/src/engine/full_layers.h - which expert layers are kept whole in the arena, and which of a window's host turns
// that makes unnecessary (STRATA_METAL_FULL_LAYERS=1, off by default).  Plain arithmetic, tested without a Mac
// (metal/tests/full_layers_test.cpp).
//
// A streaming decode window stops after every layer's router so that the host can put missing experts in place.  A
// layer whose experts are ALL in the arena can never miss, so its stop does nothing.  When the arena holds nearly every
// expert, the few that do not fit are better taken from one or two layers than spread over all of them: the other
// layers are then whole, are never evicted from while decoding, and the GPU runs through them without waiting.
// No value changes: the kernels read the same expert bytes, only the waits go.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::metal_engine {

// Slots of a size class left to the layers that are not whole: a window's experts of one layer (8 rows x 8, pinned
// while the GPU reads them) plus the read-ahead in flight.
constexpr int kFullReserve = 192;
// Below this share of a class's experts in the arena, taking the gap from few layers costs more reads than it saves
// stops (replay of a 44,655-window routing trace: 99% held 0.4 misses a window against 0.7, 96% held 2.3 against 0.9).
constexpr double kFullMinShare = 0.98;

/// The layers to keep whole.  cls[l]: the size class of layer l; slots[c]: the usable slots of class c; ne: the experts
/// per layer.  In each class the last layers give way.
inline std::vector<uint8_t> full_targets(const std::vector<int>& cls, const std::vector<int>& slots, int ne,
                                         int reserve = kFullReserve, double min_share = kFullMinShare) {
    std::vector<uint8_t> target(cls.size(), 0);
    for (size_t c = 0; c < slots.size(); ++c) {
        int layers = 0;
        for (int k : cls) layers += k == (int) c;
        if (layers == 0) continue;
        const int need = layers * ne;
        int whole = layers;
        if (slots[c] < need) {
            if ((double) slots[c] < min_share * need) continue;   // too small: this class stays as it was
            whole = slots[c] > reserve ? (slots[c] - reserve) / ne : 0;
        }
        for (size_t l = 0; l < cls.size() && whole > 0; ++l)
            if (cls[l] == (int) c) { target[l] = 1; --whole; }
    }
    return target;
}

/// The stops a window still needs.  cuts[s]: the dispatch index of stop s; cut_l[s]: its layer (empty: s itself);
/// whole[l]: layer l can not miss.  A stop stays when its layer may miss, or - with `ahead` - when the next layer may,
/// because the read-ahead for that layer starts there.
inline void needed_cuts(const std::vector<int>& cuts, const std::vector<int>& cut_l, const std::vector<uint8_t>& whole,
                        bool ahead, std::vector<int>& out_cuts, std::vector<int>& out_l) {
    out_cuts.clear();
    out_l.clear();
    auto misses = [&](int l) { return l >= 0 && (size_t) l < whole.size() && !whole[(size_t) l]; };
    for (size_t s = 0; s < cuts.size(); ++s) {
        const int l = cut_l.empty() ? (int) s : cut_l[s];
        if ((size_t) l < whole.size() && !misses(l) && !(ahead && misses(l + 1))) continue;
        out_cuts.push_back(cuts[s]);
        out_l.push_back(l);
    }
}

}  // namespace strata::metal_engine
