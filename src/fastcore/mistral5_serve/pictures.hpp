// The pictures of a request for Mistral 5 (../unit/pictures.hpp): a run of [IMG], rows from the vision tower.
#pragma once
#include "../unit/pictures.hpp"
#include "setup.hpp"

struct M5Pictures {
    static constexpr int kPlace = 10, kWidth = 3072, kEdge = 0;
    static bool size(int w, int h) { return w >= 1 && h >= 1 && w <= 16384 && h <= 16384; }
    static int places(int w, int h) { return m5_vision_tokens(w, h); }
    static bool edges(const int*, int) { return true; }
    static bool encode(const uint8_t* rgb, int w, int h, int n, std::vector<uint16_t>& rows, std::string& err) {
        int got = 0;
        if (!m5_vision_encode(rgb, w, h, rows, got, err)) return false;
        if (got != n) rows.clear();              // (refused: the prompt has another number of places)
        return true;
    }
};
using Pictures = UnitPictures<M5Pictures>;
