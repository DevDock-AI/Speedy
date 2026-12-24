// The pictures of a request for Muse (../unit/pictures.hpp), already in the size the encoder takes: <|image_start|>, one <|patch|> per 28 x 28 pixels, <|image_end|>; rows (fp16) from muse_vision.
// The 8 kept pictures are at most 55 MB each.
#pragma once
#include "../unit/pictures.hpp"
#include "setup.h"

struct MusePictures {
    static constexpr int kStart = 200080, kEnd = 200081, kPlace = 200092, kCell = 28, kMost = 4096, kWidth = 6656, kEdge = 1;
    static bool size(int w, int h) { return w >= kCell && h >= kCell && w % kCell == 0 && h % kCell == 0 && (int64_t) (w / kCell) * (h / kCell) <= kMost; }
    static int places(int w, int h) { return w / kCell * (h / kCell); }
    static bool edges(const int* first, int n) { return first[0] == kStart && first[n + 1] == kEnd; }
    static bool encode(const uint8_t* rgb, int w, int h, int, std::vector<uint16_t>& rows, std::string& err) { return muse_vision(rgb, w, h, rows, err); }
};
using Pictures = UnitPictures<MusePictures>;
