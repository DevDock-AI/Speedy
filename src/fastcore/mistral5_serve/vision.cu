// The model's vision tower (--mmproj) for the fast engine: the reader in picture_reader/, compiled into this part.  It holds no
// VRAM between two pictures; the card with more free memory works on one.
#define NC_MMPROJ_STB_IMPL
#include "picture_reader/nc_mmproj.hpp"

#include "setup.hpp"

static speedy::nemochonk::NcMmprojEncoder g_tower[2];

bool m5_vision_open(const std::string& mmproj, int width, std::string& err) {
    for (int r = 0; r < 2; ++r) if (!g_tower[r].load(mmproj, r, err)) return false;
    if (g_tower[0].config().projection_dim == width) return true;
    err = "the picture file belongs to another model";
    return false;
}
int m5_vision_tokens(int w, int h) { return g_tower[0].is_loaded() ? g_tower[0].rgb_tokens(w, h) : 0; }
bool m5_vision_encode(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& rows, int& n, std::string& err) {
    size_t f[2] = {0, 0}, t = 0;
    for (int r = 0; r < 2; ++r) { cudaSetDevice(r); cudaMemGetInfo(&f[r], &t); }
    const int first = f[1] > f[0];
    if (g_tower[first].encode_rgb(rgb, w, h, rows, n, err)) return true;
    rows.clear();
    std::string again;
    if (g_tower[1 - first].encode_rgb(rgb, w, h, rows, n, again)) return true;
    return false;
}
