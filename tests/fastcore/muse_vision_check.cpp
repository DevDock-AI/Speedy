// Runs the picture encoder of Muse on pictures from files, for comparison with the reference (bench: pics/compare.py). NAME.rgb: int32 w, int32 h, RGB bytes -> NAME.out: per stage a line
// "name rows width\n" and the numbers in fp32
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "vision.h"
int main(int n, char** a) {
    if (n < 5) { std::fprintf(stderr, "usage: %s MODEL DEVICE RUNS PICTURE.rgb...  (RUNS > 1: the times, no stages)\n", a[0]); return 2; }
    try {
        auto v = muse::open_vision(a[1], std::atoi(a[2]));
        const int runs = std::atoi(a[3]);
        for (int i = 4; i < n; i++) {
            const std::string name = a[i];
            std::FILE* f = std::fopen(name.c_str(), "rb");
            int32_t s[2] = {};
            if (!f || std::fread(s, 4, 2, f) != 2 || s[0] <= 0 || s[1] <= 0 || s[0] > 1 << 17 || s[1] > 1 << 17) throw std::runtime_error(name + " cannot be read");
            std::vector<uint8_t> rgb((size_t) s[0] * (size_t) s[1] * 3);
            if (std::fread(rgb.data(), 1, rgb.size(), f) != rgb.size()) throw std::runtime_error(name + " is too short");
            std::fclose(f);
            std::vector<uint16_t> rows, first;
            std::FILE* o = runs > 1 ? nullptr : std::fopen((name.substr(0, name.rfind('.')) + ".out").c_str(), "wb");
            auto put = [&](const char* what, const float* x, int r, int w) {
                 
                if (o) std::fprintf(o, "%s %d %d\n", what, r, w), std::fwrite(x, 4, (size_t) r * (size_t) w, o);
            };
            if (runs == 1) v->look = put;
            for (int k = 0; k < runs; k++) {
                v->encode(rgb.data(), s[0], s[1], rows);
                if (!k) first = rows;
                std::printf("%s %d x %d: %zu rows, %.1f ms, %.0f MB on the card, %s\n", name.c_str(), s[0], s[1], rows.size() / 6656, v->seconds * 1e3, (double) v->most_bytes / 1e6, rows == first ? "same bits" : "OTHER BITS");
                std::fflush(stdout);
                if (rows != first) return 1;
            }
            if (o) std::fprintf(o, "rows16 %zu 6656\n", rows.size() / 6656), std::fwrite(rows.data(), 2, rows.size(), o), std::fclose(o);
        }
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
