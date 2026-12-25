// The pictures of a GENI request, for units whose engine reads them itself: the server's file (serve/ds_pictures.py: "DSI1", int32 count, then per picture int64 start, int32 width, int32 height,
// RGB bytes). Each picture's run of places in the prompt becomes content ids, by which kept chats tell pictures apart; its rows come from the unit's encoder. The unit's pictures.hpp, which
// serve_loop_tmp.cpp includes (FC_PICTURES), says what is the model's own:
//   struct Kind {
//       static constexpr int kPlace, kWidth, kEdge;          // the id of a picture's places; numbers of a row; tokens of the picture before its places, and as many behind them
//       static bool size(int w, int h);                      // the encoder takes this size
//       static int places(int w, int h);
//       static bool edges(const int* first, int n);          // ids around the places, first: the picture's first token
//       static bool encode(const uint8_t* rgb, int w, int h, int n, std::vector<uint16_t>& rows, std::string& err);
//   };
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

template <class Kind> struct UnitPictures {
    static constexpr int kRow = 1 << 30;         // engine: ids from here on are picture rows
    std::vector<uint16_t> rows;
    std::vector<int> rope;
    int n_rows = 0, delta = 0;

    template <class Opts> bool load(const std::string& path, const Opts&, std::vector<int>& ids, std::string& err) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "the pictures' file cannot be read"; return false; }
        const bool ok = read(f, ids, err);
        std::fclose(f);
        if (!ok) return false;
        for (int id : ids) if (id == Kind::kPlace) { err = "the prompt and its images do not match"; return false; }
        if (!ids.empty() && ids.back() >= kRow) { err = "the prompt cannot end in an image"; return false; }
        return true;
    }

private:
    struct Kept { uint64_t hash; std::vector<uint16_t> rows; };
    bool read(std::FILE* f, std::vector<int>& ids, std::string& err) {
        static std::deque<Kept> kept;            // a chat sends its pictures again with every turn: the newest 8
        char magic[4];
        int32_t count = 0;
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "DSI1", 4) || std::fread(&count, 4, 1, f) != 1 || count < 1 || count > 4096) {
            err = "the pictures' file cannot be read";
            return false;
        }
        int64_t from = 0;
        for (int k = 0; k < count; ++k) {
            int64_t start = 0;
            int32_t w = 0, h = 0;
            if (std::fread(&start, 8, 1, f) != 1 || std::fread(&w, 4, 1, f) != 1 || std::fread(&h, 4, 1, f) != 1 || !Kind::size(w, h)) {
                err = "the pictures' file is damaged";
                return false;
            }
            std::vector<uint8_t> rgb((size_t) w * (size_t) h * 3);
            if (std::fread(rgb.data(), 1, rgb.size(), f) != rgb.size()) { err = "the pictures' file is damaged"; return false; }
            const int n = Kind::places(w, h);
            const int64_t first = start + Kind::kEdge, end = first + n + Kind::kEdge;
            bool fits = n > 0 && start >= from && end <= (int64_t) ids.size() && Kind::edges(ids.data() + start, n);
            for (int64_t i = first; fits && i < first + n; ++i) fits = ids[(size_t) i] == Kind::kPlace;
            if (!fits) { err = "the prompt and its images do not match"; return false; }
            uint64_t x = 1469598103934665603ull ^ ((uint64_t) (uint32_t) w << 32 | (uint32_t) h);
            for (uint8_t b : rgb) x = (x ^ b) * 1099511628211ull;
            for (int i = 0; i < n; ++i) {        // splitmix64
                uint64_t y = x + (uint64_t) i * 0x9E3779B97F4A7C15ull;
                y = (y ^ (y >> 30)) * 0xBF58476D1CE4E5B9ull;
                y = (y ^ (y >> 27)) * 0x94D049BB133111EBull;
                ids[(size_t) (first + i)] = kRow | (int) ((y ^ (y >> 31)) & (uint64_t) (kRow - 1));
            }
            auto it = std::find_if(kept.begin(), kept.end(), [&](const Kept& q) { return q.hash == x; });
            if (it == kept.end()) {
                Kept q{x, {}};
                if (!Kind::encode(rgb.data(), w, h, n, q.rows, err)) { err = "the picture could not be read: " + err; return false; }
                if (q.rows.size() != (size_t) n * Kind::kWidth) { err = "the prompt and its images do not match"; return false; }
                if (kept.size() >= 8) kept.pop_back();
                kept.push_front(std::move(q));
                it = kept.begin();
            }
            rows.insert(rows.end(), it->rows.begin(), it->rows.end());
            n_rows += n, from = end;
        }
        return true;
    }
};
