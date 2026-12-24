// The pictures of a request (src/fastcore/unit/pictures.hpp) for the two units that use it, with encoders that only count: ids, rows, what is kept, and every refusal.
#include <filesystem>
#include <random>

#include "../../src/fastcore/unit/pictures.hpp"
#include "../../src/fastcore/mistral5_serve/setup.hpp"
#include "../../src/fastcore/muse_serve/setup.h"
namespace mistral {
#include "../../src/fastcore/mistral5_serve/pictures.hpp"
}
namespace muse_unit {
#include "../../src/fastcore/muse_serve/pictures.hpp"
}

static int bad = 0, seen = 0, encoded = 0;
static void chk(bool ok, const char* what) { seen++; if (!ok) bad++, std::printf("FAILED %s\n", what); }
int m5_vision_tokens(int w, int h) { return (w + 27) / 28 * ((h + 27) / 28); }
bool m5_vision_encode(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& rows, int& n, std::string& err) {
    if (rgb[0] == 255) { err = "too bright"; return false; }
    encoded++, n = m5_vision_tokens(w, h) + (rgb[0] == 254), rows.assign((size_t) n * 3072, rgb[0]);
    return true;
}
bool muse_vision(const uint8_t* rgb, int w, int h, std::vector<uint16_t>& rows, std::string& err) {
    if (rgb[0] == 255) { err = "too bright"; return false; }
    encoded++, rows.assign((size_t) (w / 28 * (h / 28) + (rgb[0] == 254)) * 6656, rgb[0]);
    return true;
}

struct Pic { int64_t start; int w, h; uint8_t value; };
struct Got { bool ok; std::string err; std::vector<int> ids; std::vector<uint16_t> rows; int n; };
template <class P> static Got ask(std::vector<int> ids, const std::vector<Pic>& v, size_t cut = 0, const char* magic = "DSI1") {
    static const std::string f = (std::filesystem::temp_directory_path() / ("pictures_test_" + std::to_string(std::random_device{}()))).string();
    std::FILE* o = std::fopen(f.c_str(), "wb");
    const int32_t n = (int32_t) v.size();
    std::fwrite(magic, 1, 4, o), std::fwrite(&n, 4, 1, o);
    for (auto& p : v) {
        const int32_t s[2] = {p.w, p.h};
        std::vector<uint8_t> rgb((size_t) std::max(p.w, 0) * (size_t) std::max(p.h, 0) * 3, p.value);
        std::fwrite(&p.start, 8, 1, o), std::fwrite(s, 4, 2, o), rgb.empty() ? 0 : std::fwrite(rgb.data(), 1, rgb.size(), o);
    }
    std::fclose(o);
    if (cut) std::filesystem::resize_file(f, std::filesystem::file_size(f) - cut);
    P p;
    Got g{};
    g.ok = p.load(f, 0, ids, g.err), g.ids = ids, g.rows = p.rows, g.n = p.n_rows;
    std::filesystem::remove(f);
    return g;
}
// a: the picture's first and last token (0: none), pad: its places
template <class P> static void unit(int a, int pad, int z, int width) {
    const int e = a ? 1 : 0;
    std::vector<int> ids{1, 2};
    auto picture = [&](int n) { const int64_t at = (int64_t) ids.size(); if (e) ids.push_back(a); ids.insert(ids.end(), (size_t) n, pad); if (e) ids.push_back(z); return at; };
    const int64_t p = picture(6), q = picture(2);
    ids.push_back(3);
    const std::vector<Pic> two{{p, 84, 56, 7}, {q, 28, 56, 9}};
    encoded = 0;
    const Got g = ask<P>(ids, two);
    chk(g.ok && g.n == 8 && g.rows.size() == 8 * (size_t) width && g.rows[0] == 7 && g.rows.back() == 9 && encoded == 2, "two pictures and their rows, in order");
    bool same = g.ids.size() == ids.size();
    for (size_t i = 0; same && i < ids.size(); i++) same = ids[i] == pad ? g.ids[i] >= P::kRow : g.ids[i] == ids[i];
    chk(same, "their places are content ids, the text is as it was");
    chk(ask<P>(ids, two).ids == g.ids && encoded == 2, "the same pictures again: the same ids, not encoded again");
    chk(ask<P>(ids, {{p, 84, 56, 8}, {q, 28, 56, 9}}).ids != g.ids && encoded == 3, "another picture has other ids");
    auto no = [&](const Got& x, const char* why, const char* what) { chk(!x.ok && x.err == why, what); };
    const char *read = "the pictures' file cannot be read", *damaged = "the pictures' file is damaged", *match = "the prompt and its images do not match";
    P none;
    std::string err;
    std::vector<int> t = ids;
    chk(!none.load("/no/such/file", 0, t, err) && err == read, "no file");
    no(ask<P>(ids, two, 0, "DSI2"), read, "another kind of file"), no(ask<P>(ids, {}), read, "no pictures in it");
    no(ask<P>(ids, two, 5), damaged, "a file that ends early"), no(ask<P>(ids, {{p, 0, 56, 7}}), damaged, "no width"), no(ask<P>(ids, {{p, 28 * 600, 28, 7}}), a ? match : damaged, "too wide");
    no(ask<P>(ids, {two[0]}), match, "a picture in the prompt that is not in the file"), no(ask<P>(ids, {two[0], two[0]}), match, "one place for two");
    no(ask<P>(ids, {{p + 1, 84, 56, 7}, two[1]}), match, "not where the prompt has it"), no(ask<P>(ids, {{-1, 84, 56, 7}}), match, "before the prompt"), no(ask<P>(ids, {two[0], {(int64_t) ids.size() - 1, 28, 56, 9}}), match, "behind the prompt");
    no(ask<P>(ids, {{p, 84, 56, 255}, two[1]}), "the picture could not be read: too bright", "the encoder's reason"), no(ask<P>(ids, {{p, 84, 56, 254}, two[1]}), match, "the encoder gives another number of rows");
    ids.pop_back();
    const Got end = ask<P>(ids, two);
    chk(e ? end.ok : !end.ok && end.err == "the prompt cannot end in an image", "a picture at the end");
}
int main() {
    unit<mistral::Pictures>(0, 10, 0, 3072), unit<muse_unit::Pictures>(200080, 200092, 200081, 6656);
    std::printf("pictures_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
