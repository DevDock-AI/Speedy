// Muse on two cards (plan.h, kv_plan.h, load.cpp): every tensor has one place, the memory table, what fits and what is refused. No cards.
// MUSE_DIR (the model's folder; not set: that part is left out): its files are compared with the list of plan.h and slices are read from them.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

#include "kv_plan.h"
#include "load.h"
#include "speedy/fastcore/os.hpp"

using namespace muse;
static int bad = 0, seen = 0;
static void chk(bool ok, const std::string& what) { seen++; if (!ok && bad++ < 20) printf("FAILED %s\n", what.c_str()); }
static bool near(double a, double b, double part) { return std::fabs(a - b) <= part * std::fabs(b); }

static void places(const Split& sp) {
    chk(sp.error().empty(), "split");
    long long sum[3] = {}, all = 0;
    for (bool dr : {false, true}) each_tensor(dr, [&](const Tensor& t) {
        const auto v = place(t, sp, dr);
        long long cols = 1, cells = 0;
        for (size_t i = 1; i < t.shape.size(); i++) cols *= t.shape[i];
        for (size_t i = 0; i < v.size(); i++) {
            const Slice& a = v[i];
            chk(a.r0 >= 0 && a.r0 < a.r1 && a.r1 <= t.shape[0] && a.c0 >= 0 && a.c0 < a.c1 && a.c1 <= cols && a.bytes == (a.r1 - a.r0) * (a.c1 - a.c0) * elem_bytes(t.dtype), "slice of " + t.name);
            cells += (a.r1 - a.r0) * (a.c1 - a.c0), sum[a.at] += a.bytes;
            for (size_t k = 0; k < i; k++) chk(a.at != v[k].at && (a.r1 <= v[k].r0 || v[k].r1 <= a.r0 || a.c1 <= v[k].c0 || v[k].c1 <= a.c0), "two places of " + t.name);
        }
        chk(cells == t.shape[0] * cols, "all of " + t.name);
        all += t.bytes;
    });
    chk(sum[0] + sum[1] + sum[2] == all && sum[2] == 2ll * VOCAB * 256 * 2, "sums: only the drafter's two codebooks stay with the host");
    // the parts of a matrix agree: the same rows or columns of codes, scales, offsets; what q gives is what o takes
    std::map<std::string, std::vector<Slice>> m;
    each_tensor(false, [&](const Tensor& t) { m[t.name] = place(t, sp, false); });
    for (auto& [n, v] : m) if (ends(n, ".weight_packed")) {
        const std::string p = n.substr(0, n.size() - 14);
        for (const char* w : {".weight_scale", ".weight_offset"}) {
            const auto& s = m.at(p + w);
            chk(s.size() == v.size(), "parts of " + p);
            for (size_t i = 0; i < s.size() && i < v.size(); i++) chk(s[i].at == v[i].at && s[i].r0 == v[i].r0 && s[i].r1 == v[i].r1 && s[i].c0 * 128 == v[i].c0 && s[i].c1 * 128 == v[i].c1, "cut of " + p);
        }
    }
    const std::string l = "model.language_model.layers.7.";
    auto at = [&](const std::string& n) { return m.at(l + n + ".weight_packed"); };
    chk(at("mlp.gate_proj")[0].r1 == sp.ff_a && at("mlp.down_proj")[0].c1 * 2 == sp.ff_a && at("mlp.up_proj")[1].r0 == sp.ff_a, "MLP share");
    chk(at("self_attn.q_proj").size() == (sp.kv_b ? 2u : 1u) && at("self_attn.q_proj")[0].r1 == at("self_attn.o_proj")[0].c1 * 2, "attention share");
}
static Setting pair() { Setting s; s.usable[0] = 20220000000ll, s.usable[1] = 9560000000ll; return s; }     // a 20 GB and a 10 GB card
static void tables() {
    Room r[2];
    Setting s = pair();
    int pages = 0;
    chk(fit_error(s, r, &pages).empty() && pages == 15625, "4 x 200K in a pool of 1.0M");
    printf("%s", room_table(r).c_str());
    chk(near(r[0].weights, 8.67e9, .01) && near(r[1].weights, 5.69e9, .01) && near(r[0].drafter, 1.87e9, .01) && near(r[0].rings, .33e9, .01) && r[1].rings == 0, "weights, drafter, rings of the plan");
    chk(near((double) (r[0].usable - r[0].fixed()), 8.35e9, .01) && near((double) (r[0].usable - r[0].fixed()) / 4160, 2.00e6, .01), "room for chats of the plan");
    chk(near((double) r[0].pool, 4.16e9, .001) && near((double) r[0].left(), 4.2e9, .02) && near((double) r[1].left(), 3.6e9, .02), "what stays free");
    auto why = [&](Setting x) { const std::string e = fit_error(x, r); if (!e.empty()) printf("  %s\n", e.c_str()); return e; };
    s.seats = 8, s.pool = 800000; chk(fit_error(s, r, &pages).empty() && pages == 12500, "8 seats of 200K share 800K");
    { Setting m; m.usable[0] = m.usable[1] = 24000000000ll, m.seats = 32, m.chat = 16384, m.pool = 524288;      // 32 chats on two 24 GB cards
      chk(fit_error(m, r, &pages).empty() && pages == 8192, "32 seats of 16K in 512K");
      m.pool = 65536; chk(why(m).find("32 chats at once need at least 131072 tokens") == 0, "a pool too small for the seats");
      m.pool = 524288, m.usable[1] = 6000000000ll; chk(!why(m).empty(), "32 seats: no room on the second card"); }
    s = pair(), s.chat = 1100000; const std::string e = why(s);
    chk(e.find("a chat of 1100000 tokens needs 1100032 tokens") != std::string::npos, "a chat longer than the pool");
    s = pair(), s.pool = 3000000; chk(why(s).find("card 1 has room for") != std::string::npos, "pool of 3M");
    s = pair(), s.usable[1] = 6000000000ll; chk(why(s).find("card 2: weights") != std::string::npos, "small second card");
    s = pair(), s.split.ff_a = 10000; chk(!why(s).empty(), "a cut inside a group");
    s = pair(), s.pool = -1; chk(fit_error(s, r, &pages).empty() && r[0].left() >= s.spare && r[0].left() < s.spare + page_bytes(s.split, 0), "all that fits");
    s = pair(), s.split.kv_b = 1, s.chat = 128000, s.pool = -1;    // one K/V head on the second card, which then bounds the pool
    chk(fit_error(s, r, &pages).empty() && page_bytes(s.split, 0) == page_bytes(s.split, 1) && page_bytes(s.split, 0) * 2 == PAGE * 4160ll && r[1].rings > 0, "one head on each card");
    printf("one K/V head on card 2: %d tokens in all\n%s", pages * PAGE, room_table(r).c_str());
}
static void files(const std::string& dir) {
    Files f(dir + "/INT4", dir + "/INT4-assistant");
    long long vis = 0;
    std::set<std::string> names;
    f.each_vision([&](const Tensor& t, const char*) { vis += t.bytes; chk(names.insert(t.name).second && place(t, Split{}, false).at(0).at == HOST, t.name); });
    chk(vis == 1655198720ll, "vision bytes " + std::to_string(vis));
    int n = 0;
    std::string buf;
    for (int kv = 0; kv < 2; kv++) {           // slices of a layer put together again give the tensor
        const Split sp{FF / 2 + 512, VOCAB / 2 + 256 - VOCAB / 2 % 256, kv};
        for (const char* m : {"mlp.gate_proj", "mlp.down_proj", "self_attn.o_proj", "self_attn.k_proj"}) for (const char* w : {".weight_packed", ".weight_scale"}) {
            const Tensor t = f.find(std::string("model.language_model.layers.51.") + m + w, false);
            const char* d = f.data(t.name, false);
            const long long row = t.bytes / t.shape[0], eb = elem_bytes(t.dtype);
            std::string back((size_t) t.bytes, '\0');
            for (const Slice& s : place(t, sp, false)) {
                buf.assign((size_t) s.bytes, '\0'), f.copy(s, false, buf.data());
                const long long k = (s.c1 - s.c0) * eb;
                for (long long r = s.r0; r < s.r1; r++) std::memcpy(back.data() + r * row + s.c0 * eb, buf.data() + (r - s.r0) * k, (size_t) k);
            }
            chk(!std::memcmp(back.data(), d, back.size()), "slices of " + t.name), n++;
        }
    }
    printf("model files: all tensors with the expected shapes, %d matrices cut and put together\n", n);
}
int main() {
    places(Split{}), places(Split{FF / 2, VOCAB / 2 + 256 - VOCAB / 2 % 256, 1}), places(Split{FF * 5 / 8 / 256 * 256, 128000, 0});
    chk(!Split{0}.error().empty() && !Split{FF / 2, 100001}.error().empty() && !Split{FF / 2, 128000, 2}.error().empty(), "bad splits");
    try { place({"model.language_model.layers.0.mlp.other.weight", "BF16", {4}, 8}, Split{}, false); } catch (const std::exception&) { seen++; }
    tables();
    const char* d = std::getenv("MUSE_DIR");
    const std::string dir = d ? d : "";
    fc_os::FileInfo i;
    if (!dir.empty() && fc_os::file_info(dir + "/INT4/config.json", &i)) files(dir); else printf("no model in MUSE_DIR: its files are not compared\n");
    printf("muse_layout_test: %d checks, %d failed\n", seen, bad);
    return bad != 0;
}
