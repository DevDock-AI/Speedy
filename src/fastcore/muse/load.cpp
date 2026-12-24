#include "load.h"

#include <cstring>
#include <set>

#include "speedy/fastcore/os.hpp"
#include "speedy/fastcore/safetensors.h"

namespace muse {
static std::unique_ptr<SafeTensors> open(const std::string& dir, bool drafter, std::set<std::string>* names = nullptr) {
    auto t = std::make_unique<SafeTensors>();
    std::vector<std::string> v;
    if (!fc_os::dir_list(dir, v)) throw std::runtime_error(dir + ": cannot be read");
    std::sort(v.begin(), v.end());
    int n = 0;
    for (const std::string& f : v) if (ends(f, ".safetensors")) t->open(dir + "/" + f), n++;
    if (!n) throw std::runtime_error(dir + ": no .safetensors file");
    each_tensor(drafter, [&](const Tensor& x) {
        if (!t->has(x.name)) throw std::runtime_error(dir + ": " + x.name + " is missing: not a Muse Glimmer 1.5 INT4 " + (drafter ? "drafter" : "model") + ", or a file of it is not there");
        const TensorInfo& i = t->get(x.name);
        if (i.dtype != x.dtype || i.shape != x.shape || (long long) i.nbytes != x.bytes) throw std::runtime_error(x.name + ": another type or shape than this model's (" + i.dtype + ")");
        if (names) names->insert(x.name);
    });
    return t;
}
Files::Files(const std::string& model, const std::string& drafter) : m_(open(model, false)) { if (!drafter.empty()) d_ = open(drafter, true); }
Files::~Files() = default;
static const TensorInfo& info(const SafeTensors* t, const std::string& name) { if (!t) throw std::runtime_error("no drafter was opened"); return t->get(name); }
Tensor Files::find(const std::string& name, bool drafter) const { const TensorInfo& i = info(drafter ? d_.get() : m_.get(), name); return {name, i.dtype, i.shape, (long long) i.nbytes}; }
const char* Files::data(const std::string& name, bool drafter) const { return info(drafter ? d_.get() : m_.get(), name).data; }
void Files::copy(const Slice& s, bool drafter, char* to) const {
    const TensorInfo& i = info(drafter ? d_.get() : m_.get(), s.name);
    const long long rows = i.shape[0], row = (long long) i.nbytes / rows, eb = elem_bytes(i.dtype), n = (s.c1 - s.c0) * eb;
    if (n == row) { std::memcpy(to, i.data + s.r0 * row, (size_t) s.bytes); return; }
    for (long long r = s.r0; r < s.r1; r++, to += n) std::memcpy(to, i.data + r * row + s.c0 * eb, (size_t) n);
}
void Files::each(const Split& sp, const std::function<void(const Slice&, bool)>& f) const {
    for (bool dr : {false, true}) if (!dr || d_) each_tensor(dr, [&](const Tensor& t) { for (const Slice& s : place(t, sp, dr)) f(s, dr); });
}
void Files::each_vision(const std::function<void(const Tensor&, const char*)>& f) const {
    auto go = [&](const std::string& n) { const Tensor t = find(n, false); f(t, data(n, false)); };
    for (const char* n : {"patch_embedder.patch_embedding.weight", "patch_embedder.position_embedding_table.weight", "ln_pre.weight", "ln_pre.bias", "ln_post.weight", "ln_post.bias"}) go(std::string("model.vision_tower.") + n);
    for (int l = 0; l < 50; l++) {
        const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        for (const char* n : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"}) go(p + n);
        for (const char* n : {"attn.q_proj", "attn.k_proj", "attn.proj", "mlp.fc1"}) for (const char* w : {".weight_packed", ".weight_scale", ".weight_min", ".bias"}) go(p + n + w);
        for (const char* n : {"attn.v_proj", "mlp.fc2"}) for (const char* w : {".weight", ".weight_scale", ".bias"}) go(p + n + w);
    }
    for (const char* n : {"model.vision_adapter.fc1.weight", "model.vision_adapter.fc2.weight", "model.vision_projection.weight"}) go(n);
}
void Files::read_through() const { m_->read_now("Muse"); if (d_) d_->read_now("Muse drafter"); }
}  // namespace muse
