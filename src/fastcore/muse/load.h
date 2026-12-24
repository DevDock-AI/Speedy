// The weights of Muse from its safetensors files, cut as plan.h says. No CUDA: the caller gives the target of every slice.
#pragma once
#include <functional>
#include <memory>
#include <string>

#include "plan.h"

class SafeTensors;
namespace muse {
class Files {
public:
    Files(const std::string& model, const std::string& drafter);   // directories; drafter empty: none. Throws, by name, when a tensor is missing, another one is there or a shape differs
    ~Files();
    Tensor find(const std::string& name, bool drafter) const;
    const char* data(const std::string& name, bool drafter) const;
    // copies one slice, rows packed one after the other; to: slice.bytes
    void copy(const Slice& s, bool drafter, char* to) const;
    // every slice of the text model and the drafter, in the order of the layers
    void each(const Split& sp, const std::function<void(const Slice&, bool drafter)>& f) const;
    void each_vision(const std::function<void(const Tensor&, const char*)>& f) const;
    void read_through() const;                 // into memory before the copies: the file order is faster than the order of the slices
private:
    std::unique_ptr<SafeTensors> m_, d_;
};
}  // namespace muse
