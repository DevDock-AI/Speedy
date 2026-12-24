#pragma once
// Which models the fast core runs, and their sizes.
//
// All of them have the same layers in the same order; they differ in sizes, in two ratios between head counts and in
// what was measured to be the best setting. The code for the cards is compiled once per model, with its sizes as
// constants (a kernel with sizes it reads at run time is slower). The host code must not depend on them: it asks
// ModelShape, which is read from the model file.
//
// Another model of this family = one more struct below, one more line in kModels, one more unit that defines FC_MODEL.
#include <cstdio>
#include <string>

namespace speedy::fastcore::shape {

constexpr int round_up(int n, int to) { return (n + to - 1) / to * to; }

// sizes the models share
struct Family {
    static constexpr int kStreams = 4;        // residual streams of the hyper-connections
    static constexpr int kVocab = 248320;
    static constexpr int kAttentionEvery = 4; // every 4th layer is attention, the others are recurrent
    static constexpr int kKvHeads = 2, kHeadDim = 256, kRotaryDim = 64;
    static constexpr int kKeyHeads = 16, kKeyDim = 128, kValueDim = 128;  // recurrent mixer
    static constexpr int kNgramLayer = 1, kNgramHeads = 16;
    static constexpr int kTrainedPositions = 262144;  // longer contexts may need stretched rotary positions
    static constexpr int kExpertSlice = 128;  // an expert is stored, placed and cached in slices of this many hidden units
};

struct Qwen4_35B : Family {
    static constexpr const char* kName = "Qwen4-35B-A3B";
    static constexpr int kHidden = 2048, kLayers = 40;
    static constexpr int kExperts = 256, kExpertsUsed = 8, kExpertWidth = 512;
    static constexpr int kQueryHeads = 16, kValueHeads = 32;
    static constexpr int kMixerRank = 256;    // low rank of a hyper-connection read
    static constexpr int kNgramRows = 1250028;
    static constexpr int kPositions = 1048576;    // native, nothing stretched
    static constexpr int kPromptChunk = 2048;     // prompt rows one mixer launch takes: fewer, fuller launches
    static constexpr bool kSmallCards = true;     // the small-card mode was measured for it (pp_plan.h small_vram_pick)
    static constexpr int kTaggedCards = 2;        // most cards whose decode exchange carries tags in its data words
};

struct Qwen38_FlashNext : Family {
    static constexpr const char* kName = "Qwen3.8-Flash-Next";
    static constexpr int kHidden = 2560, kLayers = 48;
    static constexpr int kExperts = 512, kExpertsUsed = 10, kExpertWidth = 640;
    static constexpr int kQueryHeads = 24, kValueHeads = 48;
    static constexpr int kMixerRank = 320;
    static constexpr int kNgramRows = 2500012;
    static constexpr int kPositions = kTrainedPositions;
    static constexpr int kPromptChunk = 512;
    static constexpr bool kSmallCards = false;
    static constexpr int kTaggedCards = 4;
};

// what the host knows about a model: the same numbers as values
struct ModelShape {
    const char* name = "";
    int hidden = 0, layers = 0, streams = 0;
    int experts = 0, experts_used = 0, expert_width = 0;
    int query_heads = 0, value_heads = 0, mixer_rank = 0;
    int ngram_rows = 0, ngram_values = 0;
    int positions = 0;

    constexpr int residual_row() const { return hidden * streams; }  // values of one position between two layers
    constexpr bool is_attention(int layer) const { return layer % Family::kAttentionEvery == Family::kAttentionEvery - 1; }
    constexpr int expert_slices() const { return expert_width / Family::kExpertSlice; }
    constexpr int attention_layers() const { return layers / Family::kAttentionEvery; }
};
template <class M>
constexpr ModelShape shape_of() {
    return {M::kName,       M::kHidden,      M::kLayers,     M::kStreams,
            M::kExperts,    M::kExpertsUsed, M::kExpertWidth,
            M::kQueryHeads, M::kValueHeads,  M::kMixerRank,  M::kNgramRows,
            M::kHidden / M::kNgramHeads,     M::kPositions};
}
constexpr ModelShape kModels[] = {shape_of<Qwen4_35B>(), shape_of<Qwen38_FlashNext>()};

// what a model file says about itself; Files: has(name), get(name).shape
struct FileSizes {
    int residual_row = 0, hidden = 0, layers = 0, experts = 0;
    bool fits(const ModelShape& m) const {
        return residual_row == m.residual_row() && hidden == m.hidden && layers == m.layers && experts == m.experts;
    }
};
template <class Files>
FileSizes sizes_in(const Files& f) {
    const std::string layer = "model.language_model.layers.";
    const std::string norm = layer + "0.attn_hyper_connection.hc_norm.weight";
    const auto router = [&](int i) { return layer + std::to_string(i) + ".mlp.gate.weight"; };
    FileSizes s;
    if (f.has(norm) && !f.get(norm).shape.empty()) s.residual_row = (int)f.get(norm).shape[0];
    if (f.has(router(0)) && f.get(router(0)).shape.size() == 2) {
        s.experts = (int)f.get(router(0)).shape[0];
        s.hidden = (int)f.get(router(0)).shape[1];
    }
    while (f.has(router(s.layers))) s.layers++;
    return s;
}
// the model a file holds (null: none of ours)
inline const ModelShape* find_model(const FileSizes& s) {
    for (const ModelShape& m : kModels)
        if (s.fits(m)) return &m;
    return nullptr;
}
// "" when the file holds `built`, else the sentence for the user
template <class Files>
std::string why_not(const Files& f, const ModelShape& built) {
    const FileSizes s = sizes_in(f);
    if (s.fits(built)) return "";
    if (const ModelShape* m = find_model(s)) return std::string("the file holds ") + m->name + "; this part runs " + built.name + " only";
    char b[240];
    snprintf(b, sizeof b, "not a model this engine knows: hidden size %d (%d values per position), %d layers, %d experts; expected %s: %d (%d), %d, %d",
             s.hidden, s.residual_row, s.layers, s.experts, built.name, built.hidden, built.residual_row(), built.layers, built.experts);
    return b;
}

// The model this unit is compiled for. Everything that depends on its sizes lives in an inline namespace of the same name,
// so units of several models link into one program.
#ifndef FC_MODEL
#define FC_MODEL Qwen4_35B
#endif
using Built = FC_MODEL;
constexpr ModelShape kBuilt = shape_of<Built>();

}  // namespace speedy::fastcore::shape
