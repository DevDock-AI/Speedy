// src/fastcore/split.cuh - part of core.cu
// Who computes what: the model's parts over the cards of a tensor split, its layers over the stages of a pipeline.
#pragma once

namespace speedy::fastcore { inline namespace FC_MODEL {

static_assert(fc_stages::kLayers == LAYERS && fc_stages::kPleLayer == PLE_LAYER && fc_stages::kRW == RW, "pp_plan.h plans for another model");
static_assert(NQ % 4 == 0 && LNV % 4 == 0 && LNV % LNK == 0 && (LNV / 4) % (LNV / LNK) == 0, "attention heads over 2 and 4 cards");

namespace {
// First of n things for card `at` of `cards`; what is left over goes to the last cards
int share_begin(int n, int cards, int at) {
    const int each = n / cards, over = n % cards;
    return at * each + std::max(0, at - (cards - over));
}

// The expert groups dealt out one by one, each to the card furthest behind its weight: the groups of one expert end up on
// different cards, so every token keeps all cards busy
std::vector<int> deal_groups(const std::vector<double>& weights) {
    const double all = std::accumulate(weights.begin(), weights.end(), 0.0);
    std::vector<int> card((NE + 1) * NGRP), has(weights.size(), 0);
    for (size_t g = 0; g < card.size(); g++) {
        size_t next = 0;
        double furthest = -1e30;
        for (size_t c = 0; c < weights.size(); c++) {
            const double behind = weights[c] / all * (double)(g + 1) - has[c];
            if (behind > furthest + 1e-12) { furthest = behind; next = c; }
        }
        card[g] = (int)next;
        has[next]++;
    }
    return card;
}
}  // namespace

// Positions of every 1,024 that the second of two cards holds: fewer leave it room for a longer context
std::atomic<int>& second_card_positions() {
    static std::atomic<int> positions{[] {
        const int n = options().second_card_positions.or_(512);
        if (n >= 64 && n <= 960 && n % 32 == 0) return n;
        fprintf(stderr, "[fastcore] SPEEDY_FC_KV_SECOND=%d: 64 to 960 in steps of 32 expected, 512 used\n", n);
        return 512;
    }()};
    return positions;
}
void share_positions(std::vector<Plan>& plans) {
    const int second = second_card_positions();
    plans[0].own0 = 0;
    plans[0].own = plans[1].own0 = 1024 - second;
    plans[1].own = second;
}

std::vector<Plan> make_plan(int cards, const std::vector<double>& weights) {
    if (cards < 1 || cards > kMaxTp || (int)weights.size() != cards)
        throw std::runtime_error("fastcore: 1 (pipeline stage), 2 to 4 tensor-parallel ranks and as many expert-group weights expected");
    constexpr int kValuesPerKey = LNV / LNK, kVocabBlock = 128, kRows = 512;
    Plan all;
    all.ngpu = cards;
    all.gcard = deal_groups(weights);
    all.period = kRows * cards;
    all.own = kRows;
    std::vector<Plan> plans(cards, all);
    for (int r = 0; r < cards; r++) {
        Plan& p = plans[r];
        p.rank = r;
        p.own0 = kRows * r;
        p.q0 = share_begin(NQ, cards, r);
        p.q1 = share_begin(NQ, cards, r + 1);
        p.v0 = share_begin(LNV, cards, r);
        p.v1 = share_begin(LNV, cards, r + 1);
        p.k0 = p.v0 / kValuesPerKey;  // with 3 cards two of them may need the same key head
        p.k1 = (p.v1 - 1) / kValuesPerKey + 1;
        const auto words = [&](int at) { return VOCAB / kVocabBlock * at / cards * kVocabBlock; };
        p.voc0 = words(r);
        p.voc1 = words(r + 1);
    }
    if (cards == 2) share_positions(plans);
    return plans;
}

std::vector<Plan> make_stage_plans(const std::vector<int>& bounds, const std::vector<int>& cards) {
    const auto want = [](bool ok, const char* what) { if (!ok) throw std::runtime_error(std::string("fastcore: ") + what); };
    const int stages = (int)bounds.size() - 1;
    want(stages >= 1 && bounds.front() == 0 && bounds.back() == LAYERS, "pipeline stage bounds must start at 0 and end at the layer count");
    want(cards.empty() || (int)cards.size() == stages, "one rank count per pipeline stage expected");
    want(std::adjacent_find(bounds.begin(), bounds.end(), std::greater_equal<int>()) == bounds.end(), "every pipeline stage needs at least one layer");
    // The server counts cached text in periods, so all stages need the same one: that of the largest group. A single card
    // next to groups owns whole periods; groups of different sizes would not fit together
    const int group = cards.empty() ? 1 : std::max(1, *std::max_element(cards.begin(), cards.end()));
    for (const int c : cards) want(c == 1 || c == group, "PP x TP stages must be TP groups of one size (or single cards)");
    std::vector<Plan> plans;
    for (int s = 0; s < stages; s++) {
        const int here = cards.empty() ? 1 : cards[s];
        std::vector<Plan> ranks = make_plan(here, std::vector<double>(here, 1.0));
        for (Plan& p : ranks) {
            p.l0 = bounds[s];
            p.l1 = bounds[s + 1];
            p.stage = s;
            p.nstage = stages;
            p.wid = (int)plans.size();
            if (here == 1) p.own = p.period = p.period * group;
            plans.push_back(std::move(p));
        }
    }
    return plans;
}

std::vector<double> default_group_weights(int cards) { return choices::group_weights(cards); }
int plan_groups(const Plan& p) { return (int)std::count(p.gcard.begin(), p.gcard.end(), p.rank); }

}}  // namespace speedy::fastcore::FC_MODEL
