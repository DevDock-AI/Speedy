// src/fastcore/logit_rules.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// A request's logit_bias and repetition / frequency / presence penalties on the verify head (logit_rule.h), one set per
// seat.  They run twice: on the INT4 screen, so a lifted token can enter the candidates and a lowered one leaves them, and
// on the candidates' exact values, which decide.  A step in which no seat has rules launches no kernel of this file and its
// graph is the plain one.

// slots: every head row's seat (nullptr: all rows are the bound seat's)
RuleRows CardCore::rule_rows(const int* slots) const {
    if (slots) return {slots, slots == rslot_ ? rpos_ : nullptr, bcur_d_};   // (prompt ends: each at its seat's head_pos)
    return {nullptr, vchain_ ? posd_ : nullptr, bcur_d_};
}
// before the selection.  Verify rows also file their tokens
void CardCore::rules_screen(int m, int n, const int* slots) {
    const RuleRows w = rule_rows(slots);
    if (w.pos) k_rule_push<<<1, MAXM, 0, st_>>>(rule_d_, slots ? bvt_ : vtok_, w, m);
    k_rule_screen<<<m, 256, 0, st_>>>(logits_, n, rule_d_, rinv_d_, lmap_, w);
}
void CardCore::rules_exact(int m, int R, const int* slots) {
    k_rule_exact<<<m, kH4MaxR, 0, st_>>>(h4ws_.ex, h4ws_.cand, R, rule_d_, lmap_, rule_rows(slots));
}

// a seat's bias table: one is there from the start, more are made when needed; a card without room reads it from host memory
float* CardCore::rule_table() {
    if (!rtab_free_.empty()) {
        float* t = rtab_free_.back();
        rtab_free_.pop_back();
        return t;
    }
    float* t = nullptr;
    if (cudaMalloc(&t, (size_t)VOCAB * 4) == cudaSuccess) return t;
    cudaGetLastError();
    if (cudaHostAlloc((void**)&t, (size_t)VOCAB * 4, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) return t;
    cudaGetLastError();
    return nullptr;
}

// writes seat `slot`'s record; bias: its table's contents, nullptr: none.  False: no memory for a table (then no rules)
bool CardCore::rule_put(int slot, LogitRule& h, const float* bias) {
    float*& table = rtab_[slot];
    if (bias && !table && !(table = rule_table())) return false;
    if (!rule_any_) {   // the single heads read the bound seat from the card
        ban_bind(cur_slot_);
        rule_any_ = true;
    }
    h.on = 1;
    h.bias = bias ? table : nullptr;
    if (bias) CUDA_CHECK(cudaMemcpyAsync(table, bias, (size_t)VOCAB * 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(rule_d_ + slot, &h, sizeof h, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));   // (pageable sources)
    rule_on_[slot] = 1;
    if (slot == cur_slot_) rules_on_ = true;
    return true;
}

// the rules of seat `slot`'s request (r == nullptr: none, its table is free again).  tail: points AT the prompt's last
// token (position pos), the n - 1 before it count too.  False: this card's head cannot do it.  Called with nothing in flight
bool CardCore::set_rules(int slot, const LogitRule* r, const float* bias, const int* tail, int n, int pos) {
    if (!r) {
        if (rule_on_.empty() || !rule_on_.at(slot)) return true;
        CUDA_CHECK(cudaSetDevice(dev_));
        const int off = 0;
        CUDA_CHECK(cudaMemcpyAsync(&rule_d_[slot].on, &off, 4, cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        if (rtab_[slot]) rtab_free_.push_back(std::exchange(rtab_[slot], nullptr));
        rule_on_[slot] = 0;
        if (slot == cur_slot_) rules_on_ = false;
        return true;
    }
    CUDA_CHECK(cudaSetDevice(dev_));
    if (!rule_d_ || h4r_ <= 0 || lm_.q) return false;   // (the INT8 head has no exact candidates)
    CUDA_CHECK(cudaStreamSynchronize(st_));
    if (!rinv_ok_) {
        std::vector<int> map(vslice()), inv(VOCAB, -1);
        copy_lmap(map.data());
        for (int i = 0; i < (int)map.size(); i++)
            if (map[i] >= 0 && map[i] < VOCAB) inv[map[i]] = i;
        CUDA_CHECK(cudaMemcpy(rinv_d_, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice));
        rinv_ok_ = true;
    }
    std::unique_ptr<LogitRule> h(new LogitRule(*r));
    h->head_pos = pos;
    std::fill(h->ring, h->ring + kRuleRing, -1);
    n = std::min({n, kRuleWindow, pos + 1});
    for (int i = 0; i < n; i++) h->ring[(pos - i) & (kRuleRing - 1)] = tail[-i];
    return rule_put(slot, *h, bias);
}
// a forward outside the step graphs: its m rows' tokens, from position pos on
void CardCore::rules_host(const int* tok, int pos, int m) {
    LogitRule* const r = rule_d_ + cur_slot_;
    for (int i = 0; i < m; i++)
        CUDA_CHECK(cudaMemcpyAsync(&r->ring[(pos + i) & (kRuleRing - 1)], tok + i, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(&r->head_pos, &pos, 4, cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// a parked reply's rules: the record, then its table when it has one
void CardCore::rules_save(int slot, std::vector<char>& out) {
    if (rule_on_.empty() || !rule_on_.at(slot)) return;
    const size_t at = out.size();
    const bool biased = rtab_[slot] != nullptr;
    out.resize(at + sizeof(LogitRule) + (biased ? (size_t)VOCAB * 4 : 0));
    CUDA_CHECK(cudaMemcpyAsync(out.data() + at, rule_d_ + slot, sizeof(LogitRule), cudaMemcpyDeviceToHost, st_));
    if (biased) CUDA_CHECK(cudaMemcpyAsync(out.data() + at + sizeof(LogitRule), rtab_[slot], (size_t)VOCAB * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
}
// in the seat it goes on in; its waiting token (token, at position pos) may be the next single head's row
void CardCore::rules_load(int slot, const char* in, size_t bytes, int token, int pos) {
    if (!bytes) return;
    const size_t table = (size_t)VOCAB * 4;
    CHECK(bytes == sizeof(LogitRule) || bytes == sizeof(LogitRule) + table, "fastcore: rules record of %zu bytes", bytes);
    std::unique_ptr<LogitRule> h(new LogitRule);
    memcpy(h.get(), in, sizeof(LogitRule));
    h->head_pos = pos;
    h->ring[pos & (kRuleRing - 1)] = token;
    std::vector<float> bias;
    if (bytes > sizeof(LogitRule)) {
        bias.resize(VOCAB);
        memcpy(bias.data(), in + sizeof(LogitRule), table);
    }
    CHECK(rule_put(slot, *h, bias.empty() ? nullptr : bias.data()), "fastcore: slot %d: no memory for its logit_bias table", slot);
}
