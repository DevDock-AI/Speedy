// src/fastcore/step_control.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
// a new conversation in the bound slot: every state that grows with the text is empty
void CardCore::reset() {
    CUDA_CHECK(cudaSetDevice(dev_));
    const auto empty = [&](void* state, size_t floats) {
        if (state) CUDA_CHECK(cudaMemsetAsync(state, 0, floats * 4, st_));
    };
    const int values = p_.v1 - p_.v0, keys = p_.k1 - p_.k0;
    const int conv_channels = 2 * keys * DK + values * DV;
    for (Layer& L : L_) {
        empty(L.S, (size_t)values * DK * DV);
        empty(L.conv_hist, (size_t)3 * conv_channels);
        empty(L.ple_hist, (size_t)9 * RW);
        empty(L.ik_tail, IDX_TAIL * IDX_HD);
    }
    empty(mtp_.ik_tail, IDX_TAIL * IDX_HD);
    prev_m_ = 0;
    CUDA_CHECK(cudaStreamSynchronize(st_));
}

// Attention values between cards can carry their tag in the data words instead of a flag behind them. The sender and the
// reader must agree on it, or the reader waits for a flag that nobody raises, so both ask here. More than two cards need
// equal shares of the query heads and a model that has been run that way (Built::kTaggedCards).
static bool xll_on() { return options().tagged_exchange != 0; }
static bool xll_ranks_ok(const Plan& p) {
    using shape::Built;
    if (p.ngpu < 2 || p.ngpu > Built::kTaggedCards) return false;
    return p.ngpu == 2 || Built::kQueryHeads % p.ngpu == 0;
}
// Over how many blocks a card spreads what it sends to one other card; a single block is slower for the 12 to 25 KB of a
// step's rows (6.4 and 8.1 us)
static int xs_blocks(int rows) {
    const int few = options().exchange_blocks;
    return rows <= 8 && few > 0 ? few : std::min(16, (rows + 3) / 4);
}
