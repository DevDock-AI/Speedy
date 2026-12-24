// card.hpp over the card class of this unit's model
namespace {
class Card final : public ICard {
public:
    explicit Card(CardCore& c) : c_(c) {}
    const shape::ModelShape& model() const override { return shape::kBuilt; }
    int device() const override { return c_.device(); }

    int prompt_limit(long long context_end) const override { return c_.pf_batch(context_end); }
    int prompt_cut(int rows_left, int limit) const override { return c_.pf_batch_rows(rows_left, limit); }
    PromptReply run_prompt(const PromptRows& r) override {
        PromptReply a;
        c_.prefill_batch(r.tokens, r.first, r.count, (const bf16*)r.ngram_rows, &a.next, r.following, r.end, &a.draft, r.ngram_pinned);
        return a;
    }
    int draft_prompt(const PromptRows& r) override {
        int draft = 0;
        c_.prefill_batch_mtp(r.following, r.first, r.count, &draft);
        return draft;
    }

    void set_sampling(const Sampling& s) override { c_.set_sampling(s.temperature, s.top_p, s.top_k, s.min_p, s.seed); }
    void start_writing(const WriteStart& s) override {
        c_.spec_init(s.pending, s.drafts, s.draft_count, s.position, s.uncommitted, s.before[0], s.before[1]);
    }
    void set_text(const int* tokens, int count, int drafts) override { c_.set_history(tokens, count, drafts); }
    void add_known_text(const int* tokens, int count) override { c_.corpus_add(tokens, count); }
    bool has_block_drafter() const override { return c_.dfl_on(); }
    int block_size() const override { return c_.dfl_b(); }
    void set_fallback_drafts(int count) override { c_.dfl_set_mtp_k(count); }
    void draft_block(int token, int position, int* drafts) override { c_.dfl_first(token, position, drafts); }
    bool finds_repetitions() const override { return c_.lookup_on(); }
    int repeated_drafts() const override { return c_.lookup_drafts(); }
    int model_drafts(int wanted) const override { return c_.dfl_on() ? std::max(1, c_.dfl_kv()) : c_.conf_next(wanted); }
    bool can_launch_ahead(int drafts) const override { return c_.spec_ahead_ok(drafts); }
    void launch_step(int drafts, DraftFrom from) override { c_.spec_launch(drafts, from == DraftFrom::text); }
    int finish_step(int* tokens) override { return c_.spec_finish(tokens); }
    void drop_step() override { c_.spec_discard(); }

    int slots() const override { return c_.num_slots(); }
    int region_positions() const override { return c_.period(); }
    int regions() const override { return c_.periods(); }
    void use_slot(int slot, int first_region) override { c_.use_slot(slot, first_region); }
    void clear_slot(int slot, bool keep_lent) override { c_.reset_slot(slot, keep_lent); }
    void clear_all() override { c_.reset(); }
    void set_regions_in_use(int count) override { c_.set_kv_top(count); }
    void claim_positions(int count) override { c_.kv_claim(count); }
    void move_kv(int from_region, int to_region, int positions) override { c_.kv_move(from_region, to_region, positions); }
    void kv_ranges(int first_region, int from, int to, std::vector<MemoryRange>& out) override {
        collect(out, [&](auto& p) { c_.kv_pieces_at(first_region, from, to, p); });
    }
    void state_ranges(int slot, bool with_uncommitted, std::vector<MemoryRange>& out) override {
        collect(out, [&](auto& p) { c_.state_pieces_of(slot, with_uncommitted, p); });
    }
    void state_sizes(int slot, bool with_uncommitted, std::vector<MemoryRange>& out) const override {
        collect(out, [&](auto& p) { c_.state_sizes_of(slot, with_uncommitted, p); });
    }
    void save_writer(int slot, bool penalties, std::vector<char>& out) override { c_.park_save(slot, penalties, out); }
    void load_writer(int slot, bool penalties, const std::vector<char>& in) override { c_.park_restore(slot, penalties, in); }
    void wait() override { c_.sync(); }

    CardMemory memory() const override {
        CardMemory m;
        m.weights_gb = c_.weight_gb();
        m.host_gb = c_.host_gb();
        m.free = c_.free_bytes();
        c_.expert_tiers(m.slices_on_card, m.slices_in_ram, &m.slices_on_disk);
        return m;
    }
    size_t give_back(size_t bytes, const char* why) override { return c_.vram_lend(bytes, why); }
    void stop() override { c_.dt_stop(); }

private:
    template <class Fill>
    static void collect(std::vector<MemoryRange>& out, Fill&& fill) {
        std::vector<CardCore::Piece> pieces;
        fill(pieces);
        for (const auto& p : pieces) out.push_back({p.p, p.n});
    }
    CardCore& c_;
};
}  // namespace
std::unique_ptr<ICard> card_of(CardCore& core) { return std::make_unique<Card>(core); }
