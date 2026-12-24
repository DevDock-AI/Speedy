// src/fastcore/step_attention.cuh - part of core.cu (included there, inside namespace speedy::fastcore)
//
// One attention layer over a chunk of rows:
//   attention_inputs   projections, rotary positions, keys and values into the cache, the index keys of the block selection
//   send_queries       the queries of this card's heads to the cards that hold the other keys
//   select_blocks      long contexts: which blocks of keys each row sees
//   attend             each row against this card's keys, for all heads
//   send_partials      the results to the card that owns the head
//   combine            sum over the cards, gate, output projection
// Which kernel and which way between the cards: attention_choice.hpp.

// The slots of an exchange as the kernels see them. in_host: the step's slots in host memory; staged: the rows land in device
// memory even where the cards cannot reach each other.
Xchg CardCore::exchange_slots(Exchange kind, bool in_host, bool staged) const {
    Xchg x;
    const bool q = kind == kQueries, part = kind == kPartials;
    for (int g = 0; g < p_.ngpu; g++) {
        x.recv[g] = in_host ? (q ? xqprH_ : part ? xprH_ : xiprH_)[g] : (q ? xqpr_ : part ? xpr_ : xipr_)[g];
        x.flags[g] = in_host ? (q ? xqpfH_ : part ? xpfH_ : xipfH_)[g] : (q ? xqpf_ : part ? xpf_ : xipf_)[g];
    }
    if (float* own = q ? xqrecvd_ : part ? xrecvd_ : nullptr; staged && own) {
        x.recv[p_.rank] = own;
        if (unsigned* f = q ? xqflagd_ : xflagd_) x.flags[p_.rank] = f;
    }
    x.seq = q ? xqseq_ : part ? xseq_ : xiseq_;
    x.done = q ? xqdone_ : part ? xdone_ : xidone_;
    x.scnt = q ? xqscnt_ : part ? xscnt_ : xiscnt_;
    return x;
}

attention::ExchangeCase CardCore::exchange_case(int rows) const {
    attention::ExchangeCase c;
    c.rows = rows;
    c.cards = p_.ngpu;
    c.prompt = pf_;
    c.peer_access = comm_.p2p;
    c.tags = xll_on();
    c.tagged_cards = xll_ranks_ok(p_);
    c.host_slots = dhx_;
    c.staging = xstage_ && xout_;
    return c;
}

// Writes the rows' keys, values and index keys into the cache and leaves their queries in qbuf_ (and the selection's in gates_).
// send: the kernel that rotates the queries also writes the tagged words for the peers. side: the index keys on the side
// stream; only the block selection and later steps read them (event pfe1_).
void CardCore::attention_inputs(Layer& L, int m, const QllSend& send, bool side) {
    const int heads = p_.q1 - p_.q0, stride = (IDX_NH + 1) * IDX_HD;
    const auto index_rows = [&](cudaStream_t s) { gemv_w16_rows(L.idx, x_, H, proj2_, stride, m, s); };
    const auto index_step = [&](cudaStream_t s) {
        k_idx_prep<<<1, IDX_HD, 0, s>>>(proj2_, stride, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, m, rbcur_);
    };
    if (side) {
        CUDA_CHECK(cudaEventRecord(pfe0_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(pfs_, pfe0_, 0));
        index_rows(pfs_);
        index_step(pfs_);
        CUDA_CHECK(cudaEventRecord(pfe1_, pfs_));
    }
    qsa_proj(L.qkv, L.qkv4, x_, xh_, H, proj_, L.qkv.n, m);
    if (!side) index_rows(st_);
    (kv4_ ? k_qsa_prep<true> : k_qsa_prep<false>)<<<dim3(heads + 4, m), 256, 0, st_>>>(proj_, L.qkv.n, L.q_norm, L.k_norm, curpos_, qbuf_, L.kc, L.vc, L.ks, L.vs,
                                                                                       p_, heads, p_.q0, nullptr, rbcur_, nullptr, kvmap(L), send);
    if (side) return;
    if (m > 8) {
        k_idx_prep_rows<<<m, IDX_HD, 0, st_>>>(proj2_, stride, L.iq_norm, L.ik_norm, curpos_, gates_, L.ik_tail, L.ikb, p_, rbcur_);
        k_idx_tail<<<1, IDX_HD, 0, st_>>>(proj2_, stride, curpos_, L.ik_tail, m);
    } else index_step(st_);
}

// Prompt rows of the drafting layer that feed no draft: later positions read only their cache rows.
void CardCore::qsa_kv(Layer& L, int m) {
    lend_use(proj_, (size_t)m * L.qkv.n * 4, "QSA proj rows");
    attention_inputs(L, m, QllSend(), false);
}

// ---- queries

QllSend CardCore::tagged_queries() const {
    QllSend s;
    for (int g = 0; g < p_.ngpu; g++) if (g != p_.rank) s.xd[g] = xqpr_[g];
    s.rw = QPC(p_) * kQllHW;
    s.xseq = xqseq_;
    s.slot_floats = (size_t)p_.ngpu * XROWS * qper(p_);
    s.rank_off = (size_t)p_.rank * XROWS * qper(p_);
    s.slot_mask = XSLOT - 1;
    return s;
}

Xchg CardCore::send_queries(Layer& L, const float* q, int rows, attention::Route route) {
    using attention::Route;
    const bool half = attention::half_queries(pf_, rows);
    Xchg x = exchange_slots(kQueries, route == Route::kHost, xstage_ && xout_ && rows > 8);
    const int side = xstage_ ? (++xq_k_) & (XSLOT - 1) : 0;  // the slot the receivers read
    if (!pf_ && (route == Route::kTagged || route == Route::kFlags)) comm_test_spin(st_);  // test: a stalled store
    const auto store = [&](const Xchg& to) {
        const dim3 grid(p_.ngpu - 1, xs_blocks(rows));
        if (half) k_qxsend16<<<grid, 256, 0, st_>>>(q, rows, to, p_);
        else k_qxsend<<<grid, 256, 0, st_>>>(q, rows, to, p_);
    };
    switch (route) {
    case Route::kNone:
    case Route::kTagged: break;  // sent by attention_inputs
    case Route::kOwnRows: {      // the peers' heads from this card's rows, into its own slot
        const int width = (NQ - (p_.q1 - p_.q0)) * HD;
        qsa_proj(L.qx, L.qx4, x_, nullptr, H, qxb_, width, rows);
        const float* from = qxb_;
        for (int g = 0; g < p_.ngpu; g++) {
            if (g == p_.rank) continue;
            (kv4_ ? k_qsa_prep<true> : k_qsa_prep<false>)<<<dim3(QPC(p_), rows), 256, 0, st_>>>(from, width, L.q_norm, L.k_norm, curpos_, qbuf_, L.kc, L.vc, L.ks,
                                                                                                L.vs, p_, QPC(p_), g * QPC(p_), nullptr, rbcur_, nullptr, kvmap(L), QllSend());
            from += (size_t)QPC(p_) * HD;
        }
        k_qxlocal16<<<dim3(p_.ngpu - 1, std::min(16, (rows + 3) / 4)), 256, 0, st_>>>(q, rows, x, p_);
        break;
    }
    case Route::kStaged:
        store(xchg_outbox(kQueries, x, side, qper(p_)));
        xchg_send(kQueries, x, side, rows, (size_t)qper(p_) * (half ? 2 : 4), qper(p_), st_);
        break;
    case Route::kFlags:
    case Route::kHost: store(x); break;
    }
    return x;
}

// ---- block selection

// Which blocks of 4 keys each row attends to (contexts beyond 2051 tokens): the list goes to isel_ / insel_. Every card
// scores the blocks it holds, keeps its best 512, gets the other cards' best, and lists its own blocks above the common
// threshold. rows of one conversation start at *at.pos; rows of several have their own positions and key rows.
void CardCore::select_blocks(Layer& L, const bf16* keys, const float* queries, const RowsAt& at, int rows) {
    using namespace attention;
    const int blocks = lbc_;
    const bool slots = at.row_pos != nullptr;
    const bool by_copies = !slots && xstage_ && xouti_ && comm_.xfer == kXferCE;
    const bool in_host = !slots && dhx_ && !pf_ && !by_copies;  // decode exchanges through host memory
    Xchg to = exchange_slots(kKeys, in_host, false);
    // test of a slow link: these stores are paced to its rate too
    const float pace = !slots && !by_copies && xstage_ && comm_.lemu > 0.f && !((env_int("SPEEDY_FC_TEST_LINK_SKIP", 0) >> 4) & 1) ? comm_.lemu : 0.f;

    SelectionCase c;
    c.rows = rows;
    c.cards = p_.ngpu;
    c.segments = idx_seg_s_;
    c.resident = isel_cap_;
    c.prompt = pf_;
    c.slots = slots;
    c.keys_streamed = kvs_;
    c.many_blocks = idx_gk_;
    c.staged = xstage_;
    c.by_copies = by_copies;
    c.paced = pace > 0.f;
    const SelectionPlan plan = plan_selection(c);

    const auto tiles = [&](int blk, int per) { return dim3((blocks + blk - 1) / blk, (rows + per - 1) / per); };
    switch (plan.score) {
    case Score::kMatrix: k_idx_score_mma<<<tiles(IT_BLK, IT_ROWS), 256, IT_SMEM, st_>>>(keys, queries, at.pos, p_, blocks, rows, iscore_, at.row_base); break;
    case Score::kTiles16: k_idx_score_t<<<tiles(IS_BLK, IS_ROWS), 256, IS_SMEM, st_>>>(keys, queries, at.pos, p_, blocks, rows, iscore_, at.row_base); break;
    case Score::kTiles8: k_idx_score_t<8><<<tiles(IS_BLK, 8), 256, IS_SMEM, st_>>>(keys, queries, at.pos, p_, blocks, rows, iscore_, at.row_base); break;
    case Score::kTiles4: k_idx_score_t<4><<<tiles(IS_BLK, 4), 256, IS_SMEM, st_>>>(keys, queries, at.pos, p_, blocks, rows, iscore_, at.row_base); break;
    case Score::kEachRow: k_idx_score<<<tiles(256, 1), 256, 0, st_>>>(keys, queries, at.pos, p_, blocks, iscore_, at.row_pos, at.row_base); break;
    }

    const dim3 split(idx_seg_s_, rows);
    switch (plan.best) {
    case Best::kWithList: k_idx_sel1<<<rows, 1024, 0, st_>>>(iscore_, at.pos, p_, blocks, to, isel_, insel_); return;
    case Best::kSegments: k_idx_local_seg1<<<split, 512, idx_seg_smem(), st_>>>(iscore_, at.pos, p_, blocks, idx_seg_s_, icand_, ictr_, iloc_, at.row_pos, idx_seg_gm_); break;
    case Best::kRowGlobal: k_idx_local<true><<<rows, plan.threads, 0, st_>>>(iscore_, at.pos, p_, blocks, iloc_, at.row_pos); break;
    case Best::kRowShared: k_idx_local<<<rows, plan.threads, (size_t)blocks * 4, st_>>>(iscore_, at.pos, p_, blocks, iloc_, at.row_pos); break;
    }

    if (!pf_ && !in_host && !by_copies && p_.ngpu > 1) comm_test_spin(st_);  // test: a stalled store
    switch (plan.send) {
    case KeySend::kNone: break;  // the list kernels read this card's own keys
    case KeySend::kCopies: {
        const int side = (++xi_k_) & (XSLOT - 1);
        k_idx_send<<<p_.ngpu - 1, 256, 0, st_>>>(iloc_, rows, xchg_outbox(kKeys, to, side, IDX_TOPB), p_);
        xchg_send(kKeys, to, side, rows, (size_t)IDX_TOPB * 4, IDX_TOPB, st_);
        ce_prewait(to);
        break;
    }
    case KeySend::kPieces: k_idx_send16<<<dim3(p_.ngpu - 1, std::min(16, (rows + 3) / 4)), 256, 0, st_>>>(iloc_, rows, to, p_); break;
    case KeySend::kOneBlock: k_idx_send<<<p_.ngpu - 1, 256, 0, st_>>>(iloc_, rows, to, p_, pace, comm_.lbusy[p_.rank]); break;
    }
    if (!by_copies) xpull(to, kKeys, rows, 0, IDX_TOPB);  // without peer access: the flags into this card's memory

    switch (plan.list) {
    case List::kDone: break;
    case List::kThresholdThenSegments:
        k_idx_thr<<<rows, 1024, 0, st_>>>(iloc_, at.pos, p_, to, ithr_);
        k_idx_select_seg<<<split, 512, 0, st_>>>(iscore_, iloc_, at.pos, p_, blocks, idx_seg_s_, to, isel_, insel_, iscnt_, isdone_, nullptr, ithr_);
        break;
    case List::kSegments:
        k_idx_select_seg<<<split, 512, 0, st_>>>(iscore_, iloc_, at.pos, p_, blocks, idx_seg_s_, to, isel_, insel_, iscnt_, isdone_, at.row_pos);
        break;
    case List::kRow:  // with streamed keys it also makes the listed blocks resident
        k_idx_select<<<rows, 1024, 0, st_>>>(iscore_, iloc_, at.pos, p_, blocks, to, isel_, insel_, at.row_pos, plan.keys_replaced,
                                             kvs_ ? L.kvp : KvPool(), at.row_base, rows <= MAXM ? psel_ : nullptr);
        break;
    }
}

// ---- attention

// where the splits of a row's keys leave their results: the first in the exchange rows, the others in scratch
AttnDst CardCore::split_results(int splits) const {
    AttnDst d{};
    d.o[0] = attn_x_;
    for (int z = 1; z < splits; z++) d.o[z] = attn_spl_ + (size_t)(z - 1) * XROWS * NQ * (HD + 2);
    return d;
}

// dynamic shared memory a kernel may ask for, and the largest share of the processor's memory for it (two blocks side by side)
template <class K>
static void allow_shared(K* kernel, size_t bytes, bool largest) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
    if (largest) CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
}

// 8 prompt rows per block over the union of their listed blocks, the keys in two halves
void CardCore::attend_groups(Layer& L, const float* q, const int* pos, int rows, const Xchg& xq, const AttnDst& d, int splits) {
    const int blocks = lbc_, groups = (rows + QP_R - 1) / QP_R;
    const size_t smem = qpf_smem(blocks);
    if (qpf_attr_ < smem) {
        allow_shared(k_qsa_pfsel<true, true>, smem, false);
        allow_shared(k_qsa_pfsel<true, true, true>, smem, false);
        allow_shared(k_qsa_pfsel<true, false, true>, smem, false);
        qpf_attr_ = smem;
    }
    // 4-bit keys: products of queries and keys in 16 bits only where the norm weights bound them (alloc_state)
    const auto kernel = !kv4_ ? k_qsa_pfsel<true, true> : kv4_qkh_ok_ ? k_qsa_pfsel<true, true, true> : k_qsa_pfsel<true, false, true>;
    QpUnion u = qpu_;
    u.ctr = nullptr;
    k_qpf_union<<<groups, 256, (size_t)((blocks + 31) / 32) * 4, st_>>>(isel_, insel_, rows, blocks, u);
    // Such a block takes a whole processor. With the copy engine one thread waits for the peers' flags first: blocks that wait
    // on every processor would keep the copies' own kernels from starting.
    const bool waited = xstage_ && comm_.xfer == kXferCE;
    if (waited) k_qpf_qwait<<<1, 32, 0, st_>>>(xq, p_);
    kernel<<<dim3(NKV, groups, splits), QP_W * 32, smem, st_>>>(q, L.kc, L.vc, L.ks, L.vs, pos, d, p_, xq, isel_, insel_, blocks, rows, rbcur_,
                                                                attention::half_queries(pf_, rows), waited ? 5 : 0, u, 0, kvmap(L));
}

void CardCore::attend(Layer& L, const float* q, const int* pos, int rows, const Xchg& xq, const attention::AttendPlan& plan, bool tagged) {
    using namespace attention;
    const AttnDst d = split_results(plan.splits);
    const int* const list = sel_on_ ? isel_ : nullptr;
    const bool half = half_queries(pf_, rows);
    switch (plan.kernel) {
    case Attend::kDense:
        (kv4_ ? k_qsa_attn_tc2<2, true, true> : k_qsa_attn_tc2<2, true>)<<<dim3(NQ / 2, (rows + 31) / 32, 1), 128, TB_SMEM, st_>>>(
            q, L.kc, L.vc, L.ks, L.vs, pos, d, p_, xq, rows, rbcur_, kvmap(L));
        break;
    case Attend::kRowGroups: attend_groups(L, q, pos, rows, xq, d, plan.splits); break;
    case Attend::kRowPairs:
        if (!rowp_attr_) { allow_shared(k_qsa_rowp, QD_SMEM1, true); rowp_attr_ = true; }
        k_qsa_rowp<<<dim3(NKV, (rows + 1) / 2), 128, QD_SMEM1, st_>>>(q, L.kc, L.vc, L.ks, L.vs, pos, d, p_, xq, list, insel_, lbc_, rows, rbcur_, kvmap(L), half);
        break;
    case Attend::kPerRow: {
        const auto kernel = plan.dense_layout ? (kv4_ ? k_qsa_dec<true, 0, true> : k_qsa_dec<true>) : (kv4_ ? k_qsa_dec<false, 0, true> : k_qsa_dec<false>);
        const bool step = rows <= MAXM;
        kernel<<<dim3(NKV, rows, plan.splits), 128, plan.dense_layout ? QD_SMEM1 : QD_SMEM, st_>>>(
            q, L.kc, L.vc, L.ks, L.vs, pos, d, p_, xq, list, insel_, lbc_, nullptr, rbcur_, half, kvmap(L), kvs_ && step ? psel_ : nullptr,
            step ? qd_mint(rows, plan.splits) : 0, tagged);
        break;
    }
    }
    if (plan.merge == Merge::kAlone) k_attn_merge<<<dim3(NQ, rows), HD, 0, st_>>>(d, plan.splits, PllSend());
    if (plan.merge == Merge::kAndSend) {
        PllSend s;
        for (int g = 0; g < p_.ngpu; g++) if (g != p_.rank) s.xd[g] = xpr_[g];
        s.xseq = xseq_;
        s.slot_floats = (size_t)p_.ngpu * XROWS * xper(p_);
        s.rank_off = (size_t)p_.rank * XROWS * xper(p_);
        s.slot_mask = XSLOT - 1;
        s.nh = QPC(p_);
        k_attn_merge<<<dim3(NQ, rows), HD, 0, st_>>>(d, plan.splits, s);
    }
}

// ---- partial results

// later: the chunk's combine comes after the next chunk's attention; staged copies then run on the side stream
Xchg CardCore::send_partials(int rows, attention::Route route, bool sent, bool later) {
    using attention::Route;
    const bool half = attention::half_partials(pf_, rows), staged = route == Route::kStaged;
    const size_t row_bytes = half ? (size_t)QPC(p_) * XP16 * 4 : (size_t)xper(p_) * 4;
    Xchg x = exchange_slots(kPartials, route == Route::kHost, staged);
    const int side = xstage_ ? (++xc_k_) & (XSLOT - 1) : 0;
    if (route == Route::kNone) return x;
    if (!pf_ && (route == Route::kTagged || route == Route::kFlags)) comm_test_spin(st_);  // test: a stalled store

    if (staged && later && xce_rec_[side]) CUDA_CHECK(cudaStreamWaitEvent(st_, xce_[side], 0));  // the outbox's previous copies are done
    const Xchg to = staged ? xchg_outbox(kPartials, x, side, xper(p_)) : x;
    const int peers = p_.ngpu - 1;
    if (half) k_xsend16<<<dim3(peers, std::min(16, (rows + 3) / 4)), 256, 0, st_>>>(attn_x_, rows, to, p_, later ? qsa_ahead_ : 0);
    else if (route != Route::kTagged) k_xsend<<<dim3(peers, xs_blocks(rows)), 256, 0, st_>>>(attn_x_, rows, to, p_);
    else if (!sent) k_xsend_ll<<<dim3(peers, xs_blocks(rows)), 256, 0, st_>>>(attn_x_, rows, to, p_);

    if (staged && later) {
        // the flag's value is fixed here: the pending chunk's combine moves the counter on before these copies run
        unsigned* const number = xsw_ + 4 + side;
        k_seq_word<<<1, 1, 0, st_>>>(number, x.seq, qsa_ahead_);
        CUDA_CHECK(cudaEventRecord(xcf_, st_));
        CUDA_CHECK(cudaStreamWaitEvent(xcs_, xcf_, 0));
        xchg_send(kPartials, x, side, rows, row_bytes, xper(p_), xcs_, number);
        CUDA_CHECK(cudaEventRecord(xce_[side], xcs_));
        xce_rec_[side] = true;
    } else if (staged) {
        xchg_send(kPartials, x, side, rows, row_bytes, xper(p_));
        ce_prewait(x);
    } else if (!later && route != Route::kTagged) xpull(x, kPartials, rows, row_bytes, xper(p_));
    return x;
}

void CardCore::combine(const Partials& r, const Xchg& x, bf16* out) {
    const int heads = p_.q1 - p_.q0, width = heads * HD, ld = r.L->qkv.n;
    const dim3 grid(heads, r.rows);
    if (attention::half_partials(pf_, r.rows)) k_qsa_comb16<<<grid, HD, 0, st_>>>(r.rows_out, r.rows, r.proj, ld, out, width, x, p_, width, kv4_);
    else if (r.route == attention::Route::kTagged) k_qsa_comb2_ll<<<grid, HD, 0, st_>>>(r.rows_out, r.rows, r.proj, ld, out, width, x, p_, width, kv4_);
    else if (r.splits > 1) k_attn_mcomb1<<<grid, HD, 0, st_>>>(split_results(8), r.splits, r.rows, r.proj, ld, out, width, x, p_, width, kv4_);
    else k_qsa_comb2<<<grid, HD, 0, st_>>>(r.rows_out, r.rows, r.proj, ld, out, width, x, p_, width, kv4_);
}

void CardCore::attention_output(Layer& L, int m) {
    const int width = (p_.q1 - p_.q0) * HD;
    const bool packed = L.o4.q && !pf_;  // 4-bit weights, a step: the kernel takes 16-bit floats
    if (packed) xh_pack(ab_, width, width, m, ah_, width, st_);
    qsa_proj(L.o, L.o4, ab_, packed ? ah_ : nullptr, width, part_, H, m);
}

// ---- the layer

void CardCore::qsa(Layer& L, int m) {
    using namespace attention;
    // a pipelined prompt has two chunks under way: the second set of buffers is taken for the odd ones
    struct Buffers {
        CardCore& c;
        float *proj, *partials;
        explicit Buffers(CardCore& core) : c(core), proj(core.proj_), partials(core.attn_x_) {}
        ~Buffers() { c.proj_ = proj; c.attn_x_ = partials; }
    } keep(*this);
    if (qsa_split_ && qsa_buf_) { proj_ = projB_; attn_x_ = attnB_; }
    const int heads = p_.q1 - p_.q0;
    if (pf_) {
        lend_use(proj_, (size_t)m * L.qkv.n * 4, "QSA proj rows");
        lend_use(attn_x_, (size_t)m * NQ * (HD + 2) * 4, "QSA attention partials");
    }
    CHECK(!qsa_split_ || !qsa_buf_ || L.qkv.n <= 2 * heads * HD + 2 * NKV * HD, "fastcore: QSA rows %d past the slot-1 projection buffer", L.qkv.n);
    if (qsa_split_) qpend_[qsa_buf_].L = nullptr;
    qsa_deferred_ = false;

    const bool side = !pf_ && m <= 8;
    const bool tagged = query_route(exchange_case(m)) == Route::kTagged;
    attention_inputs(L, m, tagged ? tagged_queries() : QllSend(), side);
    bool joined = !side;
    qd_kv1_decide();
    if (m > idx_rows_) k_possub<<<1, 32, 0, st_>>>(possub_, curpos_, (m + MAXM - 1) / MAXM);

    for (int t0 = 0; t0 < m; t0 += idx_rows_) {  // as many rows as the selection's buffers hold
        const int rows = std::min(idx_rows_, m - t0);
        const int* const pos = t0 > 0 ? possub_ + t0 / MAXM : curpos_;
        const float* const q = qbuf_ + (size_t)t0 * (NQ + 4) * HD;
        ExchangeCase way = exchange_case(rows);
        way.own_rows = qx_on_ && (L.qx.q || L.qx4.q) && rows == m;
        const Route to = query_route(way), back = partial_route(way);

        Xchg xq = send_queries(L, q, rows, to);
        if (sel_on_) {
            if (!joined) { CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0)); joined = true; }
            select_blocks(L, L.ikb, gates_ + (size_t)t0 * IDX_NH * IDX_HD, {pos, nullptr, rbcur_}, rows);
        }
        if (to == Route::kStaged && comm_.xfer == kXferCE) ce_prewait(xq);
        if (to == Route::kFlags || to == Route::kHost) xpull(xq, kQueries, rows, (size_t)qper(p_) * (half_queries(pf_, rows) ? 2 : 4), qper(p_));
        if (!sel_on_) kv_need(L, rows, pos, nullptr, rbcur_, rows <= MAXM ? psel_ : nullptr);  // streamed keys: every visible one

        AttendCase a;
        a.rows = rows;
        a.cards = p_.ngpu;
        a.prompt = pf_;
        a.listed = sel_on_;
        a.one_by_one = pfdec_;
        a.two_per_processor = qd_kv1_ != 0;
        a.paired_heads = NQ == 8 * NKV;
        a.keys_4bit = kv4_;
        a.keys_streamed = kvs_;
        a.tagged_queries = to == Route::kTagged;
        a.step_splits = dec_split_;
        const AttendPlan plan = plan_attention(a);
        attend(L, q, pos, rows, xq, plan, to == Route::kTagged);

        Partials r;
        r.L = &L;
        r.proj = proj_ + (size_t)t0 * L.qkv.n;
        r.rows_out = attn_x_;
        r.rows = rows;
        r.route = back;
        r.splits = plan.merge == Merge::kInCombine ? plan.splits : 1;
        const bool later = qsa_split_ && qsa_defers(m);
        const Xchg xc = send_partials(rows, back, plan.merge == Merge::kAndSend, later);
        if (later) {  // qsa_back does the rest
            qpend_[qsa_buf_] = r;
            qsa_deferred_ = true;
            return;
        }
        combine(r, xc, ab_ + (size_t)t0 * heads * HD);
    }
    attention_output(L, m);
    if (!joined) CUDA_CHECK(cudaStreamWaitEvent(st_, pfe1_, 0));
}

bool CardCore::qsa_defers(int m) const {
    const bool staged = xstage_ && xout_;
    return m > 8 && m <= idx_rows_ && (!staged || xcs_);  // (a chunk picked in several goes cannot wait)
}

void CardCore::qsa_back(int slot) {
    Partials& r = qpend_[slot];
    if (!r.L) return;  // this chunk was not split
    const bool staged = r.route == attention::Route::kStaged;
    const Xchg x = exchange_slots(kPartials, false, staged);
    if (staged) ce_prewait(x);  // its rows come by the side stream's copies
    combine(r, x, ab_);
    attention_output(*r.L, r.rows);
    r.L = nullptr;
}

// ---- waiting and fetching

void CardCore::xpull(Xchg& x, int kind, int mr, size_t rowb, size_t per) {
    static const bool on = env_int("FC_HOST_XPULL", 1);
    if (!on || p_.ngpu < 2 || mr <= 0) return;
    // peer access on, decode exchange on this card's host-memory slots (dhx_, FC_DECODE_COMM=host or a host pick): the
    // same pull into this card's device slots (without it every attention block polled the host flags and read
    // the rows over PCIe, 3 cards 12.1 vs 8.3 ms per decode step)
    const bool hv = comm_.p2p && xpcntH_ &&
                    x.recv[p_.rank] == (kind == 0 ? xqrecvH_ : kind == 1 ? xrecvH_ : xirecvH_);
    if (!hv && (!xpcnt_ || comm_.p2p)) return;
    // kind 2 (indexer keys): flags only. Each row block of k_idx_select reads its peers' rows once (no redundant
    // host reads to save), but every block polled the host flag words: one serialized PCIe read per block and peer
    // (~0.64 ms per 512-row chunk, 3 cards without P2P); the rows stay in the host-mapped slot
    static const bool io = env_int("FC_HOST_XPULL_IDX", 1);  // (nvcc 12.8 crashes on a static inside the if)
    if (kind == 2 && !io) return;
    float* const d = hv ? (kind == 0 ? xqrecvdH_ : kind == 1 ? xrecvdH_ : nullptr)
                        : (kind == 0 ? xqrecvd_ : kind == 1 ? xrecvd_ : nullptr);
    unsigned* const f = hv ? (kind == 0 ? xqflagdH_ : kind == 1 ? xflagdH_ : xiflagdH_)
                           : (kind == 0 ? xqflagd_ : kind == 1 ? xflagd_ : xiflagd_);
    if (!f) return;
    const int bytes = kind == 2 ? 0 : (int)((size_t)mr * rowb);
    const int gy = std::max(1, std::min(8, bytes / 16384));
    k_xpull<<<dim3(p_.ngpu - 1, gy), 256, 0, st_>>>(x.recv[p_.rank], d, x.flags[p_.rank], f, x.seq, (hv ? xpcntH_ : xpcnt_) + 4 * kind, p_.rank,
                                                    p_.ngpu, (size_t)XROWS * per, bytes);
    if (d) x.recv[p_.rank] = d;
    x.flags[p_.rank] = f;
}

void CardCore::ce_prewait(const Xchg& x) {
    // Under the CE partial pipeline a pending chunk's copies run on xcs_ (and the slow-link emulation puts a kernel
    // there); a consumer grid spinning in every block held every SM, that kernel never started, its flags never left,
    // and the peers' consumers waited for them in turn (3 cards, SPEEDY_FC_TEST_LINK_GBPS=3.3, 90K: collective timeout at
    // exchange 0x70). One spinning block leaves the other SMs free.
    // SPEEDY_FC_CE_PREWAIT: 1 (default) = only when a kernel can sit on the side stream (the slow-link emulation's
    // k_link_emul; host staging: k_xs_flag / k_xs_wait / k_xs_local always run there; on the CE product path xcs_ holds
    // copies only, which need no SM, so the cycle cannot form there and the extra kernel per exchange cost 0.4 % of a
    // 3-card 90K prefill); 2 = always; 0 = off. A kernel added to xcs_ later must be added to the auto
    // condition.
    static const int mode = env_int("SPEEDY_FC_CE_PREWAIT", 1);
    const bool side_kernels = comm_.lemu > 0.f || comm_.xfer == kXferHost;
    if ((mode >= 2 || (mode == 1 && side_kernels)) && pf_ && p_.ngpu > 1 && (comm_.xfer == kXferCE || comm_.xfer == kXferHost))
        k_qpf_qwait<<<1, 32, 0, st_>>>(x, p_);
}
