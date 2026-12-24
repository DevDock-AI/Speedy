# Mistral 5 Nano unit of the fast core (95B-A7B, two cards)

Tensor parallel on two cards (`M5_NG=2`; the shapes for three cards are kept). Chunked prefill, decode of 1 to 32 conversations, greedy
or sampled, drafts from the checkpoint's MTP layer, image input. Namespace `m5`.

A block is a mixer (32 GDP: recurrent, 24 heads, three Householder writes per token; 8 sparse MQA: an indexer picks 2,048 rows) and an
FFN (28 MoE with a shared expert, 4 dense, 8 none). Three residual streams; routed experts read those before the mixer.

## Layout

| File | Holds |
|---|---|
| `engine.h` | model constants, `Config`, the `Engine` API used by `main.cpp` |
| `state.cuh` | block pattern, split over the cards, `Layer`, `Card`, `Engine::Impl` |
| `step_launch.cuh` | jobs of a launch, launch order |
| `step_rows.cuh` | steps of several rows: `rows_block`, `Engine::step`, `commit`; `M5_SEL_PRUNE`, `M5_SCAN_CH` |
| `step_plan.h` | no CUDA: row places, commit lists, times for the choice of drafts |
| `step_mtp.cuh` | MTP drafter: passes, number of drafts, `round`, `feed`, `feed_multi` |
| `sample_rule.h`, `step_sample.cuh` | sampling rule and noise, same bits on cards and host |
| `kv_pool.h`, `step_pool.cuh` | pages of K/V rows, states; VMM range, tables, host copies; `--kv ram`; images |
| `step_batch.cuh` | many conversations with drafts: passes, rows |
| `kv_split.h`, `step_split.cuh` | split K/V cache: places, buffers, jobs |
| `kv_plan.h`, `step_uneven.cuh` | `M5_KV_SPLIT` |
| `load_basis.cuh` | directions of the draft head |
| `load_gguf.h`, `load_gguf.cpp` | a GGUF under the checkpoint's names: MXFP4 experts as they are, dense Q8_0 as bf16 and FP8 scales; `check_gguf` (`--check-weights`) |
| `load.cuh` | checkpoint tensors, slices, repack; only `load_experts` knows how w1 / w2 are stored |
| `exchange_comm.*` | P2P or host memory |
| `link_probe.cuh` | data check of P2P before it is used |
| `main.cpp` | command line: speeds, checks, teacher-forced logits |
| `step.cuh` | construction, reset, graphs, decode loop |
| `prefill.cuh` | chunked prefill: lanes, steps of a block, collectives, K/V windows |
| `*_check.cuh`, `step_{fault,taps,profile}.cuh` | test only: `--check*`, `--fault`, `--taps`, stages |
| `expert_cache.cuh` | which experts lie in VRAM, by what the text routes to |
| `moe_heat.h` | experts by routing counts |

| `kernels/` | |
|---|---|
| `format.cuh` | MXFP4 / FP8 / INT8 / bf16 decoding, block FP8 of activations, tensor-core fragments, layouts |
| `step_jobs.cuh` | control block, jobs of a launch, dependencies in it, L2 prefetch |
| `step_gemv.cuh`, `step_gemv_tc.cuh` | scalar GEMVs (bf16 rows, head screen); tensor-core GEMVs (all others) |
| `step_gemv_col.cuh` | w2 by column: only columns with a non-zero input |
| `step_gemv_rows.cuh` | several rows: `TcR`, `ExS`, `ColL`, `ColM`; many rows: walks over the weights (`GdpW`, `BfW`, `ColW`, `UpW`) |
| `step_rows.cuh` | row table and counter reset (`RowsIn`), list of the distinct experts (`UnionJ`) |
| `hc.cuh`, `exchange_ar.cuh` | streams: write, reads; tagged-word exchanges, all-reduce with write and reads in its tail, step begin |
| `router.cuh`, `moe.cuh` | gather + top 10; latent all-reduce |
| `attention_gdp.cuh` | GDP delta rule; several rows in order (`DeltaR`), accepted rows into the state (`k_commit`) |
| `kv.cuh`, `attention_indexer.cuh`, `attention.cuh` | K/V and index rows; scores, top-2,048; attention over them |
| `attention_split.cuh`, `kv_place.cuh` | the same, split cache; places (SP 2: uneven) |
| `prefill_gemm.cuh` | GEMM of all weight formats |
| `prefill_gemm8.cuh` | INT8 tensor cores, activations in 8 bits (lossy): routed experts, GDP projections |
| `router_prefill.cuh`, `exchange_prefill.cuh` | top 10, expert row lists; row owner; latent sum |
| `attention_gdp_prefill.cuh` | delta rule over 32-token chunks |
| `attention_prefill.cuh` | K/V rows, scores, top rows as bit masks, attention |
| `head.cuh` | certified greedy head: 4-bit screen with a bound per row (`Screen`), exact logits of rows that pass |
| `head_sample.cuh` | head of sampled rows: noise on the bounds, proof that the winner is in the kept set |
| `drafter.cuh` | MTP passes: inputs, cheap draft head, draft, probability; `..R`: many rows |
| `load_pack.cuh` | loader kernels |


## 2 cards

- 4 head groups (`NGRP`), a state in 7 pages of 5 layers.
- Uneven cards: only the routed experts are split unevenly (`ER`, `--expert-rows`, 2,816 / 1,280 by itself); the larger card has to be the first one. Buffers of the experts
  have the size of the card's rows (`ex8`, `asz`), strides of the decode step that of `ERMAX`.
- Expert cache (`expert_cache.cuh`): the router writes slots, not places; a slot that a launched step may read is never written, the table changes between steps on
  the compute stream. The prefill's buffers
  (`Impl::pfr`) are mapped a second time as its last slots: `lend()` before a prefill, `reclaim()` some steps after it, so nothing in them may outlive a prefill. `M5_EC=0` / `--fixed-experts`: the fixed table. Changes there: run with `M5_EC_CHECK=1` and compare the text with the fixed table.
- Cold experts (`load.cuh`, `--cold`): experts, gate rows, bias in `moe_heat.h` order (router ids are places in it), a VMM range per tensor,
  its tail in host memory. With a pool of a given size (`Config::pool` >= 0) they are loaded after every buffer and leave `M5_COLD_SPARE_GB` free, else before the pool and leave
  `M5_COLD_KEEP_GB`. 3 cards: off.
- `Layer::s2` lies in host memory (`s2h`): only the prefill reads it, through a copy per block (`Prefill::s2w`).
- `fit_error()`: its constants are measured; measure them anew when buffers change.
- Not on 2 cards: `--kv copy`; `--fault` assumes 3.

## Without P2P

- Prefill, `M5_XZC`: 0 `staged`, copy engines; 1 by kernels; 2 (Windows, 3 cards) `early`: a store waits for its source alone.

## Weights

The vendor's formats but `--gdp`: `int8` (default, "fast": GDP projections in INT8 g128) or `bf16` ("original"). FP8 linears are
rounded at load (the checkpoint holds unrounded bf16). The embedding is in host memory.

## Build and run

- `speedy-fastcore-mistral5 --ids FILE --gen N`; `--mtp 5`: drafts; `--jobs FILE`: many prompts, plain and with drafts; `--help`.
- K/V cache: split by position; `--kv copy`: all on each; `--kv ram`: K/V rows in host RAM, index rows and a row cache (`KvC`, `Need`) on the cards; `--kv-split 4,1,4`: shares.
- Lossy prefill forms, on with `--gdp int8`: `--pf-exp`, `--pf-gdp`, `--pf-link 16`.

## Rules of the code

- Blocks of a launch are dispatched in index order: a job waits only for jobs before it. `Select` waits for its own: `on_card`.
- A wait inside a launch does not invalidate L1: no job may read a buffer before it waits for it there, not even as a prefetch.
- Dependency counters accumulate: every captured graph adds the same number per step to a counter (`Nop`).
- Scratch shared by layers: a tag per layer.
- A graph holds addresses in page 0 of the pool; a sequence's pages come from tables.
- Tags in a row's buffers count the row's steps (`Ctl::cnt`), not the engine's: top of `exchange_ar.cuh`.
- A row's result does not depend on the rows of the step, bit for bit: change one- and multi-row kernels together.
- Prefill: a result does not depend on the split of the prompt while chunks start at multiples of 32. Small windows: `EXTRA=-DM5_KWIN=36864`.
- A token depends on seed, position and logits alone.
- Rules of a part: top of its file. After a change there:

| File | Run |
|---|---|
| `prefill.cuh` | `--fault late` |
| `step_rows.cuh` | `--check-rows 16` |
| `step_batch.cuh` (passes rely on `rows_alloc`) | `--churn 20`, `--batch`, `--check-batch`, with `--mtp 5` |
| `step_mtp.cuh` | `--check-mtp 160`, `--jobs`: same text |
| `sample_rule.h`, `head_sample.cuh` | `--check-sample 800` |

- NaN and Inf do not survive the stores: the fp32 sums before them are tested (`bad_at`, `mark_bad`); `reset` clears.
- After a stopped card (`Impl::dead`) nothing may wait for the cards or free memory (prefill gives up after 10 s, decode after 4 s).
- Activation rounding is a step function: use `--check --iso`.
