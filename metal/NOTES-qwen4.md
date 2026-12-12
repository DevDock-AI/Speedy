# Qwen4-35B-A3B on the Metal engine: working notes

## Machine (2026-12-11)
Apple M2 Pro, 19 GPU cores, 32 GB, macOS 27.2.1, Xcode 27.2, system python3 3.9.6.
Disk: 47 GB free. Low Power Mode on. `iogpu.wired_limit_mb` 0 (default). Repo at ddd9e0a.

## Blockers (nothing run yet)
- Qwen3.8 regression baseline (Step 1) needs ~66 GB (Q2_0 + n-gram table) plus a 34-40 GB experts copy: does not fit 47 GB.
- Correction to the brief: Qwen4 shard 2 (11,520,258,240 bytes) is the per-layer embedding (PLE) table, not an
  n-gram table (`tools/setup_qwen4.py` PLE_SHARD). Same file for Q2/Q3. Flash-Next's `--ple-gguf` reads it from the SSD.

## Gap analysis (static reading, unconfirmed by runs)
Qwen4 geometry comes from `include/strata/core/geometry.hpp:86-107`; the file's own comment marks parts of it
"pre-release, unconfirmed" (GDN k heads 16 is a guess). Must be checked against the real GGUF header.

| Field | Flash-Next | Qwen4 |
|---|---|---|
| n_embd | 2560 | 2048 |
| layers | 48 | 40 (+ MTP blk.40) |
| GDN v heads / value_dim / conv ch | 48 / 6144 / 10240 | 32 / 4096 / 8192 |
| QSA q heads (GQA) | 24 (12) | 16 (8) |
| hc_lr | 320 | 256 |
| experts / top-k | 512 / 10 | 256 / 8 |
| n_ff, shared n_ff | 640 | 512 |
| PLE head_dim | 160 | 128 |
Same: GDN k heads 16, state 128, kv heads 2, head_dim 256, n_rot 64, indexer, hc 4, vocab 248320, qsa_interval 4.

Expert types in the Unsloth files (`src/kernels/native_grouped_parity.cpp:365-367`):
- UD-Q3_K_XL gate/up/down: IQ3_S/Q4_K, IQ4_XS/Q4_K, Q4_K/Q4_K
- UD-Q2_K_XL: IQ3_XXS/IQ3_S, IQ3_XXS/IQ4_XS

Metal gaps:
1. **Expert down kernels**: moe.metal / moe_mm.metal down sets cover Q5_1, Q8_0, Q2_0(R), IQ4_NL, TQK7, TQ2T only.
   Qwen4 needs Q4_K, IQ3_S, IQ4_XS down (decode `moe_down_*`, prompt `mm_down2/3_*`). Decoders exist in quant.metal.
2. **Host engine is Flash-Next-only**: `metal/src/engine/window.cpp:55` constants (N 2560, LR 320, NFF 640, TOPK 10,
   NEXP 512), :440-443 geometry check, literal 48 layers / 512 router rows / GDN sizes / QSA 24 heads throughout;
   `stream.cpp:24`, `stream.h` 48x512.
3. **Kernel macros**: qsa.metal QH 24 (Qwen4 16), qsa2 heads-per-group 6 (4); gr.metal / gr2.metal sized 2560/320;
   router / moe / prompt softmax+top-k for 512/10 (Qwen4 256/8). GDN kernels take runtime args except head width 128.
4. **No engine pick on Metal**: Qwen and DeepSeek are separate binaries; `cmake/one_engine_part.cmake` refuses APPLE
   (GNU ld + objcopy symbol hiding). Metal needs its own mechanism (e.g. `-exported_symbols_list` / `ld -r` with
   `-unexported_symbol`) or a run-time geometry in one translation unit set.
5. **Host compile**: Metal builds the shared `src/` host as Flash-Next (no STRATA_SHAPE). Qwen4 needs the host
   compiled with `STRATA_SHAPE_QWEN4_35B` as a second part, or run-time geometry.
6. Setup: `metal/setup_mac.py`, `mac_fit.py` have no Qwen4 entries. `metal_repack.py` is shape-agnostic (fine for Q2/Q3).

Reuse: GDN/QSA/HC/PLE/MTP/n-gram/streaming machinery, quant decoders, gemv/dense_mm for all dense types Qwen4 uses.

## Memory for 200k context (estimate, unmeasured)
KV only on the 10 attention layers: 10 x 2 kv heads x 256 dim x 2 (K,V) x 2 bytes = 20 KiB/token at F16
-> 200k tokens = ~3.9 GiB (half with Q8 KV). GDN state is fixed size. Q2 (16.2 GB) + KV 3.9 + scratch fits the
~25.8 GB budget; Q3 (19.4 GB) is tight but plausible. Indexer cache adds more; not counted.

## 2026-12-11 evening
- Download unblocked (HF CDN reachable). Q2 shards going to ~/models/qwen4-35b-a3b/UD-Q2_K_XL. Disk now 86 GB free.
- Real Q2 header read: arch qwen4exp, 41 blocks (40 + MTP blk.40, Q4_K), 2048, 256x top-8, GDN k16/v32, QSA 16/2x256,
  PLE layer 1 (16 heads x 128). Matches geometry.hpp's Qwen4 shape (the "guess" is right).
  Types: experts gate/up IQ3_XXS, down IQ3_S (24 layers) / IQ4_XS (16); attn_qkv_gate + shexp Q5_K; most dense Q8_0;
  output Q6_K; token_embd IQ4_NL; indexer/PLE BF16. Fused tensors: attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject.
- Speedy's Metal build was broken on main (missing host sources + new entry points): fixed (commit f806155).
- Upstream Strata (MIT, github.com/Niko1221/Strata, engine/metal) already has: compile-time shape (geo.h,
  -DSTRATA_GEOMETRY=q4_lite = Qwen4-35B-A3B), and down kernels for IQ3_S / IQ4_XS / K-quants. Upstream Metal builds
  for q4_lite on this Mac. Plan: prove it runs the Q2 GGUF, then port upstream metal into Speedy.

## 2026-12-11 night: Qwen4 Q2 runs (upstream Strata Metal engine, q4_lite build)
Engine: github.com/Niko1221/Strata @ 7db5058, `cmake -S engine/metal -DSTRATA_GEOMETRY=q4_lite` (builds clean here).
Files: Unsloth UD-Q2_K_XL shards (SHA-256 match pins). Upstream needs the trunk view: terminal/tools/qwen4_split_gguf.py
(splits merged tensors, drops blk.40) -> *-trunk40.gguf (16 GB), then upstream terminal/tools/iq_pack.py --compat-bf16
(Speedy's iq_pack pack is refused by the upstream engine: "holds the tensor only in its GGUF form").
Run: --native/--native-dense-gguf trunk40, --ple-gguf shard 2 (PLE table), --expert-profile 40x256, --mmap-experts.
- "capital of France" -> "The capital of France is Paris." (correct)
- palindrome prompt, 200 tokens greedy, warm: no MTP 21.45 tok/s. Process 17.7-18.1 GB resident, arena hit rate 1.0.
- MTP: new metal/tools/qwen4_mtp_metal.py writes blk.40 (or the FT rt + blk.40 indexer) as the Metal mtp-q2_0.gguf.
  A = in-file blk.40 (Q4_K): spec2 33.50 tok/s (accept 0.767), spec3 30.85
  B = DevDock FT v1.1 rt + blk.40 indexer: spec2 33.60 (0.730), spec3 34.29 (0.644)
  All 5 runs give byte-identical output tokens (md5 of the output line equal) -> MTP lossless as expected.
  Single runs, not interleaved yet: screen only.
- Machine state: Low Power Mode ON (cannot change), other apps open; system swap 615 MB used before runs (not from us).

## 200K context, Q3, memory (2026-12-11 night)
- Q2, ctx 204800, 190,281-token prompt, needle at 50%: found. prefill 281.3 tok/s (677 s), decode 25.7 tok/s at 190K,
  process 18.1 GB, swapouts delta 0 (vm_stat before/after).
- 4K / 16K prompts at ctx 204800 (Q2, MTP B, spec 3): prefill 218 / 290 tok/s, needle found both.
- Q3 (UD-Q3_K_XL, SHA-256 ok), MTP = FT rt + Q3 blk.40 indexer, spec 3, 200 tokens: 36.9 / 37.4 tok/s, acceptance 0.847
  (Q2 with the same drafter 0.644): Q3 is FASTER than Q2 here and better quality.
- Expert bytes: Q2 13.27 GB, Q3 16.14 GB (dense rest 2.39 / 2.72 GB). Context costs little: 6.35 -> 6.74 GB allocated
  before the arena from 8K to 200K.
- The engine's own arena plan is noisy ("held before it" 5.9-13.9 GB, counts mapped/host pages): Q3 at 200K got arena
  11.9-12.7 GB -> hit 0.79, 18 tok/s. STRATA_METAL_ARENA_GB pins it:
    Q3 ctx 204800, 16K prompt: arena 14 -> hit 0.90, 25.2 tok/s; 16 -> 0.94; 
    Q3 ctx 204800, 4K needle prompt, 200 tok, arena 17 -> hit 0.993, 38.96 tok/s, process 23.7 GB, swapouts delta 0.
- STRATA_METAL_STREAM=0 (whole file wrapped): system swap grew 0.67 -> 3.4 GB. Rejected (invalid runs).
- Bug seen: tools/setup_qwen4.get_ple copied shard 2 (11.5 GB) instead of linking it to Q2's: replaced with a hard link
  by hand; qwen4_mac must link it itself.

## Tuning, setup and server (2026-12-11 late night)
All Q3, ctx 204800, palindrome prompt, 200 tokens, interleaved, 2 rounds, outputs byte-identical (md5) across arms:
- noise floor (same arm twice): 36.5-38.2 tok/s.
- spec 2 / 3 / 4: 33.0 / 37.4 / 36.0 (acceptance 0.914 / 0.847 / 0.746). Keep 3.
- arena 15 / 16 / 17 GB: 35.8 / 37.1 / 37.3; 17 GB showed swapouts in 3 of 4 runs. Keep 16.
- drafter: FT rt + Q3 indexer 37.0 (0.847) vs in-file blk.40 33.4 (0.705). Keep FT.
- draft vocab: latin 145K subset 36.5 vs default 106K 34.6 (0.847 vs 0.732). Keep latin.
- STRATA_METAL_PROMPT_CHUNK 2048 vs 1024 (16K prompt): prefill no better (279 vs 268, noisy), swapouts. Keep default.
- STRATA_PREFILL_CPU_SHARE=0 vs default: within noise for prefill and decode. Keep default.
- Q2 arena 14 GB: hit 1.000, 33.7 tok/s.
Setup end to end: ./setup.sh --family qwen4 --model Q3_K_XL --models-dir ... --yes --no-start: exit 0, engine built from
the pinned zip, config with STRATA_METAL_ARENA_GB=16. Server from that config: 5 coding prompts correct, 35-40 tok/s;
OpenAI tool call, tool-result round trip, streaming with thinking, Anthropic /v1/messages tool_use all fine.
Not done: serve unit tests (serve/ unchanged), other models (out of scope), oracle comparison against llama.cpp.

## 2026-12-12: Speedy's own Metal engine (the pinned upstream build above is gone)
Upstream's engine/metal at 7db5058 was ported onto Speedy's host (compile-time shape `STRATA_SHAPE=qwen4_35b`). DFlash2
is not built on Metal. DeepSeek keeps its previous runtime (`mtl_rt_ds4.mm`, `gpu/runtime_ds4.cpp`).
- Parity: Q3 greedy output byte-identical to the pinned upstream engine; 30.8 vs 30.3 tok/s interleaved (3 rounds).
- The trunk must be split first (`metal/tools/qwen4_split_gguf.py`) and Speedy's packer run on the split file.
- Q3 drafter acceptance on the code prompt: tuned 0.847, stock 0.705. Server, 1,200 tokens: 39.2 vs 35.6 tok/s.

Tiles on the M2 Pro (200-token greedy code prompt, outputs byte-identical to the old tiles):
- dense GEMV (`STRATA_METAL_QWEN4_TILES=0` turns them off): Q3 36.4 -> 38.9 tok/s (10 runs an arm, alternating),
  Q2 30.8 -> 34.4 (3 runs an arm).
- expert gate/up, 8 lanes a row: Q3 35.2 -> 36.8 (6 vs 6), Q2 31.5 -> 32.6 (4 vs 4). The machine's level drifts between
  sessions, so compare inside a pair only, and do not add the gains up.
- L (lanes a row) and K (column splits) set the order of the sums. A first version chose L by window size; Q2's greedy
  output changed. The rules now never depend on the number of tokens.
- `STRATA_METAL_MOE_GU=16,1,4` on Q2 showed 37.8 tok/s, but with a different answer that drafted better (0.887 vs 0.615).
  Not a like-for-like gain.
- Rejected: hyper-connection tiles 8_4, 4_4, 4_2, 16_16 and `STRATA_METAL_HCLD=1` (all slower or no better).
- Rejected: `STRATA_METAL_PROMPT_GEMM_MIN=8` for short prompts: prefill 6.8 -> 7.7 tok/s cold, but the next 48 tokens fell
  from 36 to 26 tok/s in the same round (the prompt buffers take 1.26 GB of the expert arena, read again afterwards).
- Draft depth, 2 rounds: Q3 code 33.1 / 35.6 / 33.9 for spec 2 / 3 / 4, prose 33.1 / 30.9 / 29.6. Q2 code 31.6 / 30.1 / 27.1,
  prose 34.3 / 33.1 / 30.7. Kept 3 for Q3 (code) and 2 for Q2.
- llama.cpp Metal (73fea30), same Q3 file: 31.3 tok/s plain (llama-bench tg128), 31.9 with draft-mtp (200 tokens, greedy).
  Plain decode is still faster there than one single-token window here (about 32 ms against 53 ms before these tiles).
- Expert down 8,2,4 (best in expert_parity's bench) against the default 4,2,4: no difference end to end on Q2 or Q3. Rejected.
- `STRATA_METAL_CTAB=0` (the i-quant grids in threadgroup memory): Q2 32.8 -> 33.5 tok/s, 3 of 3 rounds; nothing on Q3.
  Gone at full power (below), so setup does not set it.
- 190,281-token needle prompt, Q3, final tiles: found, prefill 266 tok/s (715 s), no swapouts. A 3-token window took
  67.6 ms there against 63.7 ms at a short context. (The run's own 37.5 tok/s is not usable: the model had finished
  its answer and was echoing the prompt, which the n-gram drafts guess.)

### llama.cpp's Metal kernels (73fea30) against these, same shape (14336 -> 4096), M2 Pro, best tile, us a matrix
| | Q8_0 | Q4_K | Q5_K | Q6_K | IQ3_XXS | IQ3_S | IQ4_XS |
|---|---|---|---|---|---|---|---|
| 1 token, here | 375 | 264 | 321 | 298 | 227 | 230 | 193 |
| 1 token, llama.cpp | 452 | 279 | 436 | 407 | 307 | 236 | 262 |
| 3 tokens, here | 610 | 593 | 627 | 597 | 449 | 484 | 337 |
| 3 tokens, llama.cpp | 560 | 498 | 570 | 640 | 669 | 492 | 472 |
So there was nothing to port for one token. At 3 tokens its Q8_0, Q4_K and Q5_K kernels are 8-16% faster: an open item.
What is left is probably the cost between kernels (593 barrier groups a window); not measured on its own.

### Published speeds on other Macs (read 2026-12-12)
- No measured Qwen4-35B-A3B run on an M2 Pro was found.
- Rapid-MLX's public data has Qwen3.6-35B-A3B 4-bit with MTP on an M2 Pro (16 GPU cores, 32 GB): 66.5 tok/s, 5 rounds,
  Low Power Mode off. Another model and another power mode: it shows what the chip can do, not what Qwen4 should reach.
- Everything above was measured with Low Power Mode ON; the section below with it off.

## 2026-12-12, Low Power Mode off, on the charger (`pmset` checked before and after each block)
200-token greedy answers unless noted; outputs byte-identical across the arms of each comparison.
- Level, code prompt, 5 runs: Q3 (spec 3) 42.6 tok/s, Q2 (spec 2) 38.5. With Low Power Mode on, the same day: 37.3 and 33.5
  (Q2 with CTAB=0 in both), so about +15%.
- New tiles against the old ones (dense + gate/up), 3 rounds: Q3 43.1 vs 39.9 (+8%); Q2 medians 39.0 vs 33.6 (+16%, with
  CTAB=0 against 1; CTAB alone did nothing: medians 39.0 vs 38.9).
- Draft depth 2 / 3 / 4 (2 rounds): Q3 code 42.2 / 43.1 / 42.5, prose 40.7 / 37.4 / 35.8; Q2 code 38.4 / 36.0 / 33.4, prose
  42.2 / 39.3 / 36.8. Two more Q3 prompts, 500 tokens, 3 rounds, depth 2 / 3: code 43.4 / 43.5, prose 41.9 / 41.0.
  Setup now uses 2 for both sizes.
- Server, setup's own config, one 1,200-token coding answer, one run: Q3 46.9 tok/s (46.8 at spec 3), Q2 47.7.
  Repeated later, three interleaved runs each, medians: Q3 47.3, Q2 48.2 (the numbers in docs/MAC.md); the 190K prompt 325 tok/s.
- llama.cpp (73fea30), same Q3 file, no drafts: llama-bench tg128 32.1 tok/s, pp512 448 tok/s.
- 190,281-token needle prompt, Q3, setup's config (spec 2): found, prefill 335 tok/s (568 s; 266 with Low Power Mode on), no
  swapouts. A 2-token window took 49.1 ms there.

## 2026-12-12, evening: tests before the hand-over (M2 Pro, 32 GB)
- **Flash-Next on the ported engine against main.** `main` was built with f806155 only (it does not link on a Mac without it).
  Gyro-S from the published file, streamed from the SSD, arena pinned to 11 GB in both, greedy, setup's flags. Most of the n-gram
  table was left as zeros (no room on the disk), the same file for both engines, so this is a check of sameness, not of quality.
  Output byte-identical: two short prompts (150 tokens, 2 runs each), a 3,832-token prompt (120 tokens, 2 runs each), and two of
  them again with the MTP drafter (120 tokens). Decode 7.5-8.6 tok/s on main, 7.9-8.7 here; the long prompt 125 and 132 tok/s on
  main, 135 and 136 here (power mode not recorded).
- **MTP drafter for Flash-Next on this Mac:** 12.2-13.9 tok/s with it against about 8 without, on both engines. Setup leaves it
  out below 96 GB of RAM. One run each; worth a proper A/B.
- **Flash-Next through the server:** chat, caching, streaming, OpenAI and Anthropic tool calls work.
- **Kernel parity:** every self-checking program in `metal/tests` passes on both shapes, and `expert_parity` / `moe_mm_parity --v2`
  for each type pair whose rows divide into whole blocks. A Flash-Next build crashes on pairs with 256-weight blocks in the down
  expert (640 is not a multiple of 256); main does the same. The seven DeepSeek probes in `metal/tests/dsv41` pass.
- **Two tests fixed:** `buffer_free_test` failed now and then because the GPU keep-alive's command buffer holds just-freed buffers
  until it completes; `test_prompt_workspace.py` included a header by its old path.
- **Clean install of Q2** from a fresh clone: 343 s, engine build and downloads included (the n-gram table was already there).
  The split GGUF and both drafters are bit-identical to the first install's.
- **The new tiles are not bitwise equal to the old ones.** They sum in another order. The 200-token tests gave the same output, but
  after a 60,011-token prompt (Q3) the greedy text parted at token 129, in text forced past the end of the answer. Both arms had
  given the right code word and ended the answer. A run with the same tiles repeats exactly.
- **Tiles after 60,011 tokens** (Q3, 150 tokens, new / old): 31.9 / 28.0 tok/s on battery with Low Power Mode on, 35.6 / 32.8 in the
  second pair, which ended with it off. The mode changed between the pairs, perhaps during the old arm's second run.
