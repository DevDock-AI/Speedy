# Changelog

## Speedy 0.8.1: the new engine for every single RTX 30, 40 and 50 card (2026-12-26)

**Changed**
- **One RTX 30, 40 or 50 card of 8 GB or more gets the new Qwen4 engine (Linux), also with 16 GB of RAM.** The earlier engine is used only where the new one
  cannot start or answers wrong; `--core old` still chooses it. An installed Qwen4 stays as it is until you run `./setup.sh --core new`.
  - 20 GB: 186 tok/s instead of 164 with the earlier engine (6 kinds of work, one run). Three quarters of the experts' room now follow the chat.
  - 16, 12 and 8 GB: 168, 131 and 95 tok/s against 151, 131 and 99 with the earlier engine (a 20 GB card held down to these sizes, 64 GB of RAM, one or two
    runs). The processor now computes a part of the experts that do not fit on the card (`SPEEDY_FC_HOST_EXPERTS=auto`). That needs 6 cores and 40 GB of
    RAM; without it the new engine wrote 119, 79 and 50 tok/s, and `./setup.sh --fast-4bit` (199, 125 and 71, less exact on long texts) or `--core old` is
    faster there.
  - 20 GB with 16 GB of RAM: 76 tok/s, 239 with `--fast-4bit`. The earlier engine did not start there.
- Qwen3.8-Flash-Next UD-Q4_K_XL (two cards): the same rule, the new engine stays unless it fails or answers wrong.
- Chats go straight from the graphics cards to the SSD when RAM has no room for a copy. While such a chat is saved, other chats pause: 0.6 s at 30K tokens,
  2.1 s at 150K (RTX 3080 20 GB + 10 GB). `/health` says when chats are kept on the disk alone.
- Pictures: JPEG, PNG, WebP, GIF, BMP, TIFF and AVIF are read. Other formats get an error that says so.
- `disable_parallel_tool_use` and `parallel_tool_calls: false` are followed: one call per answer.

**Security**
- Control tokens written in messages, files, tool results or tool lists stay plain text for the model, also when they are split over two parts.

**Fixed: tool calls**
- Muse: a call whose closing tags the model leaves out runs with its arguments. Before, an edit could arrive empty.
- Mistral: a list left open in a call no longer loses the arguments.
- A call of a tool the request did not declare goes to the client on every model. On Mistral, Muse, DeepSeek, GLM and Inkling it came as raw text and ended the
  agent's turn. `"undeclared_tool_calls": "text"` keeps the old behaviour.
- Parameters typed by `$ref` or `allOf` keep their value (1.10 stays 1.10, long ids stay whole). A required parameter that may be null keeps its null. NaN and
  Infinity no longer give broken JSON. A file that ends in an XML `<parameter>` element keeps its last tag.
- GLM: a call cut off by `max_tokens` or a cancel is reported as unfinished. It could reach the client with half an argument.

**Fixed: everything else**
- Qwen4 on one card of 20 GB or more with 32 GB of RAM: the earlier engine did not start, because setup gave it chats of 1M tokens and counted too little RAM.
- Mistral on one card: a long chat no longer uses up the reserved graphics memory, and asking again without a seed gives another answer.
- Mistral and Muse end with a message that names the other engine when the graphics cards are taken. Mistral no longer starts its slower engine beside it.
- Repeated equal answers keep their own thinking, also across two chats. Waiting requests are served in the order they came.
- Black or white drawings on a transparent ground are readable for the model.
- Two cards: direct copies between them are used only after a test with real data.
- An engine left behind by a killed start is always recognised and ended.
- Answers name UTF-8, so PowerShell 5.1 shows accents right. `/v1/messages` without messages is refused with 400 and does not load the model.
- Windows: start files work in folders with accents (not run on Windows by us).

**New**
- `speedy --plan --json` prints what an engine would do on this PC, without using a card; `--pc-info` describes the PC.

Against 0.8.0, two cards, temperature 0: the same texts on Qwen4, Qwen 3.8, Mistral, Muse and Muse 1M; writing within 0.3%, reading within 1.1%.

## Speedy 0.8.0: a new engine for Qwen4, and two new models (2026-12-24)

**Faster**
- **Qwen4-35B-A3B on a new engine core, for RTX 30, 40 and 50 cards (Linux):** about 300 tok/s instead of 227 on 40 replayed coding-agent
  requests (UD-Q4_K_XL, RTX 3080 20 GB + 10 GB). On rented cards, one coding chat: 694 tok/s on one RTX 5090
  (466 with the earlier engine), 342 on one RTX 4090 (267; 340 against 231 on another rented PC), 455 on two RTX PRO 4000 Blackwell (291). Prose on the RTX 4090 was slower (170 against 213, and 172 against 188).
  Setup tests it on your PC against the earlier engine (about 3 minutes) and
  keeps the earlier one where the new core does not start, answers wrong or is slower. One card under 24 GB keeps the earlier engine without a test (it was faster there on agent chats). RTX 20 cards cannot run it and keep the earlier engine. An installed Qwen4 stays as it is:
  `./setup.sh --core new` adds the new core, `--core old` goes back. ([Two engines](docs/QWEN4.md#two-engines))
  - Four chats at once of up to 256K tokens each, on two cards: `./setup.sh --family qwen4 --chats 4`.
  - Up to 32 short chats at once (`--batch 32` in the config's `args`): 16 coding chats wrote 1,804 tok/s together on one RTX 5090 (one run, 8K tokens a chat).
  - One card too small for all experts: `./setup.sh --fast-4bit` is faster (275 instead of 166 tok/s on one RTX 3080 20 GB) and less exact on
    long texts.
- **Qwen3.8-Flash-Next UD-Q4_K_XL on the new core too (Linux, two cards of 20 GB and 10 GB or more, about 96 GB of RAM):** 21.9% faster than 0.7.4 on
  average (RTX 3080 20 GB + 10 GB). Setup tests it against the earlier engine on your PC and keeps the better one; `--core old` goes back.
  Other sizes and card setups stay on the earlier engine ([docs/UNSLOTH_Q4.md](docs/UNSLOTH_Q4.md#the-new-engine-core-linux-two-cards)).
- **DeepSeek-V4.1-Flash writes 20-28% faster behind prompts of 2K to 58K tokens** (same compiler for both; the ready-made engine writes 29 to 34 tok/s, RTX 3080 20 GB + 10 GB), about 5% in short
  chats (23-26 tok/s right after the start, then 29-33): the experts in graphics memory now follow the answer. The price is a slightly higher loss (0.003 on 20 test texts, 0.008 on three others); `DS4_TIER=0` turns it off
  ([docs/DEEPSEEK41.md](docs/DEEPSEEK41.md)).

**Changed**
- **Everything is called Speedy now:** programs, settings and folders no longer carry the earlier project name (only the config files keep their names). Nothing
  to do for you: old commands, settings and configs keep working, and your settings folders move to the new name by themselves at the next start.

**Fixed**
- Setup no longer counts an old display card (GTX 10 or older) beside a usable one: it picked the wrong program, or none.
- Mistral, Muse and GLM setup say when the NVIDIA driver is too old (580 is needed) before anything is downloaded.
- Setup sees the RAM limit of a container.
- `speedy-update` of a zip install on Linux marks the new engine as a program. The updater of 0.7.4 and earlier did not, and
  the new engine then failed with "Permission denied": the server of this release repairs that at its start.

**New**
- **The packaged Terminal installs Qwen4 and Mistral 5 Nano too** (`strata install -- --family qwen4`), into your own folder.
- **Muse Glimmer 1.5 30B (experimental, Linux, two cards):** pictures, tool calls, answers as JSON under a schema.
  `./setup.sh --family muse` sets it up ([docs/MUSE.md](docs/MUSE.md)); the download is about 18 GB.
  - RTX 3080 20 GB + 10 GB, INT4 weights with their drafter, coding-agent turns with longer edits: one chat about 250 tok/s, four chats
    689 together, eight chats 946 together. Mixed texts: 185 / 521 / 811.
  - One chat of up to 1M tokens (`strata-muse-1m.json`, 20 GB + 10 GB or more): 187 tok/s, 228 behind 100K tokens, 110 behind 985K (one reply).
  - Up to eight chats of 200K tokens each, or up to 32 short ones: 32 coding chats wrote 1,410 tok/s together on two rented RTX PRO 4000
    Blackwell (one run, 16K tokens a chat). When they need more room than the cards have, the youngest reply waits; nothing is cut.
  - Our coding tests: 54 of 54 tasks solved.
  - The drafter can offer several ways on at once (idea from Sneo, MIT). It changes the speed, not the text.
  - Linux only in this release. Needs two cards. Not tested: GeForce RTX 40 and 50 cards; they have no direct card-to-card access, and
    without it Muse was about half as fast on the two RTX PRO 4000 (156 instead of 295 tok/s for code).
- **Mistral 5 Nano (experimental, Linux):** a 95B model that always thinks, calls tools and reads pictures. `./setup.sh --family mistral5`
  sets it up ([docs/MISTRAL5.md](docs/MISTRAL5.md)); the download is about 60 GB. The model has its own licence, which setup asks you
  to accept.
  - Two cards (second one 7.5 GB or more) and enough RAM take a new fast engine: on RTX 3080 20 GB + 10 GB it writes about 213 tok/s after
    a 106K-token prompt, which it reads at about 3,970 tok/s. It keeps up to 45 GB in RAM.
  - Everything else takes upstream Strata's engine (MIT): 4K-token prompt, 67 tok/s on the 20 GB card alone, 39 on the 10 GB card alone.
  - One request at a time by default. Several seats (`--batch N`) finish no more work, and each chat writes about a third as fast.
  - On two rented RTX PRO 4000 Blackwell (24 GB each) the fast engine wrote code at 341 tok/s (one run).
  - Linux only in this release. Not tested: RTX 40 cards, and RTX 50 cards without direct card-to-card access (GeForce).

**Fixed (all models)**
- A reply's thinking that a client sends back is recognised again, so long chats are read again far less often.

## Speedy 0.7.4: updates that really update, and faster Qwen4

**Fixed**
- **Updating Qwen4:** `./speedy-update` and running setup again kept the old Qwen4 engine, while the updater said "Updated". Both now
  replace it. If the download or the build fails, the old engine stays and the updater says so. Thanks to a user for the report.
- **Model files stay where your config expects them:** after an install with `tools/setup_qwen4.py`, the next `./setup.sh` moved the
  models to `Strata-data` and the config no longer found them. Setup now leaves them in place and repairs a config this already broke.
- **Qwen4 starts on port 8080** with a plain `./setup.sh`, as the README says and as the other models do. It used 8095. A `port` in the
  config or `--port` still wins.
- **Mac setup** stops before the download when the disk is too small (Q3_K_XL needs about 55 GB), says so when the disk is full, and
  prints where the model goes.

**Faster**
- **Qwen4 writes faster on NVIDIA cards** (UD-Q4_K_XL, 40 replayed agent requests, two runs each): about 3% on RTX 3080 20 GB + 10 GB
  (220.8 -> 227.4 tok/s) and about 2% on one RTX 3080 20 GB (161.5 -> 164.6).
  - Q4_K, Q5_K, Q6_K and Q8_0 experts have new GPU kernels, ported from Strata (MIT), that give bit-identical results. On by default on
    RTX 30, 40 and 50 cards; we could only run them on RTX 30.
  - With two or more cards, the share of experts sent over PCIe now follows your PC's speed (`STRATA_PCIE_AUTO_SPLIT=0` turns it off).

**Docs**
- [What is lossy besides the quant](docs/QWEN4.md#what-is-lossy-besides-the-quant): one list, and how to turn the settings off.

**Updating:** run `./speedy-update`. If another model is installed beside Qwen4 and its engine was compiled on your PC, run it twice this
one time: the first run still uses the old updater.

## Speedy 0.7.3: Macs, and GLM-5.3-Flash

**New**
- **Apple Silicon Macs (32 GB and up) run Qwen4-35B-A3B**, with 200K context, our tuned drafter and tool calls:
  `./setup.sh --family qwen4 --model Q3_K_XL`. On an M2 Pro with 32 GB: 47.3 tok/s (Q3_K_XL) and 48.2 (Q2_K_XL) on a 1,200-token coding
  answer, medians of three runs. A 190K-token prompt was read at 325 tok/s and the fact hidden in it was found. Text only for now; only
  the M2 Pro was tested ([docs/MAC.md](docs/MAC.md)). The Metal engine is now upstream Strata's at 7db5058 (MIT), for Qwen3.8-Flash-Next
  on the Mac too.
- **GLM-5.3-Flash (experimental, Linux):** text, pictures and tool calls. About 30 tok/s on RTX 3080 20 GB + 10 GB with about 82 GB of
  RAM. `tools/setup_glm53.py` sets it up ([docs/GLM53.md](docs/GLM53.md)). The engine is Project Maya's (MIT).
- **Loop nudge:** when an agent makes the same tool call three times in a row and gets the same result, the server adds one short note.
  It never blocks a call (`STRATA_TOOL_LOOP_NUDGE=0` turns it off).

**Fixed**
- **Qwen4 answers on cards up to 13 GB:** the route prior is off by default for Qwen4 on every card. It traded accuracy for speed (#64):
  without it Qwen4 writes slower on these cards (about 183 -> 144 tok/s on our RTX 3080 10 GB), and answers follow the model more closely.
  `STRATA_ROUTE_PRIOR` still turns it on, and `STRATA_UPSTREAM_DEFAULTS=1` now turns it off for every model.
- **Qwen4 setup with your own GGUF** skips the draft block inside files like UD-Q8_K_XL (#63).
- The thinking limit for tool steps now also works for Qwen4.
- A tokenizer whose number rule Speedy does not know prints a warning instead of quietly using Qwen's.
- From upstream projects: a prompt chunk size set by hand stays inside CUDA's limit; speculative decoding keeps running while a prompt
  borrows memory; a row of invalid scores gives a valid token; a larger buffer for 4-bit prompt kernels on RTX 50 (compiled only, not
  run on one).

**Mac setup**
- Shortened flags (`--mod` for `--model`) are now errors.
- An interrupted setup leaves no half-written drafter, deleted files are made again, and setup warns when the disk is too small. The
  engine refuses a model file that is cut short.

## Speedy 0.7.2: one engine for every model (2026-12-11)
Measured on 2x RTX 3080 (20 GB + 10 GB), Qwen4 Orca, the 0.7.2 engine and server code, drafter v1.1, temperature 0.6: decode ~227 tok/s on 40 real agent
requests; prompt 8K / 32K / 128K ~4700 / 6900 / 7160 tok/s.

- **One engine binary (Linux):** one `strata` runs Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini and DeepSeek-V4.1-Flash.
  It picks the engine from the model file before any GPU work; `--engine` / `STRATA_ENGINE` force one, `--engines` and
  `--which-engine` show what it has. Each engine is the same code as its separate build.
  `strata-inkling` is now a link to it. Windows keeps the separate executables for now.
- **DeepSeek-V4.1-Flash in the main engine (Linux):** the one binary includes the DeepSeek-V4.1-Flash engine. The DeepSeek-V4.1-Flash
  setup still installs its own engine package for now.
- **Release downloads (Linux):** one zip per card family, `strata-linux-x64-<rtx20|rtx30|rtx40|rtx50>.zip`, for every
  model. The `-qwen4` Linux zips are gone; the installers pick the new zip (and still read the old one for older
  versions). Windows zips are unchanged.
- **Engine fixes ported from upstream Strata, PolyStrata and Avalon** (all GPU generations): a ptxas miscompile in Q8_0
  scale stores; a stop right after generation is no longer lost; a conversation-cache borrow whose donor is gone now
  reads the prompt normally; GDN prompt tiles fit RTX 20 (Turing) shared memory; GDN chunk-16 scan ordering fix; a
  guard against an nvcc 13 miscompile on RTX 50 (sm_120); device counters cleared before kernels read them. Output on
  RTX 30 is unchanged.
- **Server and app fixes ported from upstream Strata:** a think block glued to `</think>` is split correctly; the server
  keeps waiting while the engine still reports load progress; an engine crash is no longer blamed on RAM; the app host
  answers `/api` only from the app's own page; a chat-template prefix the template refuses is ignored instead of
  failing the request; a dead engine is restarted, not reused; Stop ends the whole job (process group); file copies
  no longer use recursive `cpSync`.
- **Newer tuned drafter for new Qwen4 installs:** new installs get the 12-07 drafter (v1.1, built on Qwen's 2026-12-07
  MTP weights) from DevDock-AI/Qwen4-35B-A3B-Speedy-MTP at a pinned commit, in a new folder `mtp-rt-q8-1207-ft`:
  +4.9 % decode on replayed coding-agent turns (20 GB + 10 GB).
- **Qwen4 sampling: temperature 0.6** (was 1.0) in the shipped Qwen4 presets and the configs the installer writes; top-p
  0.95, top-k 20 unchanged. Measured: the same quality, decode +2.3 % (real agent requests) to +7.3 % (coding suite), fewer replies cut off at max_tokens.
- **`/v1/models` reports the context length:** each model entry carries its context size (`context_length`,
  `max_model_len`, `max_context_length`, and llama.cpp's `meta.n_ctx`), so clients that read it can size their prompts.
- **Tests:** the desktop app host tests run in CI (Node 22 and 24); the server's test suite (about 2000 tests) runs in CI; every pull request now runs a release preflight
  (installer tests, llama.cpp pin, card families, zip names and contents) so release builds fail before tagging, not after.

## Speedy 0.7.1: faster prompts on Qwen4 (2026-12-10)
Measured on 2x RTX 3080 (20 GB + 10 GB). Same Q8_0 file, Speedy vs Strata 0.2.28, two alternating rounds:
- Decode, 40 real agent requests: 166.3 / 165.6 vs 155.7 / 154.5 tok/s (+7 %).
- Prompt 8K: 4041 / 4125 vs 4133 / 4136 tok/s (level). 32K: 6111 / 6115 vs 5972 / 5931 (+3 %).
  128K: 6695 / 6697 vs 6221 / 6268 (+7 %).
- Orca quant: prompt 8K ~4785, 32K ~6990 tok/s; decode ~220 tok/s on real requests.

- **Opt-in int8 dense prompt projections (experimental):** `STRATA_DENSE_I8=1` runs the Q8_0 dense prompt projections
  on int8 tensor cores (CUDA, RTX 30-series and newer) instead of dequant + FP16 cuBLAS. Off by default (slower than the default path on the tested RTX 3080s); other formats
  and cards keep the cuBLAS path.
- **Chunk-16 GDN prompt recurrence (`STRATA_GDN_FUSED16`):** a tensor-core DeltaNet recurrence that fits the 100 KB
  shared memory of RTX 30-series cards (sm_80+), derived from NInfer (Apache-2.0). On in the 20 GB + 10 GB Qwen4
  presets (with `STRATA_PLE_COMPACT`, `STRATA_PLE_COPY_STREAM`, `STRATA_HC_UPMIX`); off elsewhere unless set.
- **`./setup.sh --gguf FILE` (Qwen4):** use your own Qwen4 GGUF file instead of a download. The setup now prints the path
  of the config it wrote.
- **Conversation cache sized to your RAM:** the per-layer embeddings are read from the file cache (mmap) before the
  conversation cache is cut, so less RAM costs less speed.
- **Prompt chunk 8192 on 20 GB+ cards:** the 20 GB + 10 GB Qwen4 presets and generated configs with a 20 GB-class first
  card use `--prefill auto:8192` / `STRATA_PREFILL_MAX=8192` (was 4096): +15-18 % prompt speed at 32K-400K, decode and
  tool calls unchanged, 900K prompt OK. Generated configs now use 8192 on every card with 8 GB or more (the engine still
  picks a smaller chunk when the expert cache cannot lend the room): one 10 GB RTX 3080 alone reads prompts about twice as
  fast (8K 2073 -> 3685, 32K/128K ~2290 -> ~4440 tok/s), decode unchanged.
- **One 20 GB card:** the 1x Qwen4 preset gets the same prompt switches as the 20 GB + 10 GB presets: +4-5 % prompt speed
  (8K ~4270 -> ~4460, 32K ~4600 -> ~4810, 128K ~4365 -> ~4575 tok/s), decode and tool calls unchanged.
- **Setup fixes:** `./setup.sh --family qwen4` sets up every detected card (it used only the first one); `--gpus` without
  `--vram-gb` reads each card's real VRAM (it assumed 20 GB); files reused with `--reuse-from` no longer count against
  free disk space; `--dry-run` and `--engine` work through `setup.sh`; the dry run reports reuse and "would write".
- **Fused int8 prompt kernels from Strata 0.2.28** (thanks to Strata): K-quant downs, Q8_0, Q6_K and more; on by
  default for RTX 30-series and newer (sm_86+) in the Qwen4 presets and setup-written configs
  (`STRATA_PF_FUSED=1`, `STRATA_PF_FUSED_KQD=1`): +12-15 % prompt speed on the tested 2x RTX 3080, decode unchanged.
  Older cards and AMD stay off; `STRATA_PF_FUSED=0` in the shell turns it off.
- **Mid-coverage expert cache rule from Strata 0.2.28 (#4870)** (thanks to Strata): when the GPU expert cache holds
  15-65 % of the routed experts, the adaptive tier defaults to `--adapt-every 2 --adapt-swaps 192 --adapt-decay 0.92`
  (was 4 / 96 / 0.70) and reserves up to 192 RAM exchange buffers (falls back to 96). CUDA on, AMD off;
  `STRATA_ADAPT_MID=0`/`1` forces it; `--adapt-every`/`--adapt-swaps`/`--adapt-decay` on the command line always win.
- **Watchdog limits fix from Strata 0.2.28 (#6861):** `STRATA_WATCHDOG_S` / `STRATA_WATCHDOG_IO_S` values that are not a
  whole number of seconds fall back to the default (said in the log) instead of wrapping to negative seconds.
- **`--mtp-q4` fix from Strata 0.2.28 (#5841):** with an IQ4_XS output head the draft-head buffer was too small for the
  Q4_0 rows ("mtp: writing the draft head", exit 1); it now holds the wider row.
- **Qwen4 decode speed-ups from Strata 0.2.28 (qwen4-opt)** (thanks to Strata): a faster 256-expert router (top-8 without
  the full softmax), router and expert plan in one launch when every expert is in VRAM, 2048-wide unrolled reads for the
  router and GDN projections, the shared expert gate in the router launch, and `STRATA_QFUSE` that keeps the one-token
  self-commit (now on by default on RTX 30-series with `STRATA_SMALL_UNR=3`). CUDA Qwen4 build only;
  `STRATA_Q4_OPT=0` turns all of it off. The fused router + plan gives the same expert weights as the separate router (built
  with the same fast math) and, for 5-8 rows, the plan in a fixed order.
- **Prompt-speed items from Strata 0.2.28** (thanks to Strata): CUDA builds warm cuBLAS while the experts load (the first
  prompt no longer pays the cold library load; `STRATA_PREFILL_WARM=0` skips), the QSA layers' norm + rotary run in one
  pass (same bits; `STRATA_QSA_FUSE_NR=0` restores the old chain), and RTX 30-series turn on Strata's prompt-path
  defaults `STRATA_PLE_COMPACT`, `STRATA_PLE_COPY_STREAM`, `STRATA_PF_FUSED_KQ`, `STRATA_HC_UPMIX`
  (each `=0` turns it off). `STRATA_DEQUANT_SIDE` stays off (`=1` turns it on).
- **PCIe share knobs from Strata 0.2.28 (opt-in):** `STRATA_PCIE_SHARE_MAX` (ceiling of the measured PCIe share, Strata uses
  0.95 on discrete cards, Speedy keeps 0.60) and `STRATA_PCIE_K_RULE=1` (pool-rate factor). Unset: unchanged.

## Speedy 0.7.0: a tuned Qwen4 drafter, about 10 % faster (2026-12-07)
- **`./setup.sh --quant Q8_0` works (#38):** `setup.sh`/`setup.py` now accept `--quant` (Q4_K_XL, Q3_K_XL, Q2_K_XL, Q6_K,
  Q8_0, orca), pick Qwen4 by themselves and hand it to the Qwen4 installer (before, only `tools/setup_qwen4.py` knew it).
  New `--reuse-from DIR` (repeatable; same as `--gguf-dir DIR`, for every family): model files already downloaded in
  another folder are used. Qwen4: linked when size and SHA-256 match, the PLE shard under any quant's name and the
  picture reader as any `*mmproj*.gguf` (idea from upstream Strata #7881).
- **On by default now** (each can be turned off with `=0`): `STRATA_THINK_FENCE`, `STRATA_TOOL_UNION_TYPES`,
  `STRATA_QWEN4_SEGMENT_TOK`, `STRATA_QWEN4_TAG_IDS`, `STRATA_ENGINE_DIED_RETRY` (serve), `STRATA_PLE_PAR_TOUCH`
  (Windows Qwen4 load), and `SPEEDY_DL_RETRIES=3` (Qwen4 setup: a dropped download resumes up to 3 times).
- **Tuned Qwen4 MTP drafter, downloaded by the setup:** `tools/setup_qwen4.py` fetches DevDock-AI's fine-tuned MTP draft
  head and a Latin-script draft vocabulary from Hugging Face (`DevDock-AI/Qwen4-35B-A3B-Speedy-MTP`, pinned commit,
  SHA-256 checked) for every quant and card setup (generated presets included) and points the written config's `--mtp`
  and `--mtp-draft-vocab` at it. It replaces the 2 GB stock MTP download. Any failure: the stock drafter is built as
  before; `SPEEDY_MTP_DRAFTER=stock` opts out. Measured on RTX 3080 20 GB + 10 GB, UD-Q4_K_XL: decode +9.7 % on replayed
  coding-agent turns (172.4 -> 189.2 tok/s), +6.4 % at ~113K, +4.1 % at ~442K; Orca +11.6 %.
- **Load-time GGUF LoRA adapters (`--lora PATH`, `--lora-scaled PATH SCALE`):** Apply standard `llama.cpp`-format GGUF LoRA adapters at model load time (off by default, zero decode overhead). Supports dense projections, fused Qwen4 tensor splits (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), `output.weight` / `token_embd.weight`, 3D MoE routed experts in the RAM arena, additive multi-adapter stacking, server CLI/config `"lora"`, and `/v1/models` `meta.loras` reporting. See [docs/LORA.md](docs/LORA.md).

## Speedy 0.6.9: Qwen4 on any NVIDIA card(s)
- Qwen4 runs on any NVIDIA card(s): one or several (up to 8), any VRAM. The setup no longer refuses cards under 20 GB
  (#38). Measured on RTX 3080 20 GB + 10 GB and on the 20 GB card alone; those presets are unchanged. Other setups get
  a preset generated from the measured one: layers split by VRAM, expert cache sized by the engine, context and K/V
  fitted to the cards and the RAM, the MTP drafter on (left out only on a ~6 GB card). It says so ("untested hardware, generated
  preset"). `--generate` makes one even where a measured preset fits. Q6_K, Q8_0 and orca now work on one card too.
- `--models-dir`: GGUF files another tool already downloaded (under that folder or in the Hugging Face cache) are linked
  instead of downloaded again when name, size and SHA-256 match.
- README and docs/TUNING.md: how to let an AI coding agent tune Speedy for your cards and quant.
- Flash-Next / Inkling setup: a small card in a multi-GPU split is now a warning, not a stop.
- Serve: a Qwen4 tool call written right after a literal end-of-thinking marker is recovered (port of upstream #8073).
- Serve: two warning lines, no behaviour change: a config whose `--layer-split` asks for more GPUs than are visible, and
  `--mtp` set but no drafts offered after 3 requests.
- Qwen4 setup: a second `./setup.sh` run starts the installed Qwen4 model; GPU numbers (`--gpus 0,1`) reach the
  Qwen4 installer; the downloaded engine zip and llama.cpp zip are checked by SHA-256; a driver older than 580 stops
  with a clear message.
- Tests: the pre-existing failing tools/tests checks fixed.

## Speedy 0.6.8: Qwen4 closer to llama.cpp, 1M by default (2026-12-05)
- Qwen4 presets turn the route prior off (`STRATA_ROUTE_PRIOR=0`). Answers match llama.cpp more closely: top-1 agreement
  0.887 -> 0.966 in a teacher-forced test, perplexity 12.32 -> 11.43 (llama.cpp 11.31). Speed on RTX 3080 20 GB + RTX 3080
  10 GB: short prompt -2.9%, ~113K -1.4%, ~442K +8.1%.
- Two cards get the 1M preset by default again, no longer experimental: agreement 0.971 (512K: 0.972), hidden fact found
  3 of 3 at ~700K and ~950K, 120 and 113 tok/s there. `--context 512k` still picks the 512K one.
- `--quant orca`: OrcaRouter's abliterated Qwen4-35B-A3B (`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`, Mix-33G,
  Apache-2.0; gated, needs `HF_TOKEN`) on two cards at 1M, with the drafter made from the file's own MTP block. On RTX
  3080 20 GB + RTX 3080 10 GB: ~174 tok/s short, 147 after ~113K. New card
  `configs/cards/rtx3080-20gb/2x/strata-qwen4-35b-a3b-orca-1m-20g10-vision.json`.
- `--quant Q6_K` / `--quant Q8_0`: Unsloth's UD-Q6_K and Q8_0 on two cards with the 512K preset, smoke-tested: ~160 and
  ~119 tok/s on a short prompt, 147 and 125 after ~28K, hidden fact 3 of 3. No long-context numbers yet.
- `tools/mtp_qwen4_rt.py` takes an MTP block in other types than Q8_0 (requantized to Q8_0); Q8_0 input is unchanged.
- Setup downloads use `HF_TOKEN` (or the saved `hf auth login` token) for Hugging Face, and say what to do on a gated file.
- Tests: GPU tests written for one model shape are turned off in the other shape's build; the spill check allows the
  48-byte stack frames nvcc makes for sm_86 in the Qwen4 build.
- serve/version.py -> 0.6.8.

## Speedy 0.6.7: Windows Qwen4 zips (2026-12-05)
- The Qwen4 installer's tests compare paths the way the platform writes them, so the Windows Qwen4 zips build. No change to
  what runs.

## Speedy 0.6.6: Qwen4 builds fixed (2026-12-04)
- The Qwen4 release zips now build: the Turing-only up kernel (written for Flash-Next's low rank 320) is left out of the
  Qwen4 shape, where newer nvcc checked its geometry at the definition and stopped the build. No change to what runs.
- Windows Qwen4 setup: paths with backslashes are written correctly into the preset (they broke the JSON); new test.

## Speedy 0.6.5: Qwen4 ready (2026-12-04)
- **Qwen4-35B-A3B runs on Speedy**, with its MTP drafter, pictures and 512K context (1M on two cards is experimental). On RTX 3080 20 GB + RTX 3080 10 GB with Unsloth's UD-Q4_K_XL file, one stream decodes at ~173 tok/s on a short prompt (llama.cpp in the same test: 110, +57%), 142 after ~113K tokens (llama.cpp: 91), 133 after ~442K (llama.cpp: 58), and with the 1M preset 121 after ~700K and 111 after ~950K; recall 3 of 3 at every length. One 20 GB card (512K): ~150 short, 99 at ~113K, 111 at ~442K. UD-Q3_K_XL: ~190 / 165 / 131; UD-Q2_K_XL: ~190 / 148 / 146 tok/s. Top-1 agreement with llama.cpp 0.983. In a real coding session (OpenCode, tools, 64K-256K context): median 164 tok/s over 1,797 requests, peak 267. See [docs/QWEN4.md](docs/QWEN4.md).
- Engine: llama.cpp's merged Qwen4 tensors are split at read; the in-file MTP block is left out of the trunk and the pack; every path that had Flash-Next's top-k / head counts written in takes the compiled shape. The Qwen4 engine is its own build (`-DSTRATA_SHAPE=qwen4_35b`); **Qwen3.8-Flash-Next output is unchanged** (bit-identical on GPU).
- Engine: Q4_K and IQ3_S expert down weights next to other gate/up types (Unsloth's UD-Q3_K_XL and UD-Q2_K_XL mix them); unit tests check every mix found in those files.
- Drafter: Unsloth's MTP sidecar converted to the engine's drafter form (`tools/mtp_qwen4_rt.py`); `tools/make_profile.py --n-layer` for the 40 x 256 expert profile.
- serve: Qwen4's chat template, effort levels (off / low / high / xhigh) and think state; the qwen4 pre-tokenizer; pictures reach the engine as Qwen4's `<|vision_start|> <|image_pad|> ... <|vision_end|>`.
- Setup: `./setup.sh --family qwen4` / `SETUP.bat --family qwen4` (NVIDIA, Linux and Windows; the model menu's default on one card of 20 GB or more or on 20 GB + 10 GB) downloads the files (SHA-256 checked), takes or builds the Qwen4 engine, builds the pack, expert profile, drafter and picture reader, and writes the config: the 20 GB + 10 GB preset at 1M (`configs/cards/rtx3080-20gb/2x/strata-qwen4-35b-a3b-1m-20g10-vision.json`; `--context 512k` for the 512K one) or the one-card preset at 512K (`configs/cards/rtx3080-20gb/1x/strata-qwen4-35b-a3b-512k-vision.json`). `--quant Q3_K_XL` / `Q2_K_XL` picks a smaller file. Release builds add `strata-<linux|windows>-x64-<family>-qwen4.zip` (the Qwen4 engine and its picture reader).
- serve: a tool call followed by stray closing lines (`</`, `</invoke>`, a doubled `</parameter>`) is read instead of reported as malformed; a tool call the model ends malformed never vanishes (delivered for the client to refuse, or reported as not run); a config's `env` STRATA_* settings now reach the server too, not only the engine.
- serve: opt-in switches, all off by default: STRATA_TOOLCALL_LOST_RETRY=N (write a reply that stopped inside a tool call again, at most 2), STRATA_REUSE_SENT_THINKING=1, STRATA_TOOLS_WRAPPED=1.
- serve: the tool-call parser stays fast on very large streamed arguments; string values of enum parameters stay strings; malformed messages get a 400 instead of failing later.
- serve: with `tool_choice: "none"` the request's tools now stay in the prompt, so compaction and summary turns reuse the cached prompt and start much faster. No tool call is read from the reply. STRATA_TOOL_CHOICE_NONE_KEEP_TOOLS=0 restores the old behaviour.
- serve: tool-call argument keys written in another case (for example `tabID` for `tabId`) are repaired to the declared name.
- serve: STRATA_DRAFT_STATS_LOG=<file> (off by default) writes one JSON line per finished or cancelled reply: token counts, speeds, drafts offered and accepted, sampling and drafter settings, and a sha256 of the output token ids. No prompt or output text. The file rotates at STRATA_DRAFT_STATS_MAX_MIB (64), keeping STRATA_DRAFT_STATS_KEEP (8) old files; a file that cannot be written never affects a reply.
- serve: STRATA_CHAT_LOG_DIR=<dir> (off by default, separate) keeps full chats in local files: the request, prompt token ids, output text with thinking, and output ids, joined to the draft stats by id. The directory must be mode 0700. Pictures are left out. Known key and token forms are redacted on a best-effort basis, so a secret pasted into a chat may remain. STRATA_CHAT_LOG_MAX_GIB (8) caps the total; nothing is written below STRATA_CHAT_LOG_FREE_GIB (30) of free disk.
- serve/version.py -> 0.6.5.

## Speedy 0.6.4 (2026-12-02)
- serve (Inkling): a tool call to a tool the request did not declare, or one whose arguments cannot be read, is no longer returned as raw `<tool_call>` text. The model gets one retry with a tool error (STRATA_TOOLCALL_REPAIR=0 turns it off); if that fails, the answer says which call was refused. The names are in strata_rejected_tool_calls.
- serve (Inkling): tool names with a `functions.` / `mcp__` prefix or another case resolve to the declared tool, as for Qwen; a call with a corrupted name key keeps its arguments.
- serve/version.py -> 0.6.4.

## Speedy 0.6.3 (2026-12-02)
- Fix a server test that could replace /dev/null with a regular file when the serve tests ran as root; the update cache now refuses to overwrite non-regular files.
- serve/version.py -> 0.6.3.

## Speedy 0.6.2 (2026-12-02)
Fix release. No new features; Qwen3.8-Flash-Next output text is bit-identical to 0.6.1.
- **serve: `/v1/responses` without streaming no longer crashes when the client cancels the request.**
- **serve: wrong-shaped `chat_template_kwargs`, `role` or `content` now return a 400** instead of failing later in the request.
- **serve: `/v1/responses` streaming sends keep-alives while a custom tool's input is being written**, so clients with a short idle timeout no longer drop the stream.
- **serve (Inkling): a JSON tool call with one extra closing brace keeps its arguments.**
- **serve (Inkling): a follow-up turn is routed by the engine's real prompt-end checkpoint.** With two or more parallel slots, a follow-up whose reasoning level differs from the first turn went to the wrong slot and missed the prefix cache; it now lands on the slot that holds its chat (taken from Strata).
- **Engine hardening** (no change in output or speed): the elastic K/V trim waits for every GPU before it unmaps pool chunks; the adaptive tier snapshots and decays its routing counts on the window thread before a threaded round; one unneeded block barrier removed from the native router kernel.
- **Fix: `shared_expert()` with the default `native = nullptr` no longer reads through the null pointer** (only the kernel self-test used that path; the engine always passes it).
- **Tests**: the CUDA test build compiles again (`gdn_rec_parity`); `ple_parity` now runs against a small block reference in the repository (`tests/fixtures/ple/`, regenerated by `tools/ple_capture.py`) plus the model's own files, passed with `-DSTRATA_PLE_GGUF` / `-DSTRATA_PLE_PACK`, and skips when the model is not on the machine; the kernel spill guard's sm_86 allow list was re-measured with CUDA 13.4; a test checks that enum tool parameters without a type keep word values.
- Release builds: a tag no longer builds the rtx30 zips twice.
- README: link to our free draft head on Hugging Face.
- serve/version.py -> 0.6.2.

## Speedy 0.6.1 (2026-12-02)
- **Qwen4-35B-A3B architecture support prepared.** The engine now has a second compiled shape next to Qwen3.8-Flash-Next: `-DSTRATA_SHAPE=qwen4_35b` builds the kernels, loader and layout for the expected Qwen4-35B-A3B geometry (hidden 2048, 40 layers + 1 MTP block, 256 experts top-8, fused shared expert, PLE layer and constants read from the file). It was verified on synthetic random-weight models at those shapes (`tools/qwen4_synth.py`): loader, layout and geometry checks, and the GPU kernel parity tests at the 35B shape. See [docs/QWEN4.md](docs/QWEN4.md).
- **Qwen3.8-Flash-Next is unchanged.** The default build is still the Flash-Next shape; its output text is bit-identical to the build before this change (2 of 2 runs, six prompts up to 200K tokens) and its speed is the same within run-to-run noise.
- **Fix: fused hyper-connection kernel at shapes other than Flash-Next.** `fused_gr.cu` used fixed tile and chunk sizes that only fit hidden size 2560 / low rank 320; at the 35B shape one read ran past the end of its rows. Tile, up-projection halves and the Q8_0 chunk now come from the compiled shape, with compile-time checks. The Flash-Next machine code is identical.
- **Known limits.** No Qwen4-35B model has run end to end: the shape numbers are from pre-release information and are unconfirmed. The in-file MTP drafter is not wired (its tensor names are not known yet), and the check against the real model waits for the official weights. Release binaries are the Flash-Next shape only.
- Inkling 2 Mini: unchanged.
- serve/version.py -> 0.6.1.

## Speedy 0.6.0 (2026-12-01)
- **New optional engine: Inkling 2 Mini** (`strata-inkling`, sources in `engines/inkling2/`, taken from Strata's strata-inkling 0.1.71). The release zips (Linux and Windows, rtx20 / rtx30 / rtx40 / rtx50) include `strata-inkling` next to `strata`; in a source build it is off by default. The Qwen engine and its build are unchanged. Tested on RTX 3080 20 GB + RTX 3080 10 GB with the two-card expert split; RTX 20 / 40 / 50 and Windows builds compile in CI and are untested on a GPU. Speedy's own `serve/` serves it (text and tool calls; the Inkling path ported from Strata 0.2.23), Qwen behaviour unchanged. See [docs/INKLING.md](docs/INKLING.md).
- **Measured on that pair** (one stream, decode, chat / code / JSON): SQ-10 109 / 106 / 112 tokens/s plain and 132 / 179 / 221 with the DFlash 2 drafter; SQ-20 (exact weights) 85 / 82 / 87 plain and 120 / 149 / 163 with the drafter. 64 streams at once: 781 tokens/s in total on SQ-10. Tool calls 24 of 24 well-formed.
- **Our changes on top of the stock engine**: output head kept resident, activation quantised once per step, output head split by vocabulary across both cards (+7.1% plain decode), exact verify window for the drafter, fused prompt attention on RTX 30, long-context fixes, and a KV split that runs long-context attention on both cards (decode after a 512K-token prompt 23.7 -> 41.4 tokens/s with both long-context switches, same text). Every switch is off in the code; the presets turn on the tested ones.
- **Five presets** for 20 GB + 10 GB in `configs/inkling/`: SQ-10 / SQ-15 / SQ-20 at 32K with the drafter, SQ-10 at 200K and 1M (plain). 1M loads and recalls correctly, but about half of its KV cache sits in system RAM and decode drops to about 2 tokens/s at the far end.
- **License**: our Inkling changes are under the Speedy license like the rest of Speedy's own code; code taken from Strata and the other third-party parts keep their MIT / Apache / BSD notices ([NOTICE](NOTICE)).
- README: shorter, with speed tables for both models; the full Qwen tables, coding-agent and quality results moved to [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- serve/version.py -> 0.6.0.

## Speedy 0.5.5 (2026-11-24)
- **New coding-tuned MTP drafter, downloaded from Hugging Face**: setup and updates now fetch the draft head's `dense.bin` from [DevDock-AI/Qwen3.8-Flash-Next-Speedy-MTP](https://huggingface.co/DevDock-AI/Qwen3.8-Flash-Next-Speedy-MTP), pinned to a fixed commit and checked by size and sha256. Measured against the stock draft head (same engine, back-to-back runs): about +10% decode on Signal AP-Q4_K_XL and +4% on UD-Q4_K_XL. Existing installs switch to it on their next update.
- If Hugging Face cannot be reached or a file does not match, setup falls back to the previous drafter (GitHub release asset), then to the stock one; setup never fails because of it. The download goes to a temporary file and replaces the old one only after it checks out. `HF_ENDPOINT` mirrors work. `STRATA_MTP_HF=0` skips Hugging Face; `--mtp-drafter stock` / `STRATA_MTP_DRAFTER=stock` still keep the stock drafter.
- **Fresh installs get the whole drafter from Hugging Face** (~700 MB: `dense.txt`, `experts.bin`, `draft_vocab.bin` and the tuned `dense.bin`, same pinned commit, each sha256-checked) instead of downloading ~5 GB of MTP tensors from the Qwen checkpoint and packing them. It lands in `mtp/rt-tuned`; a download resumes, and every `--draft-vocab` subset still works. If Hugging Face fails, a file does not match, `STRATA_MTP_HF=0` is set, or the stock drafter is chosen (`--mtp-drafter stock` / `STRATA_MTP_DRAFTER=stock`; the stock `dense.bin` is not on Hugging Face), setup uses the Qwen download as before.
- **Signal-3.8-Flash-Next configs count as Qwen3.8-Flash-Next for the drafter**: a config whose model name or GGUF path contains `Signal-3.8-Flash-Next` gets its `--mtp` switched to the tuned drafter on update. Nothing else in such a config is changed.
- README: Signal AP-Q4_K_XL speed rows (one RTX 3080 20 GB and 20 GB + 10 GB, with the Speedy drafter), clearer benchmark setups, quick start near the top.
- serve/version.py -> 0.5.5.

## Speedy 0.5.4 (2026-11-22)
- **A client's own "thinking off" is respected** (#30): `reasoning_effort: none`, `reasoning: {"effort": "none"}` / `{"enabled": false}`, `chat_template_kwargs: {"enable_thinking": false}` and Anthropic `thinking: disabled` are no longer raised to the reasoning effort floor on tool requests (seen with Open WebUI, which sends `enable_thinking: false` and still got thinking). The floor still covers requests that name no level (server default `none`) and explicit levels above off but below it.
- **`reasoning: {"enabled": false}` is thinking off** (Chat Completions and Responses) when no level is given; an explicit level beside it wins. Before, the server rendered its default level for it.
- **MCP tool names with a drifted `mcp__` prefix are resolved** (#6486, `STRATA_TOOL_ALIAS_MCP=0` turns it off): `mcp__bash` for a declared `bash`, or `server__tool` / `mcp__tool` for a declared `mcp__server__tool`, now call that tool instead of staying text. Only an unambiguous alias counts; an exactly declared name always wins.
- **Older pack templates keep the empty think block** (#6481): a baked `chat_template.jinja` with the `preserve_thinking is defined and ...` predicate is normalized on load, so earlier turns render as the model wrote them and the conversation cache can reuse them. Our packs are already fixed and load unchanged.
- **`</think>` after a sentence-closing quote ends the thinking** (`STRATA_THINK_CLOSE_QUOTE=0` turns it off): `...he said."</think>Answer` was read as a quoted mention of the tag. A quote pair around the tag is still a mention.
- **Loop breaker: polling is not masked** (`STRATA_LOOP_BREAKER_POLL_EXEMPT=0` turns it off): a shell call that only waits or looks (`sleep N`, `wait`, `tail` of a log, `git status`, `ps`/`pgrep`/`jobs`, `kill -0`, `sleep N; <read-only command>`) still gets the loop note but never starts or extends the tool mask, and does not end an edit-cycle hold. Log lines say `poll-exempt`.
- **`--api-key-file` / `"api_key_file"`**: read the API key from a file so it is not in the process list. `--api-key` wins when both are given; a missing or empty file stops the start with a clear error.
- **Replicas: an early-stopped reply no longer leaks into the next request** (edge0 #318): with `replicas` (one engine per GPU group), a reply that ended early (stop string, client gone) now stops and drains its engine before the replica takes the next request. Before, that drain ran later, so the next request on that replica could get a 0-token `length` reply or another request's tokens. Layer-split and single-engine setups were not affected.
- **A tool call with a broken repeated parameter is still a call**: `<parameter=replace_all>false</parameter>` followed by a second `<parameter=replace_all` that lost its `>` turned the whole call into plain text (a streamed call started but never finished). Now the call comes through and the first value counts.
- Test: a thinking budget limits only the thinking (budget 800 + `max_tokens` 3000 still allows an answer longer than 800 tokens).
- **AGENTS.md template for coding agents** (docs/agents/AGENTS.coding.md) with two new rules: start background processes detached and stop them by PID; test a stated limit below, at and above it. docs/CODING_AGENTS.md recommends OpenCode `permission.bash: "allow"` for unattended runs (keep `ask` for destructive commands).
- serve/version.py -> 0.5.4.

## Speedy 0.5.3 (2026-11-21)
- **Loop breaker catches edit cycles** (on with the loop breaker; `STRATA_LOOP_BREAKER_CYCLE=0` turns it off): successful edits that go back and forth on one file while nothing else gets done were invisible to the 0.5.1 rules, because every edit succeeded and differed from the one before (seen: `PLAN.md` checkboxes `[ ]` -> `[~]` -> `[x]` -> `[ ]` for hundreds of requests). Now counted, since the last other work (a call that did not fail and is not about that file): an edit that restores text an earlier edit replaced (second time), a third different change of the same lines' checkbox marks, four edits in a row that each rewrite what the one before wrote, the same sequence of calls with the same results going round (period 2 to 6, a write in it), four turns in a row whose edits all failed (any file, any error text), and the same for whole-file writes and todo-list calls that return to an earlier content.
- **The mask now holds**: the first cycle turn gets a note that says to stop updating the file and do the next real step; from the second on, every file-editing and todo-list tool (not only the one that looped: masking `edit` alone moved the same rewrite to `write`) is kept out of the reply until two turns of other work followed, four after a relapse, up to eight. A relapse on the same file is caught on its second edit. The shell is never masked by a cycle, and a round that holds other calls (edit -> test -> revert -> test with the same results) gets the note only.
- **Not a cycle**: many edits of one file in a row while building it, edit -> test cycles, one plan update per finished step, several edits sent in one turn, a single undo, a retry after a failed edit. Eight turns in a row that only edit the session plan (`PLAN.md`, `TODO.md`) or the todo list get a soft note, never a mask.
- A failed-edit result now also means Claude Code's `<tool_use_error>` / "has not been read" / "modified since" texts.
- **Tool-name constraining rewritten: it no longer steers the model to the wrong tool** (`STRATA_TOOLCALL_CONSTRAIN`, now on by default; `0` turns it off). Since 0.4.6 the server stopped at every `<tool_call>`, wrote `\n<function=` itself and let the model pick the name under a bias. Qwen's vocabulary spells `<function=bash>` as `<function` `=b` `ash` `>` (and `=g`+`lob`, `=g`+`rep`, `=read`, `=t`+`od`+`ow`+`rite`), so the forced bare `=` token was a place the model only knows from the names written `=`+NAME: `write`, `edit`, `skill`, `task`, `webfetch`. Seen on an agent benchmark with OpenCode's ten tools: 2,377 of 2,387 constrained openings named one of those five (write 2,307) while the thinking said "invoke the `bash` tool"; one task made 1,665 `write` calls and 3 `bash` calls. With the flag off the same model wrote 81 openings, every one in the tokenizer's own spelling, 59 of them bash, and the three tasks took 76 requests instead of 2,421. Now the model writes the opening itself; the server reads along and steps in only at the first token after which no declared name can follow (another letter case and the parser's aliases count as declared). What was written stays; the rest is finished under a mask in which the model's own ranking decides: tokens every remaining name shares are written directly, and where names part, one one-token request gives the same bias to every token that continues a declared name. A valid opening costs no extra request (before: one or more per call, 20 to 600 ms). `STRATA_TOOLCALL_CONSTRAIN=eager` keeps the mask at every call, without the forced `=`. The pick keeps the request's own `-100` bans and runs without the repetition penalty (the engine applies it after the bias). Not applied when the request defers tools.
- **Tool call repair** forced the same bare `=` (`<tool_call>\n<function=`); it now forces only the tokens every declared name's opening shares.
- **"Says X, does Y"** (`STRATA_TOOLCALL_INTENT`, on; `0` turns it off): when the last sentence before a reply's first call states the tool it is about to call ("invoke the `bash` tool", "call bash instead", "let me run `cmd`") and the opening names another, the opening is written again with the stated tool, once per reply, before anything of it is streamed. Narrow on purpose: declared names only, the last sentence only, no questions, quotes, negations or later steps, and no change when the call made is the shell, a tool that only looks (read, grep, glob) or, for an edit tool, another edit tool. Where the server could not rewrite it (engine-side mask, `--batch`), such a turn gets a note after its result. On the looping benchmark transcripts it finds 1,944 such turns (1,937 of them "said bash / glob / grep / read / todowrite, called write / edit / skill / task"); on 17,300 turns of ordinary OpenCode sessions 5 (all in two sessions that were looping the same way), on 19,980 Claude Code turns none.
- **Junk writes are not work done** (loop breaker): a dummy file written in place of the step the reply described (`/tmp/opencode/cr8` holding `cr8`, `placeholder.txt` `x` -> `y`; a whole file of at most 64 bytes in a scratch directory, at most 16 bytes of change to a dummy-named file, at most 8 bytes in a file named like `x` or `cr8`) no longer counts as other work or as a workspace change: three in a row are a loop (note, then `write` masked), four turns in a row an edit cycle (note, then every editing tool masked until other work followed). Real files in a scratch directory, small edits of real files and the session plan are not judged by it.
- serve/version.py -> 0.5.3.

## Speedy 0.5.2 (2026-11-21, folded into 0.5.3)
- **Updates bring the 0.5 settings** (UPDATE.bat / `./speedy-update`, `setup.py --update`): each installed Qwen3.8-Flash-Next config gets what a fresh 0.5 install writes. The tuned MTP drafter (downloaded and SHA-checked; offline or a bad file keeps the stock one), the thinking budgets of our old generic presets (16384 / 8192 / 4096) dropped so the server default 32768 applies (the old Q2_0 "low" preset's `reasoning_effort: low` with them), and the Speedy tool-call env everywhere plus the 1-GPU speed profile on one NVIDIA card with a UD-* file. Kept: `"mtp_drafter": "stock"` / `STRATA_MTP_DRAFTER=stock`, any other budget, env entries and engine options already set, configs set up with `--speedy-profile upstream`; Qwen3.6 and DeepSeek configs are not touched. Each changed config is backed up as `strata-*.json.bak-0.5.2` and the update prints what changed and how to revert it. A second update changes nothing.
- Setup records `"speedy_profile": "upstream"` and `"mtp_drafter": "stock"` in the config when they are chosen, so an update respects them.
- serve/version.py -> 0.5.2.

## Speedy 0.5.1 (2026-11-21)
- **Loop breaker catches repeated failing edits/writes**: a write or edit whose result says it did nothing (not found, error, no match, unchanged) no longer counts as a workspace change, so the same failing call repeated is a loop (note, then the tool masked for one reply). A successful write still resets it, so edit -> test -> edit -> test is not a loop.
- **Near-identical repeats**: the same tool returning the same result 3 times in a row is a loop even when the arguments differ (a failing result, or arguments that differ only slightly). Results are compared with call ids, hex ids, timestamps and durations normalized; arguments with sorted keys.
- **Repeat warning backstop**: with the loop breaker on, the plain repeat note (same name and arguments) is still added for a call made 3+ times; a turn never gets two notes.
- **Serve fixes from upstream Strata #6474 / #6471**: restart-safe slot cleanup, STOP on an abandoned batch admission.
- serve/version.py -> 0.5.1.

## Speedy 0.5.0 (2026-11-21)
- **Smarter agent defaults** (serve; every one can be turned off, see docs/SPEEDY_DEFAULTS.md): thinking level `medium` and a 32768-token thinking budget when the config names none; the reasoning nudge at 60%/80% of the budget; the loop breaker (note naming the next step, repeated tool masked for one reply, no thinking floor); a 6144-token thinking cap on replies that follow a tool result; the answer-room reserve now also for max_tokens 128..1023 on every model family.
- **Reasoning restore**: a tool-call turn's thinking is restored by call id and spliced back, so the conversation cache continues instead of re-reading (`STRATA_REASONING_RESTORE=0` turns it off).
- **Tool calls**: argument shape repair (Strata #6315), an indented bare `<function=` held while streaming (Strata #6138), lenient missing `</parameter>`, schema-typed coercion, plural/singular parameter names (#6285), opt-in constrained tool-name decoding in the engine (Strata #5969, #6022 shape).
- **Robustness**: a stalled request body gets a 408 and frees its slot (Strata #6107, `STRATA_BODY_STALL_S`, 30 s); a client that stops reading is dropped after 120 s without progress (`STRATA_STREAM_WRITE_TIMEOUT_S`, Strata #6153 idea); a GPU that stopped answering ends the engine (#5990); `/v1/messages` timings and decode speed in the monitor.
- **Low-RAM / small-VRAM (upstream Strata v0.2.17)**: setup's RAM budget is the RAM less 17 GB from 64 GB up (old rule below 64 GB), with the reading rounded to the PC's sold size; cgroup v1 clean-cache credit and hybrid hosts; `STRATA_ADAPT_FETCH=2` default on RTX 50 cards of 16 GB or less (#2964), opt-in elsewhere; the layer-major walk counts the model's experts (#5104, #6018).
- **Setup**: a 1-GPU tuned profile (`--speedy-profile tuned`, default) writes our presets' route prior, routed prompt stream, two-pass select, GDN tensor cores and tool-call env; the tuned MTP drafter (`--mtp-drafter tuned`, default; Qwen Community License 1.0, licenses/Qwen-Community-License-1.0.txt); ccache/sccache off for vendored ggml builds (#6172); Hyper-V GPU-PV detection (#4718); WDDM shared reserve on 2+ cards; port-busy check before the download; python fallback in setup.sh.
- **Nudges and caps**: the reasoning nudge is skipped when the reply has no room left for it, and no staged nudges are sent under short max_tokens; a nudge keeps a forced tool call (`tool_choice`); the 6144-token tool-step thinking cap applies only when the request names no thinking budget of its own.
- **Setup VRAM fit check** (#25): a single-GPU Flash-Next config that cannot fit the card is caught before the download, with a clear error naming the card, the need and the options; an engine that exits at start prints a hint on the likely cause.
- **Resident quant pick on big cards** (#23): setup picks the best quant a large card holds fully resident; docs/BENCHMARKS.md notes `cache_prompt`.
- **setup.sh** (#24): python fallback, free-port check, benchmark doc.
- serve/version.py -> 0.5.0.

## Speedy 0.4.12 (2026-11-19)
- **Quoted `</think>` stays reasoning**: a typed `\n` right before the tag with a quote or backtick up to four characters back (`` `\n</think>\n\n` ``) is the model writing about its own tag, so the thinking no longer ends there. A real line break after the tag still ends it.
- **TCP_NODELAY on accepted sockets** (on by default, `STRATA_TCP_NODELAY=0` keeps Nagle on): small SSE chunks go out at once instead of waiting on the client's delayed ACK.
- **Optional malloc arena limit** (`"malloc_arena_max"` config key, `STRATA_MALLOC_ARENA_MAX` env; default 0 = glibc's own limit): caps glibc malloc arenas on Linux, with mallopt in the server and `MALLOC_ARENA_MAX` for the engine, to keep host RSS down.
- serve/version.py -> 0.4.12.

## Speedy 0.4.11 (2026-11-18)
- **Reasoning effort floor** (`"reasoning_effort_floor"` config key, `STRATA_REASONING_EFFORT_FLOOR` env; `low` / `medium` / `high` / `off`, default `low`): a request that offers tools and asks for a thinking level below the floor (`none` / `off`, `enable_thinking: false`, Anthropic `thinking: disabled`, or a server default of `none`) is raised to the floor, on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`. Reason: a quality drop with effort `none` on agent/tool requests at long context. Requests that name no level, set their own reasoning budget, or have no tools are unchanged. Opt-in `"reasoning_effort_floor_ctx_tokens"` (`STRATA_REASONING_EFFORT_FLOOR_CTX_TOKENS`, default 0 = off) applies the floor to requests without tools too when the prompt is estimated above that many tokens. The env values are read by the server process itself (process environment, then the config's `env`). Logged at start and once per raised request.
- **Suffix drafter 8-gram table** (`STRATA_SUFFIX_NGRAM8`, on by default, `0` turns it off): a second table indexes every 8-gram next to the trigram table, so a quoted stretch still finds an older source when a common trigram's slots are filled by newer repeats (long-context file edits). Proposals take the longest match of both. Greedy output is bit-identical; host RAM only (one more table of the trigram table's size), no VRAM.
- **Reasoning loop detector from 300 words**: the repeat check now covers reasoning from 300 words on (all of it, up to the last 2,000 words as before); before, reasoning under 2,000 words was never checked, so short filler loops were missed.
- **`context_length` in `/v1/models`** (Strata #6116): clients that read `context_length` / `max_context_length` see the engine's context instead of assuming 32768.
- **Lost device named in the release drain; ordered pinned frees** (Strata #6135, #5990): a GPU error while waiting for in-flight work is recorded and reported as a lost device instead of a verifier bug; buffers the GPU reads are freed only after the streams that use them finish.
- **Optional small-upload ring** (Strata #6124, `STRATA_SMALL_UPLOAD_RING=1`, default off): uploads of at most 64 KiB use their own ring of 60 slots, so the host can run further ahead of the device on a layer split (about 3.75 MiB more pinned host memory when on). Adds `pinned_ring_test`.
- **logit_bias upload ordered with sampling**: the bias is copied on the sampling stream, so a draw can no longer read a half-written bias.
- **strata_bench**: a streamed delta that carries only tool calls counts as the first token (tool-call turns report a TTFT).
- serve/version.py -> 0.4.11.

## Speedy 0.4.10 (2026-11-16)
- **Async checkpoint copies on a layer split** (Strata #6075): with `STRATA_CKPT_ASYNC=1`, one lock now covers the resize of the shared checkpoint staging buffer, the device copy into it and the background copy's submit, and a copy another stage queued is waited for first. Before, one stage could free the buffer while another stage's copy still read it ("invalid resource handle", then SIGSEGV). Off by default.
- **`STRATA_EMBED_VRAM=1` is ignored on a layer split** (as in edge0 2a84e52b): the token embedding table must be readable from every stage's card (the MTP draft layer runs on the last one), so it stays in mapped host memory and the log says why. Before, the draft layer read the first card's VRAM pointer from the last card (illegal memory access). The MTP fallback gather also reports a missing `token_embd` table instead of reading a null pointer.
- **A prefill CUDA error ends the engine at once** (Strata #6054): the prompt kernels' error check used `std::exit`, which could hang in static destructors while other threads held the GPU, so the server waited for its 300 s silence watchdog. It now prints the reason (out of memory is named as such) and exits immediately; the server sees the engine end and fails the request with an error.
- **Requests during shutdown get an error** (Strata #6055): on Ctrl+C / SIGINT the server refuses new inference requests with 503 `server_draining` whether or not `--shutdown-timeout` is set, and a request cut off because the engine is closing ends with an error instead of a reply of 0 tokens with `finish_reason: "length"`.
- **Periodic prompt checkpoints on a fixed grid** (Strata #6052): `--prompt-cache-every` checkpoints are due every N tokens from where the read started, not N tokens after the last checkpoint's chunk end. With equal prompt chunks slightly shorter than N (the host-aware plan, e.g. `--prefill auto:16384` with the default 16384), every other chunk end was skipped, so a follow-up turn re-read up to twice as much of the prompt.
- **RTX 50 (sm_120): NVFP4 prompt on FP4 tensor cores by default, experimental on RTX 50, community results welcome.** On sm_120 the engine now defaults `STRATA_PREFILL_NVFP4=w4a4` (the existing FP4 x FP4 prompt kernel, built only for `120a`), for NVFP4 experts only; `STRATA_NVFP4_PROMPT=0` or `STRATA_DEFAULTS=026` keeps `w4a8`, an explicit `STRATA_PREFILL_NVFP4` wins. Not measured on an RTX 50 by us (see docs/NVFP4.md for the KL trade-off). Every other architecture, RTX 30/40 included, is unchanged; `nv_defaults_test` covers the gate.

## Speedy 0.4.9 (2026-11-15)
- **Default sampling values reverted to the proven set** after an IFBench comparison (79 vs 68 prompt-level loose): `"default_sampling": "on"` now means temperature 0.6, top_p 0.95, top_k 20, min_p 0, repetition_penalty 1.0, presence_penalty 0. Presets that had presence_penalty 1.5 before 0.4.8 get their old values back as a `default_sampling` JSON object; the client can still override every field.

## Speedy 0.4.8 (2026-11-15)
- **Server-side default sampling** (`STRATA_DEFAULT_SAMPLING` env, `"default_sampling"` config key): fills only the sampling fields a request leaves out, on every route (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`). `on` = temperature 0.33, top_k 20, top_p 1.0, min_p 0.08, repetition_penalty 1.0, presence_penalty 0.06 (same tool-call/coding pass rate as greedy on UD-Q4_K_XL, about +10 % decode at 55K from higher MTP acceptance); `off` = no server or model-card defaults (absent fields greedy); or a JSON object of fields. Client fields always win; an explicit `temperature: 0` stays greedy and gets no defaulted penalty. On in all `configs/cards/` presets (replacing their `sampling` block). Logged at start, reported in `GET /speedy/version` and `/health` (`default_sampling`).
- **Server default reasoning effort** (`STRATA_DEFAULT_REASONING_EFFORT` env, `"default_reasoning_effort"` config key; `low` / `medium` / `high` / `max` / `off`): the thinking level for requests that name none. The client always wins: a request's own `reasoning_effort` / `reasoning`, `chat_template_kwargs`, Anthropic `thinking` / `output_config` or `reasoning_budget_tokens` gets no default. The older `"reasoning_effort"` key still works (read after the new one). `medium` in all `configs/cards/` presets (`strata-final-reason-low` keeps `low`). Logged at start, reported in `GET /speedy/version` and `/health` (`default_reasoning_effort`).
- **Opt-in `STRATA_DEFER_HITS_FUSE=1`**: deferred verify layers (`STRATA_VERIFY_DEFER_CPU`) fold `moe_hit_add` into the deferred row copy (same rounding), one graph node fewer per deferred layer and group. Off by default.
- **`STRATA_GRAPH_PRIO=1`** (already in the engine, opt-in): the verify window graph's kernel nodes run at their capturing stream's priority; bit-exact. Used together with the defer-hits fuse in the 20 GB + 10 GB production setup (UD-IQ4_XS and UD-Q4_K_XL).
- **Tools added in the conversation** (Strata #6005): Anthropic `tool_addition` blocks in a system message inside `messages` (Claude Code sends tools of MCP servers that connect mid-session this way) are now read: the tool is shown to the model where it was added (like a `tool_reference`, so the prompt's tool list and its cache stay the same) and a call for it is parsed as a tool call. Before, the block was dropped and the tool was invisible.
- **OpenAI compatibility for `/v1/models`:** every entry now has `created` (unix time) and `owned_by` (`"speedy"`), which strict OpenAI clients require.
- **RTX 3080 20 GB (one card) presets** in `configs/cards/rtx3080-20gb/1x/` (Q2_0, IQ3_S, UD-IQ3_XXS, UD-IQ4_XS, UD-Q4_K_XL at 229K and 1M) with `CARD.md`, and a README table.
- **Licence wording:** NOTICE and docs now say Speedy's own code is under the Speedy Personal & Non-Commercial License (LICENSE); code from Strata stays MIT (`licenses/Strata-MIT.txt`). README notes the 144 GB RAM of the 20 GB + 10 GB machine.

## Speedy 0.4.7 (2026-11-14)
- **New-release notice and `speedy-update`:** the server checks GitHub's latest release at start and every `STRATA_UPDATE_CHECK_HOURS` (3) hours in the background, anonymously (User-Agent `Speedy/<version>` only), cached in the user cache dir; a newer one is logged, reported in `GET /speedy/version` and `/health` (`"speedy"`), and sent as the `X-Speedy-Update` header. Never in model output, never installs by itself; `STRATA_UPDATE_CHECK=0` turns it off. `./speedy-update` (`serve/update.py`) updates a git checkout (release tag + rebuild, `--rollback`) or a zip install (verified engine zip unpacked beside the old one); `--check`, `--yes`.
- **Crash stack traces in the server** (Strata #5921): faulthandler is armed in `serve/server.py`, so a native crash prints the Python stack of every thread; SIGUSR1 prints them on a hang. `STRATA_NO_FAULTHANDLER=1` turns it off.

## Speedy 0.4.6 (2026-11-13)
- **Constrained tool-call opening** (`STRATA_TOOLCALL_CONSTRAIN=1`, opt-in): when the model writes `<tool_call>`, the next text is `\n<function=` (forced) and then one of the request's declared tool names and `>\n`, picked by the model one token at a time under a logit bias that only lets through tokens that continue a declared name (the rest is forced once one name is left). Decoding is free again after it. The bias is applied where the engine samples (the verifier), so an MTP/speculative draft that breaks it is rejected like any other draft. Stops the `<4>` / `<=edit>` / undeclared-name slips at the token after `<tool_call>`. Needs an engine with `logit_bias=1` and no `--batch`; otherwise off. Logs `[strata] constrained tool call: NAME (picks, ms)`, metric `strata:tool_calls_constrained_total`.
- **Old thinking dropped at long context** (`STRATA_DROP_THINKING_ABOVE=N`, opt-in, e.g. 300000): when the conversation is above about N tokens, the thinking of older assistant turns is left out of the prompt (the last turn keeps its own). The turns that lose it are fixed in blocks of `STRATA_DROP_THINKING_STEP` (16) assistant turns, so the prompt prefix changes once per block, not on every request. Logs the tokens saved, metric `strata:thinking_tokens_dropped_total`.
- **Repeat warning** (`STRATA_REPEAT_WARN=1`, opt-in): an assistant tool call identical (name and arguments) to one of the previous `STRATA_REPEAT_WARN_WINDOW` (3) calls gets a short note after its result ("You already made this exact call; its result is above. Do something different."), and the latest one is logged to `STRATA_TOOLCALL_FAIL_LOG` with outcome `repeat`. Metric `strata:tool_call_repeats_total`.

## Speedy 0.4.5 (2026-11-13)
- **Tool call repair** (`STRATA_TOOLCALL_REPAIR=1`, on in the presets): when a reply holds a `<tool_call>` that does not parse into a call of a declared tool (seen on UD-Q4_K_XL at 80-220K context: `<4>`, `<=edit>`, `<` where `<function=NAME>` belongs), the broken text is held back and the call is regenerated from the cached prefix with `<function=` forced (up to 2 tries); if every try fails the original reply is returned as before. Logs `tool call repaired`, metric `strata:tool_calls_repaired_total`.
- **Malformed tool calls are logged** one JSON line each to `STRATA_TOOLCALL_FAIL_LOG` (outcome repaired / failed / off / unrepaired, declared tools, snippet).
- Strata #5901: finish tool arguments that quote an unclosed call. Strata #5883: keep a value whose text has `</parameter>` then `</function>`. Strata #3371: a CPU image reader starts on demand without elastic VRAM.

## Speedy 0.4.4 (2026-11-12)
- **Opt-in `--conversation-cache-rewind-keep N`** (Strata #5862): when a follow-up resumes the live conversation and at most N of its live tokens are past the resume point (shared prefix proven equal), the park is skipped instead of copying the whole K/V image. On 2x RTX 3080 (20 GB + 10 GB) at ~271K tokens, a follow-up whose answer was edited (splice miss): first token 0.90/0.80 s vs 1.50/0.92 s, parks 13 -> 1; normal follow-ups unchanged (0.23-0.25 s, splice hit). Default 0 parks as before.

## Speedy 0.4.3 (2026-11-12)
- **Follow-up turns reuse the cache after a reply ends early or hits max_tokens** (Strata #4677 + 13eedf55, now on every backend): a decode window commits only the rows the request can still emit (up to max_new and the first EOS), so the kept conversation is exactly what the client got. Fresh-session test: turn-2 cache hits 10/10 vs 4/10 (median time to first token 0.15 s vs 1.36 s). No emitted token changes; `STRATA_SERVE_STOP_BOUND=0` turns it off.
- **Route prior: no crash on a degenerate router row** (Strata #5655): a token whose router logits are all NaN/-inf keeps the router's own top-k instead of publishing a sentinel id (which was an out-of-bounds write and an "expert id is out of range" abort). Out-of-range ids are now reported with layer, entry and id.

## Speedy 0.4.2 (2026-11-12)
- **Opt-in `STRATA_PREFILL_ROUTED_STREAM_PP=1`** (with `STRATA_PREFILL_ROUTED_STREAM=1`): the routed expert stream also runs on the primary of a two-GPU prompt (chunks up to `STRATA_PREFILL_ROUTED_STREAM_PP_MAX`, default 4096 tokens). Same bits (in-process off/on gate); UD-IQ4_XS warm turns 4-16 % faster. On in the 2x RTX 3080 presets.
- **Strata #5805:** a bare `<function=...>` tool call inside the reasoning is read as a tool call; a lone `<parameter=arguments>` is unwrapped.
- **Strata #3517:** the conversation cache pin follows the system-prompt root, not chain item 0.

## Speedy 0.4.1 (2026-11-11)
- **Two windows + penalties: no deadlock when the penalty-history staging grows** (PR #9 by William Stone): the pinned staging is sized once at capture, instead of being freed and reallocated while the other window is in flight.
- UD-Q4_K_XL presets: STRATA_RP_SNAPSHOT=1 - the route prior reads the experts resident at load, so answers no longer depend on expert-swap timing (some UD-Q4_K_XL answers could end early on two windows; greedy test 48/48 x2 with it). Costs ~15-20 % decode on UD-Q4_K_XL; IQ4_XS/IQ3_S/Q2_0 unchanged.
- **Follow-up turns stay in the conversation cache:** an assistant turn sent back without its thinking is re-encoded from the exact ids the model generated (whitespace at the start of the thinking or at a cut-off end no longer breaks the prefix). Follow-up turn 2 cache hits 5/6 vs 3/6 in a fresh-session test; every turn that cannot be re-encoded logs `[strata] restored turn not spliced: <reason>`.
- **Tool steps a client merged into one assistant message are split back** to the steps the server generated, so the cached prompt is reused (`STRATA_TOOL_STEP_SPLIT=0` turns it off).
- **Opt-in `"canonical_tools": true`** renders tools in a stable order (sorted names and keys).

## Speedy 0.4.0 (2026-11-09), two windows fixed, one 0..1M preset, Strata serve fixes
Measured on 2x / 1x RTX 3080 10 GB (P620, TR 5975WX, 128 GB DDR4-3200).
- **Two-window cut-off answers fixed** (`STRATA_PW_RES_PATCH`, default on with `--pipeline-windows 2`): the route
  prior read a residency table the pipelined loop did not keep current, and UD-Q4_K_XL ended short answers early (up
  to 18 of 48). Each stage now keeps a dirty list and patches its table on its own stream before every window. Both
  UD-Q4_K_XL presets are back on two windows: decode +25 % (229K) / +30 % (1M), greedy cut-offs 1 of 192.
- **One UD-IQ4_XS preset from 0 to 1M** (`STRATA_IDX_ELASTIC`, `STRATA_KV_HOST_ELASTIC`, `STRATA_ROPE_HOST`, yarn x4):
  the indexer and the host K/V copy grow with the request. Growth to 1M: 9/9 recall. With two windows a reply ends
  ("length") at prompt + 16384 tokens, the reasoning budget admission reserves.
- **UD-IQ4_XS 2x:** prompt chunk up to 16384 and 24K resident K/V: prefill +7-11 % (55K-185K), decode +3.6 %.
- **`STRATA_GDN_TC=1`** (split tensor-core GDN) on UD-IQ4_XS and UD-Q4_K_XL 229K, 2x and 1x: prefill +1-4 %.
- **Presence penalty 1.5 -> 0** on the UD presets (needle and gate tests clean, no loops).
- **One prompt-chunk size for both cards:** re-sending an 824K prompt takes 7 s instead of 329 s.
- **Route-prior NaN guard** (as Strata #5655): a non-finite router row still picks 10 real experts.
- **Strata #5643** (follow-up turns restore the reasoning a client dropped, so the cached prompt is reused): turn-2
  time to first token 1.44 s -> 0.23-0.28 s median. **#5648**: a tool call whose opener lost its `<` is recovered.
- **1x presets: `--vram-reserve-mib 444`** (was 700): the engine now reserves 256 MiB more after the expert cache;
  700 cost single-card prefill 10 % (UD-IQ4_XS) / 17 % (UD-Q4_K_XL). See configs/cards/rtx3080-10gb/CARD.md.
- **bench/speedbench.py** reads the request's own timing line, not its reasoning follow-up (longer prompt, all reused).
- 2x `strata-ud-iq4_xs-1m-2gpu.json` removed: `ud-iq4_xs-1m` is now an alias of the 0..1M preset.
- **Rejected after measurement:** CPU share of short prompt chunks, arena release, HANDOFF_PIPE, GDN_SPLIT, QFUSE,
  EXPDEC_R=2, CPU prefetch distance, q4_0 K/V for 1M, route prior weaker/off (fixes the cut-offs at -20/-38 % decode),
  16K chunks / 24K resident on one card (slower), Strata #5595.

## Speedy 0.3.0 (2026-11-01), unified single- and dual-GPU, on Strata v0.2.7.1
- **One codebase for one or two GPUs.** The single-GPU edition (1GPU 0.2.0) and the dual-GPU edition are merged. A
  preset with `--layer-split` runs two cards; without it the engine runs on one. Production presets for both are in
  `configs/production-1gpu/` and `configs/production-2gpu/`, including the 1M tier on two GPUs.
- **#3559 stage-local HC_Q8 upload** (havok2-htwo): on a trimmed split each card uploads only its own Q8_0 rows.
  This gives UD-IQ4_XS and UD-Q4_K_XL +7-11 % expert slots per card (292 / 345 MiB saved).
- **`STRATA_PREFILL_STREAM_MIN=512`** on UD-IQ4_XS (two GPUs): follow-up turns of 730 tokens take 2.15 -> 1.86 s, and 958 tokens 1.94 -> 1.77 s.
- **`"parallel": 2` presets** in `configs/production-2gpu/parallel2/`. These are measured, not the default: slower on
  2x 10 GB (two clients 42-48 s against 33 s queued; single-user decode -15-19 %).
- **Evals:** `evals/` has the IFBench and LiveCodeBench harness. UD-Q4_K_XL scores 81.0 on IFBench (card BF16: 81.3).
- **Releases and updates** now point at DevDock-AI/Speedy.
- **Rejected after measurement:** `STRATA_MMQ_DIRECT` (neutral), #2427 and split QSA attention (tolerance gate),
  `EXP_MODE=8`, `HELP_FRAC 0.45`, `NT=256`, Talus union-KV, StrataFast-style prompt split.

## Speedy 2GPU 0.1.0 (2026-10-31), dual-GPU edition, on Speedy 0.1.0 / Strata v0.2.7.1
Two RTX 3080 10 GB; numbers in README and docs/EDITION-2GPU.md.
- **Layer split with per-card weight trim** (from Hardin22's Strata-DualGPU, ported by cobra91): each card keeps only
  its own layers' dense weights; `--layer-split 26 --trim-stage-weights --vram-reserve-later-mib 500`. UD-IQ4_XS
  prefill +78-89 %, UD-Q4_K_XL +163-185 %, IQ3_S +76-89 % vs one card. Trim is opt-in (`STRATA_STAGE_TRIM=1`).
- **Decode overlap** `--pipeline-windows 2` + **`STRATA_PIPELINE_PENALTIES=1`** (Speedy, opt-in): penalised requests
  (presence penalty) run pipelined with the exact per-row history uploaded before each last-stage launch. Production
  sampling, same binary: UD-IQ4_XS decode +8-9 %, Q2_0 +14-19 %, IQ3_S +12-28 %, UD-Q4_K_XL +10-25 %. Tolerance
  gate (serial-vs-overlap logprobs, both baselines), continuation and coding gates pass.
- `STRATA_PREFILL_HELP=1` in all 2-GPU presets (Q2_0 warm turn 1.45-2.0 -> 1.42-1.45 s); `STRATA_SPLIT_MTP_BATCH=1`
  on UD-IQ4_XS (decode +2-9 %).
- J01 fix: the prefill pinned share is set before the layer-split startability probe (it read the 1.0 default).
- Upstream PRs (default off unless noted): #3821 `STRATA_PREFILL_PIPE_FLOOR` (ruibeikaa), #3819
  `STRATA_SPLIT_COMMIT_ASYNC` (ruibeikaa), #4020 peer-device VMM/context fixes (chimpera), #3648 `STRATA_PF_PEER_PIECES`
  (Klaus Friedel), #3742 per-GPU copy threads, `STRATA_STAGE_COPY_PARALLEL=1` (wannagoxuf), #4380 fused-ring check per
  device (moses-sun, on), #4549 draft-head room on the last card and #4534 slower-stage split pricing (cobra91, from
  Strata-DualGPU), #3306 `STRATA_PREFILL_MAX` (gopinath87607).
- Counters: pipeline survival, per-request pipeline eligibility, helper occupancy (`STRATA_DECODE_TIMING=1`).
- Debug: `STRATA_LM_DEBUG_SYNC=1` names the stage/layer of a layer-major prefill CUDA fault.
- Note: `serve/server.py` ignores the request field `cache_prompt` (upstream behaviour): a request with
  `cache_prompt: false` can still be restored from the conversation cache / prompt checkpoints. For repeatability
  tests disable them in the engine config (`--conversation-cache-mib 0`, `--prompt-cache-every 0`).
- Tested, not adopted: expert helper / peer tier instead of the split, `STRATA_SPLIT_OWN=auto`, split K 24/28,
  GPU2 at 320 W (+1 %), `STRATA_SPLIT_COMMIT_ASYNC`, prefill handoff pieces, admission theta other than 0.2.
- Configs use placeholders for paths and GPU UUIDs (docs/CONFIG-PLACEHOLDERS.md).

## Unreleased (2026-10-30), on Strata v0.2.7.1
- **K1 `STRATA_KV_STAGE_REQ=<cells>`** (Speedy, opt-in): the streamed-K/V staging pool is sized by the request
  (max of `<cells>` and the request end) instead of `--max-context`; re-laid out when a request needs more. At 1M
  context (Q2_0, YaRN x4) the auto prompt chunk goes 512 -> 4608 and a 300K cold prompt 466 -> 1527 t/s (3.3x).
  **On in the `speedy-q2_0-1m` preset** (131072).
- #4119 (Stefano Sinden) `STRATA_SELECT_TWO_PASS`: two-pass TF32 QSA block select, same selection as 3xTF32.
  UD-IQ4_XS ABBA prefill +0.2/+1-2.5/+1.6 % at 60/120/200K, decode unchanged. **On in the UD-IQ4_XS preset.**
- `STRATA_HC_Q8=1` now **on in every preset** (was UD-IQ4_XS/UD-Q4_K_XL only). 60K ABBA: Q2_0 prefill 2851 -> 2831 t/s
  (-0.7 %), decode 143.2 -> 151.1 (+5.5 %); IQ3_S prefill 2269 -> 2353 (+3.7 %), decode 112.5 -> 119.3 (+6.0 %).
- Tested, not ported: #2964 adaptive fetch, #4567 attention chunks, #3919 KV ring (no gain on the reference machine).

All notable changes to Speedy. Speedy versions are independent of Strata's; each entry names its Strata base.
Numbers are from the reference machine (RTX 3080 10 GB LHR unlocked, Threadripper PRO 5975WX, 128 GB); method in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Speedy 0.1.0 (2026-10-30), on Strata v0.2.7.1
First public release.

### Base
- **Rebased onto Strata v0.2.7.1** (upstream 46c152a1) on 2026-10-30. On the reference machine at 60/120/200K:
  Q2_0 decode +14/+22/+26 % and UD-IQ4_XS decode +12-19 % over the 0.1.45 base; prefill -1.5 % (Q2_0) and -7 to -8 %
  (UD-IQ4_XS) before #4039, which more than recovers it. Short quality gate passed on both. The previous base is tagged
  `speedy-on-0.1.45`.

### Upstream pull requests (cherry-picked, opt-in switches; adopted as defaults where noted)
- #2689/#2690 (lask3802) `STRATA_VERIFY_DEFER_CPU`, `_BELOW`: re-ported to 0.2.7's cold-batch path. **Default on.**
- #4039 (merbanan) `STRATA_PF_GROUP_SCRATCH`, `STRATA_PF_HC_REGION`: smaller prompt scratch, bigger auto chunks; sizes
  fixed for 0.2.7's `STRATA_MMQ_WS` tables. ABBA prefill UD-IQ4_XS +29-33 %, IQ3_S +22-24 %, Q2_0 +5 %; bitwise per the PR's parity check; re-verified by the short quality gate.
  **Default on** (2026-10-30).
- #4283 (Stefano Sinden) `STRATA_PREFILL_ROUTED_STREAM`: routed prompt stream. UD-IQ4_XS +8-10 % alone, +41-44 %
  with #4039. **On in the UD-IQ4_XS preset** (2026-10-30).

### Defaults (src/program/speedy_defaults.hpp)
- Production environment defaults built in; `STRATA_UPSTREAM_DEFAULTS=1` restores upstream (2026-10-29).
- `STRATA_PROMPT_ATTN_IMMA=1` (32K prefill +2.0 %, decode +2.1 %; suite and needle 3/3) and `STRATA_KV_PREFETCH=1`
  (+1.4-1.5 % at 32-128K) (2026-10-29).
- `STRATA_PF_GROUP_SCRATCH=1`, `STRATA_PF_HC_REGION=1` (#4039) (2026-10-30).

### Presets
- `configs/make_configs.py` and `configs/presets/` for Q2_0 (med/low), IQ3_S, UD-IQ4_XS (new) and UD-Q4_K_XL, with
  `/opt` placeholder paths (2026-10-29/30).
- `--resident-budget-gib 80` for both Q4-class packs (decode +25 % over 60) (2026-10-29).
- 229,376-token context validated on every pack; 1M (YaRN x4) overflow tier for Q2_0 (2026-10-30).

### Fixes and robustness
- J13: the pin-by-need resident estimate is priced with `ExpertCache::slot_stride` (guard included);
  `slot_budget_test` (2026-10-29).
- C4: opt-in PSI-driven shedding of parked conversations (`STRATA_PSI_SHED`); `memory_pressure_test` (2026-10-29).

### Tools and harness
- `bench/speedbench.py`: exact token sizing, warm-suffix mode, provenance JSON per run (2026-10-29).
- `bench/suffix.py`: agent-faithful warm turns with a 90 % reuse gate (2026-10-29).
- `tools/codemode_mcp.py`: Code Mode MCP server with tests (2026-10-29).

### Dropped or rejected
- C3 pinned bounce buffer (upstream `STRATA_CKPT_ASYNC` covers it; no gain measured).
- J02 per-expert pool readiness (branch `exp/J02-pool-dep`): +0.8 %, inside noise.
- Full list with numbers: [docs/TUNING-HISTORY.md](docs/TUNING-HISTORY.md).

### Project
- Public layout: README with logo, NOTICE, licenses/, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, CITATION.cff, docs
  (BUILD-LINUX, BENCHMARKS, CONFIGS, ARCHITECTURE, GPU-UNLOCK, ROADMAP, TUNING-HISTORY, SPEEDY_DEFAULTS). Strata's
  READMEs moved to docs/upstream/. Private hostnames and paths replaced with placeholders.
- Published history: the Strata v0.2.7.1 import, then one commit for each cherry-picked upstream PR under its original
  author, then one "Speedy" commit.
- `.github/`: Speedy CI (CPU build + CPU tests; CUDA build on manual dispatch) and issue templates; Strata's bots,
  templates and FUNDING.yml removed (kept for reference in docs/upstream/github/).

## Pre-release: Speedy on Strata v0.1.45 (2026-10-29, tag `speedy-on-0.1.45`)
- Strata v0.1.45 + patch 0001 (PR #2689/#2690); production env defaults; presets; Linux build docs; serving
  examples; J13; C3 (opt-in); C4 (opt-in); Code Mode tool; IMMA and KV prefetch defaults; harness.
