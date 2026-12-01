# Inkling 2 Mini engine (optional)

Speedy 0.6.0 adds an optional engine for **Inkling 2 Mini**, a looped mixture-of-experts model. It is a separate
binary, `strata-inkling`, built from its own sources under [`engines/inkling2/`](../engines/inkling2/). The Qwen
engine (`strata`) and its build are unchanged: the Inkling build is off by default and never configured into the
Qwen build tree.

The engine is taken from Strata (strata-inkling 0.1.71, MIT) with our speed and long-context changes on top
([`engines/inkling2/UPSTREAM.txt`](../engines/inkling2/UPSTREAM.txt)).

## Tested hardware

- RTX 3080 20 GB + RTX 3080 10 GB (sm_86), two-card expert split (`--layer-split ep2`) with P2P. This is the only
  tested setup in 0.6.0.
- sm_75, sm_89 and sm_120 (and the Windows build) compile in CI; they are not tested on a GPU.
- No single-card or 10 GB + 10 GB preset yet. Vision was not tested here.

Have other cards? Point an AI coding agent at this repository and let it adapt a preset: the switches below are
all off in the code, so it can turn them on one at a time and measure.

## Quick start

1. Build (Linux, CUDA 13.x):

   ```bash
   cmake -S engines/inkling2/src/inkling2 -B build-inkling -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
   cmake --build build-inkling --target strata-inkling -j 8
   ```

   Set `CMAKE_CUDA_ARCHITECTURES` to your card (89 for RTX 40, 120 for RTX 50). Inside the main tree,
   `-DSTRATA_BUILD_INKLING2=ON` builds the same target too; use a separate build directory for it.

   Or skip the build: from 0.6.0 every release zip (`strata-<linux|windows>-x64-<rtx20|rtx30|rtx40|rtx50>.zip`)
   contains `strata-inkling` (`strata-inkling.exe` on Windows) next to `strata`, built for that card family. Point the
   preset's `"exe"` at it. Only the Linux RTX 30 build has run on a GPU; the Windows build is compiled in CI and untested.
2. Get the model files (below).
3. Copy a preset from [`configs/inkling/`](../configs/inkling/) and fill in the placeholders.
4. Serve it (see [Serving](#serving)), or measure first with the engine's own benchmark mode:

   ```bash
   build-inkling/strata-inkling --bench --native <MODELS_DIR>/inkling2-mini/Inkling-2-Mini-SQ-10.strata \
         --gpus 0,1 --layer-split ep2 --parallel 8 --prompt-len 512 --gen 128 --kv k8v4 --max-context 2048
   ```

## Model files

Not bundled. You need the Inkling 2 Mini `.strata` packs (SQ-10, SQ-15 or SQ-20) with their `serve-tokenizer`
folder, and for drafter mode the DFlash 2 drafter (`dflash2.safetensors`, Apache-2.0, next to the packs). The
model and the drafter keep their own licenses (see [NOTICE](../NOTICE)).

| Pack | Size | Compared with the original weights (the pack publisher's numbers, not measured by us) |
|---|---|---|
| SQ-20 | 19.4 GB | **exact**: bit-identical output |
| SQ-15 | 14.4 GB | not exact: same top token 96.7% of the time |
| SQ-10 | 10.5 GB | not exact: same top token 92.4% of the time |

## Presets

In [`configs/inkling/`](../configs/inkling/). Placeholders as in [CONFIG-PLACEHOLDERS.md](CONFIG-PLACEHOLDERS.md)
(`cwd` and `serve_dir` are `<SPEEDY_DIR>`: Speedy's own `serve/`, see "Serving" below).

| Preset | Pack | Context | KV | Mode | Use |
|---|---|---|---|---|---|
| `inkling2-sq10-20g10` | SQ-10 | 32K | fp16 | drafter | default: fastest, smallest pack |
| `inkling2-sq15-20g10` | SQ-15 | 32K | fp16 | drafter | middle pack |
| `inkling2-sq20-20g10` | SQ-20 | 32K | fp16 | drafter | exact weights, best quality |
| `inkling2-sq10-200k-20g10` | SQ-10 | 200K | k8v4 | plain | long context |
| `inkling2-sq10-1m-20g10` | SQ-10 | 1M | k8v4 | plain | very long context |

Plain mode (no drafter) is one flag away: replace `--draft on --draft-plain 1.0` with `--draft off`.

## Speed (RTX 3080 20 GB + RTX 3080 10 GB)

All values are tokens per second. Test machine: Linux, Threadripper PRO 5975WX, 144 GB RAM, cards limited to 240 W
(20 GB) and 280 W (10 GB). Unless a note says otherwise, numbers are from the 0.6.0 build with the preset switches.

**One stream, decode.** Presets as shipped (32K context, fp16 KV), served over the API. Plain = `--draft off`;
drafter = `--draft on --draft-plain 1.0`. "chat", "code" and "JSON" are short prompts of that kind; the last three
columns are longer answers (up to 1,500 tokens, speed includes the wait for the first token).

| Pack | Weights | Mode | chat | code | JSON | long code | long explanation | long story |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SQ-20 | exact | plain | 85.0 | 82.4 | 87.3 | 81.5 | 81.4 | 81.4 |
| SQ-20 | exact | drafter | 119.8 | 149.1 | 163.4 | 165.7 | 120.1 | 105.8 |
| SQ-15 | not exact | plain | 93.0 | 90.6 | 94.6 | 89.0 | 89.3 | 89.0 |
| SQ-15 | not exact | drafter | 114.1 | 160.5 | 163.0 | 179.3 | 124.2 | 106.0 |
| SQ-10 | not exact | plain | 109.1 | 106.1 | 111.8 | 104.2 | 104.2 | 103.8 |
| SQ-10 | not exact | drafter | 131.7 | 178.6 | 221.2 | 215.9 | 146.7 | 134.2 |

The drafter gains most on predictable text (code, JSON) and least on prose. In a 12-round check on SQ-15 the drafter
numbers repeated within 0.3%.

**Is the drafter's output the same as plain?** The presets turn on the exact verify window
(`STRATA_INK_M_INVARIANT`). With it, drafter and plain gave the same text on SQ-20 in our check (3 of 3 prompts).
We have not confirmed that for SQ-10 and SQ-15, where an earlier build gave different text, so do not rely on it
there. Use `--draft off` when you need plain output.

**Many requests at once.** The engine's benchmark mode (`--bench`, plain, 512-token prompts, 128 new tokens per
stream, k8v4 KV). Total over all streams:

| Pack | 8 streams | 48 streams | 64 streams |
|---|---:|---:|---:|
| SQ-10 | 368 | 678 | 781 |
| SQ-15 | | | 630 |
| SQ-20 | | | 868 |

Each stream then runs at 12-14 tokens/s (46 at 8 streams). The 48-stream value is from the 0.6.0 build; the others
are from the builds just before it (same engine code for this path; the 0.6.0 build matched its predecessor within
1.4% at 48 streams). SQ-20: mean of two runs; the engine caps the stream count at 64.

**Long context** (SQ-10, plain, k8v4 KV, the 200K and 1M presets). Recall = planted facts found.

| Prompt | Decode | Prefill | Recall | Note |
|---|---:|---:|---|---|
| 128K tokens | 63.1 | | | 54.4 with the KV split off (+15.9%); build just before 0.6.0 |
| 256K tokens (a tool-call task) | 39.7 | 967 | 5 of 5 | measured before the KV split existed |
| 512K tokens | 41.4 | 563 | 5 of 5 | 23.7 with both long-context switches off, same text; prefill from the earlier run |
| 1,015K tokens | 2.0 | 284 | 5 of 5 | measured before the KV split; not repeated |

At 1M the model answers correctly but slowly: about half of the KV cache (some 500K tokens, 6 GB) no longer fits on
the cards and is kept in system RAM, and reading a 1M-token prompt takes about an hour. Treat 1M as "it works", and
200K-512K as the practical range.

**For scale.** A published recipe for two RTX 3090 (24 GB each, another engine, the official 4-bit checkpoint)
reports 313 / 166 / 126 tokens/s for the long code / explanation / story prompts. That is their published claim, not
measured by us. With the same prompts and settings our SQ-10 drafter row above gives 215.9 / 146.7 / 134.2 on the
3080 pair. The weights differ, so this is a rough guide and not a like-for-like result.

## Switches

All are off in the code; the presets turn on what was tested. Environment variables of the engine process.

| Switch | In presets | What it does |
|---|---|---|
| `STRATA_INK_EP2_LEAN` | all | lean two-card hand-off per visit |
| `STRATA_INK_EP2_GRAPH` | all | CUDA graphs for the two-card decode step |
| `STRATA_INK_FLASH_PF_SM80` | all | fused prompt attention (sm_80+) |
| `STRATA_INK_M_INVARIANT` | all | exact verify window: a row computed in a drafter window equals the same row computed alone (see the note under Speed) |
| `STRATA_INK_HEAD_CACHE` | all | output head kept resident |
| `STRATA_INK_Q8X_ONCE` | all | activation quantised once per step |
| `STRATA_INK_ATTN_GLUE` | all | fused attention glue kernels |
| `STRATA_INK_EP2_HEAD_SPLIT` | all | output head split by vocabulary across the two cards |
| `STRATA_INK_LONG_SPLITS` | 200K, 1M | more key splits for long-context decode |
| `STRATA_INK_EP2_KV_SPLIT` | 200K, 1M | splits long-context attention across both cards (the second card keeps a copy of the first part of the KV) |
| `STRATA_INK_KVS_MIN` | - | keys before the KV split engages (default 65536) |
| `STRATA_INK_PF_FP16ACC_MAXK` | - | prompt attention fp16-accumulate bound (default 65536 keys) |
| `STRATA_INK_KVS_TOGGLE` | - | test only: A/B file switch for the KV split, not for normal use |

## Serving

Speedy's own `serve/` runs Inkling 2 Mini (config `"arch": "inkling2_loop"`, or an engine named `strata-inkling`), with
the same OpenAI- and Anthropic-compatible API as for Qwen:

```bash
python serve/server.py --engine strata --config configs/inkling/inkling2-sq10-20g10.json
```

The presets listen on `127.0.0.1:8291`. The Inkling path of the serve layer is ported from Strata 0.2.23 (MIT): its
chat template and channel tokens (thinking, text, JSON tool calls), the thinking levels `none` .. `max`
(`reasoning_effort`, presets: `none`), and a default thinking budget per level (none/minimal 1024, low 2048, medium
4096, high 8192, xhigh/max 16384 tokens; `"inkling_thinking_budget"` or `"reasoning_budget_tokens"` sets one number,
0 = none). Speedy's own serve features apply on top (answer room, reasoning effort floor for tool requests, tool-call
name aliases, ...). Not in 0.6.0 for Inkling: pictures, logprobs, Strata's measured "auto" drafting (here `"drafting":
"auto"` means off; the presets name `--draft` themselves) and Strata's multi-slot conversation routing.

## License and credits

Our changes to the engine (listed in [`engines/inkling2/UPSTREAM.txt`](../engines/inkling2/UPSTREAM.txt)) are under
the same license as the rest of Speedy ([LICENSE](../LICENSE)). Everything taken from Strata stays under the MIT
License with its notices, and so does the other third-party code:

- Strata and its contributors: the engine (MIT, [licenses/Strata-MIT.txt](../licenses/Strata-MIT.txt)).
- Project Maya: design of the two-card hand-off (MIT, [licenses/Maya-MIT.txt](../licenses/Maya-MIT.txt)).
- tjm8874: DFlash 2 kernels (MIT).
- Inco AI / z-lab: the DFlash 2 drafter weights (Apache-2.0, not bundled).
- zstd decoder (BSD-3-Clause or GPLv2, used under BSD-3-Clause) and stb (MIT / public domain) under `engines/inkling2/third_party/`.

Notices: [`engines/inkling2/notices/`](../engines/inkling2/notices/), [NOTICE](../NOTICE).
