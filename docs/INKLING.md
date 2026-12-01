<!-- DRAFT for owner review (Speedy 0.6.0). Numbers marked [I82] are from the pre-merge candidate build and are replaced by the merged-build verification run before publishing. -->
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
- sm_89 and sm_120 compile in CI; they are not tested on a GPU.
- No single-card or 10 GB + 10 GB preset yet. Vision was not tested here.

## Build

```bash
cmake -S engines/inkling2/src/inkling2 -B build-inkling -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-inkling --target strata-inkling -j 8
```

Set `CMAKE_CUDA_ARCHITECTURES` to your card (89 for RTX 40, 120 for RTX 50). Inside the main tree,
`-DSTRATA_BUILD_INKLING2=ON` builds the same target too; use a separate build directory for it.

## Model files

Not bundled. You need the Inkling 2 Mini `.strata` packs (SQ-10, SQ-15 or SQ-20) with their `serve-tokenizer`
folder, and for drafter mode the DFlash 2 drafter (`dflash2.safetensors`, Apache-2.0, next to the packs). The
model and the drafter keep their own licences (see [NOTICE](../NOTICE)).

## Presets

In [`configs/inkling/`](../configs/inkling/). Placeholders as in [CONFIG-PLACEHOLDERS.md](CONFIG-PLACEHOLDERS.md),
plus `<INKLING_SERVE_DIR>` (the serve layer, see "Serving" below).

| Preset | Pack | Context | KV | Mode | Use |
|---|---|---|---|---|---|
| `inkling2-sq10-20g10` | SQ-10 | 32K | fp16 | drafter | default: agents and code |
| `inkling2-sq15-20g10` | SQ-15 | 32K | fp16 | drafter | smaller pack |
| `inkling2-sq20-20g10` | SQ-20 | 32K | fp16 | drafter | smallest pack |
| `inkling2-sq10-200k-20g10` | SQ-10 | 200K | k8v4 | plain | long context |
| `inkling2-sq10-1m-20g10` | SQ-10 | 1M | k8v4 | plain | very long context |

Plain mode (no drafter) is one flag away: replace `--draft on --draft-plain 1.0` with `--draft off`.

## Speed (RTX 3080 20 GB + 10 GB) [I82, to be replaced]

Decode tok/s, 1 stream. Plain = no drafter; drafter numbers depend on the kind of text.

| Pack | Plain (chat / code / json) | Drafter (chat / code / json) |
|---|---|---|
| SQ-10 | 108.9 / 105.9 / 111.6 | 131.4 / 178.2 / 220.2 |
| SQ-15 | 92.8 / 90.4 / 94.4 | 113.7 / 160.1 / 162.7 |
| SQ-20 | 84.9 / 82.3 / 87.1 | 119.8 / 149.0 / 163.3 |

Long context (SQ-10, k8v4, plain, KV split on): 512K decode 41.5 tok/s (23.75 with both long-context switches off), same text.

## Switches

All are off in the code; the presets turn on what was tested. Environment variables of the engine process.

| Switch | In presets | What it does |
|---|---|---|
| `STRATA_INK_EP2_LEAN` | all | lean two-card hand-off per visit |
| `STRATA_INK_EP2_GRAPH` | all | CUDA graphs for the two-card decode step |
| `STRATA_INK_FLASH_PF_SM80` | all | fused prompt attention (sm_80+) |
| `STRATA_INK_M_INVARIANT` | all | exact verify window (drafter output equals plain output) |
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

[DRAFT: depends on owner decision O3] The serve layer for `arch: inkling2_loop` is upstream Strata's serve at
commit 8db8753d5 (unmodified). Speedy's own `serve/` does not run Inkling in 0.6.0.

## Credits

Strata and its contributors (engine base, MIT); Project Maya (two-card hand-off design, MIT,
[licenses/Maya-MIT.txt](../licenses/Maya-MIT.txt)); tjm8874 (DFlash 2 kernels, MIT); the DFlash 2 drafter authors
(Apache-2.0). Notices: [`engines/inkling2/notices/`](../engines/inkling2/notices/).
