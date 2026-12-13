# Qwen4-35B-A3B on Speedy

**Short version:** Speedy runs Qwen4-35B-A3B with our tuned MTP drafter (0.7.0, [Hugging Face](https://huggingface.co/DevDock-AI/Qwen4-35B-A3B-Speedy-MTP)), pictures and up to 1M context, on Linux and
Windows, on any NVIDIA card(s). Measured presets for two cards (20 GB + 10 GB, 1M by default; 512K too) and one card of 20 GB
or more (512K); other setups get a generated preset (below). Measured on one PC with **RTX 3080
20 GB + RTX 3080 10 GB**, and on the 20 GB card alone, with Unsloth's **UD-Q4_K_XL** file (Q3_K_XL and Q2_K_XL too).

## Speed

Decode in tok/s, one stream, MTP drafter on. llama.cpp was measured on the same PC and file. The two-card numbers for the short and
~113K prompts use our tuned drafter (0.7.0); the others the stock drafter.

| Prompt | 20 GB + 10 GB | one 20 GB card | llama.cpp (20 GB + 10 GB) |
|:---|---:|---:|---:|
| short | **~206-211** | ~150 | 110 |
| ~113K tokens | **~160** | 99 | 91 |
| ~442K tokens | **133** | 111 | 58 |
| ~700K tokens (1M preset) | **120** | | |
| ~950K tokens (1M preset) | **113** | | |

0.6.8 turns the route prior off in the Qwen4 presets (`STRATA_ROUTE_PRIOR=0`): answers match llama.cpp more closely (top-1 agreement 0.887 -> 0.966 in a teacher-forced test, perplexity 12.32 -> 11.43, llama.cpp 11.31). Speed on two cards: short prompt -2.9%, ~113K -1.4%, ~442K +8.1%. The table above was measured before that change; the 1M rows were measured with it (120 and 113 tok/s).

Other files on the same two cards:

| File | short | ~113K | ~442K |
|:---|---:|---:|---:|
| UD-Q3_K_XL (512K) | ~190 | 165 | 131 |
| UD-Q2_K_XL (512K) | ~190 | 148 | 146 |
| UD-Q6_K (512K, smoke test) | ~160 | 147 at ~28K | |
| Q8_0 (512K, smoke test) | ~119 | 125 at ~28K | |
| Orca abliterated Mix-33G (1M) | ~174 | 147 | |

**Orca file, two cards, temperature 0.6 (0.7.2):** ~227 tok/s on 40 real coding-agent requests; prompts of 8K / 32K / 128K tokens are
read at ~4700 / 6900 / 7160 tok/s.

**The tuned drafter** against the stock one (same run, UD-Q4_K_XL): real coding-agent turns 172.4 -> 189.2 tok/s (**+9.7 %**), ~113K
+6.4 %, ~442K +4.1 %, the same 24/24 on our coding suite. Drafter v1.1 (0.7.2) adds another +4.9 % on replayed coding-agent turns.

A real coding session (0.7.0, OpenCode building a 3D game, temperature 1.0, tools), 1,797 requests on two cards:

| Context in the request | Peak tok/s | Median tok/s |
|:---|---:|---:|
| under 64K | 267 | 173 |
| 64K-256K | 260 | 164 |
| 256K-512K | 238 | 156 |

Quality checks: the engine's top predicted token matches llama.cpp's at 98.3% of positions (top-1 agreement 0.983;
Q3_K_XL 0.988 and Q2_K_XL 0.992 against llama.cpp on the same file), and a fact hidden in a long prompt was found 3 of
3 times at every length, up to 950K tokens. Pictures work with the model's own encoder.

## What is lossy besides the quant

Some settings trade a little exactness for memory or speed. These are the ones the Qwen4 setup uses on NVIDIA cards:

| Setting | What it does | Why | Turn it off |
|:---|:---|:---|:---|
| 8-bit context memory (`--kv int8`) | stores the conversation's working memory with less precision | long contexts fit in VRAM | part of the memory plan: leave it on |
| Late CPU experts (`STRATA_VERIFY_DEFER_CPU`) | adds the least important experts computed on the CPU one layer late | the GPU does not wait for the CPU | `"STRATA_VERIFY_DEFER_CPU": "0"` |
| 8-bit mixing layers (`STRATA_HC_Q8`) | reads some internal layers with less precision; near-tie tokens can change | faster writing | `"STRATA_HC_Q8": "0"` |
| Cards sharing prompt work (`STRATA_PREFILL_HELP`, two or more cards) | a second card computes part of the first one's work; rounding differs | faster prompt reading | `"STRATA_PREFILL_HELP": "0"` |
| Experts shared between GPU and CPU | the two round slightly differently, and the split follows the PC's speed | the model is bigger than most cards | only by fitting every expert in VRAM |

Set them in the `env` part of your config in `configs/mine`. The quality checks above were measured with the setup's settings.

Not lossy: the drafter, because the main model checks every drafted token. Off by default because they cost accuracy: skipping
low-weight experts (`STRATA_ROUTE_TAIL_SKIP`) and favouring experts already in VRAM (`STRATA_ROUTE_PRIOR`).

## What you get

- **MTP drafter**: Unsloth's MTP sidecar, converted to the engine's drafter form (`tools/mtp_qwen4_rt.py`).
- **Pictures**: the model's own encoder (`mmproj-F16.gguf`) through `strata-vision`.
- **1M context** on two cards (the default), 512K on one card, with an 8-bit KV cache. With the route prior off, the 1M preset matches llama.cpp as well as the 512K one (top-1 agreement 0.971 vs 0.972) and finds a hidden fact 3 of 3 times at ~700K and ~950K.
- **Tool calls** with the same checks and repairs as Qwen3.8-Flash-Next.
- **Qwen4's effort levels**: `off`, `low`, `high` (the model's default), `xhigh`. `none`/`minimal` map to `off`,
  `max` to `xhigh`.
- Sampling: temperature 0.6, top-p 0.95, top-k 20 (0.7.2; measured against 1.0: the same quality, decode +2.3 % to +7.3 %, fewer replies cut at max_tokens).

## Install

NVIDIA, Linux or Windows, driver 580 or newer. Run `./setup.sh` again later and it starts the installed model.

```bash
./setup.sh --family qwen4          # Windows: SETUP.bat --family qwen4 (or START-HERE.bat and pick Qwen4)
                                   # direct: python3 tools/setup_qwen4.py [--quant Q4_K_XL|Q3_K_XL|Q2_K_XL|Q6_K|Q8_0|orca]
                                   #           [--context 1m|512k] [--gpus 0,1 | <GPU1_UUID>[,<GPU2_UUID>]]
```

It downloads the two shards of the chosen file (UD-Q4_K_XL by default; `--quant Q3_K_XL` or `Q2_K_XL` for a smaller
download), the MTP sidecar and the picture encoder from `unsloth/Qwen4-35B-A3B-GGUF` at a fixed commit (about 39 GB
for Q4_K_XL; sizes and checksums are checked), takes the ready-made engine from the release
(Linux: the one-engine `strata-linux-x64-<family>.zip`; Windows: `strata-windows-x64-<family>-qwen4.zip`; or compiles one with `--build`), then makes:

| File | Made with |
|:---|:---|
| `pack-ud-q4kxl/` (`pack-ud-q3kxl/`, `pack-ud-q2kxl/`) | `tools/iq_pack.py --gguf <shard 1> --compat-bf16 --out pack-ud-q4kxl` |
| `expert-profile-40x256.bin` | `tools/make_profile.py --no-base --n-layer 40 --n-expert 256` |
| `mtp-rt-q8-1207-ft/` | downloaded: our tuned drafter (v1.1, Qwen 2026-12-07 MTP weights) + `draft-vocab-q4-tok-latin.bin` (`DevDock-AI/Qwen4-35B-A3B-Speedy-MTP`, pinned commit, SHA-256 checked); the config gets `--mtp` and `--mtp-draft-vocab` |
| `mtp-rt-q8/` | only if that download fails or `SPEEDY_MTP_DRAFTER=stock`: `tools/mtp_qwen4_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp-rt-q8` (stock drafter) |
| `strata` (Qwen4 shape) | `cmake -DSTRATA_SHAPE=qwen4_35b` plus the usual flags (README) |
| `strata-vision` | `tools/vision` against llama.cpp `73fea302f793` (upstream, after Qwen4 support was added) |

Shard 2 holds the per-layer embeddings and is the same file in all three; it has to sit next to shard 1 under the
same file's name (the installer links one already downloaded). A shard 2 of another name gives
"duplicate split shard number".

It writes a config into `configs/mine/` from one of these presets (all measured, numbers above):

| Cards | Preset |
|:---|:---|
| two, 20 GB + 10 GB, 1M (default) | [`rtx3080-20gb/2x/strata-qwen4-35b-a3b-1m-20g10-vision.json`](../configs/cards/rtx3080-20gb/2x/strata-qwen4-35b-a3b-1m-20g10-vision.json) |
| two, 20 GB + 10 GB, 512K (`--context 512k`) | [`rtx3080-20gb/2x/strata-qwen4-35b-a3b-512k-20g10-vision.json`](../configs/cards/rtx3080-20gb/2x/strata-qwen4-35b-a3b-512k-20g10-vision.json) |
| one, 20 GB or more, 512K | [`rtx3080-20gb/1x/strata-qwen4-35b-a3b-512k-vision.json`](../configs/cards/rtx3080-20gb/1x/strata-qwen4-35b-a3b-512k-vision.json) |

| two, 20 GB + 10 GB, 1M, `--quant orca` | [`rtx3080-20gb/2x/strata-qwen4-35b-a3b-orca-1m-20g10-vision.json`](../configs/cards/rtx3080-20gb/2x/strata-qwen4-35b-a3b-orca-1m-20g10-vision.json) |

The config is a JSON file in `configs/mine/` (there is no `model.json`); setup ends with a line
`Your config: /full/path.json`. Plain `./setup.sh` starts it later.

### Your own GGUF (`--gguf`)

A Qwen4-35B-A3B GGUF you already have (another quant, a fine-tune):

    python3 tools/setup_qwen4.py --gguf /path/Model-00001-of-00002.gguf [--ple-gguf /path/Model-00002-of-00002.gguf]

No model download and no checksum. Setup reads the file's header and stops, naming the tensor and type, if it is not
a Qwen4-35B-A3B file or an expert tensor has a type the engine cannot run. Shard 2 (the per-layer embeddings) is taken
from next to shard 1 unless `--ple-gguf` names it; a single-file model is used for both. The pack goes to
`pack-<file name>/` (with `source.json`: which file it came from).

The 1M preset is the 512K one with `--max-context 1048576` and `STRATA_PREFILL_MAX=8192`. Since 0.7.1 the 20 GB + 10 GB
presets use a prompt chunk of 8192 (was 4096): +15-18 % prompt speed at 32K-400K, decode unchanged. The setup keeps 4096
or less for a smaller first card or one card alone.
Since 0.7.1 the fused int8 prompt kernels (`STRATA_PF_FUSED=1`, `STRATA_PF_FUSED_KQD=1`) are on for RTX 30-series and newer (+12-15 % prompt speed on 2x RTX 3080); `STRATA_PF_FUSED=0` in the shell before starting the server turns them off.

The one-card preset is the two-card one without the layer split: all 40 layers on the card, the experts that do not fit
in its expert cache computed from RAM, the K/V beyond the first 20,480 positions streamed from RAM (as on two cards),
MTP drafter and pictures kept.
The tools need llama.cpp's gguf-py; the installer points `STRATA_GGUF_PY` at that llama.cpp.

Each engine build is compiled for one model shape, so Qwen4 has its own engine (`build-qwen4/strata`). Since 0.7.2 the
Linux release zip `strata-linux-x64-<family>.zip` carries one `strata` that holds every engine (Qwen3.8-Flash-Next,
Qwen4, Inkling 2, DeepSeek-V4.1) and picks the right one from the model file; on Windows the Qwen4 engine is still
`strata-qwen4` in `strata-windows-x64-<family>-qwen4.zip`.
`./speedy-update`, `./setup.sh --update` and running the Qwen4 setup again bring it and the picture reader to the installed
Speedy version (`strata.speedy.json` beside each says which one it is from): compiled again when you compiled it, else
downloaded. If that fails the old engine stays; an `--engine` of your own is never touched.

## Bigger files (`--quant Q6_K`, `--quant Q8_0`)

Unsloth's UD-Q6_K (29 GB + 22 GB) and Q8_0 (38 GB + 22 GB) are smoke-tested and work on two cards (20 GB + 10 GB) with
the 512K preset: Q6_K ~160 tok/s on a short prompt and 147 after ~28K tokens, Q8_0 ~119 and 125; a fact hidden at
~28K found 3 of 3 times in both, the MTP drafter works. No long-context numbers yet, and no one-card preset. Their
shard 2 is a different, bigger file (a Q8_0 table) than the one the smaller files share. Q6_K needs the Q6_K expert
kernels (`-DSTRATA_Q6K_EXPERTS=ON`, on by default and in the release builds).

## Abliterated model (`--quant orca`)

`python3 tools/setup_qwen4.py --quant orca` sets up OrcaRouter's abliterated Qwen4-35B-A3B
([`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF),
file `Qwen4-35B-A3B-abliterated-Mix-33G.gguf`, 33 GB, Apache-2.0). Model by OrcaRouter. The repository is gated: accept
its terms on Hugging Face, then set `HF_TOKEN` (or run `hf auth login`) before the installer runs.

It is one file with the per-layer embeddings and its own MTP block inside, so there is no shard 2 and no sidecar:
`pack-orca/` comes from that file, and `mtp-rt-orca-q8/` from its MTP block (`tools/mtp_qwen4_rt.py` requantizes its
Q5_K tensors to Q8_0). Pictures use the same `mmproj-F16.gguf` from Unsloth. Two cards only (20 GB + 10 GB, 1M, route
prior off); no one-card preset yet.

Measured on RTX 3080 20 GB + RTX 3080 10 GB: ~174 tok/s on a short prompt with the 1M preset; 147 tok/s after ~113K
tokens (measured with the 512K preset, route prior on); a fact hidden at ~113K found 3 of 3 times; top-1 agreement with
llama.cpp on the same file 0.976; pictures work.

## Other cards: a generated preset

Any NVIDIA setup works: one card or several (up to 8, the engine's limit), any VRAM. Where a measured preset fits
(20 GB + 10 GB or bigger, or one card of 20 GB or more) it is used unchanged. Otherwise the installer prints
"untested hardware, generated preset" and writes `configs/mine/strata-qwen4-35b-a3b-generated-<N>gpu-vision.json` from
the measured 20 GB + 10 GB preset:

- the 40 layers split in proportion to each card's VRAM (20 + 10 gives 26, the measured split; 12 + 12 gives 20);
- the expert cache on `auto`: the engine fills what is free after weights, session and reserve; experts that do not
  fit stay in system RAM;
- reserves 444 / 919 MiB on several cards (as measured); one small card leaves the reserve to the engine, which lowers
  it itself when the card is tight;
- context and K/V kept in VRAM scaled down on small cards (it says which), and the RAM checked: a smaller
  conversation cache, the word table read from the file cache, then a smaller context;
- the MTP drafter stays on; a card of about 6 GB leaves its draft layer out (same answers, slower). A card under
  about 5.7 GB cannot hold the dense weights, and setup says so.

It only stops when the cards cannot hold the dense weights, or VRAM and RAM together cannot hold the model. `--generate` makes a generated preset even where a
measured one fits (to use every card). Pass cards by hand with `--gpus UUID1,UUID2 --vram-gb 12,12`.

## Files you already have

`--models-dir DIR`: GGUF files already downloaded by another tool (LM Studio, llama.cpp, the Hugging Face cache) are
found by file name under `DIR` and in the Hugging Face cache; when size and SHA-256 match they are linked into place,
not downloaded again. `--reuse-from DIR` (repeatable; `./setup.sh` also takes `--gguf-dir DIR`) adds any other folder,
searched at any depth. Shard 2 (the per-layer table, the same in several quants) is found under any quant's name, the
picture reader as any `*mmproj*.gguf`; the SHA-256 decides. Example: `./setup.sh --quant Q8_0 --reuse-from ~/lmstudio`.

## Limits

- Measured on 20 GB + 10 GB and on one 20 GB card. Other setups use a generated preset (above), not measured yet.
- Windows reads prompts somewhat slower than Linux (as for every model).
- The picture encoder runs on the CPU, as measured.
- AMD (HIP) builds of the Qwen4 shape are untested.
