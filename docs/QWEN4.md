# Qwen4-35B-A3B on Speedy

**Short version:** Speedy 0.6.8 runs Qwen4-35B-A3B with its MTP drafter, pictures and up to 1M context, on Linux and
Windows, on two cards (20 GB + 10 GB, 1M by default; 512K too) or one card of 20 GB or more (512K). Measured on one PC with **RTX 3080
20 GB + RTX 3080 10 GB**, and on the 20 GB card alone, with Unsloth's **UD-Q4_K_XL** file (Q3_K_XL and Q2_K_XL too).

## Speed

Decode in tok/s, one stream, MTP drafter on. llama.cpp was measured in the same test, on the same PC and file.

| Prompt | 20 GB + 10 GB | one 20 GB card | llama.cpp (20 GB + 10 GB) |
|:---|---:|---:|---:|
| short | **~173** | ~150 | 110 |
| ~113K tokens | **142** | 99 | 91 |
| ~442K tokens | **133** | 111 | 58 |
| ~700K tokens (1M preset) | **120** | | |
| ~950K tokens (1M preset) | **113** | | |

0.6.8 turns the route prior off in the Qwen4 presets (`STRATA_ROUTE_PRIOR=0`): answers match llama.cpp more closely (top-1 agreement 0.887 -> 0.966 in a teacher-forced test, perplexity 12.32 -> 11.43, llama.cpp 11.31). Speed on two cards: short prompt -2.9%, ~113K -1.4%, ~442K +8.1%. The table above was measured before that change; the 1M rows were measured with it (120 and 113 tok/s).

Smaller files on the same two cards (512K preset):

| File | short | ~113K | ~442K |
|:---|---:|---:|---:|
| UD-Q3_K_XL | ~190 | 165 | 131 |
| UD-Q2_K_XL | ~190 | 148 | 146 |

In a real coding session (OpenCode, temperature 1.0, tools, 64K-256K context, two cards): median 164 tok/s over
1,797 requests, peak 267.

Quality checks: the engine's top predicted token matches llama.cpp's at 98.3% of positions (top-1 agreement 0.983;
Q3_K_XL 0.988 and Q2_K_XL 0.992 against llama.cpp on the same file), and a fact hidden in a long prompt was found 3 of
3 times at every length, up to 950K tokens. Pictures work with the model's own encoder.

## What you get

- **MTP drafter**: Unsloth's MTP sidecar, converted to the engine's drafter form (`tools/mtp_qwen4_rt.py`).
- **Pictures**: the model's own encoder (`mmproj-F16.gguf`) through `strata-vision`.
- **1M context** on two cards (the default), 512K on one card, with an 8-bit KV cache. With the route prior off, the 1M preset matches llama.cpp as well as the 512K one (top-1 agreement 0.971 vs 0.972) and finds a hidden fact 3 of 3 times at ~700K and ~950K.
- **Tool calls** with the same checks and repairs as Qwen3.8-Flash-Next.
- **Qwen4's effort levels**: `off`, `low`, `high` (the model's default), `xhigh`. `none`/`minimal` map to `off`,
  `max` to `xhigh`.
- Sampling as Qwen recommends: temperature 1.0, top-p 0.95, top-k 20.

## Install

NVIDIA, Linux or Windows:

```bash
./setup.sh --family qwen4          # Windows: SETUP.bat --family qwen4 (or START-HERE.bat and pick Qwen4)
                                   # direct: python3 tools/setup_qwen4.py [--quant Q4_K_XL|Q3_K_XL|Q2_K_XL]
                                   #           [--context 512k|1m] [--gpus <GPU1_UUID>[,<GPU2_UUID>]]
```

It downloads the two shards of the chosen file (UD-Q4_K_XL by default; `--quant Q3_K_XL` or `Q2_K_XL` for a smaller
download), the MTP sidecar and the picture encoder from `unsloth/Qwen4-35B-A3B-GGUF` at a fixed commit (about 39 GB
for Q4_K_XL; sizes and checksums are checked), takes the ready-made engine from the release
(`strata-<linux|windows>-x64-<family>-qwen4.zip`; or compiles one with `--build`), then makes:

| File | Made with |
|:---|:---|
| `pack-ud-q4kxl/` (`pack-ud-q3kxl/`, `pack-ud-q2kxl/`) | `tools/iq_pack.py --gguf <shard 1> --compat-bf16 --out pack-ud-q4kxl` |
| `expert-profile-40x256.bin` | `tools/make_profile.py --no-base --n-layer 40 --n-expert 256` |
| `mtp-rt-q8/` | `tools/mtp_qwen4_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp-rt-q8` |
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

The 1M preset is the 512K one with `--max-context 1048576` and `STRATA_PREFILL_MAX=4096`: at 1M the prompt buffers no
longer fit next to the expert cache on the first card, and the smaller prompt chunk keeps them from taking expert slots.

The one-card preset is the two-card one without the layer split: all 40 layers on the card, the experts that do not fit
in its expert cache computed from RAM, the K/V beyond the first 20,480 positions streamed from RAM (as on two cards),
MTP drafter and pictures kept.
The tools need llama.cpp's gguf-py; the installer points `STRATA_GGUF_PY` at that llama.cpp.

Each engine build is compiled for one model shape, so Qwen4 has its own engine (`build-qwen4/strata`, or
`strata-qwen4` in the release zip `strata-<linux|windows>-x64-<family>-qwen4.zip`). The Qwen3.8-Flash-Next engine is unchanged.

## Limits

- Measured on 20 GB + 10 GB and on one 20 GB card. On other cards start from the closest preset and tune
  `--layer-split`, `--kv-resident` and `--max-context`.
- Windows reads prompts somewhat slower than Linux (as for every model).
- The picture encoder runs on the CPU, as measured.
- AMD (HIP) builds of the Qwen4 shape are untested.
