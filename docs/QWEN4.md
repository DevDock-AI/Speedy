# Qwen4-35B-A3B on Speedy

**Short version:** Speedy 0.6.5 runs Qwen4-35B-A3B with its MTP drafter, pictures and up to 512K context, on Linux and
Windows, on two cards (20 GB + 10 GB) or one card of 20 GB or more. Measured on one PC with **RTX 3080 20 GB + RTX 3080
10 GB** and Unsloth's **UD-Q4_K_XL** file; one-card numbers are coming.

## Speed

Decode in tokens per second, one stream, MTP drafter on. llama.cpp was measured in the same test, on the same PC
and file.

| Prompt | Speedy | llama.cpp | |
|:---|---:|---:|:---|
| short | **173-183** (~174 typical) | 110 | +59% |
| 128K tokens | **~140** | 91 | +54% |
| ~442K tokens | **~128-134** | 58 | 2.2x |

In a real coding session (building a web game with OpenCode, temperature 1.0, tools, 20K-50K+ context): median 169
tokens/s, top 10% 211+, peak 247 (232 requests), same two cards.

Quality checks from the same work: the engine's top predicted token matches llama.cpp's at 98.3% of positions (top-1
agreement 0.983), and a fact hidden in a long prompt was found 3 times of 3.

## What you get

- **MTP drafter**: Unsloth's MTP sidecar, converted to the engine's drafter form (`tools/mtp_qwen4_rt.py`).
- **Pictures**: the model's own encoder (`mmproj-F16.gguf`) through `strata-vision`.
- **512K context** with an 8-bit KV cache in the two-card preset.
- **Tool calls** with the same checks and repairs as Qwen3.8-Flash-Next.
- **Qwen4's effort levels**: `off`, `low`, `high` (the model's default), `xhigh`. `none`/`minimal` map to `off`,
  `max` to `xhigh`.
- Sampling as Qwen recommends: temperature 1.0, top-p 0.95, top-k 20.

## Install

NVIDIA, Linux or Windows:

```bash
./setup.sh --family qwen4          # Windows: SETUP.bat --family qwen4 (or START-HERE.bat and pick Qwen4)
                                   # direct: python3 tools/setup_qwen4.py [--gpus <GPU1_UUID>[,<GPU2_UUID>]]
```

It downloads the two UD-Q4_K_XL shards, the MTP sidecar and the picture encoder from `unsloth/Qwen4-35B-A3B-GGUF`
at a fixed commit (about 39 GB; sizes and checksums are checked), takes the ready-made engine from the release
(`strata-<linux|windows>-x64-<family>-qwen4.zip`; or compiles one with `--build`), then makes:

| File | Made with |
|:---|:---|
| `pack-ud-q4kxl/` | `tools/iq_pack.py --gguf <shard 1> --compat-bf16 --out pack-ud-q4kxl` |
| `expert-profile-40x256.bin` | `tools/make_profile.py --no-base --n-layer 40 --n-expert 256` |
| `mtp-rt-q8/` | `tools/mtp_qwen4_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp-rt-q8` |
| `strata` (Qwen4 shape) | `cmake -DSTRATA_SHAPE=qwen4_35b` plus the usual flags (README) |
| `strata-vision` | `tools/vision` against llama.cpp `73fea302f793` (upstream, after Qwen4 support was added) |

and writes a config into `configs/mine/` from one of two presets:

| Cards | Preset | Status |
|:---|:---|:---|
| two, 20 GB + 10 GB | [`rtx3080-20gb/2x/strata-qwen4-35b-a3b-512k-20g10-vision.json`](../configs/cards/rtx3080-20gb/2x/strata-qwen4-35b-a3b-512k-20g10-vision.json) | measured (numbers above) |
| one, 20 GB or more | [`rtx3080-20gb/1x/strata-qwen4-35b-a3b-512k-vision.json`](../configs/cards/rtx3080-20gb/1x/strata-qwen4-35b-a3b-512k-vision.json) | ready, measured numbers coming |

The one-card preset is the two-card one without the layer split: all 40 layers on the card, the experts that do not fit
in its expert cache computed from RAM, the K/V beyond the first 20,480 positions streamed from RAM (as on two cards),
MTP drafter and pictures kept.
The tools need llama.cpp's gguf-py; the installer points `STRATA_GGUF_PY` at that llama.cpp.

Each engine build is compiled for one model shape, so Qwen4 has its own engine (`build-qwen4/strata`, or
`strata-qwen4` in the release zip `strata-<linux|windows>-x64-<family>-qwen4.zip`). The Qwen3.8-Flash-Next engine is unchanged.

## Limits

- Only the 20 GB + 10 GB two-card setup is measured so far. On other cards start from the closest preset and tune
  `--layer-split`, `--kv-resident` and `--max-context`.
- Windows reads prompts somewhat slower than Linux (as for every model).
- The picture encoder runs on the CPU, as measured.
- AMD (HIP) builds of the Qwen4 shape are untested.
