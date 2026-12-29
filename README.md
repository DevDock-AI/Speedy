<div align="center">

<img src="docs/assets/speedy-logo-xmas.webp" alt="Speedy LLM inference" width="520">

### Strong open models at home. Fast enough that you stop waiting.

**Qwen4-35B-A3B writes code at 694 tokens a second on one RTX 5090, and 1,804 with 16 chats at once.**<br>
Runs on gaming cards or a Mac and plugs into the coding agent you already use. Free for personal, non-commercial use.

[![License: Personal & Non-Commercial](https://img.shields.io/badge/License-Personal%20%26%20Non--Commercial-orange.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX%2020%E2%80%9350%20%7C%20Apple%20Silicon-76B900)
![Context](https://img.shields.io/badge/context-229K%20%7C%20grows%20to%201M-blue)
![Terminal-Bench 2.1 subset](https://img.shields.io/badge/Terminal--Bench%202.1%20subset-22%2F24-8A63D2)
[![Support](https://img.shields.io/badge/support-ko--fi-ff5e5b)](https://ko-fi.com/devdock)

**[Install](#install)** · **[Speed](#speed)** · **[Models](#models)** · **[Why Speedy](#why-speedy)** · **[Docs](#documentation)** · **[What's new](CHANGELOG.md)**

| **694** tok/s | **1,804** tok/s | **~25,950** tok/s |
|:---:|:---:|:---:|
| writing code, one chat | 16 chats at once, together | reading a prompt |

<sub>Qwen4-35B-A3B at Q4 (UD-Q4_K_XL) on one RTX 5090, Linux. Measured by us on a rented card.</sub>

</div>

## New in this release

- ⚡ **A new engine core for Qwen4** (Linux, RTX 30, 40 and 50): **694 tok/s** writing code on one RTX 5090 (466 before), **342** on one
  RTX 4090 (267), about **300** on RTX 3080 20 GB + 10 GB (227).
- 👥 **Many chats at once:** 16 coding chats write **1,804 tok/s** together on one RTX 5090; four long chats of up to 256K tokens each on two cards.
- 🧠 **Two new models:** Muse Glimmer 1.5 (**1,410 tok/s** with 32 chats on two RTX PRO 4000 Blackwell, one chat of up to 1M tokens) and
  Mistral 5 Nano (about **213 tok/s**). Both experimental, Linux only.
- 🚀 **Qwen3.8-Flash-Next (UD-Q4_K_XL) is 22% faster, DeepSeek-V4.1-Flash 20-28%** behind longer prompts, on RTX 3080 20 GB + 10 GB.
- 🛡️ **Setup proves it on your PC:** it runs the new core against the earlier engine for about three minutes and keeps the better one.

<sub>Updating is `./speedy-update`; an installed Qwen4 keeps its engine until you run `./setup.sh --core new` (`--core old` goes back).
RTX 20 cards, Windows and Mac keep the earlier engine for now. [Everything that changed](CHANGELOG.md)</sub>

## Speed

Tokens per second, measured by us. *One chat* is how fast one answer is written; *many chats* is what all of them write together.

| Model and cards | One chat | Many chats at once |
|:---|---:|---:|
| **Qwen4-35B-A3B** · one RTX 5090 | **694** | **1,804** (16 chats) |
| **Qwen4-35B-A3B** · one RTX PRO 6000 Blackwell | **688** | **1,723** (16 chats) |
| **Qwen4-35B-A3B** · two RTX PRO 4000 Blackwell | **455** | **1,344** (32 chats) |
| **Qwen4-35B-A3B** · one RTX 4090 | **342** | |
| **Qwen4-35B-A3B** · RTX 3080 20 GB + 10 GB | **~300** | |
| **Muse Glimmer 1.5** · two RTX PRO 4000 Blackwell | **295** | **1,410** (32 chats) |
| **Muse Glimmer 1.5** · RTX 3080 20 GB + 10 GB | **up to 250** | **946** (8 chats) |
| **Mistral 5 Nano** · RTX 3080 20 GB + 10 GB | **~213** | |

**The new engine core against the earlier one**, same card, same file:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-qwen4-dark.svg">
  <img src="docs/assets/speed-qwen4-light.svg" width="580" alt="Qwen4-35B-A3B, tokens per second writing code, this release against the earlier engine. One RTX 5090: 694 against 466. Two RTX PRO 4000 Blackwell: 455 against 291. One RTX 4090: 342 against 267. RTX 3080 20 GB + 10 GB: about 300 against 227.">
</picture>

Reading a prompt: about 25,950 tok/s on the RTX 5090, about 12,700 on an RTX 4090 (about 7,000 in a PC that gives the card only 8 PCIe lanes).

<sub>**How we measured, and what is not better.** The RTX 4090, 5090, PRO 4000 and PRO 6000 were rented: one to three runs each, writing code on short test texts,
reading at 32K tokens. RTX 3080 20 GB + 10 GB is our own PC: 40 recorded coding-agent requests for Qwen4, coding-agent turns with longer edits
for Muse, a 106K-token prompt for Mistral. The many-chat numbers are short chats: room for 8K tokens each (16K on the RTX PRO 6000; Muse 16K, and up to 200K for the eight chats).
Prose on the RTX 4090 was slower than before: 170 against 213 tok/s on one rented PC, 172 against 188 on another. Two GeForce RTX 40 or 50 cards in one PC are not tested.
Speed depends on the text, the file size and the length of the chat. Methods: <a href="docs/QWEN4.md#two-engines">Qwen4</a>,
<a href="docs/MUSE.md">Muse</a>, <a href="docs/MISTRAL5.md">Mistral</a>.</sub>

<details><summary><b>Every model, one RTX 3080 and the Mac</b></summary>

| Model | Hardware | Writing | Reading |
|:---|:---|---:|---:|
| **Qwen4-35B-A3B** | one RTX 3080 20 GB | **~150** | |
| **Qwen4-35B-A3B** | Mac, M2 Pro, 32 GB | **47** | 325 |
| **Qwen3.8-Flash-Next** (125B) | RTX 3080 20 GB + 10 GB | **187-218** | ~3,000 |
| **Inkling 2 Mini** | RTX 3080 20 GB + 10 GB | **132-221** | |
| **Muse Glimmer 1.5** (30B, experimental) | RTX 3080 20 GB + 10 GB | **185-250** | ~2,130 |
| **DeepSeek-V4.1-Flash** (experimental) | RTX 3080 20 GB + 10 GB | **~30** | |
| **Mistral 5 Nano** (95B, experimental) | RTX 3080 20 GB + 10 GB, ~45 GB of RAM | **~213** | ~3,970 |
| **GLM-5.3-Flash** (experimental) | RTX 3080 20 GB + 10 GB, ~82 GB of RAM | **~30** | ~1,000 |

<sub>One RTX 3080: the earlier engine, short prompt. Qwen3.8: AP-Q4_K_XL, chat and code, 110K-token prompt. Inkling: SQ-10 with drafter.
GLM: UD-Q2_K_XL, 7K-token prompt. All tables: <a href="docs/BENCHMARKS.md">Qwen3.8</a>, <a href="docs/INKLING.md">Inkling</a>,
<a href="docs/DEEPSEEK41.md">DeepSeek</a>, <a href="docs/GLM53.md">GLM</a>.</sub>

**🍎 Mac:** UD-Q3_K_XL on an M2 Pro with 32 GB, 200K context, our tuned drafter: a 1,200-token coding answer at 47 tok/s, and the fact
hidden in a 190K-token prompt was found. Medians of three runs for writing; other Macs are not tested yet ([details](docs/MAC.md)).

</details>

## Install

### 🐧 Linux

```bash
git clone https://github.com/DevDock-AI/Speedy.git speedy && cd speedy
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./setup.sh --family qwen4
```

On Ubuntu 22.04, Speedy 0.8.1 needs [one small fix first](docs/TROUBLESHOOTING.md#while-installing-or-starting).

### 🪟 Windows

Download the [latest release](https://github.com/DevDock-AI/Speedy/releases/latest) source, extract it, run `START-HERE.bat` and pick a model.

### 🍎 Mac

```bash
xcode-select --install      # once, if you don't have the Command Line Tools
git clone https://github.com/DevDock-AI/Speedy.git speedy && cd speedy
./setup.sh --family qwen4 --model Q3_K_XL
```

Needs about 55 GB of free disk. Turn Low Power Mode off for full speed.

**That's it.** Setup downloads the model (about 39 GB on a PC, 31 GB on a Mac) and writes a config for your hardware.
On a Mac it then starts the server. On a PC, start it with `./setup.sh --port 8080` (Windows: `START-HERE.bat --port 8080`).

Already have the files? Add `--reuse-from DIR` on a PC.

### Connect your agent

Point OpenCode, Claude Code, Codex CLI or any OpenAI or Anthropic client at `http://127.0.0.1:8080/v1`
([step by step](docs/CODING_AGENTS.md)). Set an API key before you open it to your network ([SECURITY.md](SECURITY.md)).


## Models

**Which one for my PC?** Setup looks at your cards and RAM and writes the config; you only pick the model.

| Your PC | Start with |
|:---|:---|
| **Linux**, one RTX 30, 40 or 50 card of 8 GB or more | Qwen4-35B-A3B on the new core |
| **Linux**, two cards (measured on 20 GB + 10 GB) | Qwen4-35B-A3B on the new core; Muse Glimmer 1.5 and Mistral 5 Nano to try |
| **Linux**, RTX 20 cards · **Windows**, RTX 20 to 50 | Qwen4-35B-A3B on the earlier engine |
| **Mac**, Apple Silicon, 32 GB or more, macOS 15+ | Qwen4-35B-A3B, text only for now ([more on Macs](docs/MAC.md)) |
| lots of RAM (up to ~128 GB) and disk | the big ones too: Qwen3.8-Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash |

Qwen4 runs on any RTX 20 to 50 card with about 32 GB of free RAM.

| Model | Good for | How to get it |
|:---|:---|:---|
| **Qwen4-35B-A3B** | the best start: fast, pictures, long context | `./setup.sh --family qwen4` ([guide](docs/QWEN4.md)) |
| **Qwen3.8-Flash-Next** | bigger (125B), needs up to ~128 GB of RAM | `./setup.sh` ([build first](docs/BUILD-LINUX.md), [sizes](docs/MODELS.md)) |
| **DeepSeek-V4.1-Flash** | very large: a 239-274 GB download | `./setup.sh --family deepseek41` ([guide](docs/DEEPSEEK41.md)) |
| **Inkling 2 Mini** | many requests at once | manual ([guide](docs/INKLING.md)) |
| **Mistral 5 Nano** | 95B with pictures on 64 GB of RAM; Linux, [own licence](docs/MISTRAL5.md) | `./setup.sh --family mistral5`, experimental ([guide](docs/MISTRAL5.md)) |
| **Muse Glimmer 1.5** | 30B with pictures, up to eight long chats (32 short ones) at once or one chat of up to 1M tokens; Linux, two cards (measured on 20 GB + 10 GB; 16 + 8 or 12 + 12 GB should be enough, not tried) | `./setup.sh --family muse`, experimental ([guide](docs/MUSE.md)) |
| **GLM-5.3-Flash** | trying something new; Linux, ~128 GB of RAM | `tools/setup_glm53.py`, experimental ([guide](docs/GLM53.md)) |

## Why Speedy

- 🎯 **Finishes real coding tasks.** Qwen3.8 solved 22 of 24 on a Terminal-Bench 2.1 subset; Qwen3.8 and Qwen4 both solved 24 of 24 on our
  own coding suite ([details](docs/BENCHMARKS.md#coding-agents)).
- 🔁 **Doesn't go in circles.** It notices a stuck agent and points it to the next step.
- 🔧 **Tool calls that work.** Malformed calls are repaired before your agent sees them.
- 🧠 **Thinks, then answers.** Room is kept for the answer, so it isn't cut off by long thinking.
- 🚀 **Our own tuned drafters**, free on Hugging Face: [Qwen4](https://huggingface.co/DevDock-AI/Qwen4-35B-A3B-Speedy-MTP), [Qwen3.8](https://huggingface.co/DevDock-AI/Qwen3.8-Flash-Next-Speedy-MTP).
- 📚 **Up to 1M tokens of context** on two cards, 512K on one 20 GB card, 200K on a 32 GB Mac.
- 🏃 **Long chats stay fast.** Qwen4 on RTX 3080 20 GB + 10 GB, earlier engine, same UD-Q4_K_XL file as llama.cpp:

| Text already in the chat | Speedy | llama.cpp |
|:---|---:|---:|
| short prompt | **~206** | 110 |
| ~113K tokens | **~160** | 91 |
| ~442K tokens | **133** | 58 |
| ~950K tokens | **113** | |

A fact hidden in the prompt was found 3 out of 3 times at every length, up to 950K tokens.
Every default can be turned off ([list](docs/SPEEDY_DEFAULTS.md)). Scores are single runs on our own task subset.

### How does it work

A model like these is a team of small experts, and each word needs only a few of them. Speedy keeps the busiest on the graphics card and
the rest in RAM, and a small drafter guesses the next tokens for the model to check ([the whole picture](docs/HOW_IT_WORKS.md)).

## Make it faster on your hardware

Speedy ships measured configs for a few cards ([`configs/cards/`](configs/cards/)) and generates one for the rest. An AI coding agent can
tune it further for you. Paste this:

```text
Read AGENTS.md and docs/TUNING.md in this repository. Detect my GPUs and RAM, run the setup (with --generate if no
measured preset fits), then tune context, expert cache, layer split and the MTP drafter with tools/speedy_bench.py and
tools/needle_bench.py until decode tok/s is best without losing recall. Work on a copy of the config, change one thing
at a time, and keep a log of every run.
```

## Documentation

| I want to... | Read |
|:---|:---|
| install or build it | [Linux](docs/BUILD-LINUX.md) · [Windows and source](docs/SOURCE_INSTALL.md) · [Mac](docs/MAC.md) |
| run a model | [Qwen4](docs/QWEN4.md) · [GLM-5.3](docs/GLM53.md) · [Mistral 5](docs/MISTRAL5.md) · [Muse](docs/MUSE.md) · [Inkling](docs/INKLING.md) · [DeepSeek](docs/DEEPSEEK41.md) · [all models](docs/MODELS.md) |
| connect an agent | [Coding agents](docs/CODING_AGENTS.md) · [API and clients](docs/DETAILS.md) |
| tune it | [Every setting](docs/CONFIGS.md) · [Defaults](docs/SPEEDY_DEFAULTS.md) · [Tuning](docs/TUNING.md) · [Two or more cards](docs/MULTI_GPU.md) · [LoRA](docs/LORA.md) |
| see the proof | [Benchmarks](docs/BENCHMARKS.md) |
| fix a problem | [Troubleshooting](docs/TROUBLESHOOTING.md) |

**Updating:** `./speedy-update` (Windows: `python serve\update.py`) shows what's new, asks, then updates. `--rollback` goes back.
On a Mac use `./update.sh`.

## Contributing

Results from other cards and Macs are very welcome: open an issue with the **Performance report** template. Speed claims need a
before-and-after test on the same machine ([CONTRIBUTING.md](CONTRIBUTING.md)). Security issues go privately ([SECURITY.md](SECURITY.md)).
AMD support comes from Strata's HIP backend; we only check that it builds ([docs/AMD_HIP.md](docs/AMD_HIP.md)).

## License

**Personal and non-commercial use only.** Speedy Personal & Non-Commercial License v1.0 ([LICENSE](LICENSE)) for original Speedy contributions: free to run, study, modify and use for personal, non-commercial purposes (AI-assisted changes included); commercial use or public redistribution of modified versions needs written permission. That covers our Inkling changes too. Speedy is built on [Strata](https://github.com/Niko1221/Strata) (MIT, [licenses/Strata-MIT.txt](licenses/Strata-MIT.txt)); code taken from Speedy and other third-party components keeps its own license and notices ([NOTICE](NOTICE), [licenses/](licenses/)). Model weights are not included and keep their own licenses.

---

<details><summary><b>Credits</b>: built on <a href="https://github.com/Niko1221/Strata">Strata</a> by Niko1221 and the Strata contributors</summary>

<sub>Dual-GPU groundwork from Hardin22's Strata-DualGPU. Upstream work carried: lask3802 (#2689/#2690), Stefano Sinden / bitaccesscomau (#4283, #4119),
merbanan (#4039), havok2-htwo (#3559), cobra91, chimpera, moses-sun, wannagoxuf, ruibeikaa, Klaus Friedel, Gopi, Jackwwg83 (#4567),
Zac Chen / xyzzing (#3919), sergqwer (#2968, #2964), gopinath87607 (#3307, #3309, #3310), G0-0000 (#4226).
Ideas: StrataFast, architectds (IMMA attention), Cloudflare Code Mode.
Inkling engine: Speedy's speedy-inkling, Project Maya (two-card hand-off design; the GLM-5.3 engine, MIT), tjm8874 (DFlash 2 kernels), Inco AI / z-lab (DFlash 2 drafter).
Optional: <a href="https://github.com/Zagitta/gpu-unlock">gpu-unlock</a> (Zagitta). Kernels derived from <a href="https://github.com/ggml-org/llama.cpp">llama.cpp / ggml</a>.
Models: <a href="https://huggingface.co/Qwen">Qwen</a>, <a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini">Inkling 2 Mini</a>, <a href="https://huggingface.co/unsloth">Unsloth</a> UD quants,
<a href="https://huggingface.co/ISTA-DASLab">ISTA-DASLab</a> GSQ-RCO quants. Benchmarks: <a href="https://github.com/allenai/IFBench">IFBench</a>, LiveCodeBench.
Full attribution: <a href="NOTICE">NOTICE</a>.</sub>
</details>

<div align="center"><br>If Speedy saved you some GPU money, <a href="https://ko-fi.com/devdock">buy me a coffee</a> ☕</div>
