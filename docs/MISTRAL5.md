# Mistral 5 Nano on Speedy (experimental)

Mistral 5 Nano (NemoChonk-Nano-95B-A7B, a preview release) is a 95B model of which 7B work on each token. It always thinks before it
answers, calls tools and reads pictures. On Speedy it runs on Linux with one or two NVIDIA cards and system RAM.

**The model has its own licence**, Mistral's "Mistral 5 Ecosystem Open-Weight License". You may use the model for free, also at work,
unless you sell or provide access to it as a service to others, or belong to a group with more than 1 billion USD of yearly revenue. This is
a summary, not legal advice: read the [licence itself](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
Setup asks whether you accept it.

## Install

```bash
./setup.sh --family mistral5
```

It downloads about 60 GB (Unsloth's UD-Q4_K_XL, the draft model and the picture reader; use an SSD), gets the engine and writes
`configs/mine/strata-mistral5-nano.json`. Then start it with the command setup prints:

```bash
.venv/bin/python serve/server.py --engine speedy --config configs/mine/strata-mistral5-nano.json --port 8080
```

`tools/setup_mistral5.py` takes more options:

| Option | Meaning |
|:---|:---|
| `--models-dir DIR` | where the files go; files already there are kept |
| `--context N` | context in tokens; 131072 by default with 16 GB of VRAM or more on the main card, else 32768 |
| `--gpus 1,0` | which cards, the main one first (nvidia-smi numbers); the two largest by default |
| `--no-drafter`, `--no-pictures` | leave the draft model or the picture reader out |
| `--accept-license` | for scripts: you have read and accept Mistral's licence |
| `--engine PATH` | a `speedy` you built yourself (`cmake -S engines/one`) |

Ready-made presets are in [`configs/mistral5/`](../configs/mistral5/): 20 GB + 10 GB (32K and 128K context), one 24 GB card, one 10 GB
card.

## Two engines, one program

The `speedy` program has two engines for this model and picks one at the start; the log says which one and why.

- **The fast one, for two cards.** It keeps all experts in RAM and the ones your text uses in video memory. It needs a second card with at
  least 7.5 GB and free RAM: about 36 GB on 20 GB + 10 GB. With more free RAM (it pins 45 GB) it is faster.
- **The other one**, for everything else: one card, less RAM, or no draft model.

`SPEEDY_MISTRAL5_FAST=0` (in the config's `"env"`) always takes the other one, `=1` allows only the fast one and stops with the reason when
it does not fit.

More options for the fast engine, in the config's `"args"`:

| Option | Meaning |
|:---|:---|
| `--batch N` | N requests at the same time; 1 by default (see below) |
| `--chat-context N` | with `--batch`: the context of each of them |
| `--conversation-disk DIR` | keeps chats in files, so they go on after a restart without reading everything again |
| `--conversation-disk-gb N` | how much those files may take, 32 by default |
| `--conversation-ram-gb N` | RAM for chats that are not on a card; by default half of the free RAM, 40 at most |

**One seat is the default, on purpose.** Several seats let short questions start sooner, but they do not finish more work, and every chat
writes much slower. The same 32 chats (two turns each, 20 GB + 10 GB, one run each):

| Seats | All 32 chats done | A chat writes |
|:---|---:|---:|
| `--batch 1` (default) | 198 s | 224 tok/s |
| `--batch 2` | 199 s | 75 tok/s |
| `--batch 4` | 200 s | 68 tok/s |
| other engine, one at a time | more than 555 s | 95 tok/s |

With one seat, further requests wait their turn. Where only the other engine runs, the options of this table are left out by themselves.

## Measured

Our PC: Threadripper PRO 5975WX (32 cores), DDR4, RTX 3080 20 GB and RTX 3080 10 GB. Tokens per second, UD-Q4_K_XL with the draft model.

| Cards | Prompt | Reading | Writing |
|:---|---:|---:|---:|
| 20 GB + 10 GB, fast engine | 106K (128K context) | ~3,970 | ~213 |
| 20 GB + 10 GB, fast engine | the 32 chats above | | ~224 |
| 20 GB + 10 GB, other engine | short | | ~103 |
| 20 GB + 10 GB, other engine | 4K | ~950 | ~90 |
| 20 GB + 10 GB, other engine | 30K | ~1,180 | ~82 |
| 20 GB + 10 GB, other engine | 107K (128K context) | ~1,040 | ~70 |
| one 20 GB card | short | | 72-79 |
| one 20 GB card | 4K | ~430 | ~67 |
| one 10 GB card | short | | 44-50 |
| one 10 GB card | 4K | ~250 | ~39 |

- **CPU:** the experts that do not fit on the cards run on the CPU, so other heavy programs slow the model down (we saw a third less).
- **Pictures:** a 900 x 500 picture takes about 5 seconds the first time it is sent, then it is kept.
- The 24 GB preset was measured on the 20 GB card. On two rented RTX PRO 4000 Blackwell (24 GB each) the fast engine wrote
  code at 341 tok/s, edits at 366 and prose at 258, and read a 23,800-token prompt at 7,240 tok/s (one run). RTX 40 cards and two GeForce RTX 50 cards are not tested.

## Thinking

The model cannot answer without thinking. `reasoning_effort` picks how much:

| `reasoning_effort` | Level in the prompt | Thinking tokens at most |
|:---|:---|---:|
| `none`, `off`, `low` | low | 2,048 |
| `medium` | high | 4,096 |
| `high` (default) | high | 8,192 |
| `max`, `xhigh` | max | 32,768 |

At the limit the server closes the thinking and the model answers. `reasoning_budget_tokens` in a request or in the config sets another
number, 0 none.

## Limits

- `repetition_penalty` is refused with a clear 400.
- With `--batch`, a new picture holds up the other requests for about 5 seconds, and `logprobs` work only for replies of one token.
- The other engine also takes one request at a time (more wait their turn) and refuses `logprobs`, `logit_bias`, presence and frequency
  penalties and saved chats.
- The fast engine runs on Linux only. More than two cards: it uses two.
- A picture takes up to 1,024 tokens; larger ones are made smaller (`"image_max_tokens"` in the config, up to 3080).
- Other file sizes are untested. The server knows the model by its GGUF, so your own config needs no `"arch"`.

## Credits

The engine for one card is Speedy's NemoChonk engine (MIT), see [NOTICE](../NOTICE). The files are Unsloth's.
