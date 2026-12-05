# Tuning a config for your hardware (for you, or your AI agent)

Setup writes a config into `configs/mine/`. On hardware we measured it is ready; anywhere else it is a generated
preset, a good start that can be tuned. This page says which settings matter and how to check a change.

## Safety first

- Never edit the files in `configs/cards/`. Copy your config from `configs/mine/` (for example `mine/tuned.json`) and
  change the copy; keep the original to go back to.
- One change at a time. Keep a log: the setting, the numbers, kept or not.
- A change that loses recall or breaks tool calls is not a gain, however fast.

## What matters (the engine's `args` in the config)

| Setting | What it does | Try |
|:---|:---|:---|
| `--max-context` | the longest prompt; mostly costs RAM with `--kv-resident` | what you really use (128K-1M) |
| `--kv-resident` | K/V cells per attention layer kept in VRAM; the rest streams from RAM | 8192-20480; more is faster on long prompts if VRAM allows |
| `--expert-cache auto` | experts kept on the card; `auto` fills the free VRAM | leave on `auto`; tune what leaves it room |
| `--layer-split K1,K2,..` | several cards: the first layer of each later card | move a few layers toward the card with the most free VRAM (the engine log prints each card's expert cache) |
| `--vram-reserve-mib`, `--vram-reserve-later-mib` | VRAM kept free on the first / later cards | lower if the log shows plenty free; raise if it says LOW |
| `--mtp`, `--spec 2` | the MTP drafter: faster decode | keep on if it fits; compare with `--spec 0` |
| `--prefill auto:N`, `STRATA_PREFILL_MAX` | prompt chunk size: bigger reads prompts faster but takes VRAM | 1024-4096 |
| `--conversation-cache-mib` | RAM for parked conversations | lower on a small-RAM PC |

The engine log (the config's `"log"`) says what it chose at start: `expert cache auto: ... -> N slots`, `KV
streaming`, `MiB of VRAM free with everything loaded` (a LOW there means requests may stall).

## Measure

Start the server with the config (`serve/server.py --engine strata --config configs/mine/tuned.json --port 8080`), then:

```bash
python tools/strata_bench.py --url http://127.0.0.1:8080          # decode / prompt tok/s, time to first token
python tools/needle_bench.py --lengths 32k,128k --depths 10,50,90  # recall: every line must say found
```

Run each config at least twice and compare medians; a difference under ~3% is noise. Keep the change only when
decode tok/s is better and recall is still found everywhere it was before.
