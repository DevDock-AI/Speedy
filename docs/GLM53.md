# GLM-5.3-Flash on Speedy (experimental)

GLM-5.3-Flash runs on Linux with NVIDIA cards and a lot of system RAM. It reads text and pictures and calls tools. It is new in 0.7.3:
expect rough edges, and tell us what you find.

## What you need

- **Linux.** Windows and Mac are not supported yet.
- **NVIDIA cards.** Tested only on two together: RTX 3080 20 GB + RTX 3080 10 GB.
- **About 110 GB of free disk and 128 GB of RAM** for the 2-bit file (UD-Q2_K_XL). The running model holds about 82 GB of RAM.

## Install

From your Speedy folder. The first command needs Hugging Face's `hf` tool (`pip install huggingface_hub`); any other way to download works too.

```bash
hf download unsloth/GLM-5.3-Flash-GGUF --include "UD-Q2_K_XL/*" "mmproj-F16.gguf" --local-dir models/glm53

python3 tools/setup_glm53.py \
  --gguf models/glm53/UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf \
  --mmproj models/glm53/mmproj-F16.gguf
```

Setup gets the engine, makes a small pack (about 1 GB) beside the model and writes `configs/mine/strata-glm53-flash.json`. Keep the
GGUF files: the engine reads them. Then start it with the command setup prints:

```bash
ulimit -l unlimited
.venv/bin/python serve/server.py --engine speedy --config configs/mine/strata-glm53-flash.json --port 8080
```

The first start takes one to two minutes.

| Option | Meaning |
|:---|:---|
| `--context N` | context in tokens; 32768 by default, tested up to 204800 (our long runs used 204800, which leaves less room for experts) |
| `--gpus 0,1` | which cards (nvidia-smi numbers); all by default |
| no `--mmproj` | text only |
| `--engine PATH`, `--reader PATH` | an engine and picture reader you built yourself |

## Measured

RTX 3080 20 GB + 10 GB, UD-Q2_K_XL, one request at a time, with the draft layer built into the model.

| | 32K context | 200K context |
|:---|---:|---:|
| Writing, short prompt | 27-31 tok/s | 23-26 tok/s |
| Reading a prompt of about 7K (32K) / 3.6K (200K) tokens | ~1,000 tok/s | ~690 tok/s |

A picture takes about 3 to 4 seconds to read: the picture reader runs on the CPU.

## Limits

- One request at a time.
- No measured quality score yet. The 2-bit file is heavily compressed.
- Other file sizes, one card and other cards are untested.

## Credits

The engine is Project Maya's GLM engine (MIT), see [NOTICE](../NOTICE). Pictures are read with llama.cpp's mtmd library.
