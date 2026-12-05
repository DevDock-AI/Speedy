# Load-time GGUF LoRA adapters

Apply standard `llama.cpp`-format GGUF LoRA adapters (`general.type = "adapter"`, `adapter.type = "lora"`) once at model load time. When omitted, the feature is completely off with zero runtime or memory overhead; when enabled, merged weights run at full base-model decode speed.

## Quick start

### Server CLI (`serve/server.py`)

```bash
# Apply a single LoRA at scale 1.0
python serve/server.py --engine strata --config path/to/config.json \
    --lora path/to/adapter.gguf

# Stack multiple LoRAs with explicit scales (additive composition)
python serve/server.py --engine strata --config path/to/config.json \
    --lora path/to/agent-lora.gguf \
    --lora-scaled path/to/style-lora.gguf 0.5
```

### Server config JSON

Add a `"lora"` field to your server config (string, object, or list of either):

```json
{
  "lora": [
    "adapters/agent-lora.gguf",
    {"path": "adapters/style-lora.gguf", "scale": 0.5}
  ]
}
```

Active adapters are reported in `GET /v1/models` under `data[0].meta.loras` as `[{"name": "<basename>", "scale": <float>}, ...]` without exposing host filesystem paths.

### Engine CLI (`strata`)

```bash
strata --pack <pack_dir> --native <shard1.gguf> --ple-gguf <shard2.gguf> \
    --lora path/to/adapter.gguf \
    --lora-scaled path/to/second.gguf 0.5 \
    ...
```

## Options and config keys

| Interface | Option | Meaning |
| --- | --- | --- |
| `strata` / `serve/server.py` | `--lora PATH` | Apply a GGUF LoRA adapter at scale `1.0` (repeatable). |
| `strata` / `serve/server.py` | `--lora-scaled PATH SCALE` | Apply a GGUF LoRA adapter at finite float `SCALE` (repeatable; `0.0` is a validated no-op, negative scales subtract the delta). |
| Config JSON | `"lora"` | Path string, `{"path": "...", "scale": 1.0}` object, or list of paths/objects. Relative paths resolve against `cwd` or the current working directory. |

## Supported formats and tensor coverage

Adapters follow the `llama.cpp` GGUF LoRA contract (`*.lora_a` / `*.lora_b` pairs in `F32`, `F16`, or `BF16` with optional `adapter.lora.alpha`, scaling by `alpha ? adapter_scale * alpha / rank : adapter_scale`):

- **2D dense, attention, shared-expert, head, and embedding projections:**
  - Float pack tensors (`WeightTable`: e.g. `ssm_beta`, `ssm_alpha`, `hc_*`, `ffn_gate_inp`) are merged in FP32 and stored back in their native engine dtype (`BF16`, `F16`, or `F32`), including `STRATA_HC_Q8=1`, `STRATA_HC_REQ8=1`, and `STRATA_GR_RDNA_Q8=1` paths.
  - Quantized native dense projections (`NativeDense`) and `output.weight` (`NativeHead`, including row-sliced TP heads) are dequantized to FP32, merged, and re-quantized to `Q8_0` (preserving `STRATA_Q8_PACKED=1` and accurate layer-split `weight_bytes_for` sizing).
  - `token_embd.weight` (`NativeEmbed`) supports `llama.cpp`'s transposed embedding LoRA layout (`A=[rank, n_vocab]`, `B=[rank, n_embd]`).
- **Fused Qwen4 LoRA tensors:** Adapters exported by `convert_lora_to_gguf.py` for Qwen4 (`attn_qkv_gate.weight`, `ssm_beta_alpha.weight`, `hc_attn_down_inject.weight`, `hc_ffn_down_inject.weight`) are automatically split to match Strata's unpacked tensor names while retaining the original fused `rank` for `alpha / rank` scaling.
- **3D MoE routed expert LoRAs:** `blk.L.ffn_{gate,up,down}_exps.weight` tensors (including fused shared-expert slices when `shexp_fused` is set) are merged in parallel across CPU threads directly in-place inside `ArenaExpertSource`'s RAM arena, preserving every expert blob's layout and format for both CPU execution and GPU cache residency.

## Semantics and limits

- **Fail-loud validation:** Every loaded adapter target must match a loaded model weight (`verify_all_applied`); architecture mismatches, malformed/unpaired tensors, non-finite scales, and unmatched targets fail startup immediately with an actionable error instead of silently applying partial weights.
- **`scale = 0.0` fast path:** All metadata, shapes, and target mappings are validated, and the underlying base weights are left untouched (bitwise identical to running without `--lora`).
- **3D expert LoRA requirements:**
  - Requires a `--native` pack and the resident RAM expert arena (not `--mmap-experts`; dense-only LoRAs work with `--mmap-experts`).
  - Automatically bypasses `STRATA_ARENA_SHM` and `STRATA_ARENA_MMAP` so shared memory or on-disk `experts.bin` files are never mutated.
  - Hadamard-folded expert layers, `NVFP4`, and canonical `Q2_0` expert blobs are rejected with a clear error rather than mis-quantized.
- **MTP drafter:** LoRA deltas are merged into the target model weights; the separate MTP draft layer remains unchanged, so strong stylistic adapters may shift draft acceptance rates while target outputs remain exact.
- **Startup memory:** Decoded FP32 adapter matrices are freed right after weight loading finishes (keeping only `output.weight` LoRA tensors when `--prefill-head-alias` reloads the head mid-serve).

## Validation measurements

> **Measured on:** NVIDIA RTX 4090 (24 GB) + AMD Ryzen 9 9950X + 128 GB RAM, `Qwen4-35B-A3B` (`Q8_0`, native pack, `--spec 2` with MTP), CUDA `sm_89`, 34-token prompt / 48 greedy output tokens.

| Run | Targets merged | LoRA load / merge time | Decode speed | Notes |
| --- | --- | --- | --- | --- |
| Baseline (no `--lora`) | — | — | 135.7 tok/s | Reference greedy output |
| Dense + fused LoRA (`scale=0.0`) | 190 dense | 42 ms | 143.5 tok/s | 48/48 tokens bitwise identical to baseline |
| Stacked cancellation (`+1.0` & `-1.0`) | 190 dense | 81 ms | 141.4 tok/s | 48/48 tokens match baseline after dequant/merge/Q8_0 round-trip |
| Dense + fused LoRA (`scale=1.0`, Pi-Agent F16) | 190 dense | 41 ms | 148.6 tok/s | Distinct output from token 0, zero decode overhead |
| Dense + 3D MoE expert LoRA (`scale=1.0`, rank-2 F16) | 52 dense + 26×256 experts (6,656 matrices) | 62 ms load + 1.60 s RAM arena merge | 127.3 tok/s | Distinct coherent output, zero NaNs |

CPU-only unit tests cover metadata guards, F32/F16/BF16 decoding, fused Qwen4 splits, row-sliced heads, `token_embd`, 3D experts, stacking, and server argument/API wiring (`ctest -R lora_test` and `python -m unittest serve.test_lora`).
