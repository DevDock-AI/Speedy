# PLE block reference for `ple_parity`

`ple_ref.bin` (1,136,756 bytes, sha256 `4a039e18d428df65bb9c34002f518e8261eb8199a80ab2cadd5f5046ad3bf829`)
is the reference for part C of `src/kernels/ple_parity.cpp`, the layer-1 PLE block. It replaces the old ggml
capture `bench/micro/ple_in.bin` / `ple_out.bin` (~131 MB, full F32 weights), which the test still accepts.

## What it holds
No model weights and no table rows: token ids, a seeded input, and computed activations.
Header `PLEREF02`, int32 `n_embd hc nt kern dil`, f32 `eps`, int32 `tokens[nt]` and their predecessors
`prev[nt][2]` (oldest first, -1 = none), f32 `hidden[nt][10240]` (seeded input), the computed conv history
`hist[10240][9]` (ggml `ne=(9, 10240)`), then every stage output for each of the `nt = 3` tokens: key, value,
gate, gated, normalized, conv_out, result (layout in `load_compact`).
At run time the test gathers `emb` from the user's PLE table (n-gram hash + gather) and reads every weight from
the user's GGUF shard 1 / pack; where the pack holds a weight too, it must be byte-identical to the GGUF's.

## How it was made (provenance)
`tools/ple_capture.py` (numpy only), not the kernel and not this project's C++:
- weights read from the GGUF with the script's own header parser (Q2_0 / BF16 / F16 / F32 decode in numpy);
- `emb` (computed, not stored) = real rows of the IQ4_NL per-layer token table (`per_layer_token_embd.weight`, shard 2) for a fixed
  13-token sequence, hashed with the n-gram hash re-implemented in the script from the GGUF metadata
  (multipliers, vocab sizes, offsets, EOS); the script refuses to run unless that hash reproduces all hash cases
  in `src/kernels/ple_oracle_vectors.inc`;
- `hidden` is NOT a real residual state (the engine has no CPU-side dump facility): it is a fixed-seed normal
  input, seed 20261202, std 0.5 (the query side is RMS-normalized, so only its direction matters there);
- the conv history is real block output: the first 10 tokens run through the same block from a zero history,
  the last 3 tokens are recorded, so the history-advance path (one normalized row per token) is exercised;
- the block is computed in float64 from the documented ggml math (grouped RMS norms, eps 1e-6; signed-sqrt
  sigmoid gate; gated = value broadcast * gate; dilated conv over `[hist | normalized]`, tap 0 oldest, SiLU;
  result = hidden + gated + conv), each stage cast to float32 as ggml stores it.

Model files (not in the repository): the Flash-Next Q2_0 GGUF
`Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{1,2}-of-00002.gguf` (shard 1 37,623,740,192 bytes, shard 2
28,800,138,432 bytes) and its pack (`tools/iq_pack.py`, `dense.bin` 1,485,606,400 bytes + `index.txt`). A
canonical pack without `index.txt` (fixed offsets) also works.

Regenerate (byte-identical):

    python tools/ple_capture.py --gguf <dir>/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf \
        --out tests/fixtures/ple/ple_ref.bin

## Running the test
Configure a CUDA test build with `-DSTRATA_PLE_GGUF=<shard 2> -DSTRATA_PLE_PACK=<pack dir>` (or set the
`STRATA_PLE_GGUF` / `STRATA_PLE_PACK` environment variables, or pass `--gguf` / `--pack`; shard 1 is found beside
shard 2, else `--gguf-main` / `STRATA_PLE_GGUF_MAIN`). Absent model files -> Skipped (77); present but wrong
-> Failed. `ple_parity --check-fixtures ...` validates the inputs on the CPU only.
