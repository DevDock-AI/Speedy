# Qwen4-35B-A3B: status

**Short version:** Speedy 0.6.1 is prepared for the Qwen4-35B-A3B architecture and the preparation is verified on
test models. No Qwen4-35B model runs yet. Full support comes when the official weights are released.

## What is done

- A second compiled shape. Each build of the engine is compiled for one model shape. The default is
  Qwen3.8-Flash-Next; `-DSTRATA_SHAPE=qwen4_35b` builds the Qwen4-35B-A3B edition:

  ```sh
  cmake -S . -B build-qwen4 -DSTRATA_SHAPE=qwen4_35b   # plus your usual CUDA options
  cmake --build build-qwen4 --target strata
  ```

- Shape used: hidden 2048, 40 layers (3 GDN + 1 QSA per group) plus one MTP block, QSA 16 query / 2 key-value heads
  of 256, hyper-connections 4 x low rank 256, 256 routed experts with top-8, expert FFN 512, PLE 16 heads x 128.
- Loader and layout: the `qwen4exp`, `qwen4moe` and `qwen4` architecture names, a shared expert stored as expert
  N+1 of the routed tensors (split at read), the PLE layer and its constants read from the file, and an in-file MTP
  block in the layout.
- Kernels: every kernel that had Flash-Next sizes written in now takes them from the compiled shape (decode,
  prefill, hyper-connections, QSA attention, PLE, expert paths).
- A build refuses a file of the other shape and names the build that runs it.

## What is verified

- Synthetic random-weight GGUF files at the 35B shapes (`tools/qwen4_synth.py`, plain and fused shared expert):
  loader, layout and geometry checks pass in both builds (`model_family_test`, `gguf_geometry_test`).
- GPU kernel parity at the 35B shape on RTX 3080 cards: 8 parity tests pass against host references (`gr_parity`,
  `gr_multi_parity`, `hc_persist_parity`, `qsa_parity`, `qsa_prompt_attn_parity`, `qsa_slots_parity`,
  `dequant_s2_parity`, `pf_shape_parity`).
- The 35B edition of `strata` compiles for RTX 20 and RTX 30 class targets (sm_75, sm_86).
- Qwen3.8-Flash-Next is unchanged: same output text bit for bit (2 of 2 runs, six prompts up to 200K tokens) and
  the same speed within noise against the build before this work.

## What is not verified

- **No real model.** The shape numbers come from pre-release information and are unconfirmed; the GDN head counts
  (16 key / 32 value) are an assumption taken from Qwen3.5-35B. If the released model differs, the shape set changes.
- **No end-to-end run.** Random weights test shapes and memory layout, not output quality. There is no reference
  comparison of a full layer yet.
- **In-file MTP drafter: not wired.** The layout accepts the MTP block, but the drafter still loads from a separate
  MTP file, and the tensor names inside a Qwen4-35B file are not known.
- `ple_parity` needs the Flash-Next PLE file and is not a Qwen4 check.
- No presets, no setup menu entry, no release binaries for this shape. Speed is unknown.

## When the weights land

Confirm the shape and tensor names against the real file, wire the in-file MTP drafter, compare against a
reference implementation, then measure and add presets. Until then Speedy does not claim that Qwen4 runs.
