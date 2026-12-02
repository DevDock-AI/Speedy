"""A tiny RANDOM-WEIGHT GGUF with the Qwen4-35B-A3B shapes (pre-release information, unconfirmed), for the loader and the
layout / geometry checks of the Qwen4-35B edition (-DSTRATA_SHAPE=qwen4_35b).

Every kernel-pinned dimension is the 35B shape's (core/geometry.hpp kQwen4_35BGeometry): hidden 2048, 40 trunk layers
(3 GDN + 1 QSA), QSA 16 q / 2 kv heads of 256, indexer 4 x 128, HC 4 x low-rank 256, expert FFN 512, PLE 16 x 128 at
layer 1, plus one in-file MTP block (HC + attention).  What the engine takes at run time is kept small so the file is
a few hundred MB: --experts routed experts (default 16, top-8), a --vocab token vocabulary (default 1024).  Large
matrices are Q2_0, vectors F32.  Values are random (seeded): this file checks shapes and the loader, not quality.

    python tools/qwen4_synth.py OUT.gguf [--experts 16] [--vocab 1024] [--fused-shexp] [--arch qwen4exp] [--seed 1]
    build/model_family_test --real OUT.gguf      # layout ok; "compiled kernels: match" only in the qwen4_35b build

The tensor table mirrors include/strata/core/family_layout.hpp (layer_tensors / global_tensors).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_writer import GGUFWriter  # noqa: E402

# the Qwen4-35B shape (kQwen4_35BGeometry); GDN 16 k / 32 v heads is a guess (Qwen3.5-35B's)
N, LAYERS, INTERVAL, MTP = 2048, 40, 4, 1
S, KH, VH, CONV = 128, 16, 32, 4
VALUE = S * VH
CONV_CH = 2 * S * KH + VALUE
HEADS, KV, HD, ROT = 16, 2, 256, 64
IDX_H, IDX_D, IDX_BLOCK, IDX_TOPK = 4, 128, 4, 2048
HC, LR = 4, 256
FF = 512
PLE_HD, NGRAM, HPN, PLE_CONV = 128, 3, 8, 4


def tensor_table(n_expert: int, vocab: int, fused: bool):
    """(name, GGUF shape) for every tensor, family_layout.hpp's order."""
    t = [("token_embd.weight", [N, vocab]), ("output.weight", [N, vocab]),
         ("output_hc_down.weight", [HC * N, LR]), ("output_hc_up.weight", [LR, HC * N]),
         ("output_hc_norm.weight", [HC * N])]
    nx = n_expert + 1 if fused else n_expert
    for layer in range(LAYERS + MTP):
        p = f"blk.{layer}."
        mtp = layer >= LAYERS
        attn = mtp or layer % INTERVAL == INTERVAL - 1
        t += [(p + "ffn_gate_inp.weight", [N, n_expert]), (p + "ffn_gate_inp_shexp.weight", [N])]
        if not fused:
            t += [(p + "ffn_gate_shexp.weight", [N, FF]), (p + "ffn_up_shexp.weight", [N, FF]),
                  (p + "ffn_down_shexp.weight", [FF, N])]
        t += [(p + "ffn_gate_exps.weight", [N, FF, nx]), (p + "ffn_up_exps.weight", [N, FF, nx]),
              (p + "ffn_down_exps.weight", [FF, N, nx])]
        for side in ("attn", "ffn"):
            t += [(p + f"hc_{side}_down.weight", [HC * N, LR]), (p + f"hc_{side}_up.weight", [LR, HC * N]),
                  (p + f"hc_{side}_inject.weight", [HC * N, HC]), (p + f"hc_{side}_norm.weight", [HC * N])]
        if not attn:
            t += [(p + "attn_qkv.weight", [N, CONV_CH]), (p + "attn_gate.weight", [N, VALUE]),
                  (p + "ssm_out.weight", [VALUE, N]), (p + "ssm_conv1d.weight", [CONV, CONV_CH]),
                  (p + "ssm_alpha.weight", [N, VH]), (p + "ssm_beta.weight", [N, VH]), (p + "ssm_a", [VH]),
                  (p + "ssm_dt.bias", [VH]), (p + "ssm_norm.weight", [S])]
        else:
            t += [(p + "attn_q.weight", [N, 2 * HEADS * HD]), (p + "attn_k.weight", [N, KV * HD]),
                  (p + "attn_v.weight", [N, KV * HD]), (p + "attn_output.weight", [HEADS * HD, N]),
                  (p + "attn_q_norm.weight", [HD]), (p + "attn_k_norm.weight", [HD])]
            # the MTP block's indexer is optional in the table; the synthetic file carries it (QSA in the MTP layer)
            t += [(p + "indexer.q_proj.weight", [N, IDX_H * IDX_D]), (p + "indexer.k_proj.weight", [N, IDX_D]),
                  (p + "indexer.q_norm.weight", [IDX_D]), (p + "indexer.k_norm.weight", [IDX_D])]
        if mtp:
            t += [(p + "nextn.eh_proj.weight", [2 * N, N]), (p + "nextn.enorm.weight", [N]),
                  (p + "nextn.hnorm.weight", [N]), (p + "nextn.shared_head_norm.weight", [N])]
    return t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--fused-shexp", action="store_true", help="the shared expert as expert N (expert_count N+1, top-9)")
    ap.add_argument("--arch", default="qwen4exp")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.experts < 8:
        ap.error("--experts must be at least 8 (top-8)")
    rng = np.random.default_rng(a.seed)
    w = GGUFWriter()
    p = a.arch + "."
    u32 = lambda k, v: w.add(p + k, v, "u32")  # noqa: E731
    w.add("general.architecture", a.arch, "string")
    w.add("general.name", "Qwen4-35B-A3B synthetic (random weights)", "string")
    u32("block_count", LAYERS + MTP)
    u32("nextn_predict_layers", MTP)
    u32("context_length", 262144)
    u32("embedding_length", N)
    u32("attention.head_count", HEADS)
    u32("attention.head_count_kv", KV)
    u32("attention.key_length", HD)
    u32("attention.value_length", HD)
    w.add(p + "attention.layer_norm_rms_epsilon", 1e-6, "f32")
    u32("rope.dimension_count", ROT)
    w.add(p + "rope.freq_base", 10000000.0, "f32")
    u32("expert_count", a.experts + (1 if a.fused_shexp else 0))
    u32("expert_used_count", 8 + (1 if a.fused_shexp else 0))
    u32("expert_feed_forward_length", FF)
    if not a.fused_shexp:
        u32("expert_shared_feed_forward_length", FF)
    u32("ssm.conv_kernel", CONV)
    u32("ssm.state_size", S)
    u32("ssm.group_count", KH)
    u32("ssm.time_step_rank", VH)
    u32("ssm.inner_size", VALUE)
    u32("full_attention_interval", INTERVAL)
    u32("hyper_connection.count", HC)
    u32("hyper_connection.low_rank", LR)
    u32("attention.indexer.head_count", IDX_H)
    u32("attention.indexer.key_length", IDX_D)
    u32("attention.indexer.top_k", IDX_TOPK)
    w.add(p + "attention.compress_ratios",
          [IDX_BLOCK if (l < LAYERS and l % INTERVAL == INTERVAL - 1) else 0 for l in range(LAYERS + MTP)], "array:u32")
    w.add(p + "ple.layers", [1], "array:u32")
    u32("ple.ngram_size", NGRAM)
    u32("ple.heads_per_ngram", HPN)
    u32("ple.conv_kernel", PLE_CONV)
    u32("embedding_length_per_layer_input", PLE_HD)
    w.add("tokenizer.ggml.tokens", [f"t{i}" for i in range(a.vocab)], "array:string")

    total = 0
    for name, shape in tensor_table(a.experts, a.vocab, a.fused_shexp):
        n = int(np.prod(shape))
        if len(shape) == 1 or shape[0] % 64 or n < 4096:
            arr = rng.standard_normal(shape, dtype=np.float32) * 0.02   # add_f32 writes the array shape as the GGUF shape
            if name.endswith("norm.weight"):
                arr += 1.0
            w.add_f32(name, arr)
        else:
            rows = n // shape[0]
            w.add_q2_0(name, rng.standard_normal((rows, shape[0]), dtype=np.float32) * 0.02, shape)
        total += 1
    out = w.write(a.out)
    print(f"{out}: {total} tensors, {out.stat().st_size / 2**20:.0f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
