#!/usr/bin/env python3
"""qwen4_mtp_metal.py - Qwen4-35B-A3B's MTP draft layer as the GGUF the Metal engine's draft layer reads (mtp-q2_0.gguf's
tensor names: mtp.*, mtp.layers.0.*, the routed experts as mlp.experts.gate_up_proj [gate rows | up rows] and down_proj).

Two sources:
  --gguf SHARD1                 the in-file MTP block blk.40 of Unsloth's shard 1 (its own types: Q4_K experts and projections)
  --rt DIR --gguf SHARD1        a CUDA drafter runtime (tools/mtp_qwen4_rt.py layout: dense.txt/bin, experts.txt/bin, e.g. the
                                tuned mtp-rt-q8-1207-ft); the indexer, which that layout leaves out, comes from blk.40

The Metal loader adds 1 to every F32 tensor (zero-centred RMSNorm weights, as the HF checkpoint stores them).  GGUF norms already
carry that 1 (llama.cpp's converter adds it), so every F32 tensor is written as its GGUF value minus 1.

    python metal/tools/qwen4_mtp_metal.py --gguf Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf --out mtp/mtp-q2_0.gguf
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

gp = os.environ.get("STRATA_GGUF_PY")
if gp:
    sys.path.insert(0, gp)
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q  # noqa: E402
from gguf.quants import dequantize  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--gguf", required=True, help="shard 1 of the model (holds blk.<trunk>, the MTP block)")
    ap.add_argument("--rt", help="a drafter runtime directory (dense.txt / experts.txt) to take the weights from instead")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    r = gguf.GGUFReader(a.gguf)
    meta = {f.name: f.contents() for f in r.fields.values() if not f.name.startswith("tokenizer.")}
    p = "qwen4exp."
    trunk = int(meta[p + "block_count"]) - int(meta.get(p + "nextn_predict_layers") or 0)
    N = int(meta[p + "embedding_length"])
    FF = int(meta[p + "expert_feed_forward_length"])
    NE = int(meta[p + "expert_count"])
    HC = int(meta[p + "hyper_connection.count"])
    LR = int(meta[p + "hyper_connection.low_rank"])
    HCD = HC * N
    b = f"blk.{trunk}."
    tens = {t.name: t for t in r.tensors}

    def T(suffix):
        return tens[b + suffix]

    def f32(t, shape):
        return dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32).reshape(shape)

    def bf16(x):
        u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)   # round to nearest even

    out = []   # (name, kind, array or bytes, numpy shape)

    def norm(name, t, n):
        out.append((name, "f32", f32(t, (n,)) - np.float32(1.0), None))

    def raw(name, t, rows):
        # the tensor as stored (whole rows of blocks), numpy shape [rows, bytes per row]
        d = np.asarray(t.data).reshape(rows, -1)
        out.append((name, int(t.tensor_type), d, None))

    def as_bf16(name, x):
        out.append((name, "bf16", bf16(x), None))

    L = "mtp.layers.0."
    if a.rt:
        rt = Path(a.rt)
        blob = np.fromfile(rt / "dense.bin", dtype=np.uint8)
        kinds = {"q8_0": int(Q.Q8_0), "bf16": "bf16", "f32": "f32"}
        top = ("fc_", "pre_fc_norm", "hyper_connection_mixer.")
        for line in (rt / "dense.txt").read_text().split("\n"):
            if not line.strip():
                continue
            name, kind, rows, cols, off, nb = line.split()
            if name in ("token_embd.weight", "output.weight"):
                continue    # the engine reads the main model's
            rows, cols, off, nb = int(rows), int(cols), int(off), int(nb)
            dst = ("mtp." if name.startswith(top) else L) + name
            d = blob[off:off + nb]
            if kind == "f32":
                out.append((dst, "f32", d.view(np.float32).copy() - np.float32(1.0), None))
            elif kind == "bf16":
                out.append((dst, "bf16", d.view(np.uint16).reshape(rows, cols).copy(), None))
            else:
                out.append((dst, kinds[kind], d.reshape(rows, -1).copy(), None))
        ex = dict(l.split() for l in (rt / "experts.txt").read_text().split("\n") if l.strip())
        gu_t, d_t, eb = int(ex["gu_type"]), int(ex["d_type"]), int(ex["blob_bytes"])
        if gu_t != int(Q.Q8_0) or d_t != int(Q.Q8_0):
            raise SystemExit(f"{rt}: experts are types {gu_t}/{d_t}, this tool reads Q8_0 runtimes")
        e = np.fromfile(rt / "experts.bin", dtype=np.uint8).reshape(NE, eb)
        gu_bytes = 2 * FF * (N // 32 * 34)
        out.append((L + "mlp.experts.gate_up_proj", int(Q.Q8_0), e[:, :gu_bytes].reshape(NE, 2 * FF, -1).copy(), None))
        out.append((L + "mlp.experts.down_proj", int(Q.Q8_0), e[:, gu_bytes:].reshape(NE, N, -1).copy(), None))
    else:
        norm("mtp.pre_fc_norm_embedding.weight", T("nextn.enorm.weight"), N)
        norm("mtp.pre_fc_norm_hidden.weight", T("nextn.hnorm.weight"), HCD)
        eh = T("nextn.eh_proj.weight")       # [2N in, N out]: the embedding half's inputs first
        ehd = np.asarray(eh.data).reshape(N, -1)
        half = ehd.shape[1] // 2
        if eh.tensor_type not in (Q.Q8_0, Q.Q4_K, Q.Q5_K, Q.Q6_K) or ehd.shape[1] % 2:
            raise SystemExit(f"eh_proj type {eh.tensor_type.name} does not split at N")
        out.append(("mtp.fc_embedding.weight", int(eh.tensor_type), ehd[:, :half].copy(), None))
        out.append(("mtp.fc_hidden.weight", int(eh.tensor_type), ehd[:, half:].copy(), None))
        norm("mtp.hyper_connection_mixer.hc_norm.weight", T("nextn.hc_head_norm.weight"), HCD)
        as_bf16("mtp.hyper_connection_mixer.input_mix_weight_down.weight", f32(T("nextn.hc_head_down.weight"), (LR, HCD)))
        as_bf16("mtp.hyper_connection_mixer.input_mix_weight_up.weight", f32(T("nextn.hc_head_up.weight"), (HCD, LR)))
        for dst, src in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            norm(L + dst + ".hc_norm.weight", T(src + "_norm.weight"), HCD)
            di = f32(T(src + "_down_inject.weight"), (LR + HC, HCD))
            as_bf16(L + dst + ".input_mix_weight_down.weight", di[:LR])
            as_bf16(L + dst + ".block_inject_weight.weight", di[LR:])
            as_bf16(L + dst + ".input_mix_weight_up.weight", f32(T(src + "_up.weight"), (HCD, LR)))
        for dst, src in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
            t = T(src + ".weight")
            raw(L + "self_attn." + dst + ".weight", t, int(t.shape[1]))
        norm(L + "self_attn.q_norm.weight", T("attn_q_norm.weight"), int(T("attn_q_norm.weight").shape[0]))
        norm(L + "self_attn.k_norm.weight", T("attn_k_norm.weight"), int(T("attn_k_norm.weight").shape[0]))
        as_bf16(L + "mlp.gate.weight", f32(T("ffn_gate_inp.weight"), (NE, N)))
        as_bf16(L + "mlp.shared_expert_gate.weight", f32(T("ffn_gate_inp_shexp.weight"), (1, N)))
        for dst, src in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
            t = T(src + ".weight")
            raw(L + "mlp.shared_expert." + dst + ".weight", t, int(t.shape[1]))
        g, u, d = T("ffn_gate_exps.weight"), T("ffn_up_exps.weight"), T("ffn_down_exps.weight")
        if g.tensor_type != u.tensor_type:
            raise SystemExit("gate and up experts differ in type")
        gd = np.asarray(g.data).reshape(NE, FF, -1)
        ud = np.asarray(u.data).reshape(NE, FF, -1)
        out.append((L + "mlp.experts.gate_up_proj", int(g.tensor_type), np.concatenate([gd, ud], axis=1), None))
        out.append((L + "mlp.experts.down_proj", int(d.tensor_type), np.asarray(d.data).reshape(NE, N, -1).copy(), None))
    # the indexer (both sources): q_proj rows then k_proj rows, BF16; its two norms
    iq, ik = T("indexer.q_proj.weight"), T("indexer.k_proj.weight")
    as_bf16(L + "self_attn.indexer.index_qk_proj.weight",
            np.concatenate([f32(iq, (int(iq.shape[1]), N)), f32(ik, (int(ik.shape[1]), N))], axis=0))
    norm(L + "self_attn.indexer.q_layernorm.weight", T("indexer.q_norm.weight"), int(T("indexer.q_norm.weight").shape[0]))
    norm(L + "self_attn.indexer.k_layernorm.weight", T("indexer.k_norm.weight"), int(T("indexer.k_norm.weight").shape[0]))

    w = gguf.GGUFWriter(a.out, "qwen4exp-mtp")
    w.add_string("strata.mtp.source", f"{Path(a.rt).name + ' + ' if a.rt else ''}{Path(a.gguf).name} blk.{trunk}")
    for name, kind, x, _ in out:
        if kind == "f32":
            w.add_tensor(name, np.ascontiguousarray(x, dtype=np.float32))
        elif kind == "bf16":
            w.add_tensor(name, np.ascontiguousarray(x), raw_dtype=Q.BF16)
        else:
            w.add_tensor(name, np.ascontiguousarray(x, dtype=np.uint8), raw_shape=list(x.shape), raw_dtype=Q(kind))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: {len(out)} tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
