"""tools/test_mtp_qwen4_rt.py - mtp_qwen4_rt.py on a tiny synthetic Qwen4 MTP sidecar (CPU only).

Checks the eh_proj split (fc_embedding = columns 0..N-1, fc_hidden = N..2N-1), the down_inject split (last 4 rows =
inject), Q8_0 tensors copied byte for byte, and the native [gate | up | down] expert blob with its experts.txt.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402

Q = gguf.GGMLQuantizationType
N, HC, LR, NE, FF, NH, HD, NKV, V = 64, 4, 32, 4, 32, 2, 32, 1, 96


def q8(a: np.ndarray) -> np.ndarray:
    return gguf.quants.quantize(a.astype(np.float32), Q.Q8_0)


def build(path: Path, rng: np.random.Generator, f32: tuple = ()) -> dict:
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    t: dict = {}

    def add(name, arr, qt=None):
        t[name] = arr
        if qt == Q.Q8_0 and name not in f32:
            w.add_tensor(name, q8(arr), raw_dtype=Q.Q8_0)
        else:
            w.add_tensor(name, arr.astype(np.float32))

    r = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    add("blk.40.nextn.eh_proj.weight", r(N, 2 * N))
    add("blk.40.nextn.enorm.weight", r(N))
    add("blk.40.nextn.hnorm.weight", r(HC * N))
    add("blk.40.nextn.hc_head_down.weight", r(LR, HC * N))
    add("blk.40.nextn.hc_head_up.weight", r(HC * N, LR))
    add("blk.40.nextn.hc_head_norm.weight", r(HC * N))
    for k in ("attn", "ffn"):
        add(f"blk.40.hc_{k}_down_inject.weight", r(LR + 4, HC * N))
        add(f"blk.40.hc_{k}_up.weight", r(HC * N, LR))
        add(f"blk.40.hc_{k}_norm.weight", r(HC * N))
    add("blk.40.attn_q.weight", r(NH * 2 * HD, N), Q.Q8_0)
    add("blk.40.attn_k.weight", r(NKV * HD, N), Q.Q8_0)
    add("blk.40.attn_v.weight", r(NKV * HD, N), Q.Q8_0)
    add("blk.40.attn_output.weight", r(N, NH * HD), Q.Q8_0)
    add("blk.40.attn_q_norm.weight", r(HD))
    add("blk.40.attn_k_norm.weight", r(HD))
    add("blk.40.ffn_gate_shexp.weight", r(FF, N), Q.Q8_0)
    add("blk.40.ffn_up_shexp.weight", r(FF, N), Q.Q8_0)
    add("blk.40.ffn_down_shexp.weight", r(N, FF), Q.Q8_0)
    add("blk.40.ffn_gate_inp.weight", r(NE, N))
    add("blk.40.ffn_gate_inp_shexp.weight", r(N))
    add("token_embd.weight", r(V, N), Q.Q8_0)
    add("output.weight", r(V, N), Q.Q8_0)
    add("blk.40.ffn_gate_exps.weight", r(NE, FF, N), Q.Q8_0)
    add("blk.40.ffn_up_exps.weight", r(NE, FF, N), Q.Q8_0)
    add("blk.40.ffn_down_exps.weight", r(NE, N, FF), Q.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return t


def main() -> int:
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        t = build(d / "side.gguf", rng)
        subprocess.run([sys.executable, str(HERE / "mtp_qwen4_rt.py"), "--gguf", str(d / "side.gguf"), "--out",
                        str(d / "rt")], check=True)
        idx = {}
        for line in (d / "rt" / "dense.txt").read_text().split("\n"):
            if line:
                n, k, rows, cols, off, nb = line.split()
                idx[n] = (k, int(rows), int(cols), int(off), int(nb))
        blob = (d / "rt" / "dense.bin").read_bytes()

        def get(name):
            k, rows, cols, off, nb = idx[name]
            raw = np.frombuffer(blob[off:off + nb], dtype=np.uint8)
            qt = {"q8_0": Q.Q8_0, "bf16": Q.BF16, "f32": Q.F32}[k]
            return gguf.quants.dequantize(raw if qt != Q.F32 else raw.view("<f4"), qt).reshape(rows, cols)

        eh = t["blk.40.nextn.eh_proj.weight"]
        ok = True
        ok &= np.allclose(get("fc_embedding.weight"), gguf.quants.dequantize(q8(eh[:, :N]), Q.Q8_0))
        ok &= np.allclose(get("fc_hidden.weight"), gguf.quants.dequantize(q8(eh[:, N:]), Q.Q8_0))
        di = t["blk.40.hc_attn_down_inject.weight"]
        ok &= np.allclose(get("attn_hyper_connection.input_mix_weight_down.weight"), di[:LR], rtol=1e-2, atol=1e-2)
        ok &= np.allclose(get("attn_hyper_connection.block_inject_weight.weight"), di[LR:], rtol=1e-2, atol=1e-2)
        ok &= get("attn_hyper_connection.block_inject_weight.weight").shape == (4, HC * N)
        ok &= np.allclose(get("self_attn.q_proj.weight"), gguf.quants.dequantize(q8(t["blk.40.attn_q.weight"]), Q.Q8_0))
        ok &= np.array_equal(get("self_attn.k_norm.weight")[0], t["blk.40.attn_k_norm.weight"])
        meta = dict(line.split() for line in (d / "rt" / "experts.txt").read_text().split("\n") if line)
        gu_row, d_row = N // 32 * 34, FF // 32 * 34
        bb = 2 * FF * gu_row + N * d_row
        ok &= meta == {"format": "native", "gu_type": "8", "d_type": "8", "n_expert": str(NE), "n_embd": str(N),
                       "n_ff": str(FF), "blob_bytes": str(bb)}
        ex = (d / "rt" / "experts.bin").read_bytes()
        ok &= len(ex) == NE * bb
        e = 2
        down = np.frombuffer(ex[e * bb + 2 * FF * gu_row:(e + 1) * bb], dtype=np.uint8)
        ok &= np.allclose(gguf.quants.dequantize(down, Q.Q8_0).reshape(N, FF),
                          gguf.quants.dequantize(q8(t["blk.40.ffn_down_exps.weight"][e]), Q.Q8_0))
        up = np.frombuffer(ex[e * bb + FF * gu_row:e * bb + 2 * FF * gu_row], dtype=np.uint8)
        ok &= np.allclose(gguf.quants.dequantize(up, Q.Q8_0).reshape(FF, N),
                          gguf.quants.dequantize(q8(t["blk.40.ffn_up_exps.weight"][e]), Q.Q8_0))
        # an MTP block that is not Q8_0 (as inside a model file): requantized to Q8_0
        other = ("token_embd.weight", "blk.40.ffn_down_exps.weight", "blk.40.ffn_gate_exps.weight")
        t2 = build(d / "in-model.gguf", np.random.default_rng(8), other)
        subprocess.run([sys.executable, str(HERE / "mtp_qwen4_rt.py"), "--gguf", str(d / "in-model.gguf"), "--out",
                        str(d / "rt2")], check=True)
        idx2 = {}
        for line in (d / "rt2" / "dense.txt").read_text().split("\n"):
            if line:
                n, k, rows, cols, off, nb = line.split()
                idx2[n] = (k, int(rows), int(cols), int(off), int(nb))
        k, rows, cols, off, nb = idx2["token_embd.weight"]
        raw = np.frombuffer((d / "rt2" / "dense.bin").read_bytes()[off:off + nb], dtype=np.uint8)
        ok &= k == "q8_0" and np.allclose(gguf.quants.dequantize(raw, Q.Q8_0).reshape(rows, cols),
                                          t2["token_embd.weight"], atol=0.05)
        ex2 = (d / "rt2" / "experts.bin").read_bytes()
        ok &= len(ex2) == NE * bb
        for e in range(NE):
            g = np.frombuffer(ex2[e * bb:e * bb + FF * gu_row], dtype=np.uint8)
            dn = np.frombuffer(ex2[e * bb + 2 * FF * gu_row:(e + 1) * bb], dtype=np.uint8)
            ok &= np.allclose(gguf.quants.dequantize(g, Q.Q8_0).reshape(FF, N), t2["blk.40.ffn_gate_exps.weight"][e],
                              atol=0.05)
            ok &= np.allclose(gguf.quants.dequantize(dn, Q.Q8_0).reshape(N, FF), t2["blk.40.ffn_down_exps.weight"][e],
                              atol=0.05)
    print("test_mtp_qwen4_rt:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
