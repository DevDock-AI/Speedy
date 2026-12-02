#!/usr/bin/env python3
"""Regenerate the compact PLE block reference used by `ple_parity` (tests/fixtures/ple/ple_ref.bin).

The oracle is NOT the CUDA kernel under test and not this project's C++ code: every weight is read from the
model files with the small GGUF parser below, the n-gram rows are hashed here from the GGUF metadata (and the
hash is checked against the generated oracle vectors in src/kernels/ple_oracle_vectors.inc), and the block is
computed in numpy float64 from the documented ggml math, each stage cast to float32 the way ggml's graph
stores it:

    key        = rms_norm_grouped(W_key @ emb) * w_norm_key           (per stream of n_embd, eps 1e-6)
    query      = rms_norm_grouped(hidden) * w_norm_query
    value      = W_value @ emb
    gate[c]    = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))),  s = <key_c, query_c> / sqrt(n_embd)
    gated[i]   = value[i % n_embd] * gate[i / n_embd]
    normalized = rms_norm_grouped(gated) * w_norm_conv
    conv[c]    = silu(sum_k w_conv[k + K*c] * x[k*dil]),  x = [history(9 rows) | normalized], tap 0 oldest
    result     = hidden + gated + conv
    history    slides one NORMALIZED row per token

Inputs: the Flash-Next Q2_0 GGUF (both shards: shard 1 holds the layer-1 PLE weights and the hash constants,
shard 2 the IQ4_NL per-layer token table). The fixture holds NO weights and no table rows: token ids, a seeded
input, and computed activations; `ple_parity` gathers the embedding and reads every weight from the user's
model files at run time.

Usage:  python tools/ple_capture.py --gguf <...-00002-of-00002.gguf> [--out tests/fixtures/ple/ple_ref.bin]
Needs numpy only. Deterministic: same files -> byte-identical fixture.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import struct
import sys

import numpy as np

MAGIC = b"PLEREF02"
EPS = np.float32(1e-6)
IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
EOS = None  # qwen4exp.ple.eos_token_id, read from the GGUF
# Fixed token sequence: WARMUP tokens fill the conv history through the block itself (from a zero history),
# then the last NT tokens are recorded. Ordinary vocabulary ids; no tokenizer needed.
TOKENS = [785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 576, 4226, 374]
NT = 3
HIDDEN_SEED = 20261202
HIDDEN_STD = 0.5


# ---------------------------------------------------------------- minimal GGUF v3 reader (header only)
class Gguf:
    SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            self.f = f
            if f.read(4) != b"GGUF":
                raise SystemExit(f"{path}: not a GGUF file")
            (ver,) = self._u("<I")
            if ver != 3:
                raise SystemExit(f"{path}: GGUF v{ver}, expected 3")
            n_t, n_kv = self._u("<QQ")
            self.meta = {}
            for _ in range(n_kv):
                k = self._s()
                (vt,) = self._u("<I")
                self.meta[k] = self._val(vt)
            self.tensors = {}
            for _ in range(n_t):
                name = self._s()
                (nd,) = self._u("<I")
                shape = list(self._u("<" + "Q" * nd))
                typ, off = self._u("<IQ")
                self.tensors[name] = (shape, typ, off)
            align = int(self.meta.get("general.alignment", 32))
            pos = f.tell()
            self.data_start = (pos + align - 1) // align * align

    def _u(self, fmt):
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))

    def _s(self):
        (n,) = self._u("<Q")
        return self.f.read(n).decode("utf-8")

    def _val(self, vt):
        if vt == 8:
            return self._s()
        if vt == 9:
            et, n = self._u("<IQ")
            return [self._val(et) for _ in range(n)]
        return self._u(self.SCALAR[vt])[0]

    def raw(self, name: str, nbytes: int, skip: int = 0) -> bytes:
        shape, typ, off = self.tensors[name]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + off + skip)
            b = f.read(nbytes)
        if len(b) != nbytes:
            raise SystemExit(f"{self.path}: short read of {name}")
        return b


def meta_find(meta: dict, suffix: str):
    hits = [k for k in meta if k.endswith(suffix)]
    if len(hits) != 1:
        raise SystemExit(f"GGUF metadata: expected one key ending in {suffix!r}, found {hits}")
    return meta[hits[0]]


# ---------------------------------------------------------------- weight decoders (ggml block layouts)
def f16(b: bytes) -> np.ndarray:
    return np.frombuffer(b, "<f2").astype(np.float32)


def bf16(b: bytes) -> np.ndarray:
    return (np.frombuffer(b, "<u2").astype(np.uint32) << 16).view(np.float32)


def q2_0(b: bytes, n: int) -> np.ndarray:
    """Q2_0: 64 values per 18-byte block = f16 scale + 16 bytes of 2-bit codes, value = (code - 1) * d,
    value j of a block in byte j/4 at bit 2*(j%4)."""
    blk = np.frombuffer(b, np.uint8).reshape(-1, 18)
    d = blk[:, :2].copy().view("<f2").astype(np.float32)[:, 0]
    qs = blk[:, 2:]
    codes = np.stack([(qs >> (2 * s)) & 3 for s in range(4)], axis=2).reshape(-1, 64)
    out = (codes.astype(np.float32) - 1.0) * d[:, None]
    return out.reshape(-1)[:n]


def iq4nl_row(b: bytes) -> np.ndarray:
    """IQ4_NL: 32 values per 18-byte block, f16 scale, split halves (qs[j] holds j and j+16)."""
    blk = np.frombuffer(b, np.uint8).reshape(-1, 18)
    d = blk[:, :2].copy().view("<f2").astype(np.float32)[:, 0]
    qs = blk[:, 2:]
    v = np.concatenate([IQ4NL[qs & 15], IQ4NL[qs >> 4]], axis=1)
    return (v * d[:, None]).reshape(-1)


# ---------------------------------------------------------------- the n-gram hash
def ngram_rows(tokens, prev, mult, vocab, offset, ngram, heads_per):
    """prev: per token the (ngram-1) predecessors, OLDEST first; <0 = missing. EOS/missing cuts every older one."""
    n_prev = ngram - 1
    out = []
    m64 = (1 << 64) - 1
    for i, t0 in enumerate(tokens):
        ctx = [t0]
        cut = False
        for s in range(1, ngram):
            t = -1 if cut else prev[i * n_prev + (n_prev - s)]
            cut = cut or t < 0 or t == EOS
            ctx.append(EOS if cut else t)
        rows = []
        for n in range(2, ngram + 1):
            mixed = (ctx[0] * mult[0]) & m64
            for j in range(1, n):
                mixed ^= (ctx[j] * mult[j]) & m64
            for g in range(heads_per):
                h = (n - 2) * heads_per + g
                rows.append(mixed % vocab[h] + offset[h])
        out.append(rows)
    return out


def check_hash_against_oracle(inc: pathlib.Path, consts) -> int:
    text = inc.read_text()
    arrays = {m.group(1): [int(x) for x in m.group(2).replace("\n", " ").split(",") if x.strip()]
              for m in re.finditer(r"inline const (?:u?int32_t) (\w+)\[\d+\] = \{(.*?)\};", text, re.S)}
    n = 0
    for name in sorted(k for k in arrays if k.endswith("_tokens")):
        base = name[:-len("_tokens")]
        got = ngram_rows(arrays[name], arrays[base + "_prev"], *consts)
        want = arrays[base + "_rows"]
        if [r for rows in got for r in rows] != want:
            raise SystemExit(f"hash disagrees with {inc.name}:{base}")
        n += 1
    return n


# ---------------------------------------------------------------- the block, float64 math, f32 stage outputs
def gnorm(x: np.ndarray, w: np.ndarray, n_embd: int) -> np.ndarray:
    x64 = x.astype(np.float64).reshape(-1, n_embd)
    scale = 1.0 / np.sqrt((x64 * x64).mean(axis=1, keepdims=True) + float(EPS))
    return (x64 * scale).reshape(-1) * w.astype(np.float64)


def block(emb, hid, hist, W, n_embd, hc, kern, dil):
    f32 = np.float32
    key = (gnorm((W["key"].astype(np.float64) @ emb.astype(np.float64)).astype(f32), W["nk"], n_embd)).astype(f32)
    query = gnorm(hid, W["nq"], n_embd).astype(f32)
    value = (W["value"].astype(np.float64) @ emb.astype(np.float64)).astype(f32)
    s = (key.astype(np.float64).reshape(hc, n_embd) * query.astype(np.float64).reshape(hc, n_embd)).sum(1) / np.sqrt(n_embd)
    mag = np.sqrt(np.maximum(np.abs(s), 1e-6))
    gate = (1.0 / (1.0 + np.exp(-(np.sign(s) * mag)))).astype(f32)
    gated = (np.tile(value.astype(np.float64), hc) * np.repeat(gate.astype(np.float64), n_embd)).astype(f32)
    normalized = gnorm(gated, W["nc"], n_embd).astype(f32)
    H = hc * n_embd
    nh = (kern - 1) * dil
    window = np.concatenate([hist.astype(np.float64).reshape(H, nh), normalized.astype(np.float64)[:, None]], axis=1)
    taps = window[:, [kk * dil for kk in range(kern)]]                    # tap 0 = oldest row
    acc = (W["conv"].astype(np.float64).reshape(H, kern) * taps).sum(1)
    conv = (acc / (1.0 + np.exp(-acc))).astype(f32)
    result = (hid.astype(np.float64) + gated.astype(np.float64) + conv.astype(np.float64)).astype(f32)
    return dict(key=key, value=value, gate=gate, gated=gated, normalized=normalized, conv_out=conv, result=result)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", required=True, help="the -00002-of-00002 shard (PLE table); shard 1 is found beside it")
    ap.add_argument("--gguf-main", help="shard 1 (default: beside --gguf)")
    ap.add_argument("--out", default="tests/fixtures/ple/ple_ref.bin")
    ap.add_argument("--oracle-inc", default=str(pathlib.Path(__file__).resolve().parents[1] /
                                                  "src/kernels/ple_oracle_vectors.inc"))
    a = ap.parse_args()
    main_path = a.gguf_main or a.gguf.replace("-00002-of-00002", "-00001-of-00002")
    g1, g2 = Gguf(main_path), Gguf(a.gguf)

    n_embd = int(g1.meta[[k for k in g1.meta if k.endswith(".embedding_length") and k.count(".") == 1][0]])
    hc = int(meta_find(g1.meta, "hyper_connection.count"))
    ngram = int(meta_find(g1.meta, ".ple.ngram_size"))
    heads_per = int(meta_find(g1.meta, ".ple.heads_per_ngram"))
    kern = int(meta_find(g1.meta, ".ple.conv_kernel"))
    mult = [int(x) for x in meta_find(g1.meta, ".ple.layer_multipliers")]
    vocab = [int(x) for x in meta_find(g1.meta, ".ple.head_vocab_sizes")]
    offset = [int(x) for x in meta_find(g1.meta, ".ple.head_offsets")]
    global EOS
    EOS = int(meta_find(g1.meta, ".ple.eos_token_id"))
    consts = (mult, vocab, offset, ngram, heads_per)
    n_cases = check_hash_against_oracle(pathlib.Path(a.oracle_inc), consts)
    dil = ngram
    H = hc * n_embd

    def tensor(name, decode):
        shape, typ, _ = g1.tensors[name]
        n = int(np.prod(shape))
        nbytes = {0: 4 * n, 1: 2 * n, 30: 2 * n, 42: n // 64 * 18}[typ]
        return decode(g1.raw(name, nbytes), typ, n), shape, typ

    def dec(b, typ, n):
        return {0: lambda: np.frombuffer(b, "<f4").copy(), 1: lambda: f16(b), 30: lambda: bf16(b),
                42: lambda: q2_0(b, n)}[typ]()

    W = {}
    for k, nm in [("key", "ple_key"), ("value", "ple_value"), ("nk", "ple_norm_key"), ("nq", "ple_norm_query"),
                  ("nc", "ple_norm_conv"), ("conv", "ple_conv1d")]:
        v, shape, typ = tensor(f"blk.1.{nm}.weight", dec)
        print(f"  blk.1.{nm}.weight  shape {shape}  type {typ}", file=sys.stderr)
        W[k] = v
    W["key"] = W["key"].reshape(H, n_embd)
    W["value"] = W["value"].reshape(n_embd, n_embd)

    tshape, ttype, _ = g2.tensors["per_layer_token_embd.weight"]
    head_dim = tshape[0]
    row_bytes = head_dim // 32 * 18
    if ttype != 20:
        raise SystemExit(f"PLE table type {ttype}, expected IQ4_NL (20)")

    prev = []
    for i in range(len(TOKENS)):
        p = [TOKENS[i - s] if i - s >= 0 else -1 for s in range(ngram - 1, 0, -1)]   # oldest first
        prev += p
    rows = ngram_rows(TOKENS, prev, *consts)
    embs = []
    for r in rows:
        embs.append(np.concatenate([iq4nl_row(g2.raw("per_layer_token_embd.weight", row_bytes, skip=row * row_bytes))
                                    for row in r]).astype(np.float32))
    rng = np.random.default_rng(HIDDEN_SEED)
    hiddens = [(rng.standard_normal(H) * HIDDEN_STD).astype(np.float32) for _ in TOKENS]

    nh = (kern - 1) * dil
    hist = np.zeros(nh * H, np.float32)          # ggml ne=(hist, H): flat = row + nh*channel
    warm = len(TOKENS) - NT
    hist0 = None
    outs = []
    for t in range(len(TOKENS)):
        if t == warm:
            hist0 = hist.copy()
        o = block(embs[t], hiddens[t], hist, W, n_embd, hc, kern, dil)
        if t >= warm:
            outs.append(o)
        h2 = hist.reshape(H, nh)
        hist = np.concatenate([h2[:, 1:], o["normalized"][:, None]], axis=1).reshape(-1).astype(np.float32)

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [MAGIC, struct.pack("<5if", n_embd, hc, NT, kern, dil, float(EPS))]
    arr = lambda *xs: b"".join(np.ascontiguousarray(x, "<f4").tobytes() for x in xs)
    # no weights and no table rows: token ids + their predecessors (oldest first, -1 = none), the seeded hidden
    # input, the computed conv history, then the stage outputs
    parts.append(np.asarray(TOKENS[warm:], "<i4").tobytes())
    parts.append(np.asarray(prev[warm * (ngram - 1):], "<i4").tobytes())
    parts.append(arr(*hiddens[warm:]))
    parts.append(arr(hist0))
    for st in ("key", "value", "gate", "gated", "normalized", "conv_out", "result"):
        parts.append(arr(*[o[st] for o in outs]))
    data = b"".join(parts)
    out.write_bytes(data)
    print(f"hash: {n_cases} oracle cases agree; tokens {TOKENS} (last {NT} recorded)")
    print(f"wrote {out} ({len(data)} bytes) sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
