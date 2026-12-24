"""Qwen4-35B-A3B on a Mac (Metal): the setup steps `./setup.sh --family qwen4` runs (metal/setup_mac.py hands over here).

The engine is Speedy's Metal engine built for the Qwen4-35B-A3B shape (-DSPEEDY_SHAPE=qwen4_35b, build-metal-qwen4/speedy;
build-metal/speedy stays Flash-Next).  Steps (each skipped when done):
  1. Unsloth's shard 1 + shard 2 (the per-layer embedding table) at tools/setup_qwen4.py's pinned revision, SHA-256 checked
  2. the trunk view of shard 1 (metal/tools/qwen4_split_gguf.py: the merged tensors apart, the MTP block out), its pack
     (tools/iq_pack.py --compat-bf16) and the expert profile
  3. the MTP draft layer: Speedy's tuned drafter (DevDock-AI, as on CUDA) with the indexer from the in-file block, written as
     the GGUF the Metal draft layer reads (metal/tools/qwen4_mtp_metal.py); the in-file block alone when the tuned one cannot
     be had
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import setup_qwen4 as Q  # noqa: E402

QUANTS = ("Q2_K_XL", "Q3_K_XL")


def say(s=""):
    print(s, flush=True)


def run(cmd, env=None):
    say("  $ " + " ".join(str(c) for c in cmd))
    rc = subprocess.call([str(c) for c in cmd], env=env)
    if rc != 0:
        raise SystemExit(f"failed ({rc}): {cmd[1] if len(cmd) > 1 else cmd[0]}")


def missing_gb(quant: str, mdir: Path, gguf_dir: Path | None = None) -> float:
    """Disk space (GB) the files that are not there yet will take: the downloads, the trunk copy, the pack, the drafters.
    What an interrupted setup already wrote is on the disk, so it is not counted again."""
    shard_gb, ple_gb = Q.QUANTS[quant][0] / 1e9, Q.ple(quant)[0] / 1e9
    s1 = (gguf_dir / Path(Q.shard(quant, 1)).name) if gguf_dir else mdir / Q.shard(quant, 1)
    trunk = trunk_of(s1)
    def left(f: Path, gb: float) -> float:
        return 0.0 if made(f) or gb - held_gb(f) < 0.05 else gb - held_gb(f)
    need = left(trunk, shard_gb)
    if not gguf_dir:
        need += 0.0 if made(trunk) else left(s1, shard_gb)
        need += min(left(mdir / Q.shard(q, 2), ple_gb) for q in Q.QUANTS)
    return need + (4.0 if need else 0.0)   # the pack and the two draft layers


def held_gb(f: Path) -> float:
    """What a half-written file takes on the disk now (its blocks: a sparse file counts for what was written)."""
    try:
        return f.stat().st_blocks * 512 / 1e9
    except OSError:
        return 0.0


def trunk_of(s1: Path) -> Path:
    return s1.with_name(s1.name.replace("-00001-of-00002.gguf", "-trunk40.gguf"))


def made(f: Path) -> bool:
    """The file was written whole (its .done marker) and is still there."""
    return f.exists() and f.with_name(f.name + ".done").exists()


def prepare(quant: str, mdir: Path, gguf_dir: Path | None = None) -> dict:
    """Model files, trunk view, pack, profile and draft layer; returns their paths."""
    py = sys.executable
    llama = Q.get_llama_cpp(False)
    env = {**os.environ, "SPEEDY_GGUF_PY": str(llama / "gguf-py")}
    s1, s2 = mdir / Q.shard(quant, 1), mdir / Q.shard(quant, 2)
    if gguf_dir:
        s1, s2 = gguf_dir / Path(Q.shard(quant, 1)).name, gguf_dir / Path(Q.shard(quant, 2)).name
    trunk = trunk_of(s1)
    # the draft layers, one per quant (the indexer is the quant's): <dir> the stock in-file block, <dir>-tuned Speedy's
    # drafter; each folder holds mtp-q2_0.gguf and draft_vocab.bin (the --mtp folder, as on CUDA: the server's
    # "mtp_drafter": "stock" swaps -tuned for the stock folder)
    stock = mdir / ("mtp-metal-" + Q.tag(quant).lower().replace("_", ""))
    tuned = stock.with_name(stock.name + serve_mtp_suffix())
    # shard 1 is read only by the split and the draft-layer converter: once they are done it may be deleted
    need_s1 = not (made(trunk) and (stock / "mtp-q2_0.gguf").exists()
                   and ((tuned / "mtp-q2_0.gguf").exists() or os.environ.get("SPEEDY_MTP_DRAFTER", "").lower() == "stock"))
    if gguf_dir:
        for f in ([s1] if need_s1 else []) + [s2]:
            if not f.exists():
                raise SystemExit(f"--gguf-dir: {f} is not there")
    else:
        if need_s1:
            size, digest = Q.QUANTS[quant]
            Q.download(Q.hf_url(Q.shard(quant, 1)), s1, size, digest, False)
        Q.get_ple(mdir, quant, False)
    if not made(trunk):
        trunk.with_name(trunk.name + ".done").unlink(missing_ok=True)
        run([py, ROOT / "metal" / "tools" / "qwen4_split_gguf.py", "--gguf", s1, "--out", trunk], env)
        trunk.with_name(trunk.name + ".done").write_text("ok")
    pack = mdir / ("pack-metal-" + Q.tag(quant).lower().replace("_", ""))
    if not (pack / "native_experts.txt").exists():
        run([py, ROOT / "tools" / "iq_pack.py", "--gguf", trunk, "--compat-bf16", "--out", pack], env)
    prof = mdir / "expert-profile-40x256.bin"
    if not prof.exists():
        run([py, ROOT / "tools" / "make_profile.py", "--no-base", "--n-layer", "40", "--n-expert", "256", "--out", prof], env)
    vocab = mdir / Q.MTP_FT_DIR / Q.MTP_FT_VOCAB   # Speedy's latin subset: better than the default for both drafters
    conv = [py, ROOT / "metal" / "tools" / "qwen4_mtp_metal.py", "--gguf", s1]
    have_ft = Q.get_mtp_ft(mdir, False)
    for d, extra in ((stock, []), (tuned, ["--rt", mdir / Q.MTP_FT_DIR]) if have_ft else (None, None)):
        if d is None or (d / "mtp-q2_0.gguf").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        if vocab.exists():
            shutil.copyfile(vocab, d / "draft_vocab.bin")
        # its final name only once it is whole: an interrupted run must not leave a file the next one would keep
        part = d / "mtp-q2_0.gguf.part"
        run(conv + ["--out", part] + extra, env)
        os.replace(part, d / "mtp-q2_0.gguf")
    mtp = tuned if (tuned / "mtp-q2_0.gguf").exists() else stock
    return {"shard1": s1, "ple": s2, "trunk": trunk, "pack": pack, "profile": prof, "mtp_rt": mtp}


# SPEEDY_METAL_ARENA_GB under 48 GB of RAM: the engine's own plan counts mapped pages as held and left Q3 at 200K
# context with a 12 GB arena (hit 0.79, 18 tok/s). Measured on the M2 Pro 32 GB, ctx 204800, no swapouts:
# Q2 14 GB -> hit 1.00, 33.7 tok/s; Q3 16 GB -> hit 0.99, 37 tok/s (15 GB: 35.8; 17 GB: swapouts).
ARENA_GB = {"Q2_K_XL": 14, "Q3_K_XL": 16}
# draft depth (M2 Pro, full power, interleaved): 2 against 3 is 42.2 / 43.1 and 43.4 / 43.5 tok/s on two code prompts and
# 40.7 / 37.4 and 41.9 / 41.0 on two prose prompts for Q3; on Q2, 2 is faster on both prompts tried
SPEC = 2


def engine_env(quant: str, ram_gb: float) -> dict:
    return {"SPEEDY_METAL_ARENA_GB": str(ARENA_GB[quant])} if 30 <= ram_gb < 48 else {}


def serve_mtp_suffix() -> str:
    return "-tuned"   # serve/server.py MTP_TUNED_SUFFIX


def engine_args(f: dict, ctx: int, spec: int = SPEC) -> list[str]:
    """The Qwen4 Metal defaults (measured on the M2 Pro, metal/NOTES-qwen4.md): MTP with --spec 2, the resident arena."""
    return ["--pack", str(f["pack"]), "--native", str(f["trunk"]), "--native-dense-gguf", str(f["trunk"]),
            "--ple-gguf", str(f["ple"]), "--expert-profile", str(f["profile"]), "--expert-cache", "64",
            "--prefill", "auto", "--spec", str(spec), "--mtp", str(f["mtp_rt"]), "--max-context", str(ctx), "--mmap-experts"]
