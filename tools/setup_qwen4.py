"""tools/setup_qwen4.py - install Qwen4-35B-A3B on Speedy (NVIDIA, Linux): files, engine, pack, drafter, config.

    ./setup.sh --family qwen4            (setup.py hands over to this script)
    python3 tools/setup_qwen4.py [--models-dir DIR] [--gpus UUID1,UUID2] [--no-vision] [--dry-run] [--yes]

The steps are the ones we used for the measured 20 GB + 10 GB setup (docs/QWEN4.md):

  1. download Unsloth's UD-Q4_K_XL GGUF (2 shards), the MTP sidecar and the picture encoder (mmproj-F16) from
     unsloth/Qwen4-35B-A3B-GGUF at a fixed commit; sizes and SHA-256 are checked
  2. llama.cpp at QWEN4_LLAMA_CPP_COMMIT (the first upstream commits that know Qwen4): its gguf-py for the tools
     below and its mtmd library for the picture reader
  3. the engine for the Qwen4 shape: the release's strata-qwen4 zip for this card family (RTX 20-50), else (or --build)
     `cmake -DSTRATA_SHAPE=qwen4_35b` into build-qwen4/
  4. the pack (tools/iq_pack.py --compat-bf16), the expert profile (tools/make_profile.py --no-base --n-layer 40
     --n-expert 256) and the MTP drafter runtime (tools/mtp_qwen4_rt.py)
  5. strata-vision against that llama.cpp (CPU encoder, as measured) into build-vision-qwen4/, unless --no-vision
  6. configs/mine/strata-qwen4-35b-a3b-512k-20g10-vision.json from the ready-made preset with your paths and cards

Only the 20 GB + 10 GB two-card preset was measured. Other cards: start from it and see docs/QWEN4.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
HF_REV = "85a51187d937d87d799be9a10fa30732ee31432c"
# path in the repository -> (size, sha256 or None)
FILES = {
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf":
        (24719106144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf":
        (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf": (2006805984, None),
    "mmproj-F16.gguf": (899283200, None),
}
VISION_FILE = "mmproj-F16.gguf"
# upstream llama.cpp after "model: qwen4" (#33626): the qwen4 pre-tokenizer the picture reader's vocabulary load needs
QWEN4_LLAMA_CPP_COMMIT = "73fea302f79394ea56cf0a2d057fdd13f663f571"
PRESET = ROOT / "configs" / "cards" / "rtx3080-20gb" / "2x" / "strata-qwen4-35b-a3b-512k-20g10-vision.json"
RELEASE_URL = "https://github.com/DevDock-AI/Speedy/releases/download/v{version}/strata-linux-x64-{fam}-qwen4.zip"
FAMILY_OF_ARCH = {"75": "rtx20", "86": "rtx30", "89": "rtx40", "120": "rtx50"}
ENGINE_FLAGS = ["-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_MMQ_KQUANTS=ON",
                "-DSTRATA_MMQ_TQ_OVERLAY=ON", "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_Q6K_EXPERTS=ON",
                "-DSTRATA_SHAPE=qwen4_35b"]


def say(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list, dry: bool, env: dict | None = None) -> None:
    say("  $ " + " ".join(str(c) for c in cmd))
    if not dry:
        subprocess.run([str(c) for c in cmd], check=True, env=env)


def hf_url(path: str) -> str:
    return f"https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/{path}"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path, size: int | None, digest: str | None, dry: bool) -> None:
    """Resumable download; a finished file is checked by size (and SHA-256 when known) and marked .done."""
    done = dst.with_name(dst.name + ".done")
    if done.exists() and dst.exists() and (size is None or dst.stat().st_size == size):
        say(f"  have {dst.name}")
        return
    say(f"  download {dst.name}" + (f" ({size / 1e9:.1f} GB)" if size else ""))
    if dry:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = dst.stat().st_size if dst.exists() else 0
    if size is None or have < size:
        req = urllib.request.Request(url, headers={"User-Agent": "speedy-setup", **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(req) as r, open(dst, "ab" if have and r.status == 206 else "wb") as f:
            shutil.copyfileobj(r, f, 1 << 24)
    if size is not None and dst.stat().st_size != size:
        raise SystemExit(f"{dst}: {dst.stat().st_size:,} bytes, {size:,} expected - delete it and run again")
    if digest and sha256(dst) != digest:
        raise SystemExit(f"{dst}: SHA-256 does not match - delete it and run again")
    done.write_text("ok\n")


def get_llama_cpp(dry: bool) -> Path:
    d = ROOT / "third_party" / f"llama.cpp-qwen4-{QWEN4_LLAMA_CPP_COMMIT[:7]}"
    if (d / "gguf-py").is_dir() or dry:
        return d
    z = d.with_suffix(".zip")
    download(f"https://github.com/ggml-org/llama.cpp/archive/{QWEN4_LLAMA_CPP_COMMIT}.zip", z, None, None, dry)
    tmp = d.with_name(d.name + "_unpack")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp, [m for m in f.namelist() if "/tools/ui/" not in m])
    shutil.move(str(next(tmp.iterdir())), str(d))
    shutil.rmtree(tmp, ignore_errors=True)
    return d


def prebuilt(arch: str, dry: bool) -> bool:
    """The release's strata-qwen4 + strata-vision-qwen4 into build-qwen4/ and build-vision-qwen4/bin/ (False: none fits)."""
    fam = FAMILY_OF_ARCH.get(arch)
    if fam is None:
        return False
    sys.path.insert(0, str(ROOT))
    from serve.version import SPEEDY_VERSION
    url = RELEASE_URL.format(version=SPEEDY_VERSION, fam=fam)
    say(f"  ready-made engine: {url}")
    if dry:
        return True
    z = ROOT / "build-qwen4" / "release.zip"
    try:
        download(url, z, None, None, dry)
    except OSError as e:
        say(f"  not available ({e}): compiling instead")
        return False
    with zipfile.ZipFile(z) as f:
        f.extract("strata-qwen4", z.parent)
        f.extract("strata-vision-qwen4", z.parent)
    (z.parent / "strata-qwen4").replace(z.parent / "strata")
    vbin = ROOT / "build-vision-qwen4" / "bin"
    vbin.mkdir(parents=True, exist_ok=True)
    (z.parent / "strata-vision-qwen4").replace(vbin / "strata-vision")
    for p in (z.parent / "strata", vbin / "strata-vision"):
        p.chmod(0o755)
    return True


def cuda_arch() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout.split()
        return min(out, key=float).replace(".", "") if out else "86"
    except (OSError, subprocess.SubprocessError):
        return "86"


def gpu_uuids() -> list:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = [line.split(",") for line in out.strip().splitlines() if "," in line]
    rows.sort(key=lambda r: -float(r[1]))            # the bigger card first: it takes the larger layer share
    return [r[0].strip() for r in rows]


def fill_preset(preset: dict, speedy_dir: Path, models_dir: Path, log_dir: Path, gpus: list,
                vision: bool, engine: Path | None = None) -> dict:
    """The ready-made preset with this PC's paths and cards (no placeholder left)."""
    text = json.dumps(preset)
    text = (text.replace("<SPEEDY_DIR>", str(speedy_dir)).replace("<MODELS_DIR>", str(models_dir))
                .replace("<LOG_DIR>", str(log_dir)))
    cfg = json.loads(text)
    if engine is not None:
        cfg["exe"] = str(engine)
    if len(gpus) >= 2:
        cfg["env"]["CUDA_VISIBLE_DEVICES"] = ",".join(gpus[:2])
    else:
        raise SystemExit("the Qwen4 preset is for two cards (20 GB + 10 GB measured); pass --gpus UUID1,UUID2")
    if not vision:
        cfg.pop("vision", None)
        cfg["args"] = [x for x in cfg["args"] if x != "--vision"]
    left = re.findall(r"<[A-Z0-9_]+>", json.dumps(cfg))
    if left:
        raise SystemExit(f"placeholders left in the config: {left}")
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=str(ROOT / "models"), help="where the files go (needs ~40 GB)")
    ap.add_argument("--gpus", help="two CUDA GPU UUIDs, the bigger card first (default: from nvidia-smi)")
    ap.add_argument("--engine", help="an engine already built for the Qwen4 shape")
    ap.add_argument("--build", action="store_true", help="compile the engine even when a ready-made one fits")
    ap.add_argument("--no-vision", action="store_true", help="no picture reader")
    ap.add_argument("--dry-run", action="store_true", help="print the steps only")
    ap.add_argument("--yes", action="store_true", help="no questions")
    a = ap.parse_args(argv)
    if os.name == "nt":
        raise SystemExit("the Qwen4 installer is Linux-only for now; on Windows use the preset by hand (docs/QWEN4.md)")
    dry, vision = a.dry_run, not a.no_vision
    mdir = Path(a.models_dir).resolve() / "qwen4-35b-a3b"
    py = sys.executable

    say("1. files")
    for path, (size, digest) in FILES.items():
        if path == VISION_FILE and not vision:
            continue
        dst = mdir / ("mmproj/" + path if path == VISION_FILE else path)
        download(hf_url(path), dst, size, digest, dry)

    say("2. llama.cpp (gguf-py, mtmd) at " + QWEN4_LLAMA_CPP_COMMIT[:12])
    llama = get_llama_cpp(dry)
    env = {**os.environ, "STRATA_GGUF_PY": str(llama / "gguf-py")}

    say("3. engine (Qwen4 shape)")
    engine = Path(a.engine) if a.engine else ROOT / "build-qwen4" / "strata"
    if not engine.exists() and (a.build or not prebuilt(cuda_arch(), dry)):
        run(["cmake", "-S", ROOT, "-B", ROOT / "build-qwen4", "-G", "Ninja", *ENGINE_FLAGS,
             f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch()}"], dry)
        run(["cmake", "--build", ROOT / "build-qwen4", "--target", "strata", "-j"], dry)

    say("4. pack, expert profile, MTP drafter")
    shard1 = mdir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    if not (mdir / "pack-ud-q4kxl" / "native_experts.txt").exists():
        run([py, ROOT / "tools" / "iq_pack.py", "--gguf", shard1, "--compat-bf16", "--out", mdir / "pack-ud-q4kxl"], dry, env)
    if not (mdir / "expert-profile-40x256.bin").exists():
        run([py, ROOT / "tools" / "make_profile.py", "--no-base", "--n-layer", "40", "--n-expert", "256",
             "--out", mdir / "expert-profile-40x256.bin"], dry, env)
    if not (mdir / "mtp-rt-q8" / "experts.txt").exists():
        run([py, ROOT / "tools" / "mtp_qwen4_rt.py", "--gguf", mdir / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf",
             "--out", mdir / "mtp-rt-q8"], dry, env)

    if vision:
        say("5. picture reader (strata-vision, CPU)")
        vexe = ROOT / "build-vision-qwen4" / "bin" / "strata-vision"
        if not vexe.exists():
            run(["cmake", "-S", ROOT / "tools" / "vision", "-B", ROOT / "build-vision-qwen4", "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_DIR={llama}", "-DSTRATA_PORTABLE=OFF"], dry)
            run(["cmake", "--build", ROOT / "build-vision-qwen4", "--target", "strata-vision", "-j"], dry)

    say("6. config")
    gpus = a.gpus.split(",") if a.gpus else gpu_uuids()
    cfg = fill_preset(json.loads(PRESET.read_text(encoding="utf-8")), ROOT, Path(a.models_dir).resolve(),
                      ROOT / "logs", gpus, vision, engine)
    out = ROOT / "configs" / "mine" / PRESET.name
    if not dry:
        out.parent.mkdir(parents=True, exist_ok=True)
        (ROOT / "logs").mkdir(exist_ok=True)
        out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    say(f"  wrote {out}\n\nStart it:\n  ulimit -l unlimited\n"
        f"  .venv/bin/python serve/server.py --engine strata --config {out} --port 8080")
    return 0


if __name__ == "__main__":
    sys.exit(main())
