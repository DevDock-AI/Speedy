#!/usr/bin/env python3
"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B, experimental): download, engine and config.

    python3 tools/setup_mistral5.py                       # downloads about 60 GB from Hugging Face
    python3 tools/setup_mistral5.py --models-dir DIR       # keep the files in DIR (use an SSD)
    python3 tools/setup_mistral5.py --context 32768 --gpus 0

Steps: Mistral's licence (you accept it, this script does not do it for you), the files of
unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF, the ready-made engine of this release (or --engine PATH), the tokenizer folder and
configs/mine/strata-mistral5-nano.json.  Files already in the folder are checked and kept.  Guide: docs/MISTRAL5.md."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.append(str(_Path(__file__).resolve().parents[1]))
try:                                               # first: settings under the earlier name are read as SPEEDY_ ones
    from speedy_control import oldnames as speedy_oldnames  # noqa: E402,F401
except ImportError:                                # (this file alone, copied out of the checkout)
    speedy_oldnames = None

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import setup_qwen4 as Q  # noqa: E402

REPO, REV = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "230bd63684ec5070de38c6feecec8ce2767de429"
QUANT = "UD-Q4_K_XL"
NAME = "NemoChonk-Nano-95B-A7B-Preview"
MODEL = [(f"{QUANT}/{NAME}-{QUANT}-00001-of-00002.gguf", 49524185280, "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d"),
         (f"{QUANT}/{NAME}-{QUANT}-00002-of-00002.gguf", 3858659584, "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4")]
DRAFTER = (f"mtp-{NAME}-Q8_0.gguf", 3530492736, "634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce")
PICTURES = ("mmproj-BF16.gguf", 3375479264, "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b")
CONFIG = "strata-mistral5-nano.json"
LICENCE_URL = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md"   # (the files' page has no licence text)
LICENCE = f"""
  Mistral 5 Nano has Mistral's own licence, the "Mistral 5 Ecosystem Open-Weight License". It is not an open-source licence.
  In short: you may use the model for free, also at work, unless you sell or provide access to it as a service to others, or belong
  to a group with more than 1 billion USD of yearly revenue. This summary is no legal advice; the text itself decides:
  {LICENCE_URL}
"""


def home() -> Path:
    """Where models, configs and logs go: this folder, or the user's folder in the packaged Terminal."""
    return Q.home() if Q.CONTROL else ROOT


def accepted(flag: bool, dry: bool) -> None:
    """The person accepts the licence, not this script: --yes of ./setup.sh does not count as an answer."""
    Q.say(LICENCE)
    if flag or dry:
        return
    if not sys.stdin.isatty():
        raise SystemExit("read the licence, then run this again with --accept-license")
    if input("  Do you accept Mistral's licence? Type yes: ").strip().lower() != "yes":
        raise SystemExit("nothing was downloaded")


def cards(asked: str) -> list[tuple[int, float]]:
    """[(nvidia-smi number, VRAM GiB)]: the main card first, then the one that keeps experts for it."""
    table = {i: v for i, (_, v) in Q.gpu_table().items()}
    if asked.strip():
        nums = [int(x) for x in asked.split(",") if x.strip()]
        gone = [n for n in nums if table and n not in table]
        if gone:
            raise SystemExit(f"--gpus: nvidia-smi lists no GPU {gone[0]}")
        picked = [(n, table.get(n, 0.0)) for n in nums]
    else:
        picked = sorted(table.items(), key=lambda c: -c[1])
    if not picked:
        raise SystemExit("no NVIDIA card found (nvidia-smi): this engine needs one")
    if len(picked) > 2:
        Q.say(f"  note: this engine uses two cards at most: GPU {picked[0][0]} and GPU {picked[1][0]}")
    return picked[:2]


def knows_mistral(engine: Path, libs: list) -> bool:
    """False only when the engine starts and lists its models without this one (an older release's engine)."""
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([*libs, os.environ.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep))
    try:
        r = subprocess.run([str(engine), "--engines"], capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError):
        return True
    return r.returncode != 0 or "mistral5" in r.stdout


def config(engine: Path, folder: Path, context: int, gpus: list, libs: list, drafter: bool, pictures: bool) -> dict:
    args = ["--native", str(folder / MODEL[0][0]), "--max-context", str(context)]
    if drafter:
        args += ["--mtp-gguf", str(folder / DRAFTER[0]), "--mtp-depth", "2"]
    if pictures:
        args += ["--mmproj", str(folder / PICTURES[0])]
    args += ["--elastic", "1", "--promote", "3", "--vram-reserve-gb", "0.5"]
    if len(gpus) > 1:
        args += ["--gpu-ids", "0", "--peer-device", "1", "--peer-direct", "1"]
        args += ["--batch", "1"]                       # one chat at a time: as fast in all as several seats, and each reply three times as fast (docs/MISTRAL5.md)
    return {"arch": "nemochonk", "exe": str(engine), "args": args, "cwd": str(ROOT), "tokenizer": str(folder / "tokenizer"),
            "model_name": "mistral-5-nano", "log": str(home() / "logs" / "speedy-mistral5-nano.log"), "lib_dirs": libs, "port": 8080,
            "host": "127.0.0.1", "engine_ready_s": 1800, "gpu": gpus if len(gpus) > 1 else gpus[0], "gpus_asked": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--models-dir", help="where the model files go (default: models/mistral5 here); files already there are used")
    ap.add_argument("--reuse-from", action="append", default=[], metavar="DIR", help="a folder with files already downloaded: linked when they match")
    ap.add_argument("--context", type=int, help="tokens of context (default 131072 with 16 GB of VRAM or more on the main card, else 32768)")
    ap.add_argument("--gpus", default="", help="nvidia-smi numbers, the main card first (default: the two largest)")
    ap.add_argument("--no-drafter", action="store_true", help="without the draft model (3.5 GB less, about a quarter slower)")
    ap.add_argument("--no-pictures", action="store_true", help="text only (3.4 GB less)")
    ap.add_argument("--engine", help="a speedy you built yourself (cmake -S engines/one) instead of the release's")
    ap.add_argument("--accept-license", action="store_true", help="you have read and accept Mistral's licence")
    ap.add_argument("--dry-run", action="store_true", help="say what would be done, change nothing")
    a = ap.parse_args(argv)
    if sys.platform != "linux" and not a.engine:
        raise SystemExit("Mistral 5 Nano runs on Linux only for now")
    if not a.engine:
        Q.need_driver()
    gpus = cards(a.gpus)
    engine = Path(a.engine).resolve() if a.engine else Q.part_exe("engine")
    if a.engine and not engine.exists():
        raise SystemExit(f"{engine} is not there")
    folder = Path(a.models_dir).expanduser().absolute() if a.models_dir else home() / "models" / "mistral5"
    files = MODEL + ([] if a.no_drafter else [DRAFTER]) + ([] if a.no_pictures else [PICTURES])
    accepted(a.accept_license, a.dry_run)
    room, ram = sum(v for _, v in gpus), Q.ram_gib()
    size = sum(s for _, s, _ in MODEL) / 2**30
    if ram and ram + room < size + 14:
        Q.say(f"  WARNING: the model is {size:.0f} GiB; {ram:.0f} GiB of RAM and {room:.0f} GiB of VRAM will probably not hold it")
    Q.SEARCH_DIRS[:] = [Path(d).expanduser() for d in a.reuse_from] + [Q.hf_cache_dir()]
    missing = sum(s for n, s, d in files if not (folder / n).exists() and Q.find_existing(Path(n).name, s, d, folder / n, verify=False) is None)
    probe = folder
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if missing and free < missing + 5e9:
        raise SystemExit(f"{folder}: {missing / 1e9:.0f} GB to download and 5 GB to spare, only {free / 1e9:.0f} GB free; "
                         "--models-dir puts the files on another disk")
    for name, size_, digest in files:
        Q.download(Q.hf_url(name, REPO, REV), folder / name, size_, digest, a.dry_run)
    if not a.engine:
        if not Q.prebuilt(Q.cuda_arch(), a.dry_run, ("engine",)):
            raise SystemExit("no ready-made engine for this card: build it (cmake -S engines/one) and pass --engine")
        Q.pip_cuda_libs(a.dry_run)
    context = a.context or (131072 if gpus[0][1] >= 15.5 else 32768)
    cfg = config(engine, folder, context, [n for n, _ in gpus], Q.cuda_lib_dirs(), not a.no_drafter, not a.no_pictures)
    out = home() / "configs" / "mine" / CONFIG
    if a.dry_run:
        Q.say(f"  would write {out}:\n{json.dumps(cfg, indent=2)}")
        return 0
    if not knows_mistral(engine, Q.cuda_lib_dirs()):
        raise SystemExit(f"{engine} is an engine without Mistral 5 Nano: update Speedy, or build it (cmake -S engines/one) and pass --engine")
    from speedy_tokenizer import extract
    extract(str(folder / MODEL[0][0]), str(folder))
    out.parent.mkdir(parents=True, exist_ok=True)
    (home() / "logs").mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    Q.say(f"\nready. Start it with:\n  {Q.start_line(out)}")
    return 0


if __name__ == "__main__":
    if not {"-h", "--help", "--dry-run"} & set(sys.argv[1:]):
        Q.ensure_venv(sys.argv[1:], __file__)
    Q.main = main                                      # its _entry says network errors in plain words
    sys.exit(Q._entry())
