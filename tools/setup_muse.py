#!/usr/bin/env python3
"""Muse Glimmer 1.5 (30B, INT4; two NVIDIA cards, Linux): download, engine and configs.

    python3 tools/setup_muse.py                        # downloads about 18 GB from Hugging Face
    python3 tools/setup_muse.py --models-dir DIR        # keep the files in DIR (use an SSD)

It writes up to two configs into configs/mine/: strata-muse.json (up to 8 chats at once, 200,000 tokens each, 800,000 together) and
strata-muse-1m.json (one chat of up to 1,000,000 tokens). Files already in the folder are checked and kept."""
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

# False until a config's own checks are done: setup writes only the ready ones, and with none says so instead of installing.
READY = {"strata-muse.json": True, "strata-muse-1m.json": True}
REPO, REV = "meta-models/Muse-Glimmer-1.5-30B-INT4", "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
DRAFT_REPO, DRAFT_REV = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", "1966a87abdb368b106ae19d1382667ecf6d0b928"
# (name, bytes, SHA-256)
MODEL = [
    ("config.json", 5428, "b528fab55c1add21d3620bd6cb65b5e84d132db9930d1be86ad51563885f2711"),
    ("generation_config.json", 178, "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9"),
    ("model-00001-of-00004.safetensors", 5365367904, "86f1da0b23f94cb766313474d805bf10638b0e6fe5506bc3a3562404023b84c5"),
    ("model-00002-of-00004.safetensors", 5325425088, "2c2ada974242d0d6b67197770fcbe385422a58d6cd1aaa1277f98f2827b3d926"),
    ("model-00003-of-00004.safetensors", 3674087016, "f2e095e0014e501e72918e99f9c3dbd87198326778285f4b4df0ee9c051a0b03"),
    ("model-00004-of-00004.safetensors", 1655356584, "6508c18bc571cbda27c20d9108741641b9ac0cf4bc180efc1cf032512650acd5"),
    ("model.safetensors.index.json", 270425, "c1dc3841b27efd919ea124e048b4222a1091caa250a2caf1ade50bc515a804c0"),
    ("packed_quant_config.json", 4524, "063f279b034c50326929bfde66c07a1ca3303e14388c5ba735f97a87d63bf791"),
    ("processor_config.json", 1119, "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8"),
    ("qat_quantization_spec.json", 4856, "2b69af0930bc4a62cf8756f9c9e586fe32a20131d05e2e65ce07030e583fd87a"),
    ("tokenizer.json", 28129897, "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"),
    ("tokenizer_config.json", 79967, "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f"),
    ("chat_template.jinja", 17034, "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"),
    ("LICENSE", 11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    ("USAGE_POLICY.md", 5238, "d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af"),
]
DRAFTER = [
    ("config.json", 1356, "f513e471699003d152b5bebebe8c79eae13847deb014818500339fa0d6b6cf34"),
    ("model.safetensors", 1750416504, "65247c973f2469b9766c89d3792a57f58977aef0231b0509dab86810ba5d962e"),
    ("model.safetensors.index.json", 10047, "7878963f57d684a9d35d4f8685e4af302aa9bdbf9f814bc0b403348ee5af37a4"),
    ("packed_quant_config.json", 1503, "825d068c2cc2506fb5ad0335a963bf6013ee655392c0dea5016e8aa65359714d"),
    ("LICENSE", 11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    ("USAGE_POLICY.md", 5238, "d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af"),
]
NOTICE = f"""
  Muse Glimmer 1.5 is under the Apache License 2.0, and Meta asks you to follow its usage policy. Both files are downloaded with
  the model; read them here: https://huggingface.co/{REPO}
"""
MEASURED = (19.5, 9.5)                     # GiB: a 20 GB and a 10 GB card
# (GiB of the bigger card, of the smaller one, chats at once, tokens all chats share), by src/fastcore/muse/kv_plan.h; the first row that fits
ROOM = ((19.5, 7.4, 8, 800000), (15.5, 9.5, 8, 800000), (15.5, 7.4, 8, 400000), (11.5, 11.5, 4, 200000))
CONFIGS = {"strata-muse.json": ["--max-context", "200000", "--batch", "8", "--pool-tokens", "800000", "--draft-trees", "1"],
           "strata-muse-1m.json": ["--max-context", "1000000", "--batch", "1", "--pool-tokens", "1000000", "--draft-trees", "1"]}


def home() -> Path:
    return Q.home() if Q.CONTROL else ROOT


def cards(asked: str) -> tuple:
    """([nvidia-smi numbers of the two cards, the bigger one first], chats at once, tokens they share)."""
    table = {i: v for i, (_, v) in Q.gpu_table().items()}
    nums = [int(x) for x in asked.split(",") if x.strip()] or list(table)
    gone = [n for n in nums if n not in table]
    if gone:
        raise SystemExit(f"--gpus: nvidia-smi lists no GPU {gone[0]}")
    nums = sorted(nums, key=lambda n: -table[n])[:2]
    room = next((r for r in ROOM if len(nums) == 2 and table[nums[0]] >= r[0] and table[nums[1]] >= r[1]), None)
    if room is None:
        have = " + ".join(f"{table[n]:.0f} GB" for n in nums) or "none"
        raise SystemExit(f"Muse Glimmer 1.5 needs two NVIDIA cards, 16 GB + 8 GB or 12 GB + 12 GB or more (here: {have}); one card, of any size, "
                         "cannot run it in this version")
    if any(table[n] < need for n, need in zip(nums, MEASURED)):
        Q.say(f"  note: tested on 20 GB + 10 GB only; for these cards: up to {room[2]} chats at once that share {room[3]:,} tokens")
    return nums, room[2], room[3]


def knows_muse(engine: Path, libs: list) -> bool:
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([*libs, os.environ.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep))
    try:
        r = subprocess.run([str(engine), "--engines"], capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "muse" in r.stdout


def chat_ram(ram: float) -> int:
    """GB of RAM for chats that are not on the cards: 20, or a quarter of a smaller PC's RAM."""
    return 20 if not ram else max(2, min(20, int(ram / 4)))


def config(engine: Path, folder: Path, extra: list, name: str, gpus: list, libs: list) -> dict:
    return {"arch": "muse", "exe": str(engine),
            "args": ["--engine", "muse", "--model", str(folder / "INT4"), "--drafter", str(folder / "INT4-assistant"), *extra,
                     "--conversation-ram-gb", str(chat_ram(Q.ram_gib()))],
            "cwd": str(ROOT), "tokenizer": str(folder / "tokenizer"), "model_name": Path(name).stem.removeprefix("strata-"),
            "log": str(home() / "logs" / f"{Path(name).stem}.log"), "lib_dirs": libs, "port": 8080, "host": "127.0.0.1",
            "gpu": gpus, "gpus_asked": True,
            # with --conversation-disk: a chat of a million tokens is 7 GB, written when the server stops
            **({"env": {"SPEEDY_ENGINE_FILES_WAIT_S": "300"}} if "1m" in name else {})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--models-dir", help="where the model files go (default: models/muse here); files already there are used")
    ap.add_argument("--reuse-from", action="append", default=[], metavar="DIR", help="a folder with files already downloaded: linked when they match")
    ap.add_argument("--gpus", default="", help="nvidia-smi numbers of the two cards (default: the two largest)")
    ap.add_argument("--engine", help="a speedy you built yourself (cmake -S engines/one) instead of the release's")
    ap.add_argument("--dry-run", action="store_true", help="say what would be done, change nothing")
    a = ap.parse_args(argv)
    ready = [n for n in CONFIGS if READY[n]]
    if not ready:
        raise SystemExit("Muse Glimmer 1.5 is not ready in this version of Speedy yet")
    if sys.platform != "linux":
        raise SystemExit("Muse Glimmer 1.5 is for Linux only in this release")
    if not a.engine:
        Q.need_driver()
    if not a.engine and Q.cuda_arch() == "75":
        raise SystemExit("Muse Glimmer 1.5 needs RTX 30 cards or newer: the program for a PC with an RTX 20 card is built without it")
    gpus, chats, pool = cards(a.gpus)
    if any(Q.gpu_table()[n][1] < need for n, need in zip(gpus, MEASURED)):
        ready = [n for n in ready if "1m" not in n]    # a million tokens on the cards: 0.8 GB stay free on a 10 GB card
    engine = Path(a.engine).resolve() if a.engine else Q.part_exe("engine")
    folder = Path(a.models_dir).expanduser().absolute() if a.models_dir else home() / "models" / "muse"
    Q.say(NOTICE)
    files = [(REPO, REV, "INT4", *f) for f in MODEL] + [(DRAFT_REPO, DRAFT_REV, "INT4-assistant", *f) for f in DRAFTER]
    Q.SEARCH_DIRS[:] = [Path(d).expanduser() for d in a.reuse_from] + [Q.hf_cache_dir()]
    missing = sum(size for _, _, sub, n, size, d in files if not (folder / sub / n).exists()
                  and Q.find_existing(n, size, d, folder / sub / n, verify=False) is None)
    probe = next(d for d in (folder, *folder.parents) if d.exists())
    free = shutil.disk_usage(probe).free
    if missing and free < missing + 5e9:
        raise SystemExit(f"{folder}: {missing / 1e9:.0f} GB to download and 5 GB to spare, only {free / 1e9:.0f} GB free; "
                         "--models-dir puts the files on another disk")
    for repo, rev, sub, n, size, digest in files:
        Q.download(Q.hf_url(n, repo, rev), folder / sub / n, size, digest, a.dry_run)
    if not a.engine:
        if not Q.prebuilt(Q.cuda_arch(), a.dry_run, ("engine",)):
            raise SystemExit("no ready-made engine for this card: build it (cmake -S engines/one) and pass --engine")
        Q.pip_cuda_libs(a.dry_run)
    libs = Q.cuda_lib_dirs()
    if not a.dry_run:
        if not knows_muse(engine, libs):
            raise SystemExit(f"{engine} is an engine without Muse Glimmer 1.5: update Speedy, or build it (cmake -S engines/one) and pass --engine")
        from muse_tokenizer import convert
        convert(folder / "INT4", folder / "tokenizer")
    mine = home() / "configs" / "mine"
    for name in ready:
        extra = list(CONFIGS[name])
        if name == "strata-muse.json":
            extra[extra.index("--batch") + 1], extra[extra.index("--pool-tokens") + 1] = str(chats), str(pool)
        cfg = config(engine, folder, extra, name, gpus, libs)
        if a.dry_run:
            Q.say(f"  would write {mine / name}:\n{json.dumps(cfg, indent=2)}")
            continue
        mine.mkdir(parents=True, exist_ok=True)
        (home() / "logs").mkdir(parents=True, exist_ok=True)
        (mine / name).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        Q.say(f"  wrote {mine / name}")
    Q.say(f"\nStart it with:\n  {Q.start_line(mine / ready[0])}" + ("\n(one chat of up to 1M tokens: strata-muse-1m.json)" if len(ready) > 1 else ""))
    return 0


if __name__ == "__main__":
    if not {"-h", "--help", "--dry-run"} & set(sys.argv[1:]):
        Q.ensure_venv(sys.argv[1:], __file__)
    Q.main = main                                      # its _entry says network errors in plain words
    sys.exit(Q._entry())
