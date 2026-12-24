#!/usr/bin/env python3
"""GLM-5.3-Flash (experimental, Linux + NVIDIA): the engine, a pack and a config from a GGUF you downloaded.

    python3 tools/setup_glm53.py --gguf DIR/GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf [--mmproj DIR/mmproj-F16.gguf]

Steps: the ready-made engine of this release (or --engine PATH), the pack (engines/glm53/tools/iq_pack.py, about 1 GB beside
the GGUF; the GGUF stays where it is and is still needed) and configs/mine/strata-glm53-flash.json. Guide: docs/GLM53.md."""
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
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import setup_qwen4 as Q  # noqa: E402


def shards(first: Path) -> list[Path]:
    """Every file of the model, from its first shard; stops when one is missing."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    if int(m.group(1)) != 1:
        raise SystemExit(f"--gguf: give the first file (…-00001-of-{m.group(2)}.gguf)")
    files = [first.with_name(f"{first.name[:m.start()]}-{i:05d}-of-{m.group(2)}.gguf") for i in range(1, int(m.group(2)) + 1)]
    gone = [f.name for f in files if not f.exists()]
    if gone:
        raise SystemExit(f"missing beside it: {', '.join(gone)}")
    return files


def config(engine: Path, pack: Path, gguf: Path, mmproj: Path | None, reader: Path, context: int, gpus: list, libs: list) -> dict:
    cfg = {"exe": str(engine), "args": ["--glm-pack", str(pack), "--max-context", str(context)], "cwd": str(ROOT),
           "tokenizer": str(pack / "tokenizer"), "model_name": "glm53-flash", "arch": "glm5-next",
           "log": str(ROOT / "logs" / "speedy-glm53-flash.log"), "lib_dirs": libs, "port": 8080, "host": "127.0.0.1",
           "engine_ready_s": 3600, "gpu": gpus if len(gpus) > 1 else gpus[0], "gpus_asked": True}
    profile = ROOT / "engines" / "glm53" / "data" / "expert-profile-glm.bin"   # which experts are used most: they start in VRAM
    if profile.exists():
        cfg["args"] += ["--expert-profile", str(profile)]
    if len(gpus) > 1:
        cfg["args"] += ["--layer-split", "auto"]
    if mmproj:
        cfg["args"].append("--vision")
        cfg["vision"] = {"exe": str(reader), "mmproj": str(mmproj), "model": str(gguf), "threads": min(32, os.cpu_count() or 8),
                         "max_tokens": 1024}
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--gguf", required=True, help="the model's first GGUF file")
    ap.add_argument("--mmproj", help="the picture reader's GGUF (mmproj-F16.gguf); without it the model reads text only")
    ap.add_argument("--context", type=int, default=32768, help="tokens of context (default 32768; tested up to 204800)")
    ap.add_argument("--gpus", default="", help="nvidia-smi numbers, comma-separated (default: all)")
    ap.add_argument("--engine", help="a speedy you built yourself (cmake -S engines/one) instead of the release's")
    ap.add_argument("--reader", help="a speedy-vision you built yourself (tools/vision), with --engine and --mmproj")
    a = ap.parse_args(argv)
    if sys.platform != "linux":
        raise SystemExit("GLM-5.3-Flash runs on Linux only for now")
    gguf = Path(a.gguf).expanduser().absolute()             # not resolve(): the Hugging Face cache links to hash names
    mmproj = Path(a.mmproj).expanduser().absolute() if a.mmproj else None
    for f in (gguf, mmproj):
        if f and not f.exists():
            raise SystemExit(f"{f} is not there")
    files = shards(gguf)
    reader = Path(a.reader).resolve() if a.reader else ROOT / "build-vision-qwen4" / "bin" / "speedy-vision"
    if a.engine:
        engine = Path(a.engine).resolve()
        if not engine.exists():
            raise SystemExit(f"{engine} is not there")
        if mmproj and not reader.exists():
            raise SystemExit("--mmproj needs the picture reader: add --reader PATH/speedy-vision")
    else:
        Q.need_driver()
        if not Q.prebuilt(Q.cuda_arch(), False):
            raise SystemExit("no ready-made engine for this card: build it (cmake -S engines/one) and pass --engine")
        Q.pip_cuda_libs(False)
        engine = ROOT / "build-qwen4" / "speedy"
    size, ram = sum(f.stat().st_size for f in files) / 2**30, Q.ram_gib()
    if ram and ram < size:
        Q.say(f"  WARNING: the model is {size:.0f} GiB and this PC has {ram:.0f} GiB of RAM: it will probably not fit")
    known = [int(i) for i in sorted(Q.gpu_table())]
    gpus = [int(x) for x in a.gpus.split(",") if x.strip()] or known or [0]
    gone = [g for g in gpus if known and g not in known]
    if gone:
        raise SystemExit(f"--gpus: nvidia-smi lists no GPU {gone[0]}")
    pack = gguf.parent / "pack"
    if not (pack / ".done").exists():
        env = {**os.environ, "MAYA_GGUF_PY": str(Q.get_llama_cpp(False) / "gguf-py")}
        Q.run([sys.executable, ROOT / "engines" / "glm53" / "tools" / "iq_pack.py", "--gguf", gguf, "--out", pack,
               "--compat-bf16"], False, env)
        (pack / ".done").write_text("ok\n")
    out = ROOT / "configs" / "mine" / "strata-glm53-flash.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    out.write_text(json.dumps(config(engine, pack, gguf, mmproj, reader, a.context, gpus, Q.cuda_lib_dirs()), indent=2) + "\n",
                   encoding="utf-8")
    Q.say(f"\nready. Start it with:\n  ulimit -l unlimited\n  .venv/bin/python serve/server.py --engine speedy --config {Q.quote_path(out)} --port 8080")
    return 0


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv[1:]):
        Q.ensure_venv(sys.argv[1:], __file__)
    sys.exit(main())
