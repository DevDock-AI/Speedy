"""tools/setup_qwen4.py - install Qwen4-35B-A3B on Speedy (NVIDIA; Linux and Windows): files, engine, pack, drafter, config.

    ./setup.sh --family qwen4            (setup.py hands over to this script)
    python3 tools/setup_qwen4.py [--quant Q4_K_XL|Q3_K_XL|Q2_K_XL|Q6_K|Q8_0|orca] [--context 1m|512k] [--models-dir DIR]
                                 [--gpus UUID1,UUID2] [--no-vision] [--dry-run] [--yes]

The steps are the ones we used for the measured 20 GB + 10 GB setup (docs/QWEN4.md):

  1. download Unsloth's UD-Q4_K_XL GGUF (or --quant UD-Q3_K_XL / UD-Q2_K_XL; 2 shards, shard 2 is the same
     per-layer embedding file for all three and sits next to shard 1), the MTP sidecar and the picture encoder (mmproj-F16) from
     unsloth/Qwen4-35B-A3B-GGUF at a fixed commit; sizes and SHA-256 are checked
  2. llama.cpp at QWEN4_LLAMA_CPP_COMMIT (the first upstream commits that know Qwen4): its gguf-py for the tools
     below and its mtmd library for the picture reader
  3. the engine for the Qwen4 shape: the release's strata-qwen4 zip for this card family (RTX 20-50), else (or --build)
     `cmake -DSTRATA_SHAPE=qwen4_35b` into build-qwen4/
  4. the pack (tools/iq_pack.py --compat-bf16), the expert profile (tools/make_profile.py --no-base --n-layer 40
     --n-expert 256) and the MTP drafter runtime (tools/mtp_qwen4_rt.py)
  5. strata-vision against that llama.cpp (CPU encoder, as measured) into build-vision-qwen4/, unless --no-vision
  6. configs/mine/<preset> from the ready-made preset with your paths and cards: two cards (the bigger one first)
     -> the 20 GB + 10 GB preset (1M context; --context 512k for the 512K one); one card of 20 GB or more -> the
     one-card preset (512K)

Linux and Windows (Windows: the release zip, or Visual Studio + the CUDA toolkit to compile).  Both presets were
measured (20 GB + 10 GB and one 20 GB card).  Other cards: see docs/QWEN4.md.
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
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
HF_REV = "85a51187d937d87d799be9a10fa30732ee31432c"
# path in the repository -> (size, sha256 or None)
# shard 1 of each quant (the experts and the rest of the model)
QUANTS = {
    "Q4_K_XL": (24719106144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
    "Q3_K_XL": (19360743520, "3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967"),
    "Q2_K_XL": (16161538144, "3f2281d1735242bfc7d44d28f151e54a3b3d963c2796b320a2621eca7ef0f75a"),
    "Q6_K": (29186981984, "51a62faf719e54096d462a20aa7cb8061213bc5a875c6ba59697461ad3cf52f4"),     # UD-Q6_K
    "Q8_0": (38232743776, "f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8"),
}
HIGH = ("Q6_K", "Q8_0")          # smoke-tested on two cards at 512K only (Q6_K needs -DSTRATA_Q6K_EXPERTS=ON, the default)
# shard 2 = the per-layer embeddings (PLE): the same file in every quant.  It must sit next to shard 1 under the same
# quant's name (llama.cpp and the picture reader look for it there; a shard 2 of another name gives
# "duplicate split shard number")
PLE_SHARD = (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
PLE_SHARD_Q8 = (21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")   # Q6_K and Q8_0: a Q8_0 table


def ple(quant: str) -> tuple:
    return PLE_SHARD_Q8 if quant in HIGH else PLE_SHARD


def tag(quant: str) -> str:
    """The quant's name in Unsloth's repository: UD-Q4_K_XL ... UD-Q6_K, but plain Q8_0."""
    return quant if quant == "Q8_0" else "UD-" + quant
FILES = {
    "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf":
        (2006805984, "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89"),
    "mmproj-F16.gguf": (899283200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"),
}
VISION_FILE = "mmproj-F16.gguf"
# --quant orca: OrcaRouter's abliterated Qwen4-35B-A3B (Apache-2.0), one file with its own MTP block (blk.40).  The
# repository is gated: accept its terms on Hugging Face, then set HF_TOKEN (or log in with `hf auth login`).
ORCA = "orca"
ORCA_REPO = "orcarouter/Qwen4-35B-A3B-abliterated-GGUF"
ORCA_REV = "b2a21ecd9c38ee6ce71a56015c21cadd74d0a40a"
ORCA_FILE = ("Qwen4-35B-A3B-abliterated-Mix-33G.gguf", 33102024960, "3f21677a16d5177a5901701cd7f86680972b84541fdc41d906e1d90dd3538811")
# upstream llama.cpp after "model: qwen4" (#33626): the qwen4 pre-tokenizer the picture reader's vocabulary load needs
QWEN4_LLAMA_CPP_COMMIT = "73fea302f79394ea56cf0a2d057fdd13f663f571"
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
CARDS = ROOT / "configs" / "cards" / "rtx3080-20gb"
PRESET = CARDS / "2x" / "strata-qwen4-35b-a3b-1m-20g10-vision.json"          # two cards, 20 GB + 10 GB, 1M (default, measured)
PRESET_512K = CARDS / "2x" / "strata-qwen4-35b-a3b-512k-20g10-vision.json"   # two cards, 512K (measured)
PRESET_1X = CARDS / "1x" / "strata-qwen4-35b-a3b-512k-vision.json"          # one card of 20 GB or more, 512K (measured)
PRESET_ORCA = CARDS / "2x" / "strata-qwen4-35b-a3b-orca-1m-20g10-vision.json"  # --quant orca: two cards, 1M (measured)
MIN_VRAM_GB = 19.5                               # one 20 GB card, or the measured pair
RELEASE_URL = ("https://github.com/DevDock-AI/Speedy/releases/download/v{version}/strata-"
               + ("windows" if WIN else "linux") + "-x64-{fam}-qwen4.zip")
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


def hf_url(path: str, repo: str = HF_REPO, rev: str = HF_REV) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{path}"


def hf_token() -> str | None:
    """HF_TOKEN, else the token `hf auth login` saved (only gated files need one)."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    try:
        return (home / "token").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def shard(quant: str, n: int) -> str:
    """Path in the repository (and under the models dir) of shard n of a quant."""
    return f"{tag(quant)}/Qwen4-35B-A3B-{tag(quant)}-0000{n}-of-00002.gguf"


def pack_name(quant: str) -> str:
    return "pack-" + tag(quant).lower().replace("_", "")        # Q4_K_XL -> pack-ud-q4kxl, Q8_0 -> pack-q80


def get_ple(mdir: Path, quant: str, dry: bool) -> None:
    """Shard 2 next to this quant's shard 1: a link to one already downloaded for another quant, else a download."""
    dst = mdir / shard(quant, 2)
    done = dst.with_name(dst.name + ".done")
    if not (done.exists() and dst.exists()):
        for q in QUANTS:
            src = mdir / shard(q, 2)
            if q == quant or not (src.exists() and src.with_name(src.name + ".done").exists()):
                continue
            if src.stat().st_size != ple(quant)[0]:
                continue
            say(f"  link {dst.name} -> {src}")
            if dry:
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                try:
                    os.symlink(src, dst)
                except OSError:
                    break
            done.write_text("ok\n")
            return
    download(hf_url(shard(quant, 2)), dst, *ple(quant), dry)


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
        headers = {"User-Agent": "speedy-setup", **({"Range": f"bytes={have}-"} if have else {})}
        tok = hf_token() if url.startswith("https://huggingface.co/") else None
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(url, headers=headers)
        try:
            r = urllib.request.urlopen(req)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and url.startswith("https://huggingface.co/"):
                raise SystemExit(f"{url}: HTTP {e.code}. A gated file: accept the terms on its Hugging Face page and set "
                                 "HF_TOKEN (or run `hf auth login`), then run again") from e
            raise
        with r, open(dst, "ab" if have and r.status == 206 else "wb") as f:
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
        f.extract("strata-qwen4" + EXE, z.parent)
        f.extract("strata-vision-qwen4" + EXE, z.parent)
    (z.parent / ("strata-qwen4" + EXE)).replace(z.parent / ("strata" + EXE))
    vbin = ROOT / "build-vision-qwen4" / "bin"
    vbin.mkdir(parents=True, exist_ok=True)
    (z.parent / ("strata-vision-qwen4" + EXE)).replace(vbin / ("strata-vision" + EXE))
    for p in (z.parent / ("strata" + EXE), vbin / ("strata-vision" + EXE)):
        p.chmod(0o755)
    return True


def cuda_arch() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout.split()
        return min(out, key=float).replace(".", "") if out else "86"
    except (OSError, subprocess.SubprocessError):
        return "86"


def gpu_list() -> list:
    """(uuid, VRAM GiB) of every NVIDIA card, the biggest first (it takes the larger layer share)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = [line.split(",") for line in out.strip().splitlines() if "," in line]
    rows = [(r[0].strip(), float(r[1]) / 1024) for r in rows]
    return sorted(rows, key=lambda r: -r[1])


def pick_preset(cards: list, context: str = "1m") -> tuple:
    """(preset, cards used) for [(uuid, GiB)]: two cards -> the measured 20 GB + 10 GB preset (1M, or 512K), else one
    card of 20 GB or more -> the one-card preset (512K).  None when nothing fits."""
    if len(cards) >= 2 and cards[0][1] + cards[1][1] >= 28:
        return (PRESET_512K if context == "512k" else PRESET), cards[:2]
    if cards and cards[0][1] >= MIN_VRAM_GB:
        return PRESET_1X, cards[:1]
    return None, []


def fill_preset(preset: dict, speedy_dir: Path, models_dir: Path, log_dir: Path, gpus: list,
                vision: bool, engine: Path | None = None, quant: str = "Q4_K_XL") -> dict:
    """The ready-made preset with this PC's paths, cards and quant (no placeholder left)."""
    text = json.dumps(preset)
    if quant in QUANTS and quant != "Q4_K_XL":
        text = text.replace("UD-Q4_K_XL", tag(quant)).replace(pack_name("Q4_K_XL"), pack_name(quant))
    esc = lambda p: json.dumps(str(p))[1:-1]   # a JSON string body: Windows paths keep their backslashes
    text = (text.replace("<SPEEDY_DIR>", esc(speedy_dir)).replace("<MODELS_DIR>", esc(models_dir))
                .replace("<LOG_DIR>", esc(log_dir)))
    cfg = json.loads(text)
    if engine is not None:
        cfg["exe"] = str(engine)
    want = 2 if "--layer-split" in cfg["args"] else 1
    if len(gpus) < want:
        raise SystemExit(f"this Qwen4 preset is for {want} cards; pass --gpus with {want} UUIDs")
    cfg["env"]["CUDA_VISIBLE_DEVICES"] = ",".join(gpus[:want])
    if not vision:
        cfg.pop("vision", None)
        cfg["args"] = [x for x in cfg["args"] if x != "--vision"]
    left = re.findall(r"<[A-Z0-9_]+>", json.dumps(cfg))
    if left:
        raise SystemExit(f"placeholders left in the config: {left}")
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", choices=[*QUANTS, ORCA], default="Q4_K_XL",
                    help="Unsloth UD quant: Q4_K_XL (default, best answers), Q3_K_XL or Q2_K_XL (smaller download, a bit "
                         "faster); Q6_K or Q8_0 (bigger, slower, two cards, 512K); orca: OrcaRouter's abliterated model (gated on Hugging Face, two cards, 1M)")
    ap.add_argument("--context", choices=["1m", "512k"], default="1m",
                    help="two cards: 1M (default) or 512K tokens; one card is always 512K")
    ap.add_argument("--models-dir", default=str(ROOT / "models"), help="where the files go (needs ~30-40 GB)")
    ap.add_argument("--gpus", help="one or two CUDA GPU UUIDs, the bigger card first (default: from nvidia-smi)")
    ap.add_argument("--vram-gb", type=float, help="with --gpus: the VRAM in GiB, for the preset choice")
    ap.add_argument("--engine", help="an engine already built for the Qwen4 shape")
    ap.add_argument("--build", action="store_true", help="compile the engine even when a ready-made one fits")
    ap.add_argument("--no-vision", action="store_true", help="no picture reader")
    ap.add_argument("--dry-run", action="store_true", help="print the steps only")
    ap.add_argument("--yes", action="store_true", help="no questions")
    a = ap.parse_args(argv)
    dry, vision = a.dry_run, not a.no_vision
    mdir = Path(a.models_dir).resolve() / "qwen4-35b-a3b"
    py = sys.executable

    q = a.quant
    orca = q == ORCA
    if orca and a.context == "512k":
        raise SystemExit("--quant orca comes as the two-card 1M preset only")
    label = "OrcaRouter abliterated Mix-33G" if orca else tag(q)
    say(f"1. files ({label})")
    if orca:
        model = mdir / "orca" / ORCA_FILE[0]
        download(hf_url(ORCA_FILE[0], ORCA_REPO, ORCA_REV), model, *ORCA_FILE[1:], dry)
    else:
        model = mdir / shard(q, 1)
        download(hf_url(shard(q, 1)), model, *QUANTS[q], dry)
        get_ple(mdir, q, dry)
    for path, (size, digest) in FILES.items():
        if (path == VISION_FILE and not vision) or (orca and path != VISION_FILE):   # orca: its own MTP block
            continue
        dst = mdir / ("mmproj/" + path if path == VISION_FILE else path)
        download(hf_url(path), dst, size, digest, dry)

    say("2. llama.cpp (gguf-py, mtmd) at " + QWEN4_LLAMA_CPP_COMMIT[:12])
    llama = get_llama_cpp(dry)
    env = {**os.environ, "STRATA_GGUF_PY": str(llama / "gguf-py")}

    say("3. engine (Qwen4 shape)")
    engine = Path(a.engine) if a.engine else ROOT / "build-qwen4" / ("strata" + EXE)
    if not engine.exists() and (a.build or not prebuilt(cuda_arch(), dry)):
        run(["cmake", "-S", ROOT, "-B", ROOT / "build-qwen4", "-G", "Ninja", *ENGINE_FLAGS,
             f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch()}"], dry)
        run(["cmake", "--build", ROOT / "build-qwen4", "--target", "strata", "-j"], dry)

    say("4. pack, expert profile, MTP drafter")
    pack = mdir / ("pack-orca" if orca else pack_name(q))
    if not (pack / "native_experts.txt").exists():
        run([py, ROOT / "tools" / "iq_pack.py", "--gguf", model, "--compat-bf16", "--out", pack], dry, env)
    if not (mdir / "expert-profile-40x256.bin").exists():
        run([py, ROOT / "tools" / "make_profile.py", "--no-base", "--n-layer", "40", "--n-expert", "256",
             "--out", mdir / "expert-profile-40x256.bin"], dry, env)
    mtp_src, mtp = (model, "mtp-rt-orca-q8") if orca else (mdir / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf", "mtp-rt-q8")
    if not (mdir / mtp / "experts.txt").exists():
        run([py, ROOT / "tools" / "mtp_qwen4_rt.py", "--gguf", mtp_src, "--out", mdir / mtp], dry, env)

    if vision:
        say("5. picture reader (strata-vision, CPU)")
        vexe = ROOT / "build-vision-qwen4" / "bin" / ("strata-vision" + EXE)
        if not vexe.exists():
            run(["cmake", "-S", ROOT / "tools" / "vision", "-B", ROOT / "build-vision-qwen4", "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_DIR={llama}", "-DSTRATA_PORTABLE=OFF"], dry)
            run(["cmake", "--build", ROOT / "build-vision-qwen4", "--target", "strata-vision", "-j"], dry)

    say("6. config")
    if a.gpus:
        uuids = a.gpus.split(",")
        cards = [(u, a.vram_gb or (30.0 if len(uuids) >= 2 else 20.0)) for u in uuids]
    else:
        cards = gpu_list()
    preset, used = pick_preset(cards, a.context)
    if preset is None:
        raise SystemExit("Qwen4-35B-A3B needs one NVIDIA card of 20 GB or more, or two cards with about 30 GB together")
    if orca:
        if preset is PRESET_1X:
            raise SystemExit("--quant orca needs two cards (20 GB + 10 GB measured); no one-card preset yet")
        preset = PRESET_ORCA
    elif q in HIGH:
        if preset is PRESET_1X:
            raise SystemExit(f"--quant {q} needs two cards (20 GB + 10 GB measured); no one-card preset yet")
        preset = PRESET_512K                     # smoke-tested at 512K only
    say(f"  preset: {preset.relative_to(ROOT)}  ({label})")
    cfg = fill_preset(json.loads(preset.read_text(encoding="utf-8")), ROOT, Path(a.models_dir).resolve(),
                      ROOT / "logs", [u for u, _ in used], vision, engine, q)
    name = preset.name if q in ("Q4_K_XL", ORCA) else preset.name.replace("qwen4-35b-a3b-", f"qwen4-35b-a3b-{q.lower()}-")
    out = ROOT / "configs" / "mine" / name
    if not dry:
        out.parent.mkdir(parents=True, exist_ok=True)
        (ROOT / "logs").mkdir(exist_ok=True)
        out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    py_run = r".venv\Scripts\python" if WIN else "ulimit -l unlimited\n  .venv/bin/python"
    say(f"  wrote {out}\n\nStart it:\n  {py_run} serve/server.py --engine strata --config {out} --port 8080")
    return 0


if __name__ == "__main__":
    sys.exit(main())
