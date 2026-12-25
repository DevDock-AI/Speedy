"""tools/setup_qwen4.py - install Qwen4-35B-A3B on Speedy (NVIDIA; Linux and Windows): files, engine, pack, drafter, config.

    ./setup.sh --family qwen4            (setup.py hands over to this script)
    python3 tools/setup_qwen4.py [--quant Q4_K_XL|Q3_K_XL|Q2_K_XL|Q6_K|Q8_0|orca] [--context 1m|512k|4x256k] [--models-dir DIR]
                                 [--gpus UUID1,UUID2] [--core auto|new|old] [--no-vision] [--dry-run] [--yes]

The steps are the ones we used for the measured 20 GB + 10 GB setup (docs/QWEN4.md):

  1. download Unsloth's UD-Q4_K_XL GGUF (or --quant Q3_K_XL / Q2_K_XL; 2 shards, shard 2 is the same
     per-layer embedding file for all three and sits next to shard 1), the MTP sidecar and the picture encoder (mmproj-F16) from
     unsloth/Qwen4-35B-A3B-GGUF at a fixed commit; sizes and SHA-256 are checked
  2. llama.cpp at QWEN4_LLAMA_CPP_COMMIT (the first upstream commits that know Qwen4): its gguf-py for the tools
     below and its mtmd library for the picture reader
  3. the engine for the Qwen4 shape: the release zip for this card family (RTX 20-50; Linux: the one-engine speedy), else (or --build)
     `cmake -DSPEEDY_SHAPE=qwen4_35b` into build-qwen4/
  4. the pack (tools/iq_pack.py --compat-bf16), the expert profile (tools/make_profile.py --no-base --n-layer 40
     --n-expert 256) and the MTP drafter runtime (tools/mtp_qwen4_rt.py)
  5. speedy-vision against that llama.cpp (CPU encoder, as measured) into build-vision-qwen4/, unless --no-vision
  6. configs/mine/<preset> from the ready-made preset with your paths and cards: 20 GB + 10 GB or bigger (the bigger
     one first) -> the measured two-card preset (1M; --context 512k for the 512K one); one card of 20 GB or more -> the
     measured one-card preset (512K).  Any other NVIDIA card(s), 1 to 8, any VRAM: a preset GENERATED from the measured
     one (layers split by VRAM, expert cache auto, context / K-V / reserves fitted to the cards and the RAM)

Two engines can run this model: the one of the earlier releases and the new core (`speedy --engine fastcore`), which is used wherever it can
run (tools/engine_pick.py has the limits).  Setup then also downloads its draft model, writes BOTH configs and tests both on this PC
(tools/core_check.py): the old one is used only when the new one does not start or answers wrong.  `--core old` or `--core new`
decides it yourself, any time.

Linux and Windows (Windows: the release zip, or Visual Studio + the CUDA toolkit to compile).  Measured on 20 GB + 10 GB
and on one 20 GB card; other setups get a generated preset (docs/QWEN4.md).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.append(str(_Path(__file__).resolve().parents[1]))
try:                                               # first: settings under the earlier name are read as SPEEDY_ ones
    from speedy_control import oldnames as speedy_oldnames  # noqa: E402,F401
except ImportError:                                # (this file alone, copied out of the checkout)
    speedy_oldnames = None

import argparse
import hashlib
import json
import time
import http.client
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import core_check  # noqa: E402
import engine_pick  # noqa: E402

# The packaged Terminal and the desktop app run this with their own Python (SPEEDY_CONTROL_INSTALL=1): the scripts stay in ROOT,
# everything written goes to a folder of the user (SPEEDY_INSTALL_DIR), as in setup.py.
CONTROL = os.environ.get("SPEEDY_CONTROL_INSTALL") == "1"
_CONTROL_HOME = Path(os.environ["SPEEDY_INSTALL_DIR"]).resolve() if CONTROL and os.environ.get("SPEEDY_INSTALL_DIR") else None


SETUP = "speedy install --" if CONTROL else "./setup.sh"           # how the person runs setup again


def home() -> Path:
    """Where the engine, the models, the configs and the logs go (a function: the tests point ROOT elsewhere)."""
    return _CONTROL_HOME or ROOT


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
HIGH = ("Q6_K", "Q8_0")          # smoke-tested on two cards at 512K only (Q6_K needs -DSPEEDY_Q6K_EXPERTS=ON, the default)
# shard 2 = the per-layer embeddings (PLE): the same file in every quant.  It must sit next to shard 1 under the same
# quant's name (llama.cpp and the picture reader look for it there; a shard 2 of another name gives
# "duplicate split shard number")
PLE_SHARD = (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
PLE_SHARD_Q8 = (21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")   # Q6_K and Q8_0: a Q8_0 table


def ple(quant: str) -> tuple:
    return PLE_SHARD_Q8 if quant in HIGH else PLE_SHARD


# --gguf PATH: a Qwen4-35B-A3B GGUF of your own (any quant whose expert types the engine takes); no download, no SHA.
CUSTOM = "gguf"                    # the quant name setup uses for it
CUSTOM_SIZES: dict = {}            # CUSTOM -> (shard 1 bytes, PLE bytes), set by use_custom_gguf()
QWEN4_ARCH = "qwen4exp"            # general.architecture of the Qwen4-35B-A3B files the presets are for
QWEN4_EXPERTS = 256
# The expert types the engine runs natively: is_iq() in src/kernels/cuda/iq_kernels.cu (ggml type ids).  The engine is
# built with -DSPEEDY_Q6K_EXPERTS=ON (ENGINE_FLAGS), which adds Q6_K (14).  tools/test_setup_qwen4_gguf.py parses
# is_iq() and checks both lists against it, so they cannot drift.
ENGINE_EXPERT_TYPES = frozenset({16, 17, 18, 20, 21, 22, 23, 29, 42, 11, 12, 13, 7, 6, 2, 3, 8, 40,
                                 144, 145, 146, 147, 148, 149})
ENGINE_EXPERT_TYPES_Q6K = frozenset({14})
# #51: is_iq() is not enough: the grouped expert kernels have one list of gate/up types and another of down types
# (SPEEDY_GU_FMTS / SPEEDY_D_FMTS in iq_kernels.cu, the -DSPEEDY_Q6K_EXPERTS=ON variant); a file with e.g. an IQ2_XXS
# or IQ3_XXS down passes is_iq() but the engine refuses it at load.  tools/test_setup_qwen4_gguf.py parses both lists.
ENGINE_GU_TYPES = frozenset({16, 17, 18, 21, 22, 23, 29, 42, 12, 13, 14, 6, 2, 3, 8, 40, 144, 145, 147, 148, 149})
ENGINE_DOWN_TYPES = frozenset({20, 21, 23, 42, 12, 7, 6, 2, 3, 8, 13, 14, 40, 144, 146, 147, 148, 149})
EXPERT_TENSOR = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")
# #63: the trunk's projections the native forward reads straight from the GGUF (src/core/verify.cpp native_of) must be
# a type of native_mmvq_supported (src/kernels/cuda/native_mmvq.cu); BF16 / F16 ones (UD-Q8_K_XL) it cannot run
ENGINE_DENSE_TYPES = frozenset({2, 6, 7, 8, 11, 12, 13, 14, 20, 23, 42, 16, 17, 18, 21, 22, 29})
DENSE_TENSOR = re.compile(r"^blk\.\d+\.(attn_qkv_gate|attn_qkv|attn_gate|ssm_out|attn_q|attn_k|attn_v|attn_output|"
                          r"ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp)\.weight$")


def check_gguf(path: Path) -> dict:
    """The header of a GGUF given with --gguf: refuses (SystemExit) another model family or an expert tensor of a type
    the engine cannot run, naming it.  Returns {"arch", "experts": n expert tensors}."""
    sys.path.insert(0, str(ROOT / "tools"))
    from gguf_reader import GGML_TYPES, GGUFFile
    try:
        g = GGUFFile(path)
    except (OSError, ValueError) as e:
        raise SystemExit(f"--gguf {path}: cannot read it as a GGUF file ({e})") from None
    arch = g.metadata.get("general.architecture")
    if arch != QWEN4_ARCH:
        raise SystemExit(f"--gguf {path}: general.architecture is {arch!r}, the Qwen4 presets need a Qwen4-35B-A3B file "
                         f"({QWEN4_ARCH!r}); for other models run ./setup.sh without --family qwen4")
    n_exp = g.metadata.get(f"{QWEN4_ARCH}.expert_count")
    if n_exp is not None and int(n_exp) != QWEN4_EXPERTS:
        raise SystemExit(f"--gguf {path}: {n_exp} experts per layer, the Qwen4-35B-A3B presets need {QWEN4_EXPERTS}")
    experts = [t for t in g.tensors if EXPERT_TENSOR.match(t.name)]
    # #63: the in-file MTP block (block_count 41, nextn_predict_layers 1 -> blk.40) is not run from this file: the
    # trunk loader and iq_pack skip it and the drafter comes from its own GGUF, so its type (BF16 in UD-Q8_K_XL) is moot
    n_mtp = int(g.metadata.get(f"{QWEN4_ARCH}.nextn_predict_layers", 0) or 0)
    n_blk = g.metadata.get(f"{QWEN4_ARCH}.block_count")
    trunk = None
    if n_mtp > 0 and n_blk is not None:
        trunk = int(n_blk) - n_mtp
        experts = [t for t in experts if int(t.name.split(".")[1]) < trunk]
    if not experts:
        raise SystemExit(f"--gguf {path}: no expert tensors (blk.N.ffn_{{gate,up,down}}_exps.weight); with a split "
                         "model pass shard 1 (...-00001-of-0000N.gguf)")
    for t in experts:
        down = EXPERT_TENSOR.match(t.name).group(1) == "down"
        ok = ENGINE_DOWN_TYPES if down else ENGINE_GU_TYPES
        if t.type_id not in ok:
            names = ", ".join(sorted(GGML_TYPES.get(i, str(i)) for i in ok))
            raise SystemExit(f"--gguf {path}: expert tensor {t.name} is {t.type_name} (ggml type {t.type_id}), which the "
                             f"Speedy engine cannot run as an expert {'down' if down else 'gate/up'} projection. Supported "
                             f"{'down' if down else 'gate/up'} types: {names}. Pick another quant of the model")
    for t in g.tensors:
        if DENSE_TENSOR.match(t.name) and (trunk is None or int(t.name.split(".")[1]) < trunk) \
                and t.type_id not in ENGINE_DENSE_TYPES:
            names = ", ".join(sorted(GGML_TYPES.get(i, str(i)) for i in ENGINE_DENSE_TYPES))
            raise SystemExit(f"--gguf {path}: {t.name} is {t.type_name} (ggml type {t.type_id}); the Speedy engine runs "
                             f"the attention / shared-expert projections only as {names}. Pick another quant of the "
                             f"model (Q8_0: ./setup.sh --family qwen4 --quant Q8_0)")
    return {"arch": arch, "experts": len(experts)}


def find_ple(model: Path, given: str | None) -> Path:
    """--ple-gguf, else shard 2 next to a split shard 1, else the file itself (a single-file model holds its PLE)."""
    if given:
        p = Path(given).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"--ple-gguf {p}: no such file")
        return p
    m = re.search(r"-00001-of-(\d{5})\.gguf$", model.name)
    if m:
        p = model.with_name(model.name[:m.start()] + f"-00002-of-{m.group(1)}.gguf")
        if not p.is_file():
            raise SystemExit(f"{p} is missing: put shard 2 next to shard 1, or pass --ple-gguf PATH")
        return p
    return model


def custom_pack_name(model: Path) -> str:
    return "pack-" + re.sub(r"[^A-Za-z0-9._-]+", "-", model.stem)


def use_custom_gguf(model: Path, ple_path: Path) -> None:
    """Register the file's sizes for the RAM / disk estimates (quant CUSTOM)."""
    size = model.stat().st_size
    ple_size = ple_path.stat().st_size if ple_path != model else PLE_SHARD[0]
    CUSTOM_SIZES[CUSTOM] = (size - (ple_size if ple_path == model else 0), ple_size)


def write_source(pack: Path, model: Path) -> None:
    """pack/source.json: which GGUF the pack was made from."""
    st = model.stat()
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "source.json").write_text(json.dumps({"gguf": str(model), "size": st.st_size, "mtime": st.st_mtime},
                                                 indent=2) + "\n", encoding="utf-8")


def set_model_paths(cfg: dict, model: Path, ple_path: Path, pack: Path) -> dict:
    """A filled preset pointed at your own files (the flags themselves, not a rename of the Unsloth tag)."""
    a = cfg["args"]
    _set(a, "--native", model)
    _set(a, "--ple-gguf", ple_path)
    _set(a, "--pack", pack)
    if "tokenizer" in cfg:                     # #51: the preset's tokenizer is the Unsloth pack's; iq_pack writes one into this pack
        cfg["tokenizer"] = str(pack / "tokenizer")
    if "vision" in cfg:
        cfg["vision"]["model"] = str(model)
    return cfg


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
# The tuned MTP drafter (v1.1: Qwen's 2026-12-07 MTP weights, dense part fine-tuned on real agentic-coding sessions) and a
# Latin-script draft vocabulary, from DevDock-AI's Hugging Face repository at a pinned commit, every file SHA-256 checked.
# Measured on 20 GB + 10 GB: v1.0 decode +9.7 % (short replies), +6.4 % at 113K, +4.1 % at 442K, Orca +11.6 % vs stock;
# v1.1 a further +4.9 % (Orca, replayed coding-agent turns).  A new folder name, so v1.0 downloads are never mixed in.  Used for every
# --quant (Orca included: measured there too).  Any failure, or SPEEDY_MTP_DRAFTER=stock: the stock drafter is built.
MTP_FT_REPO = "DevDock-AI/Qwen4-35B-A3B-Speedy-MTP"
MTP_FT_REV = "e4644e45e53b3e46ffdef4ad7208e65a9d20b808"   # HF commit of the v1.1 (2026-12-07) upload
MTP_FT_DIR = "mtp-rt-q8-1207-ft"
MTP_FT_VOCAB = "draft-vocab-q4-tok-latin.bin"
MTP_FT_FILES = {
    "dense.bin": (1148401664, "84cd12c386b5fcaadbf39214d71d6e6c7cea0faa271fcb834b755dbd1e02aeb9"),
    "dense.txt": (1745, "a0f307d7d840d32764f5f1ec176c2b63aeec44c0ab7b2192a09a85e5552cdbf6"),
    "experts.bin": (855638016, "ce12b1ecc17ca63297eaa2c10a1a64da1393767c07b9e0d59899ddf6638ed512"),
    MTP_FT_VOCAB: (581832, "52552ed02ad4b284a59b2044ce689df132a2f08c47dcae111ae77194ed3d2d51"),
    "experts.txt": (86, "8765f26a2b1733859fac05904299c432a715c48b655ab78bb5e796bd071cb253"),   # last: marks a complete drafter
}
# upstream llama.cpp after "model: qwen4" (#33626): the qwen4 pre-tokenizer the picture reader's vocabulary load needs
QWEN4_LLAMA_CPP_COMMIT = "73fea302f79394ea56cf0a2d057fdd13f663f571"
QWEN4_LLAMA_CPP_ZIP_SHA256 = "d8c465d3446e4286ae9dc1876bdb709c6085fd246ecbfb014762ed73e111aef3"   # GitHub's archive of it
# The new core's draft model (Apache-2.0), at a fixed commit
DFLASH_REPO, DFLASH_REV = "RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
DFLASH_FILE = ("dflash2/model.safetensors", 790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d")
RELEASES_API = "https://api.github.com/repos/DevDock-AI/Speedy/releases/tags/v{version}"
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
CARDS = ROOT / "configs" / "cards" / "rtx3080-20gb"
PRESET = CARDS / "2x" / "strata-qwen4-35b-a3b-1m-20g10-vision.json"          # two cards, 20 GB + 10 GB, 1M (default, measured)
PRESET_512K = CARDS / "2x" / "strata-qwen4-35b-a3b-512k-20g10-vision.json"   # two cards, 512K (measured)
PRESET_1X = CARDS / "1x" / "strata-qwen4-35b-a3b-512k-vision.json"          # one card of 20 GB or more, 512K (measured)
PRESET_NEW = CARDS / "2x" / "strata-qwen4-35b-a3b-1m-20g10-vision-fastcore.json"         # the new core: one chat of up to 1M (measured)
PRESET_NEW_4X = CARDS / "2x" / "strata-qwen4-35b-a3b-4x256k-20g10-vision-fastcore.json"  # the new core: 4 chats at once of up to 256K (measured)
PRESET_ORCA = CARDS / "2x" / "strata-qwen4-35b-a3b-orca-1m-20g10-vision.json"  # --quant orca: two cards, 1M (measured)
MIN_VRAM_GB = 19.5                               # one 20 GB card, or the measured pair
# 0.7.2: the Linux release ships the one-engine speedy (every model, engines/one) as speedy-linux-x64-<family>.zip; Windows
# keeps the Qwen4 engine's own zip.  LEGACY_RELEASE_URL: the Linux -qwen4 zip of 0.6.5-0.7.1, tried when the first is missing.
RELEASE_URL = ("https://github.com/DevDock-AI/Speedy/releases/download/v{version}/speedy-"
               + ("windows-x64-{fam}-qwen4.zip" if WIN else "linux-x64-{fam}.zip"))
LEGACY_RELEASE_URL = "https://github.com/DevDock-AI/Speedy/releases/download/v{version}/speedy-linux-x64-{fam}-qwen4.zip"
FAMILY_OF_ARCH = {"75": "rtx20", "86": "rtx30", "89": "rtx40", "120": "rtx50"}
ENGINE_FLAGS = ["-DCMAKE_BUILD_TYPE=Release", "-DSPEEDY_ENABLE_CUDA=ON", "-DSPEEDY_MMQ_KQUANTS=ON",
                "-DSPEEDY_MMQ_TQ_OVERLAY=ON", "-DSPEEDY_NATIVE_EXPERTS=ON", "-DSPEEDY_Q6K_EXPERTS=ON",
                "-DSPEEDY_SHAPE=qwen4_35b"]


def say(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list, dry: bool, env: dict | None = None) -> None:
    """One step; a missing tool or a failed step stops with what to do, not a traceback."""
    say("  $ " + " ".join(str(c) for c in cmd))
    if dry:
        return
    try:
        subprocess.run([str(c) for c in cmd], check=True, env=env)
    except FileNotFoundError as e:
        hint = {"cmake": "install CMake 3.24+ (and Ninja, a C++ compiler and the CUDA toolkit) - docs/BUILD-LINUX.md",
                "ninja": "install Ninja - docs/BUILD-LINUX.md"}.get(Path(str(cmd[0])).stem.lower(), "install it")
        raise SystemExit(f"{cmd[0]} was not found: {hint}; then run this again (finished steps are skipped)") from e
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"this step failed (exit {e.returncode}): {' '.join(str(c) for c in cmd)}\n"
                         "the lines above say why; fix that and run this again (finished steps are skipped)") from e


def quote_path(p) -> str:
    """A path for a command line to copy: quoted when it has a space (or always on Windows), so it stays one argument."""
    return f'"{p}"' if (" " in str(p) or WIN) else str(p)


def parse_cards(gpus: str | None, vram_gb: str | None) -> list | None:
    """--gpus / --vram-gb -> [(uuid, GiB)], the biggest card first like gpu_list() (it takes the bigger share; the
    order typed does not matter).  None without --gpus.  Bad input stops with a clear message."""
    if not gpus:
        if vram_gb:
            raise SystemExit("--vram-gb needs --gpus UUID[,UUID..] (the cards it describes); without --gpus every card "
                             "nvidia-smi lists is used with its real VRAM")
        return None
    uuids = [u.strip() for u in gpus.split(",") if u.strip()]
    if not uuids:
        raise SystemExit("--gpus is empty: give CUDA GPU UUIDs (nvidia-smi -L) or nvidia-smi numbers, comma-separated")
    if all(u.isdigit() for u in uuids):                  # nvidia-smi numbers (setup.py's --gpus 0,1): their UUIDs and VRAM
        known = gpu_table()
        missing = [u for u in uuids if int(u) not in known]
        if missing:
            raise SystemExit(f"--gpus {gpus}: nvidia-smi lists no GPU {missing[0]} (it has: "
                             f"{', '.join(str(i) for i in sorted(known)) or 'none'})")
        if not vram_gb:
            return sorted((known[int(u)] for u in uuids), key=lambda c: -c[1])
        uuids = [known[int(u)][0] for u in uuids]
    sizes = []
    for x in (vram_gb.split(",") if vram_gb else []):
        try:
            v = float(x)
        except ValueError:
            raise SystemExit(f"--vram-gb: {x.strip()!r} is not a number of GiB (example: --vram-gb 12 or 20,10)") from None
        if not 0 < v < 1024:
            raise SystemExit(f"--vram-gb: {x.strip()} GiB is not a card's VRAM")
        sizes.append(v)
    if len(sizes) == 1:
        sizes *= len(uuids)
    if not sizes:                                        # UUIDs without --vram-gb: their real VRAM from nvidia-smi
        by_uuid = {u: v for u, v in gpu_table().values()}
        if all(u in by_uuid for u in uuids):
            return sorted(((u, by_uuid[u]) for u in uuids), key=lambda c: -c[1])
        sizes = [20.0, 10.0] + [10.0] * (len(uuids) - 2) if len(uuids) >= 2 else [20.0]
        print(f"setup: WARNING nvidia-smi does not list {', '.join(u for u in uuids if u not in by_uuid)}: assuming "
              f"{', '.join(f'{v:.0f}' for v in sizes)} GB; pass --vram-gb to give the real VRAM", file=sys.stderr)
    if len(sizes) != len(uuids):
        raise SystemExit(f"--vram-gb has {len(sizes)} values for {len(uuids)} cards in --gpus: give one per card, or one for all")
    return sorted(zip(uuids, sizes), key=lambda c: -c[1])


def reuse_needs_space(src: Path | None, probe: Path) -> bool:
    """True when a file found to reuse still takes new space under --models-dir: none found, or adopt() would have to
    copy it (another file system where symbolic links do not work: Windows without the right)."""
    if src is None:
        return True
    try:
        if src.stat().st_dev == probe.stat().st_dev:
            return False                             # a hard link
    except OSError:
        return True
    return WIN


def need_disk_gb(quant: str, orca: bool, vision: bool, have: Path) -> float:
    """GB the files still to download and the pack (about 0.8 GB for UD-Q4_K_XL) need under --models-dir."""
    files = [(have / "orca" / ORCA_FILE[0], ORCA_FILE[1])] if orca else [] if quant == CUSTOM else \
        [(have / shard(quant, 1), QUANTS[quant][0]), (have / shard(quant, 2), ple(quant)[0])]
    files += [(have / ("mmproj/" + k if k == VISION_FILE else k), v[0]) for k, v in FILES.items()
              if (vision or k != VISION_FILE) and not (orca and k != VISION_FILE)]
    probe = next((d for d in (have, *have.parents) if d.exists()), have)
    todo = 0
    for f, size in files:
        if f.exists():
            todo += size - f.stat().st_size
        elif not reuse_needs_space(find_existing(f.name, size, None, f, verify=False), probe):
            continue                                 # --reuse-from / a known folder: linked, no new space
        else:
            todo += size
    pack = have / ("pack-orca" if orca else pack_name(quant) if quant in QUANTS else "-")
    if not (pack / "native_experts.txt").exists():
        todo += 1.5e9
    return max(todo, 0) / 1e9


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


SEARCH_DIRS: list = []            # --models-dir and the Hugging Face cache: GGUFs another tool already downloaded


def hf_cache_dir() -> Path:
    return Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")


def other_names(name: str) -> list:
    """Names an own copy of this file may have in another folder (upstream Strata #7881 idea): shard 2 (the PLE table,
    the same bytes in several quants) under any quant's name, the picture reader as any *mmproj*.gguf.  SHA-256 decides."""
    if name.endswith("-00002-of-00002.gguf"):
        return [name, "Qwen4-35B-A3B-*-00002-of-00002.gguf"]
    if name == VISION_FILE:
        return [name, "*mmproj*.gguf"]
    return [name]


def find_existing(name: str, size: int | None, digest: str | None, skip: Path, dirs=None, verify: bool = True) -> Path | None:
    """A file of this name and size anywhere under the search dirs (LM Studio, llama.cpp, Ollama-style folders, the HF
    cache), whose SHA-256 matches: reused instead of downloaded again.  verify=False: the size alone (the disk estimate
    and dry runs, which must not hash 20 GB)."""
    if size is None or (digest is None and verify):
        return None
    for d in (SEARCH_DIRS if dirs is None else dirs):
        d = Path(d)
        if not d.is_dir():
            continue
        try:
            seen = set()
            for f in (f for pat in other_names(name) for f in d.rglob(pat)):
                if f in seen:
                    continue
                seen.add(f)
                try:
                    if f.resolve() == skip.resolve() or not f.is_file() or f.stat().st_size != size:
                        continue
                except OSError:
                    continue
                if not verify:
                    return f
                if os.environ.get("SPEEDY_REUSE_BY_SIZE") == "1":        # tools/hw_check.py --quick: files somebody checked already
                    say(f"  found {f} (same size; SHA-256 not checked)")
                    return f
                say(f"  found {f} - checking its SHA-256")
                if sha256(f) == digest:
                    return f
        except OSError:
            continue
    return None


def adopt(src: Path, dst: Path) -> None:
    """dst becomes src without a copy where the file system allows it (hard link, else symbolic link, else copy)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    for how in (os.link, os.symlink):
        try:
            how(src.resolve(), dst)
            return
        except OSError:
            pass
    shutil.copyfile(src, dst)


def download(url: str, dst: Path, size: int | None, digest: str | None, dry: bool) -> None:
    """Resumable download; a finished file is checked by size (and SHA-256 when known) and marked .done.  A file of the
    same name, size and SHA-256 already under --models-dir or in the Hugging Face cache is linked, not downloaded."""
    done = dst.with_name(dst.name + ".done")
    if done.exists() and dst.exists() and (size is None or dst.stat().st_size == size):
        say(f"  have {dst.name}")
        return
    if not dst.exists() and dry:
        src = find_existing(dst.name, size, digest, dst, verify=False)
        if src is not None:
            say(f"  would reuse {src} (same size; its SHA-256 is checked in the real run)")
            return
    if not dst.exists() and not dry:
        src = find_existing(dst.name, size, digest, dst)
        if src is not None:
            say(f"  reuse {src} (size and SHA-256 match)")
            adopt(src, dst)
            done.write_text("ok\n")
            return
    say(f"  download {dst.name}" + (f" ({size / 1e9:.1f} GB)" if size else ""))
    if dry:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    # SPEEDY_DL_RETRIES=N (default 3; 0 turns it off): a connection that drops or times out mid-file is resumed from the bytes
    # already written (HTTP Range), up to N times with a growing pause, instead of stopping the setup (splash #963 idea)
    tries = max(0, int(os.environ.get("SPEEDY_DL_RETRIES", "3") or 0))
    for attempt in range(tries + 1):
        try:
            _fetch(url, dst, size)
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == tries:
                raise
            say(f"  {dst.name}: HTTP {e.code}, retry {attempt + 1}/{tries}")
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            if attempt == tries:
                raise
            say(f"  {dst.name}: {type(e).__name__} after {dst.stat().st_size if dst.exists() else 0:,} bytes, "
                f"resume {attempt + 1}/{tries}")
        time.sleep(min(30.0, 2.0 * (attempt + 1)) * float(os.environ.get("SPEEDY_DL_PAUSE_SCALE", "1")))
    if size is not None and dst.stat().st_size != size:
        raise SystemExit(f"{dst}: {dst.stat().st_size:,} bytes, {size:,} expected - delete it and run again")
    if digest and sha256(dst) != digest:
        raise SystemExit(f"{dst}: SHA-256 does not match - delete it and run again")
    done.write_text("ok\n")


def _fetch(url: str, dst: Path, size: int | None) -> None:
    """One pass of download(): append from the bytes dst has (Range), or write it anew when the server ignores it."""
    have = dst.stat().st_size if dst.exists() else 0
    if size is None or have < size:
        headers = {"User-Agent": "speedy-setup", **({"Range": f"bytes={have}-"} if have else {})}
        tok = hf_token() if url.startswith("https://huggingface.co/") else None
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(url, headers=headers)
        try:
            r = urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and url.startswith("https://huggingface.co/"):
                raise SystemExit(f"{url}: HTTP {e.code}. A gated file: accept the terms on its Hugging Face page and set "
                                 "HF_TOKEN (or run `hf auth login`), then run again") from e
            raise
        with r, open(dst, "ab" if have and r.status == 206 else "wb") as f:
            shutil.copyfileobj(r, f, 1 << 24)
        if size is not None and dst.stat().st_size < size and os.environ.get("SPEEDY_DL_RETRIES", "3") not in ("", "0"):
            raise ConnectionError("the server ended the file early")   # a dropped body reads as a short EOF, not an error


def mtp_ft_plan(mdir: Path) -> list:
    """(url, destination, size, sha256) of every tuned-drafter file, in download order."""
    return [(hf_url(name, MTP_FT_REPO, MTP_FT_REV), mdir / MTP_FT_DIR / name, *MTP_FT_FILES[name]) for name in MTP_FT_FILES]


def get_mtp_ft(mdir: Path, dry: bool) -> bool:
    """The tuned drafter + draft vocabulary from Hugging Face; False (stock drafter) on any failure or opt-out."""
    if os.environ.get("SPEEDY_MTP_DRAFTER", "").strip().lower() == "stock":
        say("  tuned MTP drafter: off (SPEEDY_MTP_DRAFTER=stock), the stock drafter is built")
        return False
    for url, dst, size, digest in mtp_ft_plan(mdir):
        try:
            download(url, dst, size, digest, dry)
        except (SystemExit, Exception) as e:          # noqa: BLE001 - never fail the setup over the drafter
            if isinstance(e, SystemExit) and dst.exists():
                dst.unlink()                            # wrong size or SHA-256: never kept (a dropped one resumes later)
            say(f"  tuned MTP drafter not available ({e}); the stock drafter is built instead")
            return False
    return True


def use_mtp_ft(cfg: dict, models_dir: Path) -> dict:
    """Point a filled preset's --mtp at the tuned drafter and add its draft vocabulary (a preset without --mtp, e.g. a
    small card's generated one, is left as it is)."""
    a = cfg["args"]
    if "--mtp" in a:
        d = models_dir / "qwen4-35b-a3b" / MTP_FT_DIR
        _set(a, "--mtp", d)
        _set(a, "--mtp-draft-vocab", d / MTP_FT_VOCAB)
    return cfg


def get_llama_cpp(dry: bool) -> Path:
    d = home() / "third_party" / f"llama.cpp-qwen4-{QWEN4_LLAMA_CPP_COMMIT[:7]}"
    if (d / "gguf-py").is_dir() or dry:
        return d
    z = d.with_suffix(".zip")
    download(f"https://github.com/ggml-org/llama.cpp/archive/{QWEN4_LLAMA_CPP_COMMIT}.zip", z, None,
             QWEN4_LLAMA_CPP_ZIP_SHA256, dry)
    tmp = d.with_name(d.name + "_unpack")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp, [m for m in f.namelist() if "/tools/ui/" not in m])
    shutil.move(str(next(tmp.iterdir())), str(d))
    shutil.rmtree(tmp, ignore_errors=True)
    return d


def release_digest(version: str, asset: str) -> tuple | None:
    """(size, sha256) GitHub's releases API publishes for a release asset (a different origin from the download), or
    None when it does not say (offline, rate limit, no such release)."""
    try:
        req = urllib.request.Request(RELEASES_API.format(version=version),
                                     headers={"User-Agent": "speedy-setup", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rel = json.loads(r.read().decode("utf-8"))
    except Exception:                                    # noqa: BLE001 - no answer: the caller says so and goes on
        return None
    for a in rel.get("assets") or []:
        d = str(a.get("digest") or "")
        if a.get("name") == asset and d.startswith("sha256:"):
            return int(a.get("size") or 0) or None, d.split(":", 1)[1]
    return None


# -- which release the engine and the picture reader came from -----------------------------------------------------
# A stamp beside each file (speedy.speedy.json) says which Speedy version installed it and how.  No stamp (an install from
# before the stamps), another version, or a file of another size: the file is not this release's and is replaced.
PARTS = ("engine", "vision")
UPDATE_CMD = "speedy install --update" if CONTROL else "START-HERE.bat --update" if WIN else "./setup.sh --update"


def speedy_version() -> str:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from serve.version import SPEEDY_VERSION
    return SPEEDY_VERSION


def part_exe(part: str) -> Path:
    return (home() / "build-qwen4" / ("speedy" + EXE) if part == "engine"
            else home() / "build-vision-qwen4" / "bin" / ("speedy-vision" + EXE))


def old_part_exe(part: str) -> Path:
    """The same file under the name an earlier version gave it."""
    exe = part_exe(part)
    return exe.with_name(speedy_oldnames.old_name(exe.name)) if speedy_oldnames else exe


def adopt_old_part(part: str) -> None:
    """An engine installed under the earlier name also gets the new one, so it is updated like any other.  The old file
    stays: the way back to the version before still finds it, and the server takes the new name beside it."""
    exe, old = part_exe(part), old_part_exe(part)
    if exe.exists() or not old.is_file():
        return
    tmp = exe.with_name(exe.name + ".adopt")
    try:
        shutil.copy2(old, tmp)
        os.replace(tmp, exe)
    except OSError:
        tmp.unlink(missing_ok=True)


def part_build_dir(part: str) -> Path:
    return home() / ("build-qwen4" if part == "engine" else "build-vision-qwen4")


def stamp_path(exe: Path) -> Path:
    return exe.with_name(exe.name + ".speedy.json")


def read_stamp(exe: Path) -> dict:
    """{"version", "source", "size"}, or {} when there is none for this very file."""
    try:
        s = json.loads(stamp_path(exe).read_text(encoding="utf-8"))
        return s if s["size"] == exe.stat().st_size else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def write_stamp(exe: Path, source: str) -> None:
    stamp_path(exe).write_text(json.dumps({"version": speedy_version(), "source": source, "size": exe.stat().st_size})
                               + "\n", encoding="utf-8")


def part_current(part: str) -> bool:
    return read_stamp(part_exe(part)).get("version") == speedy_version()


def compiled_here(part: str) -> bool:
    """Was it compiled in this folder (then it is compiled again, not replaced by a download)?"""
    s = read_stamp(part_exe(part))
    return s.get("source") == "compiled" if s else (part_build_dir(part) / "CMakeCache.txt").exists()


def locked(exe: Path) -> bool:
    """Windows keeps a running program's file locked; Linux lets it be replaced (the running one goes on)."""
    if not WIN or not exe.exists():
        return False
    try:
        with open(exe, "r+b"):
            return False
    except OSError:
        return True


def compile_part(part: str, dry: bool, llama: Path | None = None) -> None:
    """Compile into the part's build folder; a build that fails leaves the file that was there."""
    exe, bdir = part_exe(part), part_build_dir(part)
    configured = exe.exists() and (bdir / "CMakeCache.txt").exists()     # its generator, cards and options stay
    keep = exe.with_name(exe.name + ".keep")
    have = exe.exists() and not dry
    if have:
        shutil.copy2(exe, keep)
    try:
        if part == "vision":
            run(["cmake", "-S", ROOT / "tools" / "vision", "-B", bdir, f"-DLLAMA_DIR={llama or get_llama_cpp(dry)}",
                 *([] if configured else ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DSPEEDY_PORTABLE=OFF"])], dry)
        elif not configured:
            run(["cmake", "-S", ROOT, "-B", bdir, "-G", "Ninja", *ENGINE_FLAGS,
                 f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch()}"], dry)
        run(["cmake", "--build", bdir, "--target", "speedy" if part == "engine" else "speedy-vision", "-j"], dry)
        if not dry:
            write_stamp(exe, "compiled")
    except BaseException:                                # Ctrl+C too
        if have:
            os.replace(keep, exe)
        raise
    if have:
        keep.unlink(missing_ok=True)


def refresh(part: str, dry: bool, build: bool = False, llama: Path | None = None) -> bool:
    """Make the engine or the picture reader this Speedy version's: nothing to do when its stamp says so, compiled again
    when it was compiled here (or `build`), else the release's ready-made one.  False: an older one was there, could not be
    replaced and is kept (said here).  With none there, a failure stops the setup."""
    exe, version = part_exe(part), speedy_version()
    name = "Qwen4 engine" if part == "engine" else "picture reader"
    if part_current(part):
        say(f"  have the {name} of v{version}")
        return True
    if not dry:
        adopt_old_part(part)
    if not exe.exists():
        if part == "vision" or build or not prebuilt(cuda_arch(), dry):
            compile_part(part, dry, llama)
        return True
    old = read_stamp(exe).get("version")
    say(f"  the installed {name} is from {'v' + old if old else 'an earlier version'}: updating it to v{version}")
    compiled = build or compiled_here(part)
    try:
        # the zip brings both: a reader compiled here is left to its own step
        parts = [part] if part == "vision" or compiled_here("vision") else list(PARTS)
        if not dry and any(locked(part_exe(p)) for p in ([part] if compiled else parts)):
            raise SystemExit("it is running: stop the model (close its window) first")
        if compiled:
            compile_part(part, dry, llama)
            return True
        if not compute_caps():                           # cuda_arch() would guess a card
            raise SystemExit("nvidia-smi did not answer, so the card is not known")
        drv = driver_version()
        if drv is not None and drv < MIN_DRIVER:
            raise SystemExit(f"it needs NVIDIA driver {MIN_DRIVER} or newer, this PC has {drv}")
        if not prebuilt(cuda_arch(), dry, parts):
            raise SystemExit(f"the ready-made one of v{version} could not be fetched")
        return True
    except (Exception, SystemExit) as e:                 # noqa: BLE001 - whatever it was, the old one still works
        say(f"  WARNING: the {name} was NOT updated: {e}\n  The old one is kept and still works: {exe}")
        if compiled and not build and not read_stamp(exe):
            say(f"  (To use the ready-made one instead of compiling, delete {part_build_dir(part) / 'CMakeCache.txt'})")
        return False


def used_parts() -> tuple:
    """(the parts the configs in configs/mine use from this folder, the engines of your own they name instead)."""
    def key(p) -> str:
        p = os.path.join(home(), str(p))                   # an absolute path stays as it is
        n = os.path.join(os.path.realpath(os.path.dirname(p)), os.path.basename(p))
        return os.path.normcase(n[:-4] if n.lower().endswith(".exe") else n)
    ours = {key(part_exe(p)): p for p in PARTS}
    ours.update({key(old_part_exe(p)): p for p in PARTS})   # a config of an earlier version names the file it had
    used, own = set(), []
    for f in sorted((home() / "configs" / "mine").glob("strata-*.json")):
        try:
            cfg = json.loads(f.read_text(encoding="utf-8-sig"))
            exes = [cfg["exe"], (cfg.get("vision") or {}).get("exe")]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        used |= {ours[key(x)] for x in exes if x and key(x) in ours}
        if key(exes[0]) not in ours and f.name.startswith("strata-qwen4-"):
            own.append(exes[0])
    return used, list(dict.fromkeys(own))


def needs_update() -> bool:
    """An installed config uses an engine or picture reader of this folder that is not this version's."""
    return any(not part_current(p) for p in used_parts()[0])


def update_engine(dry: bool = False) -> int:
    """--update-engine (setup.py --update, speedy-update): only the engine and picture reader the installed configs use.
    No question, no model file, no config is written.  1: something stayed old."""
    used, own = used_parts()
    for exe in own:
        say(f"  {exe}: your own engine, not touched (build it again yourself when you want this version's)")
    stale = [p for p in PARTS if p in used and not part_current(p)]
    if used and not stale:
        say(f"  the Qwen4 engine is v{speedy_version()}'s already")
    failed = False
    try:
        if "engine" in stale and not compiled_here("engine"):
            pip_cuda_libs(dry)                           # first: the new engine may need newer ones than the old
        for p in stale:
            if part_current(p):                          # came in the engine's zip
                continue
            if failed and not compiled_here(p):          # the same zip: said once
                continue
            failed = not refresh(p, dry) or failed
    except (Exception, SystemExit) as e:                 # noqa: BLE001
        say(f"  WARNING: the Qwen4 engine was NOT updated: {e}")
        failed = True
    if failed:
        say(f"  To try again: {UPDATE_CMD}")
    elif "engine" in used:
        tell_of_the_new_core()
    return int(failed)


def tell_of_the_new_core() -> None:
    """After an update: one line when this PC can run the new core for its Q4_K_XL config and does not have it. Nothing is changed."""
    names = [p.name for p in (home() / "configs" / "mine").glob("strata-qwen4-*.json")]
    if any("fastcore" in n for n in names) or not any(re.match(r"strata-qwen4-35b-a3b-(1m|512k|generated)-", n) for n in names):
        return
    pick = engine_pick.pick_engine("qwen4", "Q4_K_XL", card_caps(gpu_list()), "windows" if WIN else sys.platform, ram_gib())
    if pick.engine == "new":
        say(f"  New: Qwen4-35B-A3B has a new engine core. {SETUP} --core new adds it (0.8 GB to download) and tests it against yours on this PC. "
            "Your config stays as it is, and --core old goes back.")


def prebuilt(arch: str, dry: bool, parts=PARTS) -> bool:
    """The release's Qwen4 engine + speedy-vision-qwen4 into build-qwen4/ and build-vision-qwen4/bin/ (False: none fits).
    The engine is the zip's speedy-qwen4 (Windows, Linux up to 0.7.1) or its one-engine speedy (Linux 0.7.2+).  They are
    unpacked aside and moved into place, so an installed (even running) engine is there until the new one is complete."""
    fam = FAMILY_OF_ARCH.get(arch)
    if fam is None:
        return False
    SPEEDY_VERSION = speedy_version()
    urls = [RELEASE_URL.format(version=SPEEDY_VERSION, fam=fam)]
    if not WIN:
        urls.append(LEGACY_RELEASE_URL.format(version=SPEEDY_VERSION, fam=fam))
    say(f"  ready-made engine: {urls[0]}")
    if dry:
        return True
    z = home() / "build-qwen4" / f"release-{SPEEDY_VERSION}-{fam}.zip"
    for i, url in enumerate(urls):
        pub = release_digest(SPEEDY_VERSION, url.rsplit("/", 1)[1])
        if pub is None and i + 1 < len(urls) and not z.exists():
            try:                                         # not in the release (an older one): the legacy name
                urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "speedy-setup"}),
                                       timeout=60).close()
            except OSError:
                say(f"  {url.rsplit('/', 1)[1]} is not in the release: {urls[i + 1].rsplit('/', 1)[1]} instead")
                continue
        if pub is None:
            say("  note: GitHub did not give this zip's SHA-256 (offline or rate-limited): installed without that check")
        try:
            download(url, z, *(pub or (None, None)), dry)
        except OSError as e:
            say(f"  not available ({e})")
            return False
        except SystemExit:
            drop = [z, z.with_name(z.name + ".done")]
            for f in drop:
                f.unlink(missing_ok=True)
            raise SystemExit(f"the ready-made engine {url.rsplit('/', 1)[1]} does not match the size / SHA-256 its release "
                             "publishes: it was deleted, nothing was installed from it. Run again; if it repeats, use --build")
        break
    else:
        return False
    new = z.parent / "new"
    try:
        shutil.rmtree(new, ignore_errors=True)
        with zipfile.ZipFile(z) as f:
            names = set(f.namelist())
            eng = "speedy-qwen4" + EXE if "speedy-qwen4" + EXE in names else "speedy" + EXE   # one-engine zip: speedy
            member = {"engine": eng, "vision": "speedy-vision-qwen4" + EXE}
            for p in parts:
                f.extract(member[p], new)
        for p in parts:
            exe = part_exe(p)
            exe.parent.mkdir(parents=True, exist_ok=True)
            (new / member[p]).chmod(0o755)
            os.replace(new / member[p], exe)
            write_stamp(exe, "prebuilt")
    except (zipfile.BadZipFile, KeyError) as e:          # damaged, or not the zip we know: never reused
        for f in (z, z.with_name(z.name + ".done")):
            f.unlink(missing_ok=True)
        raise SystemExit(f"the ready-made engine's zip is not usable ({e}): it was deleted. Run this again; if it "
                         "repeats, use --build") from e
    finally:
        shutil.rmtree(new, ignore_errors=True)
    return True


# the ready-made engine imports cuBLAS / the CUDA runtime, which the zip does not carry (NVIDIA's licence): the same
# pinned pip wheels setup.py installs for its ready-made engines (tools/test_setup_qwen4_fresh_user checks they match)
CUDA_WHEELS = ["nvidia-cublas==13.0.2.14", "nvidia-cuda-runtime==13.0.96"]


def pip_cuda_libs(dry: bool) -> None:
    where = ["--target", home() / "cuda-libs"] if CONTROL else []      # the packaged Python itself is never changed
    if CONTROL and cuda_lib_dirs():
        return say("  have them")
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *where, *CUDA_WHEELS], dry)


def cuda_lib_dirs() -> list:
    """Where pip put cuBLAS (nvidia/cu13/bin/x86_64 on Windows, nvidia/cu13/lib on Linux)."""
    pattern = "cublas64_13.dll" if WIN else "libcublas.so.13*"
    dirs = []
    for sp in {Path(p) for p in sys.path if p.endswith("site-packages")} | ({home() / "cuda-libs"} if CONTROL else set()):
        for hit in (sp / "nvidia").rglob(pattern) if (sp / "nvidia").is_dir() else []:
            if str(hit.parent) not in dirs:
                dirs.append(str(hit.parent))
    return dirs


def cuda_arch() -> str:
    """The family of the release's program for this PC: its oldest card that can run the engine (see compute_caps)."""
    caps = compute_caps()
    return f"{min(caps):.1f}".replace(".", "") if caps else "86"


def compute_caps() -> list:
    """Compute capability of every NVIDIA card the engine can use, as floats (8.6 for an RTX 3080), [] when nvidia-smi does not answer. An older
    card beside a usable one (a GT 1030 for the screen) does not count; when all are older they are all listed, so that setup can say it."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout.split()
        caps = [float(x) for x in out]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return [c for c in caps if c >= engine_pick.MIN_CC] or caps


def caps_by_uuid() -> dict:
    """{uuid: compute capability} of every NVIDIA card nvidia-smi can say it for."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    caps = {}
    for line in out.splitlines():
        u, _, c = line.partition(",")
        try:
            caps[u.strip()] = float(c)
        except ValueError:
            pass
    return caps


def without_old_cards(cards: dict | list):
    """gpu_table() / gpu_list() without the cards older than RTX 20 (no release program runs on them), unless there are only such cards."""
    caps = caps_by_uuid()
    def usable(card):
        return caps.get(card[0], engine_pick.MIN_CC) >= engine_pick.MIN_CC
    if isinstance(cards, dict):
        return {i: c for i, c in cards.items() if usable(c)} or cards
    return [c for c in cards if usable(c)] or cards


def need_driver() -> None:
    """Stop with one sentence when the NVIDIA driver is older than the release's program needs (every model's installer)."""
    drv = driver_version()
    if drv is not None and drv < MIN_DRIVER:
        raise SystemExit(f"the NVIDIA driver {drv} is too old for this engine (CUDA 13 needs driver {MIN_DRIVER} or newer): update it from "
                         f"https://www.nvidia.com/drivers (Linux: your distribution's nvidia-driver-{MIN_DRIVER} package or newer), then run this again")


PF_FUSED_KEYS = ("SPEEDY_PF_FUSED", "SPEEDY_PF_FUSED_KQD")   # fused int8 prompt kernels (Strata 0.2.28 port)
PF_FUSED_MIN_CC = 8.6                                          # tested on 2x RTX 3080 (sm_86): prompt +12-15 %


def set_pf_fused(cfg: dict, caps: list, environ=None) -> dict:
    """SPEEDY_PF_FUSED=1 + SPEEDY_PF_FUSED_KQD=1 in the config's env when every card is sm_86 or newer (the tested set;
    set in the config, not a start-up table, because the engine reads them at static initialisation).  Older or unknown
    cards: both keys removed.  A value the user set in the environment wins (written as is)."""
    environ = os.environ if environ is None else environ
    env = cfg.setdefault("env", {})
    on = bool(caps) and min(caps) >= PF_FUSED_MIN_CC
    for k in PF_FUSED_KEYS:
        if k in environ:
            env[k] = str(environ[k])
        elif on:
            env[k] = "1"
        else:
            env.pop(k, None)
    return cfg


MIN_DRIVER = 580                  # CUDA 13.0, what the release's Qwen4 engines are built with (setup.py: the same)


def driver_version() -> int | None:
    """The NVIDIA driver's major version (580 for 580.97), None when nvidia-smi does not say."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout.split()
        return int(out[0].split(".")[0]) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def gpu_table() -> dict:
    """{nvidia-smi index: (uuid, VRAM GiB)} of every NVIDIA card ({} when nvidia-smi does not answer)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = [[x.strip() for x in line.split(",")] for line in out.strip().splitlines() if line.count(",") >= 2]
    return without_old_cards({int(r[0]): (r[1], float(r[2]) / 1024) for r in rows if r[0].isdigit()})


def gpu_list() -> list:
    """(uuid, VRAM GiB) of every NVIDIA card, the biggest first (it takes the larger layer share)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = [line.split(",") for line in out.strip().splitlines() if "," in line]
    rows = [(r[0].strip(), float(r[1]) / 1024) for r in rows]
    return sorted(without_old_cards(rows), key=lambda r: -r[1])


def pick_preset(cards: list, context: str = "1m") -> tuple:
    """(preset, cards used) for [(uuid, GiB)]: two cards -> the measured 20 GB + 10 GB preset (1M, or 512K), else one
    card of 20 GB or more -> the one-card preset (512K).  None when nothing fits."""
    if len(cards) >= 2 and cards[0][1] >= MIN_VRAM_GB and cards[1][1] >= 9.5:   # 20 GB + 10 GB, or bigger
        return (PRESET_512K if context == "512k" else PRESET), cards[:2]
    if cards and cards[0][1] >= MIN_VRAM_GB:
        return PRESET_1X, cards[:1]
    return None, []


# ---- any NVIDIA card(s): a preset generated from the closest measured one ------------------------------------------
# Every number below comes from the engine (src/program/generate.cpp) or from its own log of the measured 20 GB + 10 GB
# start (0.6.8, UD-Q4_K_XL, 1M, --kv-resident 20480).  Setup only picks the split, the context and the reserves; the
# engine still sizes the expert cache itself (--expert-cache auto: free VRAM after weights, session and reserve) and
# lowers its own reserve on a small single card (#496) when the config does not set one.
N_LAYER = 40
MAX_CARDS = 8                     # SplitDrive::kMax: up to 7 later cards beside the first one
GAP_GIB = 0.30                    # the part of a card CUDA does not give (10 GB RTX 3080: 9.70 GiB of 10.0 visible)
DENSE_GIB_Q4 = (1155.6 + 517) / 1024    # "320 native projection matrices, 1155.60 MiB" + "517 MiB of weights loaded"
EXPERTS_GIB_Q4 = 19.92            # "experts loaded: 19.92 GiB" (held in system RAM, the VRAM cache copies the hot ones)
FIRST_FIXED_GIB = 2.34            # CUDA0 (26 layers): 19.70 visible - 16.30 free - 26/40 of the dense weights
LAST_FIXED_GIB = 3.86             # CUDA1 (14 layers + head + draft layer): 9.70 - 5.27 free - 14/40 of the dense weights
SINGLE_FIXED_GIB = 8.0 - 2.24      # one card, measured: an 8 GB card (128K, --kv-resident 4096, prompt chunk 1024, MTP on)
                                  # had "expert cache auto: 2.24 GiB free" (12 GB: 5.76 of 12 at 512K / 20480 cells)
MTP_GIB = 1148401664 / 2 ** 30    # the drafter's dense.bin (mtp-rt-q8), on the last card
SLOT_MIB = 2.30 * 1e6 / 2 ** 20   # "largest blob 2.30 MB": one expert-cache slot
MIN_CACHE_GIB = 0.5               # #496: a working cache needs the prompt path's 256-token loan + 128 slots (~400 MiB)
LATE_GIB = 256 / 1024             # kLateAllocMib: what is allocated after the cache
SMALL_RESERVE_MIB = 300           # kSmallReserveMib: the least reserve the engine lowers itself to
RESERVE_1X, RESERVE_FIRST, RESERVE_LATER = 700, 444, 919   # the measured presets' --vram-reserve(-later)-mib
KV_RAM_GIB_PER_1M = 10.32         # one card, "KV streaming: ... the K/V in 10.31 GiB of pinned RAM" at 1M, 5.16 at 512K, 1.29 at 128K; up to 0.8.0
                                  # 6.19 stood here, too little: one 20 GB card with 32 GB of RAM got 1M tokens and the engine did not start
OS_RAM_GIB = 4.0                  # uma_desktop_reserve: the OS, the desktop and request-time CPU work
CONV_CACHE_MIB = 8192             # the presets' --conversation-cache-mib (system RAM)
CONTEXTS = (1048576, 524288, 262144, 131072, 65536, 32768, 16384)


def gguf_bytes(quant: str) -> int:
    if quant in CUSTOM_SIZES:
        return CUSTOM_SIZES[quant][0]
    return ORCA_FILE[1] - PLE_SHARD[0] if quant == ORCA else QUANTS[quant][0]


def experts_gib(quant: str) -> float:
    """The experts of a file, from the measured Q4_K_XL figure scaled by shard 1's size."""
    return EXPERTS_GIB_Q4 * gguf_bytes(quant) / QUANTS["Q4_K_XL"][0]


def dense_gib(quant: str) -> float:
    return DENSE_GIB_Q4 * gguf_bytes(quant) / QUANTS["Q4_K_XL"][0]


def ple_gib(quant: str) -> float:
    if quant in CUSTOM_SIZES:
        return CUSTOM_SIZES[quant][1] / 2 ** 30
    return (PLE_SHARD[0] if quant == ORCA else ple(quant)[0]) / 2 ** 30


def container_gib(root: str = "/sys/fs/cgroup") -> float:
    """The RAM limit of the container this runs in (Docker, a rented PC), in GiB; infinite without one."""
    for name in ("memory.max", "memory/memory.limit_in_bytes"):
        try:
            limit = Path(root, name).read_text().strip()
        except OSError:
            continue
        if limit.isdigit():
            return int(limit) / 2 ** 30
    return float("inf")


def ram_gib() -> float:
    """Total system RAM in GiB (0: unknown)."""
    try:
        if WIN:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            m = MS()
            m.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 2 ** 30
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return min(int(line.split()[1]) / 2 ** 20, container_gib())
    except (OSError, ValueError, AttributeError):
        pass
    return 0.0


def measured_ram_gib(quant: str) -> float:
    """System RAM the measured presets were set up with in mind: the experts, the locked per-layer embeddings, the
    conversation cache and the OS (plan_any's need() with --ple-io ram, before the K/V)."""
    return experts_gib(quant) + ple_gib(quant) + CONV_CACHE_MIB / 1024 + OS_RAM_GIB


def split_points(vram: list) -> list:
    """--layer-split for cards of these sizes: the first layer of each later card, layers in proportion to VRAM
    (20 GB + 10 GB -> 26, the measured split)."""
    total, acc, ks = sum(vram), 0.0, []
    for i, v in enumerate(vram[:-1]):
        acc += v
        k = int(N_LAYER * acc / total + 1e-9)
        lo = (ks[-1] + 1) if ks else 2
        hi = N_LAYER - (len(vram) - 1 - i)
        ks.append(min(max(k, lo), hi))
    return ks


def stage_room(vis: float, layers: int, first: bool, last: bool, quant: str, mtp: bool, reserve_mib: int) -> float:
    """GiB left for one card's expert cache (the engine's sizing, with the measured fixed parts)."""
    if first and last:                                # one card: calibrated on the one-card starts (cards in total GiB)
        return (vis + GAP_GIB - SINGLE_FIXED_GIB - dense_gib(quant) + DENSE_GIB_Q4 + (0.0 if mtp else MTP_GIB)
                - reserve_mib / 1024 - LATE_GIB)
    fixed = (FIRST_FIXED_GIB if first else 0.0) + (LAST_FIXED_GIB if last else 0.0)
    if not first and not last:
        fixed = FIRST_FIXED_GIB                       # a middle card: a session and buffers like the first one
    if last and not mtp:
        fixed -= MTP_GIB
    return vis - fixed - dense_gib(quant) * layers / N_LAYER - reserve_mib / 1024 - LATE_GIB


def plan_any(cards: list, quant: str = "Q4_K_XL", context: str = "1m", ram: float = 0.0) -> dict:
    """A generated plan for [(uuid, GiB)] of any size and number.  Never refuses for VRAM; raises SystemExit only when
    the model cannot be held by VRAM and RAM together."""
    notes = []
    cards = sorted(cards, key=lambda c: -c[1])
    if len(cards) > MAX_CARDS:
        notes.append(f"the engine splits over at most {MAX_CARDS} cards: using the {MAX_CARDS} biggest")
        cards = cards[:MAX_CARDS]
    while len(cards) > 1:                                # a card that cannot hold even its layers would only slow it
        vram = [max(v - GAP_GIB, 0.1) for _, v in cards]
        ks = split_points(vram)
        bounds = [0, *ks, N_LAYER]
        rooms = [stage_room(vram[i], bounds[i + 1] - bounds[i], i == 0, i == len(cards) - 1, quant, True,
                            RESERVE_FIRST if i == 0 else RESERVE_LATER) for i in range(len(cards))]
        worst = min(range(len(cards)), key=lambda i: rooms[i])
        if rooms[worst] >= MIN_CACHE_GIB:
            break
        notes.append(f"card {cards[worst][0]} ({cards[worst][1]:.0f} GB) is too small to take a share of the layers: left out")
        cards = cards[:worst] + cards[worst + 1:]
    vram = [max(v - GAP_GIB, 0.1) for _, v in cards]
    split = split_points(vram) if len(cards) > 1 else []
    bounds = [0, *split, N_LAYER]
    if len(cards) == 1:
        reserve, reserve_later = (RESERVE_1X if vram[0] >= 15.5 else None), None   # None: the engine adapts (#496)
    else:
        reserve, reserve_later = RESERVE_FIRST, RESERVE_LATER
    rooms = lambda mtp_on: [stage_room(vram[i], bounds[i + 1] - bounds[i], i == 0, i == len(cards) - 1, quant, mtp_on,
                                       (reserve or SMALL_RESERVE_MIB) if i == 0 else (reserve_later or SMALL_RESERVE_MIB))
                            for i in range(len(cards))]
    mtp = True
    room = rooms(mtp)
    if len(cards) == 1 and min(room) < MIN_CACHE_GIB:
        mtp = False         # --spec 2 stays (a native pack needs it; it then drafts without the MTP layer, same answers)
        room = rooms(mtp)
        notes.append("small card: the MTP draft layer is left out so the model fits (same answers, slower decode)")
    if min(room) < MIN_CACHE_GIB:
        need = vram[0] + GAP_GIB + MIN_CACHE_GIB - min(room)
        if len(cards) == 1:
            raise SystemExit(f"Qwen4-35B-A3B needs about {need:.1f} GB of VRAM on one card (its dense weights, the session "
                             f"and a minimal expert cache); the biggest card here has {cards[0][1]:.1f} GB. A smaller model "
                             "fits: ./setup.sh --family qwen")
        notes.append("small cards: a shorter context and less K/V in VRAM leave the engine room for its expert cache "
                     "(it sizes the cache itself)")
    small = min(vram)
    kv_res = 20480 if small >= 9.0 else 4096          # under 9 GB: 4096 cells (measured on "8 GB")
    if min(room) < MIN_CACHE_GIB:
        kv_res = min(kv_res, 4096)
    first = vram[0]
    ctx_cap = 1048576 if first >= 15.5 else 524288 if first >= 11 else 262144 if first >= 9 else 131072
    if min(room) < MIN_CACHE_GIB:
        ctx_cap = min(ctx_cap, 131072)
    ctx = min(1048576 if context == "1m" else 524288, ctx_cap)
    # prompt chunk ceiling (--prefill auto:N and SPEEDY_PREFILL_MAX): 8192 on every card of the 8 GB class or more.
    # It is a ceiling, not an allocation: --prefill auto lends the prompt buffers from the expert cache and picks the
    # largest chunk the cache can lend (at most 85 % of its slots, 128 left; generate.cpp kAutoLendPct), so a smaller
    # card simply gets a smaller chunk; with nothing to lend the engine falls back to its own 2048-token buffers
    # (generate.cpp: "nothing to lend from").  A lone 10 GB RTX 3080, generated 256K preset: 8192 vs 2048 gave prompt
    # +78 % at 8K and +94 % at 32K and 128K, decode 116 vs 116 tok/s, 0 bad tool calls, no OOM to 128K.
    prefill_max = 8192 if small >= 7.5 else 1024
    # system RAM: the experts, the per-layer embeddings (locked, --ple-io ram), the streamed K/V and the conversation cache
    ple_io, conv = "ram", CONV_CACHE_MIB
    need = lambda c, p, cv: (experts_gib(quant) + (ple_gib(quant) if p == "ram" else 0) + KV_RAM_GIB_PER_1M * c / 1048576
                             + cv / 1024 + OS_RAM_GIB)
    if ram > 0:
        if ram + sum(vram) < experts_gib(quant) + dense_gib(quant) + OS_RAM_GIB:
            raise SystemExit(f"Qwen4-35B-A3B ({tag(quant) if quant in QUANTS else quant}) does not fit this PC at all: "
                             f"{ram:.0f} GiB RAM + {sum(vram):.0f} GiB VRAM, it needs about "
                             f"{experts_gib(quant) + dense_gib(quant) + OS_RAM_GIB:.0f} GiB; a smaller --quant fits")
        # the cheap savings first, then the context: the per-layer embeddings from the file cache (--ple-io mmap, as
        # upstream does first), only then a smaller conversation cache
        for step in ("mmap", "conv2048", "conv0"):
            if need(ctx, ple_io, conv) <= ram:
                break
            if step == "mmap":
                ple_io = "mmap"
            else:
                conv = int(step[4:])
        while need(ctx, ple_io, conv) > ram and ctx > CONTEXTS[-1]:
            ctx = CONTEXTS[CONTEXTS.index(ctx) + 1] if ctx in CONTEXTS else 524288
        if need(ctx, ple_io, conv) > ram:
            notes.append(f"system RAM is short ({ram:.0f} GiB, about {need(ctx, ple_io, conv):.0f} needed): experts are "
                         "read through the file cache, slower; more RAM or a smaller --quant helps")
        elif ple_io == "mmap" or conv < CONV_CACHE_MIB:
            notes.append(f"{ram:.0f} GiB RAM: per-layer embeddings {'from the file cache' if ple_io == 'mmap' else 'in RAM'}, "
                         f"conversation cache {conv} MiB")
    kv_res = min(kv_res, ctx)
    return {"cards": cards, "split": split, "context": ctx, "kv_resident": kv_res, "prefill_max": prefill_max,
            "reserve": reserve, "reserve_later": reserve_later, "mtp": mtp, "ple_io": ple_io, "conv_mib": conv,
            "room_gib": [round(r, 2) for r in room], "notes": notes}


def base_preset(quant: str, context: str) -> Path:
    """The closest measured preset to generate from."""
    return PRESET_ORCA if quant == ORCA else PRESET_512K if (quant in HIGH or context == "512k") else PRESET


def _set(args: list, flag: str, value) -> None:
    if flag in args:
        i = args.index(flag)
        if value is None:
            del args[i:i + 2]
        else:
            args[i + 1] = str(value)
    elif value is not None:
        args += [flag, str(value)]


def generate_preset(base: dict, p: dict) -> dict:
    """A measured preset turned into one for the plan's cards (still with its placeholders; fill_preset fills them)."""
    cfg = json.loads(json.dumps(base))
    a = cfg["args"]
    n = len(p["cards"])
    _set(a, "--layer-split", ",".join(map(str, p["split"])) if n > 1 else None)
    if n == 1 and "--trim-stage-weights" in a:
        a.remove("--trim-stage-weights")
    _set(a, "--max-context", p["context"])
    _set(a, "--kv-resident", p["kv_resident"])
    _set(a, "--vram-reserve-mib", p["reserve"])
    _set(a, "--vram-reserve-later-mib", p["reserve_later"] if n > 1 else RESERVE_LATER)
    _set(a, "--ple-io", p["ple_io"])
    _set(a, "--conversation-cache-mib", p["conv_mib"])
    _set(a, "--prefill", f"auto:{p['prefill_max']}")
    _set(a, "--expert-cache", "auto")
    if not p["mtp"]:
        _set(a, "--mtp", None)          # --spec stays: a native pack needs --spec 2 or more (the engine exits 2 without)
    cfg["env"]["SPEEDY_PREFILL_MAX"] = str(p["prefill_max"])
    cfg["env"]["CUDA_VISIBLE_DEVICES"] = ",".join(f"<GPU{i + 1}_UUID>" for i in range(n))
    cfg["log"] = re.sub(r"[^/\\]*\.log$", "strata-qwen4-35b-a3b-generated.log", cfg["log"])
    cfg["generated"] = {"cards_gib": [round(v, 1) for _, v in p["cards"]],
                        "note": "untested hardware: generated by tools/setup_qwen4.py from the measured 20 GB + 10 GB preset",
                        "conversation_cache_note": f"--conversation-cache-mib {p['conv_mib']} (system RAM): raise it if "
                                                   "you have more free RAM"}
    return cfg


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
    a_ = cfg["args"]
    want = (len(a_[a_.index("--layer-split") + 1].split(",")) + 1) if "--layer-split" in a_ else 1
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


def card_caps(cards: list) -> list:
    """[(GiB, compute capability)] of [(uuid, GiB)], 0 for a card nvidia-smi does not list (a config written for another PC)."""
    caps = caps_by_uuid()
    return [(v, caps.get(u, 0.0)) for u, v in cards]


def choose_core(asked: str, quant: str, cards: list, ram: float, plain: bool, bits: int = 6) -> engine_pick.Pick:
    """The engine for this PC.  `asked`: --core; `plain`: no option that belongs to the old engine (--build, --generate); `bits`: of the experts."""
    system = "windows" if WIN else "linux" if sys.platform.startswith("linux") else sys.platform
    seen = card_caps(cards)
    if asked == "old":
        return engine_pick.Pick("old", "asked for with --core old")
    if asked == "new":
        no = engine_pick.can_run("qwen4", quant, system)
        if no:
            raise SystemExit(f"--core new: {no}; leave --core out (or --core old)")
        pick = engine_pick.pick_engine("qwen4", quant, seen, system, ram, bits)
        return engine_pick.Pick("new", "asked for with --core new" + ("" if pick.engine == "new" else f" (note: {pick.why})"))
    if not plain:
        return engine_pick.Pick("old", "the options given are for the engine of the earlier releases")
    return engine_pick.pick_engine("qwen4", quant, seen, system, ram, bits)


def knows_new_core(engine: Path, libs: list) -> bool:
    """Has this program the new core (`speedy --engines` lists it)?"""
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([*libs, os.environ.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep))
    try:
        r = subprocess.run([str(engine), "--engines"], capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError):
        return False
    if r.returncode and "error while loading shared libraries" in r.stderr:
        raise SystemExit(f"{engine} does not start on this PC: {r.stderr.strip().splitlines()[-1].rsplit(': error while ', 1)[-1]}\n"
                         "(the ready-made engine brings its CUDA libraries along; with --engine they must be on this PC)")
    return r.returncode == 0 and "fastcore" in r.stdout


def new_core_config(context: str, plan: engine_pick.Plan, used: list, models_dir: Path, vision: bool, engine: Path, bits: int = 6) -> tuple:
    """(the config's file name, the new core's preset filled for these cards): context and split from tools/engine_pick.py; the program itself
    shortens the context when less memory is free.  --context 512k lowers it, 4x256k (two cards) takes the preset for four chats."""
    four = context == "4x256k" and len(used) > 1
    base = json.loads((PRESET_NEW_4X if four else PRESET_NEW).read_text(encoding="utf-8"))
    args = base["args"]
    tokens = 1048576 if four else min(plan.context, 524288 if context == "512k" else plan.context)
    _set(args, "--max-context", tokens)
    if plan.split:
        _set(args, "--split", plan.split)
    base["env"]["SPEEDY_FC_EXPERT_BITS"] = str(bits)
    if engine_pick.open_share(plan, bits):
        base["env"]["SPEEDY_FC_EC_OPEN"] = engine_pick.open_share(plan, bits)
    base["env"].update(engine_pick.draft_rule(plan, bits))
    base["env"].update(engine_pick.processor_helps(plan, bits))
    cfg = fill_preset(in_home(base), ROOT, models_dir, home() / "logs", [u for u, _ in used], vision, engine)
    cfg["env"]["CUDA_VISIBLE_DEVICES"] = ",".join(u for u, _ in used)   # (fill_preset counts cards by --layer-split, which this engine has not)
    if len(used) == 2 and (four or tokens == 1048576):
        name = (PRESET_NEW_4X if four else PRESET_NEW).name
    else:
        name = f"strata-qwen4-35b-a3b-{'1m' if tokens == 1048576 else f'{tokens // 1024}k'}-{len(used)}gpu-vision-fastcore.json"
    return name.replace(".json", "-4bit.json") if bits == 4 else name, cfg


def in_home(preset: dict) -> dict:
    """The programs setup installs are under home(); only in the packaged Terminal is that another folder than the scripts'."""
    if home() == ROOT:
        return preset
    return json.loads(json.dumps(preset).replace("<SPEEDY_DIR>/build", json.dumps(str(home()))[1:-1] + "/build"))


def used_mib(uuids: list) -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = [line.split(",") for line in out.splitlines() if "," in line]
    return {r[0].strip(): int(r[1]) for r in rows if r[0].strip() in uuids and r[1].strip().isdigit()}


CHECK_FILE = "qwen4-core-check.txt"       # in configs/mine: what the test of the new core found on this PC


def test_new_core(new_cfg: Path, old_cfg: Path) -> core_check.Verdict | None:
    """Run both engines on this PC (tools/core_check.py) and keep the result; None: not tried, the cards are in use."""
    uuids = json.loads(new_cfg.read_text(encoding="utf-8"))["env"]["CUDA_VISIBLE_DEVICES"].split(",")
    if any(m > 2048 for m in used_mib(uuids).values()):
        return None
    say("  testing the new core on this PC with a few questions (about 2 minutes; --no-start-check skips it) ...")
    result = core_check.compare(new_cfg, old_cfg)
    new_cfg.with_name(CHECK_FILE).write_text(core_check.report(*result), encoding="utf-8")
    return result[0]


def write_config(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    (home() / "logs").mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def start_line(cfg: Path) -> str:
    """The command that starts this config."""
    py, server = ((quote_path(sys.executable), quote_path(ROOT / "serve" / "server.py")) if CONTROL else
                  (r".venv\Scripts\python" if WIN else ".venv/bin/python", "serve/server.py"))
    return f"{py} {server} --engine speedy --config {quote_path(cfg)} --port 8080"


def make_newest(path: Path) -> None:
    """./setup.sh starts the config written last."""
    newest = max((p.stat().st_mtime_ns for p in path.parent.glob("strata-qwen4-*.json")), default=0)
    t = max(time.time_ns(), newest + 1_000_000)
    os.utime(path, ns=(t, t))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", choices=[*QUANTS, ORCA], default="Q4_K_XL",
                    help="Unsloth UD quant: Q4_K_XL (default, best answers), Q3_K_XL or Q2_K_XL (smaller download, a bit "
                         "faster); Q6_K or Q8_0 (bigger, slower, two cards, 512K); orca: OrcaRouter's abliterated model (gated on Hugging Face, two cards, 1M)")
    ap.add_argument("--context", choices=["1m", "512k", "4x256k"], default="1m",
                    help="two cards: 1M (default) or 512K tokens; 4x256k: four chats at once of up to 256K each (new core); "
                         "one card is always 512K (new core: by its memory)")
    ap.add_argument("--core", choices=engine_pick.CORES, default="auto",
                    help="new: the new core, old: the engine of the earlier releases (default: the new one where it can run, tested on this PC)")
    ap.add_argument("--fast-4bit", action="store_true", help="new core: keep the experts with 4 bits instead of 6: faster on small cards, less exact on long texts")
    ap.add_argument("--no-start-check", action="store_true", help="do not test the new core against the earlier engine at the end (about 3 minutes)")
    ap.add_argument("--models-dir", default=str(home() / "models"), help="where the files go (about 41 GB free for Q4_K_XL; 32-65 GB by --quant)")
    ap.add_argument("--gpus", help="CUDA GPU UUIDs, any number (default: every card nvidia-smi lists)")
    ap.add_argument("--vram-gb", help="with --gpus: each card's VRAM in GiB, comma-separated (or one for all)")
    ap.add_argument("--generate", action="store_true",
                    help="a generated preset over all cards even where a measured preset fits")
    ap.add_argument("--engine", help="an engine already built for the Qwen4 shape")
    ap.add_argument("--build", action="store_true", help="compile the engine even when a ready-made one fits")
    ap.add_argument("--no-vision", action="store_true", help="no picture reader")
    ap.add_argument("--reuse-from", action="append", default=[], metavar="DIR",
                    help="a folder with GGUF files already downloaded (any depth, e.g. LM Studio's): a file of the same "
                         "name, size and SHA-256 is linked instead of downloaded again (repeatable)")
    ap.add_argument("--gguf", metavar="PATH",
                    help="your own Qwen4-35B-A3B GGUF (a single file, or shard 1 of a split one): no model download; the "
                         "expert types are checked against what the engine runs")
    ap.add_argument("--ple-gguf", metavar="PATH",
                    help="with --gguf: the per-layer-embedding file (default: shard 2 next to shard 1, or the file itself)")
    ap.add_argument("--update-engine", action="store_true",
                    help="only bring the installed engine and picture reader to this Speedy version (setup.py --update "
                         "runs it): no model download, no config change")
    ap.add_argument("--dry-run", action="store_true", help="print the steps only")
    ap.add_argument("--yes", action="store_true", help="no questions")
    a = ap.parse_args(argv)
    if a.update_engine:
        return update_engine(a.dry_run)
    dry, vision = a.dry_run, not a.no_vision
    mdir = Path(a.models_dir).resolve() / "qwen4-35b-a3b"
    SEARCH_DIRS[:] = [Path(a.models_dir).resolve(), *(Path(d).expanduser().resolve() for d in a.reuse_from), hf_cache_dir()]
    py = sys.executable

    q = a.quant
    custom = ple_path = None
    if a.ple_gguf and not a.gguf:
        raise SystemExit("--ple-gguf goes with --gguf")
    if a.gguf:
        custom = Path(a.gguf).expanduser().resolve()
        if not custom.is_file():
            raise SystemExit(f"--gguf {custom}: no such file")
        check_gguf(custom)
        ple_path = find_ple(custom, a.ple_gguf)
        use_custom_gguf(custom, ple_path)
        q = CUSTOM
    orca = q == ORCA
    if orca and a.context == "512k":
        raise SystemExit("--quant orca comes as a 1M preset only")
    for given, name in ((a.context == "4x256k", "--context 4x256k"), (a.fast_4bit, "--fast-4bit")):
        if given and a.core == "old":
            raise SystemExit(f"{name} needs the new core (leave out --core old)")
    # the cards first: a PC without a usable NVIDIA card stops here, not after a 40 GB download
    cards = parse_cards(a.gpus, a.vram_gb)
    if cards is None:
        cards = gpu_list()
    if not cards:
        raise SystemExit("no NVIDIA card found (nvidia-smi did not answer): Qwen4 on Speedy needs an NVIDIA card and its "
                         "driver (nvidia-smi must work). To only write a config for other cards, pass --gpus UUID[,UUID..] "
                         "--vram-gb N[,N..]")
    if not a.engine:
        need_driver()
    ram = ram_gib()
    bits = 4 if a.fast_4bit else 6
    pick = choose_core("new" if (a.context == "4x256k" or a.fast_4bit) and a.core == "auto" else a.core, q, cards, ram,
                       not (a.build or a.generate), bits)
    if not dry:
        mroot = Path(a.models_dir).resolve()
        probe = next((d for d in (mroot, *mroot.parents) if d.exists()), mroot)
        need = need_disk_gb(q, orca, vision, mdir) + 2 + (0.8 if pick.engine == "new" else 0)
        free = shutil.disk_usage(probe).free / 1e9
        if free < need:
            raise SystemExit(f"not enough disk space under {mroot}: {free:.0f} GB free, about {need:.0f} GB needed "
                             "(model files and the pack). Free some space, or pass --models-dir on a bigger drive "
                             "(or a smaller --quant)")
    label = "OrcaRouter abliterated Mix-33G" if orca else custom.name if custom else tag(q)
    say(f"1. files ({label})")
    if custom:
        model = custom
        say(f"  your GGUF: {model} (no download; per-layer embeddings: {ple_path})")
    elif orca:
        model = mdir / "orca" / ORCA_FILE[0]
        download(hf_url(ORCA_FILE[0], ORCA_REPO, ORCA_REV), model, *ORCA_FILE[1:], dry)
    else:
        model = mdir / shard(q, 1)
        download(hf_url(shard(q, 1)), model, *QUANTS[q], dry)
        get_ple(mdir, q, dry)
    say("  MTP drafter (tuned, " + MTP_FT_REPO + ")")
    ft = get_mtp_ft(mdir, dry)
    for path, (size, digest) in FILES.items():
        if (path == VISION_FILE and not vision) or (orca and path != VISION_FILE):   # orca: its own MTP block
            continue
        if ft and path != VISION_FILE:                  # the tuned drafter replaces the stock MTP file
            continue
        dst = mdir / ("mmproj/" + path if path == VISION_FILE else path)
        download(hf_url(path), dst, size, digest, dry)

    if pick.engine == "new":
        say("  draft model of the new core (" + DFLASH_REPO + ", Apache-2.0)")
        download(hf_url("model.safetensors", DFLASH_REPO, DFLASH_REV), mdir / DFLASH_FILE[0], *DFLASH_FILE[1:], dry)

    say("2. llama.cpp (gguf-py, mtmd) at " + QWEN4_LLAMA_CPP_COMMIT[:12])
    llama = get_llama_cpp(dry)
    env = {**os.environ, "SPEEDY_GGUF_PY": str(llama / "gguf-py")}

    say("3. engine (Qwen4 shape)")
    engine = Path(a.engine) if a.engine else part_exe("engine")
    kept = []                                    # what stayed an earlier version's (an --engine of your own is never touched)
    if (not a.engine or not engine.exists()) and not refresh("engine", dry, a.build):
        kept.append("engine")
    if not a.engine:
        say("  NVIDIA cuBLAS + CUDA runtime (pip, ~0.4 GB; the engine loads them)")
        pip_cuda_libs(dry)

    say("4. pack, expert profile, MTP drafter")
    pack = mdir / ("pack-orca" if orca else custom_pack_name(model) if custom else pack_name(q))
    if not (pack / "native_experts.txt").exists():
        run([py, ROOT / "tools" / "iq_pack.py", "--gguf", model, "--compat-bf16", "--out", pack], dry, env)
    if custom and not dry:
        write_source(pack, model)
    if not (mdir / "expert-profile-40x256.bin").exists():
        run([py, ROOT / "tools" / "make_profile.py", "--no-base", "--n-layer", "40", "--n-expert", "256",
             "--out", mdir / "expert-profile-40x256.bin"], dry, env)
    mtp_src, mtp = (model, "mtp-rt-orca-q8") if orca else (mdir / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf", "mtp-rt-q8")
    if not ft and not (mdir / mtp / "experts.txt").exists():
        run([py, ROOT / "tools" / "mtp_qwen4_rt.py", "--gguf", mtp_src, "--out", mdir / mtp], dry, env)

    if vision:
        say("5. picture reader (speedy-vision, CPU)")
        if kept and part_exe("vision").exists() and not compiled_here("vision"):
            say("  kept as it is, like the engine (they come in one zip)")
        elif not refresh("vision", dry, llama=llama):
            kept.append("picture reader")

    say("6. config")
    old_context = "512k" if a.context == "512k" else "1m"
    preset, used = (None, []) if a.generate else pick_preset(cards, old_context)
    if preset is not None and 0 < ram < measured_ram_gib(q):
        say(f"  {ram:.0f} GiB RAM is less than the measured preset needs (about {measured_ram_gib(q):.0f} GiB): "
            "a preset generated for this RAM instead")
        preset, used = None, []
    if preset is PRESET_1X and (orca or q in HIGH):
        preset = None                            # no measured one-card preset for these files: generated below
    base, gen = None, None
    if preset is not None:
        if orca:
            preset = PRESET_ORCA
        elif q in HIGH:
            preset = PRESET_512K                 # smoke-tested at 512K only
        if len(cards) > len(used):
            say(f"  measured preset on {len(used)} of your {len(cards)} cards (the others are not used; --generate "
                "spreads a generated preset over all of them)")
        base = json.loads(preset.read_text(encoding="utf-8"))
    else:
        if orca and a.context == "512k":
            raise SystemExit("--quant orca comes as a 1M preset only")
        gen = plan_any(cards, q, old_context, ram)
        used = gen["cards"]
        preset = base_preset(q, old_context)
        base = generate_preset(json.loads(preset.read_text(encoding="utf-8")), gen)
        say("  NOTE: untested hardware, generated preset (from the measured 20 GB + 10 GB one): "
            + " + ".join(f"{v:.0f} GB" for _, v in used)
            + (f", layer split {','.join(map(str, gen['split']))}" if gen["split"] else ", one card")
            + f", context {gen['context'] // 1024}K, --kv-resident {gen['kv_resident']}, expert cache auto"
            + ("" if gen["mtp"] else ", MTP drafter off"))
        for n in gen["notes"]:
            say("  note: " + n)
    say(f"  preset: {preset.relative_to(ROOT)}{' (generated from it)' if gen else ''}  ({label})")
    cfg = fill_preset(in_home(base), ROOT, Path(a.models_dir).resolve(),
                      home() / "logs", [u for u, _ in used], vision, engine, q)
    set_pf_fused(cfg, compute_caps())
    if custom:
        set_model_paths(cfg, model, ple_path, pack)
    if ft:
        use_mtp_ft(cfg, Path(a.models_dir).resolve())
    libs = cuda_lib_dirs()
    if libs:                                   # first, so a toolkit of another version on the PC is not picked up
        cfg["lib_dirs"] = libs + [d for d in cfg.get("lib_dirs", []) if d not in libs]
    if gen:
        preset = preset.with_name(f"strata-qwen4-35b-a3b-generated-{len(used)}gpu-vision.json")
    sub = re.sub(r"[^a-z0-9._-]+", "-", custom.stem.lower()) if custom else q.lower()
    name = preset.name if q in ("Q4_K_XL", ORCA) else preset.name.replace("qwen4-35b-a3b-", f"qwen4-35b-a3b-{sub}-")
    out = home() / "configs" / "mine" / name
    kept_cfg = pick.engine == "new" and out.exists()             # adding the new core never changes the config you have
    if not dry and not kept_cfg:
        write_config(out, cfg)
        if pick.engine == "old":
            make_newest(out)
    say(f"  {'kept' if kept_cfg else 'would write' if dry else 'wrote'} {out}")
    say(f"  engine: {'the new core' if pick.engine == 'new' else 'the one of the earlier releases'} - {pick.why}")
    if pick.engine == "new":
        seen = card_caps(cards)
        if not dry:
            engine_pick.use_program(engine, cfg.get("lib_dirs", []))      # (the program is here now: its own plan)
        plan = engine_pick.new_core_plan(seen, bits) or engine_pick.Plan(list(range(min(2, len(cards)))), 131072, "", 0.0, False)
        if not dry and not knows_new_core(engine, cfg.get("lib_dirs", [])):
            pick = engine_pick.Pick("old", "")
            say(f"  NOTE: {engine} has no new core (it comes with the ready-made engine): the config above is used")
        else:
            nname, ncfg = new_core_config(a.context, plan, [cards[i] for i in plan.cards], Path(a.models_dir).resolve(), vision, engine, bits)
            ncfg["lib_dirs"] = cfg.get("lib_dirs", ncfg["lib_dirs"])
            nout, verdict = out.with_name(nname), None
            if a.context == "4x256k" and len(plan.cards) == 1:
                say("  NOTE: four chats at once need two cards: this config runs one chat at a time")
            if not dry:
                write_config(nout, ncfg)
                if not a.no_start_check:
                    verdict = test_new_core(nout, out)
            if verdict is not None and not verdict.new:
                pick = engine_pick.Pick("old", "")
                say(f"  The engine of the earlier releases is used: {verdict.why}.\n  ({out}; the new core's log: {ncfg['log']}; to use it "
                    f"anyway: {SETUP} --core new)")
                make_newest(out)
            else:
                if verdict is not None:
                    say(f"  {verdict.why}")
                elif not dry:
                    say(f"  NOTE: the new core was not tested here ({'--no-start-check' if a.no_start_check else 'a card is in use by another program'})."
                        f" If it fails or is slow: {SETUP} --core old")
                say(f"  {'would write' if dry else 'wrote'} {nout} (this one is used; back to the other: {SETUP} --core old)")
                out, gen = nout, None
                if not dry:
                    make_newest(out)
            if bits == 6 and engine_pick.fast_4bit_hint(seen, ram):
                say(f"  {SETUP} --fast-4bit: {engine_pick.fast_4bit_hint(seen, ram)}")
    say(f"\nStart it:\n  {'' if WIN else 'ulimit -l unlimited' + chr(10) + '  '}{start_line(out)}")
    if gen:
        say(f"  note: conversation cache {gen['conv_mib']} MiB; with more free RAM you can raise "
            "--conversation-cache-mib in the config")
    say(f"\nYour config: {out.resolve()} (start it with {'' if CONTROL else './setup.sh, or '}the command above; "
        "configs live in configs/mine/, there is no model.json)")
    if kept:
        say(f"\nWARNING: the {' and the '.join(kept)} could NOT be updated to v{speedy_version()} (the reason is above); the "
            f"old one is kept and used. To try again: {UPDATE_CMD}")
    if gen:
        say("\nTip: point an AI coding agent at this repository to tune this preset for your cards (README: "
            "\"Make it faster on your hardware\", docs/TUNING.md).")
    return 0


def _entry(argv=None) -> int:
    """main() with the network's errors said plainly (downloads resume on the next run)."""
    try:
        return main(argv)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"download failed: HTTP {e.code} for {e.url}. Run this again later; finished and partial "
                         "downloads are kept and resume") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise SystemExit(f"network problem ({getattr(e, 'reason', e)}): check the internet connection (or proxy) and run "
                         "this again; finished and partial downloads are kept and resume") from None
    except KeyboardInterrupt:
        raise SystemExit("\nstopped; run this again to go on (finished and partial downloads are kept)") from None


def venv_python() -> Path:
    return ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_venv(argv: list, script=__file__) -> None:
    """Run under the project's .venv (numpy for the pack, pip for the CUDA wheels), as ./setup.sh does: a plain
    `python3 tools/setup_qwen4.py` makes .venv if needed, installs requirements.txt into it and runs again there."""
    vpy = venv_python()
    if CONTROL or "--dry-run" in argv or os.environ.get("SPEEDY_QWEN4_NO_VENV") == "1" or Path(sys.prefix).resolve() == (ROOT / ".venv").resolve():
        return
    fix = ("python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt && "
           ".venv/bin/python tools/setup_qwen4.py ...  (or just ./setup.sh --gguf FILE)")
    try:
        if vpy.exists() and subprocess.run([str(vpy), "-m", "pip", "--version"], capture_output=True).returncode != 0:
            shutil.rmtree(ROOT / ".venv")                  # half-made by an earlier run: no pip in it
        if not vpy.exists():
            print(f"Making .venv with {sys.executable} ...", flush=True)
            subprocess.run([sys.executable, "-m", "venv", str(ROOT / ".venv")], check=True)
        print("Installing the Python packages (requirements.txt) into .venv ...", flush=True)
        subprocess.run([str(vpy), "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                        "-r", str(ROOT / "requirements.txt")], check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"could not set up .venv ({e}). Debian/Ubuntu: sudo apt install python3-venv, then run: {fix}") from None
    if os.name == "nt":
        sys.exit(subprocess.run([str(vpy), str(Path(script).resolve()), *argv]).returncode)
    os.execv(str(vpy), [str(vpy), str(Path(script).resolve()), *argv])


if __name__ == "__main__":
    ensure_venv(sys.argv[1:])
    sys.exit(_entry())
