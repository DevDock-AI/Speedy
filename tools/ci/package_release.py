#!/usr/bin/env python3
"""Packages a release engine zip: BUILD.json + the binaries, under the asset name the installers download.

Used by .github/workflows/release.yml's Package steps and, with --stub (fake binaries, no CUDA), by ci.yml's
release preflight on every PR, so a change that breaks the zip layout or its name fails the PR first.

  python tools/ci/package_release.py --kind one --os linux --fam rtx30 --tag v0.7.2 --llama <sha>
  python tools/ci/package_release.py --kind qwen4 --os windows --fam rtx30 --tag v0.7.2 --llama <sha>

Kinds: one (Linux, 0.7.2+): the one-engine speedy (engines/one: Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini,
DeepSeek-V4.1, GLM-5.3-Flash, Mistral 5 Nano, Muse Glimmer 1.5 and the new core in one executable) + the Qwen4 picture reader, as speedy-linux-x64-<family>.zip.  main / qwen4: the
separate engines (Windows, which has no one-engine build yet), speedy-<os>-x64-<family>.zip and ...-qwen4.zip.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import private_scan  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARCH_OF_FAMILY = {"rtx20": 75, "rtx30": 86, "rtx40": 89, "rtx50": 120}
# engines/one/CMakeLists.txt's parts, in its order (tools/test_release_one_zip.py compares them)
ONE_ENGINES = ["flash_next", "qwen4_35b", "inkling", "dsv41", "glm53", "mistral5", "mistral5_fast", "muse", "fastcore", "fastcore_flash_next"]
KINDS_OF_OS = {"linux": ("one",), "windows": ("main", "qwen4")}   # what release.yml builds per OS


def layout(kind: str, osname: str, new_core: bool = False) -> dict[str, str]:
    """{name in the zip: where the build leaves it}, in zip order (BUILD.json is written separately)."""
    exe = ".exe" if osname == "windows" else ""
    if kind == "one":
        return {"speedy": "build-one/speedy", "speedy-vision-qwen4": "build-vision-qwen4/bin/speedy-vision"}
    if kind == "main":
        return {f"speedy{exe}": f"build/speedy{exe}", f"speedy-inkling{exe}": f"build-inkling/speedy-inkling{exe}"}
    return {f"speedy-qwen4{exe}": f"build-qwen4/speedy{exe}",
            f"speedy-vision-qwen4{exe}": f"build-vision-qwen4/bin/speedy-vision{exe}",
            **({f"speedy-fastcore{exe}": f"build-fastcore/speedy-fastcore{exe}"} if new_core else {})}


def licences(src: Path = ROOT) -> str:
    """LICENSE, NOTICE and every licence text of code that is in the programs (MIT asks for the text in each copy); `src`: their source tree."""
    found = [src / "LICENSE", src / "NOTICE", *sorted((src / "licenses").glob("*.txt"))]
    for d in ("engines", "third_party"):
        found += sorted(p for p in (src / d).rglob("*") if p.is_file() and (p.name.upper().startswith(("LICENSE", "NOTICE")) or p.parent.name == "notices"))
    return "\n\n".join(f"===== {p.relative_to(src).as_posix()} =====\n\n{p.read_text(encoding='utf-8')}" for p in found)


def asset_name(kind: str, osname: str, fam: str) -> str:
    return f"speedy-{osname}-x64-{fam}" + ("-qwen4" if kind == "qwen4" else "") + ".zip"


def build_json(kind: str, tag: str, fam: str, llama: str | None) -> dict:
    meta = {"version": tag.lstrip("v"), "backend": "cuda", "toolkit": 13, "archs": [ARCH_OF_FAMILY[fam]],
            "ptx": False, "source": "release", "isa_floor": "avx2"}
    if kind in ("main", "one"):
        meta["vision"] = False                  # setup.py's Flash-Next image encoder is not in the zip (as before)
    if kind == "one":
        if not llama:
            sys.exit("--llama (the Qwen4 llama.cpp commit) is required for --kind one")
        meta.update({"one": True, "engines": ONE_ENGINES, "qwen4_vision": "cpu", "vision_llama_cpp": llama})
    elif kind == "qwen4":
        if not llama:
            sys.exit("--llama (the Qwen4 llama.cpp commit) is required for --kind qwen4")
        meta.update({"shape": "qwen4_35b", "vision": "cpu", "vision_llama_cpp": llama})
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["one", "main", "qwen4"], required=True)
    ap.add_argument("--os", dest="osname", choices=["linux", "windows"], required=True)
    ap.add_argument("--fam", choices=sorted(ARCH_OF_FAMILY), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--llama")
    ap.add_argument("--root", default=".", help="where the build folders are (default: the current folder)")
    ap.add_argument("--out", default=".", help="folder for the zip")
    ap.add_argument("--stub", action="store_true", help="write fake binaries first (CI dry run, no CUDA)")
    ap.add_argument("--new-core", action="store_true",
                    help="kind qwen4: with the new core's own program (Windows, once it has run on a real PC; release.yml does not use it yet)")
    ap.add_argument("--local", action="store_true", help="a package for this PC only: its program may hold the build folder's paths (names still count)")
    a = ap.parse_args()

    if a.kind == "one" and a.osname != "linux":
        sys.exit("--kind one is Linux only (the one-engine build links with GNU ld)")
    if not a.tag.startswith("v"):
        sys.exit(f"tag {a.tag!r} must start with v")
    root, out = Path(a.root), Path(a.out)
    files = layout(a.kind, a.osname, a.new_core and a.kind == "qwen4")
    pkg = out / "pkg"
    shutil.rmtree(pkg, ignore_errors=True)
    pkg.mkdir(parents=True)
    for name, src in files.items():
        p = root / src
        if a.stub:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"stub engine for the CI packaging dry run\n")
            p.chmod(0o755)
        if not p.is_file():
            sys.exit(f"missing build output {p}")
        shutil.copy2(p, pkg / name)
    (pkg / "LICENSES.txt").write_text(licences(root if (root / "LICENSE").is_file() else ROOT), encoding="utf-8")
    (pkg / "BUILD.json").write_text(json.dumps(build_json(a.kind, a.tag, a.fam, a.llama), indent=1), encoding="utf-8")

    zpath = out / asset_name(a.kind, a.osname, a.fam)
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in [*files, "BUILD.json", "LICENSES.txt"]:
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3                     # Unix: the mode below is honoured by unzip/zipfile on Linux
            info.external_attr = (0o100644 if name in ("BUILD.json", "LICENSES.txt") else 0o100755) << 16
            z.writestr(info, (pkg / name).read_bytes(), compresslevel=9)
    with zipfile.ZipFile(zpath) as z:        # read back: the members, and a BUILD.json setup can parse
        names = sorted(z.namelist())
        want = sorted([*files, "BUILD.json", "LICENSES.txt"])
        if names != want:
            sys.exit(f"{zpath.name}: members {names}, expected {want}")
        json.loads(z.read("BUILD.json"))
    # The same package under the earlier names (asset and programs): the updaters of 0.6 - 0.7 ask the release for that
    # asset and the servers of those versions start the programs by those names.  Same bytes, other names.
    old_word = "str" + "ata"                             # (as speedy_control/oldnames.py: never in one piece, see tools/dev/rename.py)

    def old_name(n: str) -> str:
        return old_word + n[len("speedy"):] if n.startswith("speedy") else n
    old_zip = out / old_name(zpath.name)
    old_zip.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath) as z, zipfile.ZipFile(old_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as o:
        for info in z.infolist():
            twin = zipfile.ZipInfo(old_name(info.filename), date_time=info.date_time)
            twin.compress_type, twin.create_system, twin.external_attr = zipfile.ZIP_DEFLATED, info.create_system, info.external_attr
            o.writestr(twin, z.read(info.filename), compresslevel=9)
    print(old_zip)
    if not a.stub and (r := private_scan.main([str(zpath)], folders=not a.local)):        # a developer's folders, and the names of SPEEDY_NAME_LIST
        return r
    print(zpath)
    return 0


if __name__ == "__main__":
    sys.exit(main())
