#!/usr/bin/env python3
"""Release preflight (no CUDA): what .github/workflows/release.yml relies on, checked on every PR by ci.yml.

- the llama.cpp pin release.yml downloads equals tools/setup_qwen4.py's QWEN4_LLAMA_CPP_COMMIT (and the archive exists, --online)
- the card families / CUDA archs release.yml builds equal the ones setup.py, setup_qwen4.py and package_release.py use
- the release test packages (tools/ci/requirements-release-tests.txt) are pinned like requirements.txt
- every release zip (Linux: the one-engine zip; Windows: main + qwen4) packages (stub binaries) under the asset name the installers download, with the members they extract
- the scripts release.yml calls exist
Exit 1 with a list of problems.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS_ROOT = HERE.parents[1]            # the checkout these scripts and release.yml come from (the workflow's commit)
_ap = argparse.ArgumentParser(description="release preflight (no CUDA)")
_ap.add_argument("--src", type=Path, default=TOOLS_ROOT,
                 help="the source tree being released (an older tag's tree when release.yml rebuilds one)")
_ap.add_argument("--online", action="store_true", help="also check the pinned llama.cpp archive downloads (release.yml)")
ARGS = _ap.parse_args()
ROOT = ARGS.src.resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(HERE)]
import package_release as pr  # noqa: E402
import setup  # noqa: E402
import setup_qwen4 as sq  # noqa: E402
from serve.version import SPEEDY_VERSION  # noqa: E402

problems: list[str] = []


def check(ok: bool, msg: str) -> None:
    if not ok:
        problems.append(msg)


def pins(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*([A-Za-z0-9_.-]+)==([^\s;]+)\s*(;.*)?$", line)
        if m and not m.group(3):
            out[m.group(1).lower()] = m.group(2)
    return out


def main() -> int:
    wf = (TOOLS_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

    llama = set(re.findall(r"QWEN4_LLAMA:\s*([0-9a-f]{40})", wf))
    check(llama == {sq.QWEN4_LLAMA_CPP_COMMIT},
          f"release.yml QWEN4_LLAMA {sorted(llama)} != setup_qwen4.QWEN4_LLAMA_CPP_COMMIT {sq.QWEN4_LLAMA_CPP_COMMIT}")
    if ARGS.online:
        url = f"https://github.com/ggml-org/llama.cpp/archive/{sq.QWEN4_LLAMA_CPP_COMMIT}.zip"
        for attempt in range(4):                 # the first try and 3 retries: 5, 15, 45 s apart
            try:
                urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "speedy-ci"}), timeout=60)
                break
            except OSError as e:
                if attempt == 3:
                    problems.append(f"llama.cpp archive {url}: {e}")
                else:
                    time.sleep(5 * 3 ** attempt)

    m = re.search(r"ARCHS:\s*\$\{\{\s*fromJSON\('(\{.*?\})'\)", wf)
    check(bool(m), "release.yml: the ARCHS fromJSON map was not found")
    if m:
        wf_archs = {k: int(v) for k, v in json.loads(m.group(1)).items()}
        check(wf_archs == pr.ARCH_OF_FAMILY, f"release.yml ARCHS {wf_archs} != package_release {pr.ARCH_OF_FAMILY}")
        check({v: k for k, v in wf_archs.items()} == setup.PREBUILT_FAMILY,
              f"release.yml ARCHS {wf_archs} != setup.PREBUILT_FAMILY {setup.PREBUILT_FAMILY}")
        check({str(v): k for k, v in wf_archs.items()} == sq.FAMILY_OF_ARCH,
              f"release.yml ARCHS {wf_archs} != setup_qwen4.FAMILY_OF_ARCH {sq.FAMILY_OF_ARCH}")

    req, rel = pins(ROOT / "requirements.txt"), pins(HERE / "requirements-release-tests.txt")
    for name, ver in rel.items():
        check(req.get(name) == ver, f"requirements-release-tests.txt {name}=={ver} but requirements.txt has {req.get(name)}")

    for script in sorted(set(re.findall(r"tools/ci/[\w.-]+", wf))):
        check((TOOLS_ROOT / script).is_file(), f"release.yml calls {script}, which does not exist")

    check(bool(re.fullmatch(r"\d+\.\d+\.\d+", SPEEDY_VERSION)), f"serve/version.py SPEEDY_VERSION {SPEEDY_VERSION!r} is not X.Y.Z")
    here = "windows" if sys.platform == "win32" else "linux"
    tag = f"v{SPEEDY_VERSION}"
    with tempfile.TemporaryDirectory() as tmp:
        for osname in ("linux", "windows"):
            for fam, arch in pr.ARCH_OF_FAMILY.items():
                for kind in pr.KINDS_OF_OS[osname]:
                    out = Path(tmp) / f"{osname}-{fam}-{kind}"
                    out.mkdir()
                    for f in ("LICENSE", "NOTICE"):        # the texts come from the tested tree: the scripts' own checkout has none
                        shutil.copy(ROOT / f, out)
                    cmd = [sys.executable, str(HERE / "package_release.py"), "--kind", kind, "--os", osname,
                           "--fam", fam, "--tag", tag, "--llama", sq.QWEN4_LLAMA_CPP_COMMIT, "--stub", "--root", str(out), "--out", str(out)]
                    r = subprocess.run(cmd, capture_output=True, text=True)
                    if r.returncode:
                        problems.append(f"package_release {osname} {fam} {kind}: {r.stdout}{r.stderr}".strip())
                        continue
                    zpath = Path(r.stdout.strip().splitlines()[-1])
                    with zipfile.ZipFile(zpath) as z:
                        names = set(z.namelist())
                        for i in z.infolist():
                            if i.filename not in ("BUILD.json", "LICENSES.txt"):
                                check((i.external_attr >> 16) & 0o111 == 0o111 and i.create_system == 3,
                                      f"{zpath.name}: {i.filename} has no Unix exec bit")
                        meta = json.loads(z.read("BUILD.json"))
                    check(meta["version"] == SPEEDY_VERSION and meta["archs"] == [arch], f"{zpath.name}: BUILD.json {meta}")
                    if osname != here:
                        continue
                    exe = ".exe" if osname == "windows" else ""
                    if kind == "one":                   # both installers download it: setup.py and setup_qwen4.prebuilt
                        want = setup.prebuilt_asset({"archs": [arch]})
                        q4 = sq.RELEASE_URL.format(version=SPEEDY_VERSION, fam=fam).rsplit("/", 1)[1]
                        check(q4 == want, f"setup_qwen4 downloads {q4} but setup.py downloads {want}")
                        needed = {"speedy", "speedy-vision-qwen4"}
                        check(meta.get("one") is True and meta.get("engines") == pr.ONE_ENGINES, f"{zpath.name}: BUILD.json {meta}")
                    elif kind == "qwen4":
                        want = sq.RELEASE_URL.format(version=SPEEDY_VERSION, fam=fam).rsplit("/", 1)[1]
                        needed = {"speedy-qwen4" + exe, "speedy-vision-qwen4" + exe}   # what setup_qwen4.prebuilt extracts
                    else:
                        want = setup.prebuilt_asset({"archs": [arch]})
                        needed = {"speedy" + exe}
                    check(zpath.name == want, f"release builds {zpath.name} but the installer downloads {want}")
                    check(needed <= names, f"{zpath.name} lacks {sorted(needed - names)} (the installer extracts them)")

    for p in problems:
        print("PREFLIGHT:", p)
    print("release preflight:", "FAILED" if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
