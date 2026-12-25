#!/usr/bin/env python3
"""A new install and an update, from the finished zips of a release that is not published yet.  No card, no model.

  python tools/ci/release_trial.py --version X.Y.Z --assets DIR --previous vA.B.C --previous-assets DIR --work DIR

GitHub's releases are answered from the folders (every Python started here gets that through a sitecustomize.py); the programs, the
installer and the updaters are the real ones.  pip packages come from the internet.
1. new user: the tree's installer takes the engine from the release, and the engine lists its parts
2. git install of the previous release: its own updater, then the rollback
3. zip install of the previous release: its own updater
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
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCH = {"rtx20": "75", "rtx30": "86", "rtx40": "89", "rtx50": "120"}
OLD = "str" + "ata"                                      # the earlier name (speedy_control/oldnames.py)
SITE = '''# the releases on GitHub, answered from folders on this PC
import hashlib, io, json, os, re, urllib.error, urllib.request
DIRS, LATEST = json.loads(os.environ["TRIAL_RELEASES"]), os.environ["TRIAL_LATEST"]
real = urllib.request.urlopen
class File(io.FileIO):
    status = 200
    def __init__(s, p): super().__init__(p); s.headers = {"Content-Length": str(os.path.getsize(p))}
    def getcode(s): return 200
    def geturl(s): return s.name
    def info(s): return s.headers
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return "sha256:" + h.hexdigest()
def urlopen(req, *a, **k):
    u = req if isinstance(req, str) else req.full_url
    if not re.match(r"https://(api\\.)?github\\.com/", u): return real(req, *a, **k)
    m = re.search(r"/releases/(?:tags/(v[^/]+)|(latest))$", u)
    if m and (m.group(1) or LATEST) in DIRS:
        tag = m.group(1) or LATEST; d = DIRS[tag]
        base = "https://github.com/x/y/releases/download/" + tag + "/"
        return io.BytesIO(json.dumps({"tag_name": tag, "body": "notes", "assets": [{"name": f, "size": os.path.getsize(os.path.join(d, f)),
            "digest": sha(os.path.join(d, f)), "browser_download_url": base + f} for f in sorted(os.listdir(d)) if FAM in f or f == "SHA256SUMS"]}).encode())
    m = re.search(r"/releases/(?:download/(v[^/]+)|latest/download)/([^/]+)$", u)
    if m and (m.group(1) or LATEST) in DIRS:
        p = os.path.join(DIRS[m.group(1) or LATEST], m.group(2))
        if os.path.exists(p): return File(p)
    raise urllib.error.HTTPError(u, 404, "not in the trial's releases", {}, None)
FAM = os.environ["TRIAL_FAMILY"]
urllib.request.urlopen = urlopen
'''
INSTALL = ("import sys; sys.path[:0] = ['.', 'tools']; import setup_qwen4 as q; ok = q.prebuilt(sys.argv[1], False); "
           "q.pip_cuda_libs(False) if hasattr(q, 'pip_cuda_libs') else None; print('INSTALLED', q.part_exe('engine'), q.part_exe('vision')); sys.exit(not ok)")
LIBS = "import sys; sys.path[:0] = ['.', 'tools']; import setup_qwen4 as q; print(':'.join(map(str, q.cuda_lib_dirs())))"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Trial:
    def __init__(self, a):
        self.a, self.bad = a, 0
        self.src, self.work = a.src.resolve(), a.work.resolve()
        self.tag = f"v{a.version}"
        shutil.rmtree(self.work, ignore_errors=True)
        (self.work / "site").mkdir(parents=True)
        (self.work / "home").mkdir()
        (self.work / "site/sitecustomize.py").write_text(SITE, encoding="utf-8")
        venv.create(self.work / "venv", with_pip=True)
        self.py = str(self.work / "venv/bin/python")
        keep = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "PIP_CACHE_DIR")}
        self.env = {**keep, "HOME": str(self.work / "home"), "GIT_CONFIG_GLOBAL": "/dev/null", "PYTHONPATH": str(self.work / "site"),
                    "CUDA_VISIBLE_DEVICES": "", "TRIAL_FAMILY": a.family, "TRIAL_LATEST": self.tag,
                    "TRIAL_RELEASES": json.dumps({self.tag: str(a.assets.resolve()), a.previous: str(a.previous_assets.resolve())}),
                    "SPEEDY_QWEN4_NO_VENV": "1", OLD.upper() + "_QWEN4_NO_VENV": "1"}
        with zipfile.ZipFile(a.assets / f"speedy-linux-x64-{a.family}.zip") as z:
            self.want = {"engine": digest(z.read("speedy")), "vision": digest(z.read("speedy-vision-qwen4"))}

    def check(self, what: str, ok: bool, more: str = "") -> bool:
        print(f"{'ok  ' if ok else 'FAIL'} {what}" + (f": {more}" if more and not ok else ""), flush=True)
        self.bad += not ok
        return ok

    def git(self, *args, at=None) -> str:
        return subprocess.check_output(["git", *args], cwd=at or self.src, text=True).strip()

    def run(self, log: str, cmd: list, at: Path, env=None) -> int:
        with open(self.work / log, "w", encoding="utf-8") as f:
            return subprocess.run([str(c) for c in cmd], cwd=at, env={**self.env, **(env or {})}, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode

    def tail(self, log: str) -> str:
        return " | ".join((self.work / log).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-4:])[-500:]

    def install(self, log: str, at: Path) -> dict | None:
        rc = self.run(log, [self.py, "-c", INSTALL, ARCH[self.a.family]], at)
        m = re.search(r"^INSTALLED (\S+) (\S+)$", (self.work / log).read_text(encoding="utf-8"), re.M)
        return dict(zip(("engine", "vision"), map(Path, m.groups()))) if rc == 0 and m else None

    def runs(self, exe: Path, at: Path) -> tuple[bool, str]:
        libs = subprocess.run([self.py, "-c", LIBS], cwd=at, env=self.env, capture_output=True, text=True).stdout.strip()
        r = subprocess.run([str(exe), "--engines"], cwd=at, env={**self.env, "LD_LIBRARY_PATH": libs}, capture_output=True, text=True)
        return r.returncode == 0 and "fastcore" in r.stdout, (r.stdout + r.stderr)[-300:]

    def new_user(self) -> None:
        d = self.work / "new"
        self.git("clone", "-q", "--shared", str(self.src), str(d))
        got = self.install("new.log", d)
        if not self.check("new install: the installer takes the engine and the picture reader from the release", bool(got), self.tail("new.log")):
            return
        self.check("new install: they are the zip's", all(digest(got[p].read_bytes()) == self.want[p] for p in got))
        self.check("new install: the engine starts and lists its parts", *self.runs(got["engine"], d))
        rc = self.run("new-dry.log", [self.py, "tools/setup_qwen4.py", "--dry-run", "--gpus", "GPU-a,GPU-b", "--vram-gb", "20,10", "--engine", got["engine"],
                                      "--models-dir", self.work / "models"], d)
        self.check("new install: setup's dry run for two cards", rc == 0 and "Traceback" not in (self.work / "new-dry.log").read_text(encoding="utf-8"), self.tail("new-dry.log"))

    def git_update(self) -> None:
        prev, new, d, bare = self.git("rev-parse", self.a.previous + "^{commit}"), self.git("rev-parse", "HEAD"), self.work / "Speedy", self.work / "remote.git"
        # what GitHub will hold: main is one commit on top of the previous release
        self.git("clone", "-q", "--bare", "--shared", str(self.src), str(bare))
        for ref in self.git("for-each-ref", "--format=%(refname)", at=bare).splitlines():
            self.git("update-ref", "-d", ref, at=bare)
        who = ["-c", "user.name=trial", "-c", "user.email=trial@example.invalid"]
        squash = new if self.git("rev-parse", new + "~1") == prev else self.git(*who, "commit-tree", new + "^{tree}", "-p", prev, "-m", self.tag, at=bare)
        self.git("symbolic-ref", "HEAD", "refs/heads/main", at=bare)
        self.git("update-ref", "refs/heads/main", prev, at=bare)
        self.git("clone", "-q", "--shared", "-b", "main", str(bare), str(d))
        old = self.install("old.log", d)
        if not self.check(f"{self.a.previous}, git: its installer takes its own release", bool(old), self.tail("old.log")):
            return
        before = {p: digest(f.read_bytes()) for p, f in old.items()}
        cfg = d / f"configs/mine/{OLD}-qwen4-35b-a3b-1m-q4_k_xl.json"     # the name setup gives it
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps({"exe": str(old["engine"]), "args": [], "vision": {"exe": str(old["vision"])}}), encoding="utf-8")
        self.git("update-ref", "refs/heads/main", squash, at=bare)
        self.git("update-ref", f"refs/tags/{self.tag}", squash, at=bare)
        rc = self.run("update.log", [self.py, "serve/update.py", "--yes"], d)
        self.check(f"{self.a.previous}, git: its own updater ends with 0", rc == 0, self.tail("update.log"))
        self.check("  the files are the new release's", self.git("rev-parse", "HEAD", at=d) == squash)
        exe = {"engine": d / "build-qwen4/speedy", "vision": d / "build-vision-qwen4/bin/speedy-vision"}
        same = all(f.is_file() and digest(f.read_bytes()) == self.want[p] for p, f in exe.items())
        if self.check("  the engine and the picture reader are the new release's", same):
            self.check("  the engine starts and lists its parts", *self.runs(exe["engine"], d))
        if (d / "speedy_control/oldnames.py").is_file():
            r = subprocess.run([self.py, "-c", "import sys, json; sys.path.insert(0, '.'); from speedy_control import oldnames as o; "
                                "c = json.load(open(sys.argv[1])); print(o.exe(c['exe'])); print(o.exe(c['vision']['exe']))", str(cfg)],
                               cwd=d, env=self.env, capture_output=True, text=True)
            self.check("  the config of before leads to them", r.stdout.split() == [str(exe["engine"]), str(exe["vision"])], r.stdout + r.stderr[-300:])
        rc = self.run("rollback.log", [self.py, "serve/update.py", "--rollback", "--yes"], d)
        back = self.git("rev-parse", "HEAD", at=d) == prev and all(f.is_file() and digest(f.read_bytes()) == before[p] for p, f in old.items())
        self.check(f"  the rollback brings {self.a.previous} and its engine back", rc == 0 and back, self.tail("rollback.log"))

    def zip_update(self) -> None:
        d = self.work / "Speedy-zip"
        (d / "engine").mkdir(parents=True)
        tar = subprocess.Popen(["git", "archive", self.a.previous], cwd=self.src, stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(d)], stdin=tar.stdout, check=True)
        names = [n for n in (f"speedy-linux-x64-{self.a.family}.zip", f"{OLD}-linux-x64-{self.a.family}.zip") if (self.a.previous_assets / n).is_file()]
        with zipfile.ZipFile(self.a.previous_assets / names[0]) as z:
            z.extractall(d / "engine")
        before = {f.name: f.stat().st_size for f in (d / "engine").iterdir()}
        rc = self.run("update-zip.log", [self.py, "serve/update.py", "--yes"], d)
        self.check(f"{self.a.previous}, zip: its own updater ends with 0", rc == 0, self.tail("update-zip.log"))
        new = d / f"engine-v{self.a.version}"
        exe = next((new / n for n in ("speedy", OLD) if (new / n).is_file()), None)
        if self.check("  the new engine is beside the old one", bool(exe) and digest(exe.read_bytes()) == self.want["engine"]):
            exe.chmod(0o755)                             # updaters up to 0.7.4 lose the bit; the server puts it back (serve/server.py)
            self.check("  it starts and lists its parts", *self.runs(exe, self.work / "new"))
        self.check("  the old engine folder is untouched", before == {f.name: f.stat().st_size for f in (d / "engine").iterdir()})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", required=True)
    ap.add_argument("--src", type=Path, default=ROOT, help="the checkout that is released (its HEAD)")
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--previous", required=True, help="the release people update from: its tag, which the checkout must have")
    ap.add_argument("--previous-assets", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="emptied first")
    ap.add_argument("--family", choices=ARCH, default="rtx30")
    t = Trial(ap.parse_args())
    for part in (t.new_user, t.git_update, t.zip_update):
        try:
            part()
        except (OSError, subprocess.CalledProcessError, StopIteration, IndexError, KeyError) as e:
            t.check(part.__name__, False, repr(e))
    print(f"trial: {t.bad} failed; logs in {t.work}")
    return 1 if t.bad else 0


if __name__ == "__main__":
    sys.exit(main())
