#!/usr/bin/env python3
"""Looks for a developer's own folders, and for names that must not be published, in the tracked files and in built files.

  python tools/ci/private_scan.py [FILE|ZIP ...]        the tracked files, and these (a zip: its members)

Folders are searched always. The names are not in the repository: SPEEDY_NAME_LIST names a text file outside of it, one
regular expression a line (case is ignored); without it only the folders are searched, and the last line says so.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = rb"/srv/(?:projects|models|private|backups)\b|/mnt/(?:hdd|win)\b|/root/(?!\.cache/)[A-Za-z0-9._-]+/"
SKIP = ("bench/results/",)                      # results of other people's machines, as they sent them
THIS = "tools/ci/private_scan.py"


def names() -> list[bytes]:
    f = os.environ.get("SPEEDY_NAME_LIST")
    return [x.strip().encode() for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()] if f else []


def pattern(words: list[bytes]) -> re.Pattern:
    return re.compile(b"|".join([rb"(?P<folder>" + FOLDERS + rb")", *(rb"(?i:" + w + rb")" for w in words)]))


def hits(data: bytes, rx: re.Pattern, folders: bool = True) -> list[str]:
    return [f"{data.count(bytes([10]), 0, m.start()) + 1}: {data[max(0, m.start() - 30):m.end() + 40]!r}" for m in rx.finditer(data)
            if folders or m.lastgroup != "folder"]


def tracked(rx: re.Pattern) -> list[str]:
    out = []
    for f in subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).split(b"\0"):
        f = f.decode()
        p = ROOT / f
        if not f or f == THIS or not p.is_file():
            continue
        rows = hits(p.read_bytes(), rx, not f.startswith(SKIP)) + ([f"the file's name: {f}"] if rx.search(f.encode()) else [])
        out += [f"{f}:{r}" for r in rows]
    return out


def built(path: Path, rx: re.Pattern, folders: bool = True) -> list[str]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return [f"{path.name}/{n}: {r}" for n in z.namelist() for r in hits(z.read(n), rx, folders)]
    return [f"{path.name}: {r}" for r in hits(path.read_bytes(), rx, folders)]


def main(files: list[str], folders: bool = True) -> int:
    """folders=False: folders in the built files do not count."""
    words = names()
    rx = pattern(words)
    found = tracked(rx) + [r for f in files for r in built(Path(f), rx, folders)]
    print("\n".join(found[:60]))
    print(f"private scan: {len(found)} found; {len(words)} names" + ("" if words else " (SPEEDY_NAME_LIST is not set: folders only)"))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
