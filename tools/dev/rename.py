#!/usr/bin/env python3
"""tools/dev/rename.py - the old product name becomes "speedy" in every tracked file and path, except what must stay.

    python3 tools/dev/rename.py              rename the checkout this file is in (git mv + rewrite); run it again any time
    python3 tools/dev/rename.py --check      change nothing; print what is left and exit 1 if a rename is still due
    python3 tools/dev/rename.py --filter     stdin -> stdout: the same rules for a patch or any text (an upstream diff:
                                             git format-patch ... | rename.py --filter | git am)

Three word forms keep their case (lower, Capital, UPPER).  Running it twice changes nothing the second time.
What stays is listed below, each with its reason.  The compatibility code (speedy_control/oldnames.py and friends) never spells
the old name in one piece, so it passes through untouched.
"""
import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = "str" + "ata"                                   # never in one piece here either: the script may rename itself
FORMS = [(OLD.upper(), "SPEEDY"), (OLD.capitalize(), "Speedy"), (OLD, "speedy")]
ANY = re.compile(OLD, re.I)

# -- 1. whole files and folders that stay as they are (content AND path) ------------------------------------------------
KEEP_PATHS = [
    ("LICENSE", "licence text"),
    ("NOTICE", "credits the MIT licence asks for"),
    ("licenses/*", "other people's licence texts"),
    ("third_party/*", "third-party code"),
    ("CITATION.cff", "cites the upstream project by its name"),
    ("CHANGELOG.md", "the past: what earlier releases were told (old names in old entries stay true)"),
    ("bench/results/*", "measured results of the past, with the scripts and logs as they ran"),
    ("bench/prompts/*", "the standard benchmark's prompts: hashed byte for byte"),
    ("apps/host/tests/fixtures/*", "recorded web pages of other sites"),
    ("apps/host/src/locales/*", "translated sentences: checked by hand, not by a script"),
]

# -- 2. pieces of text that stay, wherever they are (masked before the rename, put back after) ---------------------------
_O = "(?i:%s)" % OLD
OWNERS = ("Niko1221|eddoursul|kuraneko1|Yasei-no-otoko|architectds|agentionai|sergqwer|Maximilian228|Hardin22|someone|"
          "%s-engine|deepseek-harness" % OLD)
KEEP_TEXT = [
    # other people's repositories, pages and Hugging Face names
    (r"(?i:%s)/[\w.-]*%s[\w.-]*" % (OWNERS, _O), "other people's repositories / Hugging Face names"),
    (r"https?://(?!github\.com/DevDock-AI|127\.|localhost|my-server|\[|[\w.-]*example\.)[^\s\"'<>)`\\]*%s[^\s\"'<>)`\\]*" % _O, "other sites' URLs"),
    (r"buymeacoffee\.com/\w+", "upstream's page"),
    (r"[\w.-]*%s[\w.-]*-(?:GGUF|NVFP4)[\w.-]*|(?:Qwen|NVFP4)[\w.-]*-%s\b" % (_O, _O), "model repository names"),
    # credits and true statements about upstream
    (r"%s-MIT(?:\.txt)?" % _O, "the upstream licence file"),
    (r"(?:[Bb]uilt on|[Ff]ork of|[Ff]rom|[Uu]pstream|[Cc]ite|with|tuned|and|[Ii]n|of|to) (?:the )?(?:<a [^>]*>)?\[?%s\b(?! (?:Terminal|data|folder))(?= ?(?:v?\d|\]|</a>|,| contributors| maintainers| fork| \(MIT| upstream|'s (?:HIP|%s-inkling|own releases)|\.$))" % (OLD.capitalize(), OLD),
     "credits: sentences about the upstream project"),
    (r"\b%s (?:contributors|maintainers|upstream|\(MIT)" % OLD.capitalize(), "credits"),
    (r"\b[Uu]pstream %s\b|(?<![\"'])\b%s v?\d+\.\d+(?:\.\d+)?\b|\b%s-\d+(?:\.|\[\.\])\d+[\w.\[\]-]*" % (_O, OLD.capitalize(), OLD.capitalize()),
     "upstream versions and installer names"),
    (r"\b%s(?:-DualGPU|Fast|-Paper)\b" % OLD.capitalize(), "other projects' names"),
    # keys and bytes inside files people already have
    (r"(?<![\w/])%s\.(?:ple|mtp|embd|serving|engine|tuning|theme|chat|apikey|lang|monitor|prefs|sessions|active-session|"
     r"config-draft|inspector-sections|remote-model|run-variant|tasks-open|touched|seg)\b(?!\.(?:py|hpp|h|cpp|js|mjs|ts)\b)" % OLD,
     "keys in model packs (GGUF metadata), result files and the browser's saved chats and settings"),
    (r"localStorage\.\w+\(\s*['\"`]%s\." % OLD, "the browser's saved chats and settings"),
    (r"[\"']%s_version[\"']" % OLD, "key in saved files"),
    (r"(?i:x-%s-[a-z-]+)" % OLD, "HTTP header names scripts may send"),
    (r"(?<![A-Za-z_])(?<!self)(?<!result)(?<!catalog)(?<!cat)(?<!data)(?<!providers)(?<!nothing)(?<!fine)(?<!Window)(?<!Browser)"
     r"(?<!Control)(?<!window)\.%s(?=[\"'`\s:;]|\)|$|, |\. )(?!\()" % OLD, "the .%s model file extension (Inkling files on disk)" % OLD),
    (r"\*\.%s\b|\w+\.%s\"" % (OLD, OLD), "the model file extension"),
    (r"%s\\\\?x00|'S', 'T', 'R', 'A', 'T', 'A'" % OLD.upper(), "magic bytes of the model file"),
    (r"%s-data\b" % _O, "the data folder people already have next to their install"),
    (r"%s\\0|%s-ARENA-SH|%s_(?:HIPBLASLT|ROCBLAS)_TUNING_V\d" % ((OLD.upper(),) * 3),
     "magic values of model files, the shared arena and saved AMD tuning tables"),
    (r"(?:(?<![\w/.-])|(?<=\\[nt]))%s-(?:ple|embd|pack|dflash2-q\d|answer|owned-launch-v\d|engine-presets-v\d|monitor-bundle|qwen38-thinking-v\d-draft\.\d)(?![\w-])" % OLD,
     "format names written into packs, drafter files and reports; the grammar rule name (same engine output)"),
    (r"(?:component:)?(?<![\w.-])%s-(?:engine|feed)(?![\w])" % OLD, "the engine package id in installed packages and run configs; the signed feed's name"),
    (r"[\"']service[\"']\)?\]?\s*(?:[:=]=?|!=|,)\s*[\"']%s[\"']" % OLD, "the health answer other programs check"),
    (r"(?<![\w])%s_(?:status|models|remove|install|start|stop|logs|benchmark|connect_info)\b(?!\.py)" % OLD,
     "MCP tool names in people's agent settings"),
    # run configs and presets keep their file names: people's start commands (llama-swap, systemd, .bat files) name them,
    # and setup tells an install's state from the names it finds
    (r"(?:(?<![\w.])|(?<=\\[nt]))%s-[^\s\"'`/,;]*\.json" % OLD, "run config and preset file names (<old>-<model>.json), and the signed feed's"),
    (r"startswith\(\s*\(?[\"']%s-(?:qwen4-)?[\"']|len\([\"']%s-\.json[\"']\)|[\"']%s-qwen4-(?=[\w({])|(?:(?<=[\"'])|(?<=[A-Za-z]/))%s-(?=[\"'])" % (OLD, OLD, OLD, OLD),
     "the same names where code builds or tests them piece by piece"),
    (r"\b[dc]\.name\.lower\(\)\.startswith\([\"']%s[\"']\)" % OLD,
     "setup's search for other installs by folder name: it never matched Speedy folders, and stays that way (it can move model files)"),
    # other words
    (r"(?i:sub%s|%sgem|(?<![\\\w])n%s\b|Unbiased%s|%ss\b|local%s|%slocal|%snetwork|%sspa)" % ((OLD,) * 9), "other words"),
    (r"%sMATHPLACEHOLDER" % OLD.upper(), "a marker that must not look like text"),
]
KEEP_RE = re.compile("|".join("(?:%s)" % p for p, _ in KEEP_TEXT), re.M)

# -- 3. old file names people call themselves: a small stand-in stays under the old name -------------------------------
#    (new path after the rename, kind).  The stand-ins are written by this script, so they are always in step.
SHIMS = [("speedy.py", "py")] + [("tools/speedy_bench.py", "py")]
SHIM_GLOBS = [("tools/speedy_*.py", "py"), ("bin/speedy", "sh"), ("bin/speedy.cmd", "cmd"), ("bin/speedy.ps1", "ps1")]


def kept_path(p: str) -> bool:
    return p == "tools/dev/rename.py" or any(fnmatch.fnmatch(p, pat) or p == pat for pat, _ in KEEP_PATHS)


def forms(s: str) -> str:
    for a, b in FORMS:
        s = s.replace(a, b)
    return ANY.sub(lambda m: "Speedy" if m.group(0)[0].isupper() else "speedy", s)     # odd cases (sTrata)


def rename_text(s: str) -> str:
    if not ANY.search(s):
        return s
    kept = []

    def mask(m):
        kept.append(m.group(0))
        return "\ue000%d\ue001" % (len(kept) - 1)
    s = KEEP_RE.sub(mask, s)
    s = forms(s)
    return re.sub("\ue000(\\d+)\ue001", lambda m: kept[int(m.group(1))], s)


def rename_path(p: str) -> str:
    if kept_path(p):
        return p
    parts = p.split("/")
    out = []
    for i, part in enumerate(parts):
        if i == len(parts) - 1 and re.match(r"(?i)%s-.*\.json(\..*)?$" % OLD, part):
            out.append(part)                                   # run configs and presets keep their file names
            continue
        keep_ext = part.lower().endswith("." + OLD)            # a model file's extension stays
        new = forms(part[:-len(OLD) - 1]) + part[-len(OLD) - 1:] if keep_ext else forms(part)
        out.append(new)
    return "/".join(out)


def old_name(new: str) -> str:
    d, _, f = new.rpartition("/")
    return (d + "/" if d else "") + f.replace("speedy", OLD, 1)


def shim_list(files):
    out = dict(SHIMS)
    for pat, kind in SHIM_GLOBS:
        for f in files:
            if fnmatch.fnmatch(f, pat) and f.count("/") == pat.count("/"):
                out[f] = kind
    return sorted(out.items())


def shim_text(new: str, kind: str) -> str:
    name = new.rpartition("/")[2]
    if kind == "py":
        return ('#!/usr/bin/env python3\n"""The earlier name of %s: runs it, so scripts that call the old name keep working."""\n'
                "import os, runpy, sys\n"
                "_new = os.path.join(os.path.dirname(os.path.abspath(__file__)), %r)\n"
                "sys.argv[0] = _new\n"
                'if __name__ == "__main__":\n'
                '    runpy.run_path(_new, run_name="__main__")\n'
                "else:                                   # imported under the old name: the same module\n"
                "    import importlib.util as _u\n"
                "    _s = _u.spec_from_file_location(__name__, _new)\n"
                "    _m = _u.module_from_spec(_s); sys.modules[__name__] = _m; _s.loader.exec_module(_m)\n") % (name, name)
    if kind == "sh":
        return ("#!/bin/sh\n# The earlier name of %s: runs it.\n"
                'self=$0\nwhile [ -L "$self" ]; do d=$(CDPATH= cd -- "$(dirname -- "$self")" && pwd -P); t=$(readlink "$self"); '
                'case $t in /*) self=$t ;; *) self=$d/$t ;; esac; done\n'
                'exec "$(CDPATH= cd -- "$(dirname -- "$self")" && pwd -P)/%s" "$@"\n') % (name, name)
    if kind == "cmd":
        return '@echo off\r\nrem The earlier name of %s: runs it.\r\ncall "%%~dp0%s" %%*\r\nexit /b %%ERRORLEVEL%%\r\n' % (name, name)
    if kind == "ps1":
        return "# The earlier name of %s: runs it.\n& (Join-Path $PSScriptRoot '%s') @args\nexit $LASTEXITCODE\n" % (name, name)
    raise ValueError(kind)


def git(*a, root=ROOT, **kw):
    return subprocess.run(["git", *a], cwd=root, check=True, text=True, stdout=subprocess.PIPE, **kw).stdout


def tracked(root=ROOT):
    return [p for p in git("ls-files", "-z", root=root).split("\0") if p]


def run(root=ROOT, check=False) -> int:
    files = tracked(root)
    known_shims = {o for o in (old_name(n) for n, _ in shim_list([rename_path(f) for f in files] + files))
                   if (root / o).is_file() and b"The earlier name of" in (root / o).read_bytes()[:300]}
    moves, edits, left = [], 0, 0
    for p in files:
        if kept_path(p) or p in known_shims:
            continue
        q = rename_path(p)
        if q != p:
            moves.append((p, q))
    targets = {}
    for p, q in moves:
        if q in targets or ((root / q).exists() and q not in {a for a, _ in moves} and q.lower() != p.lower()):
            sys.exit(f"rename.py: {p} -> {q} would land on a file that is there ({targets.get(q, q)}): nothing changed")
        targets[q] = p
    if check:
        for p, q in moves[:20]:
            print(f"path  {p} -> {q}")
    else:
        # deepest first is not needed for files; folders follow their files
        for p, q in moves:
            (root / q).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "mv", "-k", p, q], cwd=root, check=True)
    for p in (tracked(root) if not check else files):
        if kept_path(p) or p in known_shims:
            continue
        f = root / p
        if f.is_symlink() or not f.is_file():
            continue
        raw = f.read_bytes()
        if b"\0" in raw[:8192] or not re.search(OLD.encode(), raw, re.I):
            continue
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            s = raw.decode("latin-1")
            enc = "latin-1"
        else:
            enc = "utf-8"
        t = rename_text(s)
        left += len(ANY.findall(t))
        if t != s:
            edits += 1
            if check:
                if edits <= 20:
                    print(f"text  {p}")
            else:
                f.write_bytes(t.encode(enc))
    shims = 0
    if not check:
        now = tracked(root)
        for new, kind in shim_list(now):
            if not (root / new).exists():
                continue
            old = root / old_name(new)
            text = shim_text(new, kind)
            if not old.exists() or old.read_bytes() != text.encode():
                old.write_bytes(text.encode())
                if kind in ("py", "sh"):
                    old.chmod(0o755)
                shims += 1
            subprocess.run(["git", "add", "-f", str(old.relative_to(root))], cwd=root, check=True)
    print(f"rename.py: {len(moves)} paths, {edits} files rewritten, {shims} stand-ins written, "
          f"{left} kept mentions in rewritten files" + (" (check only)" if check else ""))
    return 1 if check and (moves or edits) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--filter", action="store_true")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--list-kept", action="store_true", help="print the exception list with reasons")
    a = ap.parse_args(argv)
    if a.list_kept:
        for pat, why in KEEP_PATHS:
            print(f"path  {pat:32} {why}")
        for pat, why in KEEP_TEXT:
            print(f"text  {why}")
        return 0
    if a.filter:
        out, keep = [], False
        for line in sys.stdin.read().splitlines(keepends=True):
            h = re.match(r"diff --git a/(\S+) b/", line)
            if h:
                keep = kept_path(h.group(1))
            if keep:
                out.append(line)
                continue
            m = re.match(r"(diff --git a/)(\S+)( b/)(\S+)(\s*)$|((?:---|\+\+\+) [ab]/)(\S+)(\s*)$|(rename (?:from|to) )(\S+)(\s*)$", line)
            if m and m.group(1):
                line = m.group(1) + rename_path(m.group(2)) + m.group(3) + rename_path(m.group(4)) + m.group(5)
            elif m and m.group(6):
                line = m.group(6) + rename_path(m.group(7)) + m.group(8)
            elif m and m.group(9):
                line = m.group(9) + rename_path(m.group(10)) + m.group(11)
            else:
                line = rename_text(line)
            out.append(line)
        sys.stdout.write("".join(out))
        return 0
    return run(Path(a.root), a.check)


if __name__ == "__main__":
    sys.exit(main())
