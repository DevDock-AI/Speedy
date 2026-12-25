#!/usr/bin/env python3
"""The way from a finished branch to a published release, as one command.  Without --go nothing is written to GitHub.

  python tools/ci/release.py X.Y.Z @settings.txt              every quick check, what GitHub holds, and what each step would do
  python tools/ci/release.py X.Y.Z @settings.txt --long       also the long local steps that have not passed yet for this state of the tree
  python tools/ci/release.py X.Y.Z @settings.txt --go STEP    this one step on GitHub, if everything before it is in order

Run it again after every step: it looks at the tree and at GitHub each time, so it goes on where it stopped.  Only the results of the long
steps are kept (--work), each for the exact files it ran on; another commit or another zip makes them open again.

settings.txt holds one option a line (--work /some/folder); paths and names of one PC belong there, never in the repository.
Local steps:  tree version changelog notes names commits workflow | long: ci suites zips trial
GitHub steps: hold branch pr checks merge tag draft sums publish verify resume       (checks, sums and verify only read)

A fault stops every later --go.  A person can take one over with --accept 'the text of the fault as printed'; it stays in the output.
Not for ci, suites and trial: they have to pass.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True                          # the tree stays as it is
import workflow_jobs  # noqa: E402

AUTHOR = "DevDock <devdock.ai@gmail.com>"
TRAILER = re.compile(r"^\s*[\w-]+-(?:by|session):\s|generated (?:with|by) \[", re.I | re.M)
ENGINE_FILES = ("CMakeLists.txt", "cmake", "engines", "include", "src", "third_party", "tools/one", "tools/vision")
LONG = {"ci": "CI's Linux jobs in containers, an hour or more", "suites": "about 20 minutes", "zips": "reads every zip, minutes", "trial": "installs from the zips, minutes"}
WRITES = ("hold", "branch", "pr", "merge", "tag", "draft", "publish", "resume")
OLD = "str" + "ata"                                      # the earlier name (speedy_control/oldnames.py)


class Fault(Exception):
    """One or more things that are wrong: the arguments, one line each."""


class Open(Exception):
    """Not done yet: what is missing, or what --go would do."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Release:
    def __init__(self, a):
        self.a, self.src, self.work = a, a.src.resolve(), a.work.resolve()
        self.version, self.tag, self.repo = a.version, f"v{a.version}", a.repo
        self.work.mkdir(parents=True, exist_ok=True)
        self.head, self.tree = self.git("rev-parse", "HEAD"), self.git("rev-parse", "HEAD^{tree}")
        self.remote_branch = a.remote_branch or f"release/{a.version}"
        self.title = self.body = ""
        self.cache: dict = {}
        self.results = self.work / "results.json"

    # -- helpers ------------------------------------------------------------------------------------------------
    def git(self, *args, check=True, at=None) -> str:
        r = subprocess.run(["git", *args], cwd=at or self.src, capture_output=True, text=True)
        if check and r.returncode:
            raise Fault(f"git {' '.join(args[:3])}: {r.stderr.strip()[-300:]}")
        return r.stdout.strip()

    def module(self, name: str):
        """tools/ci/<name>.py of the tree that is released."""
        spec = importlib.util.spec_from_file_location(name, self.src / f"tools/ci/{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def text(self, path: str) -> str:
        f = self.src / path
        if not f.is_file():
            raise Fault(f"{path} is not in the tree")
        return f.read_text(encoding="utf-8")

    def get(self, path: str, missing=None):
        """Reads from GitHub. `missing`: the answer when it does not exist (None: a fault)."""
        r = subprocess.run([self.a.gh, "api", "-X", "GET", f"repos/{self.repo}/{path}"], capture_output=True, text=True)
        if r.returncode:
            if missing is not None and "404" in r.stderr + r.stdout:
                return missing
            raise Fault(f"GitHub, GET {path.split('?')[0]}: {r.stderr.strip()[-200:]}")
        return json.loads(r.stdout or "null")

    def write(self, step: str, cmd: list, body: dict | None = None) -> str:
        """The only place that writes to GitHub: prints the command; runs it when --go names this step."""
        shown = " ".join(shlex.quote(str(c)) for c in cmd)
        if body is not None:
            shown += "  with " + json.dumps({k: f"<the release text, {len(v)} characters>" if k == "body" else v for k, v in body.items()})
        go = self.a.go == step
        print(f"         {'doing' if go else 'would do'}: {shown}", flush=True)
        if not go:
            return ""
        r = subprocess.run([str(c) for c in cmd], cwd=self.src, input=None if body is None else json.dumps(body), capture_output=True, text=True)
        if r.returncode:
            raise Fault(f"GitHub did not take it: {(r.stderr or r.stdout).strip()[-400:]}")
        self.cache.clear()
        return r.stdout

    def api(self, step: str, method: str, path: str, body: dict | None = None) -> str:
        cmd = [self.a.gh, "api", "-X", method, f"repos/{self.repo}/{path}"]
        return self.write(step, cmd + (["--input", "-"] if body is not None else []), body)

    def once(self, key: str, make):
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]

    # -- what GitHub holds --------------------------------------------------------------------------------------
    def main_tip(self) -> str:
        return self.once("main", lambda: self.get("git/ref/heads/main")["object"]["sha"])

    def tree_of(self, sha: str) -> str:
        return self.once("tree " + sha, lambda: self.get(f"git/commits/{sha}")["tree"]["sha"])

    def tag_commit(self) -> str:
        """The commit of the release's tag, or ""."""
        def look():
            for r in self.get(f"git/matching-refs/tags/{self.tag}", missing=[]):
                if r["ref"] == f"refs/tags/{self.tag}":
                    o = r["object"]
                    return o["sha"] if o["type"] == "commit" else self.get(f"git/tags/{o['sha']}")["object"]["sha"]
            return ""
        return self.once("tag", look)

    def branch_tip(self) -> str:
        return self.once("branch", lambda: next((r["object"]["sha"] for r in self.get(f"git/matching-refs/heads/{self.remote_branch}", missing=[])
                                                 if r["ref"] == f"refs/heads/{self.remote_branch}"), ""))

    def pull(self) -> dict:
        """The pull request of this release (open or merged), or {}."""
        def look():
            rows = self.get(f"pulls?state=all&per_page=50&head={self.repo.split('/')[0]}:{self.remote_branch}", missing=[])
            rows = [p for p in rows if p["head"]["ref"] == self.remote_branch and p["base"]["ref"] == "main" and (p["state"] == "open" or p.get("merged_at"))]
            return next((p for p in rows if p["state"] == "open" or self.tree_of(p["merge_commit_sha"]) == self.tree), {})
        return self.once("pull", look)

    def merged(self) -> str:
        """The commit on main that holds exactly this tree, or ""."""
        if self.tree_of(self.main_tip()) == self.tree:
            return self.main_tip()
        p = self.pull()
        return p["merge_commit_sha"] if p.get("merged_at") else ""

    def release(self) -> dict:
        """The release or its draft.  A draft can carry the tag name 'untagged-...': then it is known by its title."""
        def look():
            rows = self.get("releases?per_page=100", missing=[])
            return next((r for r in rows if r["tag_name"] == self.tag), None) or next(
                (r for r in rows if r["draft"] and (r["name"] == self.title or self.version in (r["name"] or ""))), {})
        return self.once("release", look)

    def published(self) -> bool:
        r = self.release()
        return bool(r) and not r["draft"]

    # -- local, quick -------------------------------------------------------------------------------------------
    def tree_step(self) -> str:
        bad = []
        if dirty := self.git("status", "--porcelain"):
            bad.append(f"the tree is not clean: {len(dirty.splitlines())} files, first {dirty.splitlines()[0].strip()}")
        now = self.git("symbolic-ref", "--short", "-q", "HEAD", check=False) or "no branch"
        if now != self.a.branch:
            bad.append(f"on {now}, the release is made from {self.a.branch}")
        tip = self.main_tip()
        if self.merged():
            pass
        elif self.git("cat-file", "-t", tip, check=False) != "commit":
            bad.append(f"GitHub's main {tip[:9]} is not known here: git fetch first")
        elif subprocess.run(["git", "merge-base", "--is-ancestor", tip, "HEAD"], cwd=self.src).returncode:
            bad.append(f"GitHub's main {tip[:9]} is not in this branch: publishing would undo what it holds")
        if bad:
            raise Fault(*bad)
        return f"clean, {now} at {self.head[:9]}, " + (f"on main as {self.merged()[:9]}" if self.merged() else f"on top of main {tip[:9]}")

    def version_step(self) -> str:
        bad = []
        m = re.search(r'^SPEEDY_VERSION = "([^"]+)"', self.text("serve/version.py"), re.M)
        found = {"serve/version.py": m and m.group(1)}
        m = re.search(r"^## Speedy (\d+\.\d+\.\d+)", self.text("CHANGELOG.md"), re.M)
        found["CHANGELOG.md, newest entry"] = m and m.group(1)
        bad += [f"{k} says {v}, not {self.version}" for k, v in found.items() if v != self.version]
        numbers = [tuple(map(int, t[1:].split("."))) for t in self.once("tags", lambda: [
            r["ref"].rsplit("/", 1)[1] for r in self.get("git/matching-refs/tags/v", missing=[])]) if re.fullmatch(r"v\d+\.\d+\.\d+", t)]
        mine = tuple(map(int, self.version.split(".")))
        if self.tag_commit() and self.tree_of(self.tag_commit()) != self.tree:
            bad.append(f"{self.tag} exists on GitHub already, with other files")
        elif newer := [n for n in numbers if n > mine]:
            bad.append(f"GitHub has a newer version already: v{'.'.join(map(str, max(newer)))}")
        if bad:
            raise Fault(*bad)
        return ", ".join(found) + f": {self.version}"

    def changelog_step(self) -> str:
        m = re.search(rf"^## (Speedy {re.escape(self.version)}: (.+?)) \((\d{{4}}-\d\d-\d\d)\)\n(.*?)(?=^## |\Z)", self.text("CHANGELOG.md"), re.M | re.S)
        if not m:
            raise Fault(f"CHANGELOG.md has no entry '## Speedy {self.version}: title (YYYY-MM-DD)'")
        self.title = m.group(1)
        points = len(re.findall(r"^- ", m.group(4), re.M))
        if not points:
            raise Fault("the changelog entry is empty")
        if re.search(r"\b(?:TODO|TBD|FIXME|XXX)\b", m.group(4)):
            raise Fault("the changelog entry has an open TODO")
        return f"{self.title} ({m.group(3)}), {points} points"

    def notes_step(self) -> str:
        if not self.a.notes:
            raise Open("--notes FILE: the text of the release page and the pull request, approved by a person")
        self.body = self.a.notes.read_text(encoding="utf-8").strip()
        if not self.body or re.search(r"\b(?:TODO|TBD|FIXME|XXX)\b", self.body) or TRAILER.search(self.body):
            raise Fault("the release text is empty, has an open TODO or a trailer")
        other = sorted({v for v in re.findall(r"releases/download/v(\d+\.\d+\.\d+)/", self.body) if v != self.version})
        if other:
            raise Fault(f"the release text links to downloads of {', '.join(other)}")
        return f"{len(self.body)} characters"

    def scan(self):
        s = self.module("private_scan")
        if self.a.name_list:
            os.environ["SPEEDY_NAME_LIST"] = str(self.a.name_list)
        words = s.names()
        if not words:
            raise Fault("the list of private names is missing or empty: --name-list FILE")
        return s, s.pattern(words), len(words)

    def names_step(self) -> str:
        """Places only, never the words or the text around them."""
        s, rx, n = self.scan()
        where = []
        for f in filter(None, self.git("ls-files", "-z").split("\0")):
            p = self.src / f
            if f == s.THIS or not p.is_file():
                continue
            if rx.search(f.encode()):
                where.append("a file's own name")
            where += [f"{f}:{h.split(':', 1)[0]}" for h in s.hits(p.read_bytes(), rx, not f.startswith(s.SKIP))]
        for what, text in (("the title", self.title), ("the release text", self.body), ("the branch name", self.remote_branch)):
            where += [f"{what}, line {h.split(':', 1)[0]}" for h in s.hits(text.encode(), rx)]
        if where:
            raise Fault(f"{len(where)} private names or folders: {', '.join(where[:20])}")
        return f"0 found in the files, title and text; {n} names, and the folders"

    def commits_step(self) -> str:
        if self.merged():
            rows = [self.get(f"git/commits/{self.merged()}")]
            rows = [(r["sha"], f"{r['author']['name']} <{r['author']['email']}>", r["message"]) for r in rows]
        else:
            raw = self.git("log", "--format=%H%x1f%an <%ae>%x1f%cn <%ce>%x1f%B%x1e", f"{self.main_tip()}..HEAD")
            rows = []
            for r in filter(None, map(str.strip, raw.split("\x1e"))):
                sha, author, committer, message = r.split("\x1f")
                rows.append((sha, author if author == committer else f"{author}, committed by {committer}", message))
        bad = [f"commit {s[:9]} is by {who}" for s, who, _ in rows if who != self.a.author]
        bad += [f"commit {s[:9]} has a trailer" for s, _, msg in rows if TRAILER.search(msg)]
        if bad:
            raise Fault(*bad)
        return f"{len(rows)} commits, all by {self.a.author}, no trailers"

    def workflow_step(self) -> str:
        """What a push would find out an hour later: the workflow against the tree, by reading."""
        wf = self.text(".github/workflows/ci.yml")
        bad, note = [], []
        jobs = workflow_jobs.jobs(self.src / ".github/workflows/ci.yml")
        for j in jobs:
            if j["linux"]:
                workflow_jobs.steps(j)                   # an error here: a step that cannot be run on this PC
            for s in j["job"]["steps"]:
                for line in str(s.get("run", "")).splitlines():
                    if "-DSPEEDY_BUILD_TESTS=ON" in line and "-DSPEEDY_BUILD_CONVERSATION_TESTS=ON" not in line:
                        (bad if j["linux"] else note).append(f"ci.yml, {j['name']}: tests are built without -DSPEEDY_BUILD_CONVERSATION_TESTS=ON, about 30 would be left out silently")
        m = re.search(r"^set\(_parts ([\w ]+)\)", self.text("engines/one/CMakeLists.txt"), re.M)
        parts = set(m.group(1).split()) if m else set()
        known = set(re.findall(r"\bspeedy_entry_(\w+)", wf))
        if not parts:
            bad.append("engines/one/CMakeLists.txt: the list of parts was not found")
        bad += [f"ci.yml does not know the engine part {p}: its symbol check would fail on speedy_entry_{p}" for p in sorted(parts - known)]
        bad += [f"ci.yml expects speedy_entry_{p}, there is no such engine part" for p in sorted(known - parts)]
        bad += self.toolkit_names()
        r = subprocess.run([self.a.python, "tools/ci/release_preflight.py"], cwd=self.src, capture_output=True, text=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        if r.returncode:
            bad.append("release_preflight.py: " + " | ".join((r.stdout + r.stderr).strip().splitlines()[-4:]))
        for x in dict.fromkeys(note):
            print(f"         note: {x}")
        if bad:
            raise Fault(*bad)
        return f"{len(jobs)} jobs, {len(parts)} engine parts known, preflight ok"

    def toolkit_names(self) -> list[str]:
        """CUDA names in our code that this PC's newer toolkit has and the one of the CI does not."""
        rx = r"\b(?:CU_|CUDA_|cu|cuda)[A-Za-z0-9_]+\b"
        cache = self.work / ("names-" + re.sub(r"[^\w.]+", "_", workflow_jobs.IMAGE) + ".txt")
        if not cache.is_file():
            r = subprocess.run(["docker", "run", "--rm", "--network", "none", "-e", "NVIDIA_VISIBLE_DEVICES=void", "--entrypoint", "sh", workflow_jobs.IMAGE, "-c",
                                "find -L /usr/local/cuda/include -name 'cu*.h' -exec cat {} +"], capture_output=True, text=True, errors="replace")
            if r.returncode:
                return [f"the names of the CI's CUDA could not be read from {workflow_jobs.IMAGE}: {r.stderr.strip()[-200:]}"]
            cache.write_text("\n".join(sorted(set(re.findall(rx, r.stdout)))), encoding="utf-8")
        old = set(cache.read_text(encoding="utf-8").split())
        new = {n for f in self.a.cuda_include.rglob("cu*.h") for n in re.findall(rx, f.read_text(encoding="utf-8", errors="replace"))}
        if not new:
            return [f"no CUDA headers in {self.a.cuda_include} to compare with: --cuda-include"]
        out = {}
        files = self.git("ls-files", "--", *[f"{d}/**.{e}" for d in ("src", "engines", "include") for e in ("h", "hpp", "cuh", "cu", "cpp", "inc")])
        for f in files.splitlines():
            if "/hip_compat/" in f:                          # defines CUDA's names itself, for AMD
                continue
            code = re.sub(r"""//[^\n]*|/\*.*?\*/|'"'|"(?:\\.|[^"\\\n])*\"""", lambda m: "\n" * m.group().count("\n"), (self.src / f).read_text(encoding="utf-8", errors="replace"), flags=re.S)
            for i, line in enumerate(code.splitlines(), 1):
                for n in re.findall(rx, line):
                    if n not in old and (n in new or n.startswith("CU_")):
                        out.setdefault(n, f"{f}:{i}")
        return [f"{where}: {n} is not in the CUDA of {workflow_jobs.IMAGE}" for n, where in out.items()]

    # -- local, long --------------------------------------------------------------------------------------------
    def kept(self) -> dict:
        try:
            return json.loads(self.results.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def long(self, step: str, key: str, make) -> str:
        """The result kept for exactly this key, or a new run (--long)."""
        k = f"{step} {key}"
        if k in self.kept():
            r = self.kept()[k]
            return f"{r['line']} (passed {r['at']})"
        if not self.a.long:
            raise Open(f"not run for this state: --long ({LONG[step.split('/')[0]]})")
        line = make()
        self.results.write_text(json.dumps({**self.kept(), k: {"line": line, "at": time.strftime("%Y-%m-%d %H:%M")}}, indent=1), encoding="utf-8")
        return line

    def ci_step(self) -> str:
        folder, bad, todo, done = self.work / "ci", [], [], 0
        folder.mkdir(exist_ok=True)
        for j in [j for j in workflow_jobs.jobs(self.src / ".github/workflows/ci.yml") if j["linux"]]:
            def one(j=j):
                ok, line = workflow_jobs.run(j, self.src, folder, self.a.cpus, say=lambda s: print("       " + s, flush=True))
                if not ok:
                    raise Fault(line)
                return line
            try:
                print("         " + self.long(f"ci/{j['id']}", self.tree, one), flush=True)
                done += 1
            except Fault as e:
                bad += e.args
            except Open:
                todo.append(j["id"])
        if bad:
            raise Fault(*bad)
        if todo:
            raise Open(f"{done} jobs passed, not run for this state: {', '.join(todo)}: --long ({LONG['ci']})")
        return f"{done} Linux jobs passed"

    def suites_step(self) -> str:
        def go():
            copy = self.work / "suites-tree"
            subprocess.run(["rm", "-rf", str(copy)], check=True)
            self.git("clone", "-q", "--shared", str(self.src), str(copy))
            if not (copy / "tools/ci/suites.sh").is_file():
                raise Fault("tools/ci/suites.sh is not in the tree")
            r = subprocess.run(["bash", "tools/ci/suites.sh", str(self.work / "suites-logs")], cwd=copy, capture_output=True, text=True,
                               env={**os.environ, "PYTHON": self.a.python})
            lines = r.stdout.strip().splitlines()
            if r.returncode:
                raise Fault("suites: " + " | ".join(x for x in lines if "FAILED" in x or x.startswith(("FAIL", "ERROR", "not ok")))[-600:])
            subprocess.run(["rm", "-rf", str(copy)], check=True)
            return "; ".join(re.sub(r"\s+", " ", x) for x in lines if not x.startswith("logs:"))
        return self.long("suites", self.tree, go)

    def expected(self) -> dict[str, tuple[str, str, str]]:
        """{zip: (kind, system, family)} of a release, new names."""
        pr = self.module("package_release")
        return {pr.asset_name(k, o, f): (k, o, f) for o, kinds in pr.KINDS_OF_OS.items() for k in kinds for f in pr.ARCH_OF_FAMILY}

    def downloads(self) -> dict[str, dict]:
        """{name: size, sha256} of everything the release page gets, from the folder; the sums are kept with the files' times."""
        d = self.a.assets
        if not d:
            raise Open("--assets DIR: the finished zips of GitHub's build")
        want = {n for z in self.expected() for n in (z, OLD + z[len("speedy"):])}
        have = {f.name for f in d.iterdir()} - {"SHA256SUMS"}
        bad = [f"missing in the downloads: {n}" for n in sorted(want - have)] + [f"not a download of this release: {n}" for n in sorted(have - want)]
        if bad:
            raise Fault(*bad)
        store = self.work / "sums.json"
        known = json.loads(store.read_text()) if store.is_file() else {}
        out = {}
        for n in sorted(want):
            st = (d / n).stat()
            key = f"{(d / n).resolve()} {st.st_size} {st.st_mtime_ns}"
            known.setdefault(key, None)
            known[key] = known[key] or sha256(d / n)
            out[n] = {"size": st.st_size, "sha256": known[key], "path": str(d / n)}
        store.write_text(json.dumps(known), encoding="utf-8")
        text = "".join(f"{v['sha256']}  {n}\n" for n, v in out.items())
        sums = d / "SHA256SUMS"
        if sums.is_file():
            if dict(reversed(x.split()) for x in sums.read_text().splitlines()) != {n: v["sha256"] for n, v in out.items()}:
                raise Fault("SHA256SUMS does not fit the zips beside it")
        else:
            sums = self.work / "SHA256SUMS"
            sums.write_text(text, encoding="utf-8")
        out["SHA256SUMS"] = {"size": sums.stat().st_size, "sha256": sha256(sums), "path": str(sums)}
        return out

    def zips_key(self) -> str:
        return hashlib.sha256(json.dumps({n: v["sha256"] for n, v in self.downloads().items()}).encode()).hexdigest()[:16]

    def zips_step(self) -> str:
        key = f"{self.tree} {self.zips_key()} {self.a.built_from}"

        def go():
            bad = []
            pr, (s, rx, _) = self.module("package_release"), self.scan()
            llama = re.search(r'^QWEN4_LLAMA_CPP_COMMIT = "(\w+)"', self.text("tools/setup_qwen4.py"), re.M).group(1)
            if not self.a.built_from:
                bad.append("--built-from COMMIT: the source the zips were built from (ref of the build runs)")
            else:
                changed = self.git("diff", "--name-only", self.a.built_from, "HEAD", "--", *ENGINE_FILES).splitlines()
                bad += [f"changed after the zips were built: {f}" for f in changed]
            for name, (kind, osname, fam) in self.expected().items():
                with zipfile.ZipFile(self.a.assets / name) as z, zipfile.ZipFile(self.a.assets / (OLD + name[len("speedy"):])) as o:
                    files = {i.filename: i for i in z.infolist()}
                    if broken := z.testzip():
                        bad.append(f"{name}: {broken} is damaged")
                    need = {*pr.layout(kind, osname), "BUILD.json", "LICENSES.txt"}
                    if set(files) != need:
                        bad.append(f"{name}: holds {sorted(files)}, expected {sorted(need)}")
                        continue
                    meta = json.loads(z.read("BUILD.json"))
                    if meta != pr.build_json(kind, self.tag, fam, llama):
                        bad.append(f"{name}: BUILD.json does not fit (version {meta.get('version')}, archs {meta.get('archs')})")
                    bad += [f"{name}: {n} has no program bit" for n in pr.layout(kind, osname) if not files[n].external_attr >> 16 & 0o100]
                    twin = {(OLD + i.filename[len("speedy"):] if i.filename.startswith("speedy") else i.filename): (i.CRC, i.file_size) for i in files.values()}
                    if twin != {i.filename: (i.CRC, i.file_size) for i in o.infolist()}:
                        bad.append(f"{name}: the zip under the earlier name holds something else")
                    for n in files:
                        if h := s.hits(z.read(n), rx):
                            bad.append(f"{name}: {n} has {len(h)} private names or folders, at line {', '.join(x.split(':', 1)[0] for x in h[:5])}")
            if bad := [b for b in bad if not self.accepted(b)]:
                raise Fault(*bad)
            return f"{len(self.expected())} zips and their twins under the earlier name, sums, contents and names in order"
        return self.long("zips", key, go)

    def trial_step(self) -> str:
        a = self.a
        if not (a.assets and a.previous and a.previous_assets):
            raise Open("--assets, --previous TAG and --previous-assets DIR: what people update from")

        def go():
            r = subprocess.run([a.python, str(HERE / "release_trial.py"), "--version", self.version, "--src", str(self.src), "--assets", str(a.assets),
                                "--previous", a.previous, "--previous-assets", str(a.previous_assets), "--work", str(self.work / "trial"), "--family", a.family],
                               capture_output=True, text=True)
            lines = (r.stdout + r.stderr).strip().splitlines()
            if r.returncode:
                raise Fault(*([x for x in lines if x.startswith("FAIL")] or lines[-3:]))
            return f"{sum(x.startswith('ok') for x in lines)} checks: new install, update from {a.previous} (git and zip), rollback"
        return self.long("trial", f"{self.tree} {self.zips_key()} {a.previous}", go)

    # -- GitHub --------------------------------------------------------------------------------------------------
    def workflow_state(self) -> str:
        return self.once("workflow", lambda: self.get("actions/workflows/release.yml")["state"])

    def hold_step(self) -> str:
        if self.published():
            return "not needed any more, the release is published"
        if self.workflow_state() != "active":
            return f"the Release workflow is off ({self.workflow_state()})"
        self.api("hold", "PUT", "actions/workflows/release.yml/disable")
        if self.a.go == "hold" and self.workflow_state() != "active":
            return "the Release workflow is off"
        raise Open("the tag would start the Release workflow, which overwrites the tested zips: it is switched off until the end")

    def snapshot(self, make: bool) -> str:
        """One commit with this tree on top of what GitHub has, so that no local commit message becomes public."""
        parent = self.branch_tip() or self.main_tip()
        if not make:
            return "<one new commit>"
        if self.git("cat-file", "-t", parent, check=False) != "commit":
            raise Fault(f"{self.remote_branch} is at {parent[:9]} on GitHub, which is not known here: git fetch first")
        name, mail = re.fullmatch(r"(.+) <(.+)>", self.a.author).groups()
        when = self.git("log", "-1", "--format=%cI")
        env = {**os.environ, **{f"GIT_{w}_{k}": v for w in ("AUTHOR", "COMMITTER") for k, v in (("NAME", name), ("EMAIL", mail), ("DATE", when))}}
        return subprocess.run(["git", "commit-tree", self.tree, "-p", parent, "-m", self.title], cwd=self.src, env=env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def branch_step(self) -> str:
        if self.merged():
            return f"merged already as {self.merged()[:9]}"

        def there():
            tip = self.branch_tip()
            return tip if tip and self.tree_of(tip) == self.tree else ""
        if there():
            return f"{self.remote_branch} is at {there()[:9]}, the same files"
        print(f"         one commit with the files of {self.head[:9]} on top of {(self.branch_tip() or self.main_tip())[:9]}: {self.title}")
        sha = self.snapshot(self.a.go == "branch")
        self.write("branch", ["git", "-c", "credential.helper=", "-c", f"credential.helper=!{self.a.gh} auth git-credential", "push", self.a.push_url,
                              f"{sha}:refs/heads/{self.remote_branch}"])
        if self.a.go == "branch":
            if there():
                return f"{self.remote_branch} is at {there()}"
            raise Fault("the branch on GitHub does not hold these files after the push")
        raise Open("the branch is not on GitHub")

    def pr_step(self) -> str:
        p = self.pull()
        if p.get("merged_at") or self.merged():
            return f"merged already{', #' + str(p['number']) if p else ''}"
        if not p:
            self.api("pr", "POST", "pulls", {"title": self.title, "head": self.remote_branch, "base": "main", "body": self.body})
        elif (p["title"], (p["body"] or "").replace("\r\n", "\n").strip()) != (self.title, self.body):
            self.api("pr", "PATCH", f"pulls/{p['number']}", {"title": self.title, "body": self.body})
        else:
            return f"#{p['number']} is open with this title and text"
        if self.a.go == "pr" and self.pull():
            return f"#{self.pull()['number']} is open"
        raise Open("no pull request with this title and text")

    def checks_step(self) -> str:
        if self.merged() and not self.pull():
            return "merged already"
        if not self.pull():
            raise Open("there is no pull request")
        sha, end = self.pull()["head"]["sha"], time.time() + 60 * self.a.wait
        want = {j["name"] for j in workflow_jobs.jobs(self.src / ".github/workflows/ci.yml")}
        while True:
            newest: dict = {}
            for r in self.get(f"commits/{sha}/check-runs?per_page=100")["check_runs"]:
                if r["id"] >= newest.get(r["name"], r)["id"]:
                    newest[r["name"]] = r
            failed = [n for n, r in newest.items() if r["status"] == "completed" and r["conclusion"] not in ("success", "skipped", "neutral")]
            failed += [f"{n} (skipped)" for n in want if newest.get(n, {}).get("conclusion") in ("skipped", "neutral")]
            waiting = [n for n, r in newest.items() if r["status"] != "completed"] + sorted(want - set(newest))
            if failed:
                raise Fault(*[f"check failed on {sha[:9]}: {n}" for n in failed])
            if not waiting:
                return f"{len(want)} of {len(want)} green on {sha[:9]}"
            if time.time() >= end:
                raise Open(f"waiting for {len(waiting)}: {', '.join(waiting)[:300]} (--wait MINUTES stays and looks again)")
            time.sleep(30)

    def merge_step(self) -> str:
        if not self.merged():
            p = self.pull()
            n, sha = (p["number"], p["head"]["sha"]) if p else ("<number>", "<full SHA of its head>")
            if p and self.tree_of(sha) != self.tree:
                raise Fault(f"#{n} holds other files than this tree")
            self.write("merge", [self.a.gh, "pr", "merge", n, "-R", self.repo, "--squash", "--admin", "--match-head-commit", sha, "--subject", self.title, "--body", ""])
            if self.a.go != "merge":
                raise Open("not merged")
            if not self.merged():
                raise Fault("GitHub's main does not hold these files after the merge")
        c = self.get(f"git/commits/{self.merged()}")
        if TRAILER.search(c["message"]) or c["message"].splitlines()[0] != self.title:
            raise Fault(f"the commit on main has another title or a trailer: {c['message'].splitlines()[0][:100]}")
        return f"main has these files as {self.merged()}"

    def tag_step(self) -> str:
        at = self.merged()
        if not self.tag_commit():
            self.api("tag", "POST", "git/refs", {"ref": f"refs/tags/{self.tag}", "sha": at or "<full SHA of the merge>"})
            if self.a.go != "tag":
                raise Open(f"no tag {self.tag}")
        if self.tag_commit() != at:
            raise Fault(f"{self.tag} is at {self.tag_commit()[:9]}, main has the release as {at[:9] or 'nothing yet'}")
        return f"{self.tag} is at {at}"

    def draft_faults(self) -> list[str]:
        r = self.release()
        out = [f"the {'draft' if r['draft'] else 'release'} {r['id']} has {k} {r[k]!r}, not {v!r}"
               for k, v in (("tag_name", self.tag), ("name", self.title)) if r[k] != v]
        if self.body and (r["body"] or "").replace("\r\n", "\n").strip() != self.body:
            out.append(f"the {'draft' if r['draft'] else 'release'} {r['id']} has another text than --notes")
        return out

    def sums_faults(self) -> tuple[list[str], list[str]]:
        """(wrong or too many, still missing) on the release page against the folder."""
        want, have = self.downloads(), {x["name"]: x for x in self.release().get("assets", [])}
        wrong = [f"on the release page: {n} is not a download of this release" for n in sorted(set(have) - set(want))]
        for n, w in want.items():
            if n in have and (have[n]["size"], have[n].get("digest")) != (w["size"], "sha256:" + w["sha256"]):
                wrong.append(f"on the release page: {n} is not the tested file")
        return wrong, sorted(set(want) - set(have))

    def draft_step(self) -> str:
        r, go = self.release(), self.a.go == "draft"
        meta = {"tag_name": self.tag, "target_commitish": self.merged() or "<full SHA of the merge>", "name": self.title, "body": self.body}
        if r and not r["draft"]:
            if bad := self.draft_faults():
                raise Fault(*bad)
            return "published already"
        bad = self.draft_faults() if r else []
        if not r:
            self.api("draft", "POST", "releases", {**meta, "draft": True})
        elif bad:
            self.api("draft", "PATCH", f"releases/{r['id']}", {**meta, "draft": True})
        wrong, missing = self.sums_faults()
        rid = self.release().get("id", "<id>")
        for x in self.release().get("assets", []):
            if any(f" {x['name']} is" in w for w in wrong):          # half an upload, or another build
                self.api("draft", "DELETE", f"releases/assets/{x['id']}")
                missing += [x["name"]] if x["name"] in self.downloads() else []
        for i, n in enumerate(missing):
            if i and not go:
                print(f"         and the same for {', '.join(missing[1:])}")
                break
            f = self.downloads()[n]
            self.write("draft", [self.a.gh, "api", "-X", "POST", "-H", "Content-Type: application/octet-stream", "--input", f["path"],
                                 f"https://uploads.github.com/repos/{self.repo}/releases/{rid}/assets?name={n}"])
        if go:
            wrong, missing = self.sums_faults()
            if left := self.draft_faults() + wrong + [f"not uploaded: {n}" for n in missing]:
                raise Fault(*left)
        elif bad or wrong:
            raise Fault(*bad, *wrong)
        elif not r or missing:
            raise Open("no draft" if not r else f"{len(missing)} files are not uploaded")
        return f"draft {self.release()['id']} for {self.tag}, {len(self.release()['assets'])} files"

    def sums_step(self) -> str:
        if not self.release():
            raise Open("there is no draft")
        wrong, missing = self.sums_faults()
        if wrong:
            raise Fault(*wrong)
        if missing:
            raise Open(f"{len(missing)} files are not uploaded")
        return f"{len(self.release()['assets'])} files on GitHub have the sizes and sums of the tested ones"

    def publish_step(self) -> str:
        if self.published():
            return f"{self.release()['html_url']}"
        self.api("publish", "PATCH", f"releases/{self.release().get('id', '<id>')}", {"tag_name": self.tag, "draft": False, "prerelease": False, "make_latest": "true"})
        if self.a.go == "publish":
            if self.published() and not self.draft_faults():
                return f"{self.release()['html_url']}"
            raise Fault("the release is not public after the call", *self.draft_faults())
        raise Open("not published")

    def verify_step(self) -> str:
        if not self.published():
            raise Open("not published")
        bad = self.draft_faults()
        if self.tag_commit() != self.merged():
            bad.append(f"{self.tag} is not at the commit on main")
        if (latest := self.get("releases/latest")["tag_name"]) != self.tag:
            bad.append(f"the latest release is {latest}")
        for x in self.release()["assets"]:                          # as a user gets it: no login
            want = self.downloads().get(x["name"])
            try:
                req = urllib.request.Request(x["browser_download_url"], method="GET" if self.a.hash_downloads else "HEAD", headers={"User-Agent": "speedy-release"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    size = int(r.headers.get("Content-Length") or -1)
                    h = hashlib.sha256()
                    if self.a.hash_downloads:
                        for b in iter(lambda: r.read(1 << 20), b""):
                            h.update(b)
                if not want or size != want["size"] or (self.a.hash_downloads and h.hexdigest() != want["sha256"]):
                    bad.append(f"download {x['name']}: not the tested file")
            except OSError as e:
                bad.append(f"download {x['name']}: {e}")
        if bad:
            raise Fault(*bad)
        return f"latest is {self.tag}, {len(self.release()['assets'])} downloads answer with the right size" + (" and sum" if self.a.hash_downloads else " (--hash-downloads: read them whole)")

    def resume_step(self) -> str:
        if self.workflow_state() == "active":
            if self.published():
                return "the Release workflow is on"
            raise Open("at the end: the Release workflow is switched on again")
        self.api("resume", "PUT", "actions/workflows/release.yml/enable")
        if self.a.go == "resume" and self.workflow_state() == "active":
            return "the Release workflow is on again"
        raise Open("the Release workflow is off")

    # -- the run -------------------------------------------------------------------------------------------------
    def accepted(self, line: str) -> bool:
        if line in (self.a.accept or []):
            print(f"         accepted by hand: {line}")
            return True
        return False

    def run(self) -> int:
        order = ["tree", "version", "changelog", "notes", "names", "commits", "workflow", *LONG, "hold", "branch", "pr", "checks", "merge", "tag", "draft",
                 "sums", "publish", "verify", "resume"]
        faults, opened = [], []
        print(f"Speedy {self.version} from {self.head[:9]}, for github.com/{self.repo}: " + (f"--go {self.a.go}" if self.a.go else "dry run, nothing is written to GitHub"))
        for s in order:
            if self.a.go and s == self.a.go and (faults or opened):
                print(f"{s:<10} REFUSED  not everything before it is in order: {', '.join(faults + opened)}")
                return 1
            try:
                line, word = getattr(self, f"{s}_step")(), "ok"
            except Open as e:
                line, word = str(e), "open"
                opened.append(s)
            except workflow_jobs.Unknown as e:
                line, word = f"cannot be run as GitHub does: {e}", "FAULT"
                faults.append(s)
            except Fault as e:
                left = [x for x in e.args if s in ("ci", "suites", "trial") or not self.accepted(x)]
                line, word = ("\n" + " " * 20).join(map(str, left)) or "accepted by hand", "FAULT" if left else "ok"
                faults += [s] if left else []
            print(f"{s:<10} {word:<8} {line}", flush=True)
            if s == self.a.go:
                return int(word != "ok")
        first = next((s for s in order if s in faults + opened), "")
        print(f"{len(faults)} faults{': ' + ', '.join(faults) if faults else ''}; " + (f"open: {', '.join(opened)}" if opened else "nothing open")
              + (f"; next: --go {first}" if not faults and first in WRITES else ""))
        return 1 if faults else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, fromfile_prefix_chars="@")
    ap.convert_arg_line_to_args = lambda line: line.split(None, 1) if line.strip() and not line.startswith("#") else []
    ap.add_argument("version")
    ap.add_argument("--src", type=Path, default=HERE.parents[1], help="the checkout that is released (default: this one)")
    ap.add_argument("--branch", default="next", help="the local branch releases are made from")
    ap.add_argument("--work", type=Path, required=True, help="folder for logs, results and trial installs, outside the repository")
    ap.add_argument("--notes", type=Path, help="the approved release text")
    ap.add_argument("--name-list", type=Path, help="private names, one regular expression a line (private_scan.py)")
    ap.add_argument("--author", default=AUTHOR)
    ap.add_argument("--assets", type=Path, help="folder with the zips GitHub built, and nothing else (SHA256SUMS may be there)")
    ap.add_argument("--built-from", help="the commit they were built from")
    ap.add_argument("--previous", help="tag of the release people update from")
    ap.add_argument("--previous-assets", type=Path, help="folder with that release's zip of --family")
    ap.add_argument("--family", default="rtx30")
    ap.add_argument("--python", default=sys.executable, help="with the packages of requirements.txt")
    ap.add_argument("--cuda-include", type=Path, default=Path("/usr/local/cuda/include"))
    ap.add_argument("--cpus", type=int, default=4, help="for the containers")
    ap.add_argument("--long", action="store_true", help="run the long local steps that are open")
    ap.add_argument("--wait", type=int, default=0, help="minutes to wait for GitHub's checks")
    ap.add_argument("--hash-downloads", action="store_true", help="verify: read every download whole")
    ap.add_argument("--accept", action="append", metavar="TEXT")
    ap.add_argument("--go", choices=WRITES, help="write this one step to GitHub")
    ap.add_argument("--repo", default="DevDock-AI/Speedy")
    ap.add_argument("--remote-branch", help="default: release/X.Y.Z")
    ap.add_argument("--push-url", help="default: the repository's https address")
    ap.add_argument("--gh", default="gh", help="the GitHub program")
    a = ap.parse_args()
    if not re.fullmatch(r"\d+\.\d+\.\d+", a.version):
        ap.error("the version is X.Y.Z")
    a.push_url = a.push_url or f"https://github.com/{a.repo}.git"
    return Release(a).run()


if __name__ == "__main__":
    sys.exit(main())
