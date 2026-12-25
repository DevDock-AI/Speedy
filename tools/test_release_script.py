"""tools/ci/release.py from the first dry run to the published release, against a small repository and a stand-in for GitHub; and the
faults it has to find before a push.  No network, no container, no card."""
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ME = ("DevDock", "devdock.ai@gmail.com")
PARTS = ("alpha", "beta")
CI = """name: CI
on: [pull_request]
jobs:
  cpu:
    name: CPU
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - run: cmake -S . -DSPEEDY_BUILD_TESTS=ON -DSPEEDY_BUILD_CONVERSATION_TESTS=ON
  one:
    name: One
    runs-on: ubuntu-24.04
    container: nvidia/cuda:12.8.1-devel-ubuntu24.04
    steps:
      - run: for e in speedy_entry_alpha speedy_entry_beta; do nm x | grep "$e"; done
  by-hand:
    if: github.event_name == 'workflow_dispatch'
    runs-on: ubuntu-24.04
    steps:
      - uses: some/thing@v1
"""
# GitHub, as far as the script asks it: refs, commits and merges come from a bare repository, the rest from state.json
GH = r'''#!@PY@
import json, os, subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent; sf = here / "state.json"; st = json.loads(sf.read_text()); a = sys.argv[1:]
def git(*x, **k): return subprocess.check_output(["git", "-C", str(here / "remote.git"), *x], text=True, **k).strip()
def refs(p): return [{"ref": r, "object": {"sha": s, "type": "commit"}} for s, r in (x.split() for x in git("for-each-ref", "--format=%(objectname) %(refname)").splitlines()) if r.startswith("refs/" + p)]
def log(*x):
    with open(here / "calls.txt", "a") as f: f.write(" ".join(x) + "\n")
def out(x): sf.write_text(json.dumps(st)); print(json.dumps(x)); sys.exit()
def no(): print("gh: Not Found (HTTP 404)", file=sys.stderr); sys.exit(1)
if a[:2] == ["pr", "merge"]:
    log("MERGE", *a); p = st["pulls"][0]; sha = git("rev-parse", "refs/heads/" + p["head"]["ref"])
    assert a[a.index("--match-head-commit") + 1] == sha and len(sha) == 40 and "--squash" in a
    env = {**os.environ, **{f"GIT_{w}_{k}": v for w in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "DevDock"), ("EMAIL", "devdock.ai@gmail.com"))}}
    c = git("commit-tree", sha + "^{tree}", "-p", "refs/heads/main", "-m", a[a.index("--subject") + 1], env=env); git("update-ref", "refs/heads/main", c)
    p.update(state="closed", merged_at="now", merge_commit_sha=c); out({})
method, url = a[a.index("-X") + 1], next(x for x in a if x.startswith(("repos/", "https://")))
path = url.split("/", 3 if url.startswith("repos/") else 6)[-1]; p, _, q = path.partition("?")
if method != "GET": log(method, path)
body = {}
if "--input" in a: body = json.load(sys.stdin) if a[a.index("--input") + 1] == "-" else {}
rel = lambda i: next(r for r in st["releases"] if str(r["id"]) == str(i))
if method == "GET":
    if p == "git/ref/heads/main": out({"object": {"sha": git("rev-parse", "refs/heads/main")}})
    if p.startswith("git/matching-refs/"): out(refs(p[len("git/matching-refs/"):]))
    if p.startswith("git/commits/"):
        s = p.rsplit("/", 1)[1]; n, m, msg = git("show", "-s", "--format=%an%x1f%ae%x1f%B", s).split("\x1f")
        out({"sha": s, "tree": {"sha": git("rev-parse", s + "^{tree}")}, "author": {"name": n, "email": m}, "message": msg})
    if p == "pulls":
        for x in st["pulls"]: x["head"]["sha"] = git("rev-parse", "refs/heads/" + x["head"]["ref"])
        out(st["pulls"])
    if p == "releases": out(st["releases"])
    if p == "releases/latest": out(next((r for r in st["releases"] if not r["draft"]), None) or no())
    if p.endswith("/check-runs"): out({"check_runs": st["checks"]})
    if p == "actions/workflows/release.yml": out({"state": st["workflow"]})
    no()
if p.startswith("actions/workflows/release.yml/"): st["workflow"] = "active" if p.endswith("enable") else "disabled_manually"; out(None)
if (method, p) == ("POST", "pulls"): st["pulls"].insert(0, {"number": 7, "state": "open", "merged_at": None, "merge_commit_sha": None, "title": body["title"], "body": body["body"], "head": {"ref": body["head"]}, "base": {"ref": "main"}}); out({})
if (method, p) == ("POST", "git/refs"): git("update-ref", body["ref"], body["sha"]); out({})
if (method, p) == ("POST", "releases"):
    r = {**body, "id": 5, "assets": [], "html_url": "u"}
    if st.get("untagged"): r["tag_name"] = "untagged-0123456789"
    st["releases"].insert(0, r); out(r)
if method == "PATCH": rel(p.split("/")[1]).update(body); out({})
if method == "DELETE":
    for r in st["releases"]: r["assets"] = [x for x in r["assets"] if str(x["id"]) != p.rsplit("/", 1)[1]]
    out(None)
if p.endswith("/assets"):
    import hashlib, shutil
    n = q.split("=", 1)[1]; f = here / "up" / n; f.parent.mkdir(exist_ok=True); shutil.copy(a[a.index("--input") + 1], f); d = f.read_bytes()
    rel(p.split("/")[1])["assets"].append({"id": 100 + len(os.listdir(f.parent)), "name": n, "size": len(d), "digest": "sha256:" + hashlib.sha256(d).hexdigest(), "browser_download_url": f.as_uri()}); out({})
no()
'''


def git(at, *a):
    who = ["-c", f"user.name={ME[0]}", "-c", f"user.email={ME[1]}"]
    return subprocess.run(["git", *who, *a], cwd=at, check=True, capture_output=True, text=True).stdout.strip()


@unittest.skipIf(sys.platform == "win32", "releases are made on Linux")
@unittest.skipUnless(shutil.which("git") and importlib.util.find_spec("yaml"), "needs git and pyyaml")
class ReleaseScript(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = d = Path(tmp.name).resolve()
        self.src = src = d / "src"
        for f in ("tools/ci/private_scan.py", "tools/ci/package_release.py", "LICENSE", "NOTICE"):
            (src / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, src / f)
        files = {"serve/version.py": 'SPEEDY_VERSION = "1.1.0"\n', "CHANGELOG.md": "# Changelog\n\n## Speedy 1.1.0: a start (2026-01-01)\n\n- one\n",
                 ".github/workflows/ci.yml": CI, "engines/one/CMakeLists.txt": f"set(_parts {' '.join(PARTS)})\n",
                 "src/a.cuh": "// CU_NEW_NAME\nint a = CU_OLD_NAME;\n", "tools/setup_qwen4.py": 'QWEN4_LLAMA_CPP_COMMIT = "abc"\n',
                 "tools/ci/release_preflight.py": "", "tools/ci/suites.sh": "echo 'serve: ok  Ran 3 tests'\n"}
        for f, text in files.items():
            (src / f).parent.mkdir(parents=True, exist_ok=True)
            (src / f).write_text(text)
        git(d, "init", "-q", "-b", "next", str(src))
        git(src, "add", "-A")
        git(src, "commit", "-q", "-m", "Speedy 1.1.0")
        git(d, "clone", "-q", "--bare", str(src), "remote.git")
        git(d / "remote.git", "branch", "-m", "next", "main")
        git(d / "remote.git", "tag", "v1.1.0")
        self.edit("serve/version.py", "1.1.0", "1.2.0")
        self.edit("CHANGELOG.md", "# Changelog\n", "# Changelog\n\n## Speedy 1.2.0: more of it (2026-02-02)\n\n- two\n")
        self.commit("the work, in words for ourselves")
        for f in ("work", "assets", "cuda"):
            (d / f).mkdir()
        (d / "work/names-nvidia_cuda_12.8.1_devel_ubuntu24.04.txt").write_text("CU_OLD_NAME")
        (d / "cuda/cuda.h").write_text("CU_OLD_NAME CU_NEW_NAME cudaNewCall")
        (d / "names.txt").write_text("sec-?ret\n")
        (d / "notes.md").write_text("Better.\n")
        for o, kinds in (("linux", ["one"]), ("windows", ["main", "qwen4"])):
            for k in kinds:
                for fam in ("rtx20", "rtx30", "rtx40", "rtx50"):
                    subprocess.run([sys.executable, src / "tools/ci/package_release.py", "--kind", k, "--os", o, "--fam", fam, "--tag", "v1.2.0", "--llama", "abc",
                                    "--stub", "--root", d / "b", "--out", d / "assets"], check=True, capture_output=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        shutil.rmtree(d / "assets/pkg")
        self.put({"pulls": [], "releases": [], "workflow": "active", "checks": [
            {"id": i, "name": n, "status": "completed", "conclusion": "success"} for i, n in enumerate(("CPU", "One"))]})
        (d / "gh").write_text(GH.replace("@PY@", sys.executable))
        (d / "gh").chmod(0o755)
        self.docker("echo '== all steps passed'")

    # -- helpers
    def edit(self, f, a, b):
        text = (self.src / f).read_text()
        self.assertIn(a, text)
        (self.src / f).write_text(text.replace(a, b, 1))

    def commit(self, message, *more):
        git(self.src, "commit", "-q", "-a", "-m", message, *more)

    def put(self, state):
        (self.d / "state.json").write_text(json.dumps(state))

    def state(self, **change):
        st = json.loads((self.d / "state.json").read_text())
        if change:
            self.put({**st, **change})
        return st

    def docker(self, text):
        (self.d / "bin").mkdir(exist_ok=True)
        (self.d / "bin/docker").write_text(f"#!/bin/sh\n[ \"$1\" = run ] || exit 0\n{text}\n")
        (self.d / "bin/docker").chmod(0o755)

    def calls(self):
        f = self.d / "calls.txt"
        return f.read_text().splitlines() if f.exists() else []

    def release(self, *more, version="1.2.0"):
        """(exit code, {step: (word, line)}, the whole output)"""
        spec = importlib.util.spec_from_file_location("release_script", ROOT / "tools/ci/release.py")
        m = importlib.util.module_from_spec(spec)
        d = self.d
        args = ["release.py", version, "--src", d / "src", "--work", d / "work", "--notes", d / "notes.md", "--name-list", d / "names.txt", "--assets", d / "assets",
                "--built-from", "HEAD", "--gh", d / "gh", "--push-url", d / "remote.git", "--cuda-include", d / "cuda", *more]
        out = io.StringIO()
        env = {"PATH": f"{d / 'bin'}:{os.environ['PATH']}", "PYTHONDONTWRITEBYTECODE": "1"}
        with mock.patch.object(sys, "argv", list(map(str, args))), mock.patch.object(sys, "path", list(sys.path)), mock.patch.dict(os.environ, env), \
                contextlib.redirect_stdout(out):
            spec.loader.exec_module(m)
            with mock.patch.object(m.Release, "trial_step", lambda self: "not part of this test"):
                rc = m.main()
        text = out.getvalue()
        rows = {}
        for x in re.finditer(r"^(\w+) +(ok|open|FAULT|REFUSED) +(.*(?:\n {20}.*)*)", text, re.M):
            rows[x.group(1)] = (x.group(2), x.group(3))
        return rc, rows, text

    def fault(self, step, words, *more, **k):
        rc, rows, text = self.release(*more, **k)
        self.assertEqual((rc, rows[step][0]), (1, "FAULT"), text)
        self.assertIn(words, rows[step][1])
        self.assertEqual(self.calls(), [])
        return text

    # -- the way through
    def test_from_dry_run_to_published(self):
        rc, rows, text = self.release()
        self.assertEqual((rc, self.calls()), (0, []), text)                  # a dry run only reads
        self.assertEqual([s for s, r in rows.items() if r[0] == "ok"], ["tree", "version", "changelog", "notes", "names", "commits", "workflow", "trial"], text)
        rc, rows, _ = self.release("--go", "hold")
        self.assertEqual((rc, rows["hold"][0], self.calls()), (1, "REFUSED", []))        # the long steps have not run
        rc, rows, text = self.release("--long")
        self.assertEqual([rows[s][0] for s in ("ci", "suites", "zips")], ["ok"] * 3, text)
        self.docker("exit 9")                                                # their results are kept: nothing runs again
        self.assertEqual(self.release("--go", "merge")[1]["merge"][0], "REFUSED")
        self.state(untagged=True)
        for step in ("hold", "branch", "pr", "merge", "tag"):
            before = len(self.calls())
            rc, rows, text = self.release("--go", step)
            self.assertEqual((rc, rows[step][0]), (0, "ok"), text)
            self.assertLessEqual(len(self.calls()), before + 1)
        rc, rows, text = self.release("--go", "draft")                       # GitHub gave the draft another tag name
        self.assertEqual((rc, rows["draft"][0]), (1, "FAULT"), text)
        self.assertIn("tag_name 'untagged-0123456789', not 'v1.2.0'", rows["draft"][1])
        self.assertEqual(self.release("--go", "publish")[1]["publish"][0], "REFUSED")
        rc, rows, text = self.release("--go", "draft")
        self.assertEqual((rc, rows["draft"][0]), (0, "ok"), text)
        self.assertEqual(sum("/assets?name=" in c for c in self.calls()), 25)          # nothing was sent twice
        self.assertTrue(self.state()["releases"][0]["draft"])
        for step in ("publish", "resume"):
            rc, rows, text = self.release("--go", step)
            self.assertEqual((rc, rows[step][0]), (0, "ok"), text)
        n = len(self.calls())
        rc, rows, text = self.release("--hash-downloads")
        self.assertEqual((rc, {r[0] for r in rows.values()}, len(self.calls())), (0, {"ok"}, n), text)
        log = git(self.d / "remote.git", "log", "--format=%an <%ae> %s", "refs/heads/main", "refs/heads/release/1.2.0")
        self.assertNotIn("words for ourselves", log)                         # local messages stay here

    # -- faults, each found without a write
    def test_wrong_version(self):
        self.edit("serve/version.py", "1.2.0", "1.1.9")
        self.commit("x")
        self.fault("version", "serve/version.py says 1.1.9, not 1.2.0")

    def test_version_exists(self):
        git(self.d / "remote.git", "tag", "v1.2.0", "main")
        self.fault("version", "v1.2.0 exists on GitHub already, with other files")

    def test_missing_changelog(self):
        self.edit("CHANGELOG.md", "## Speedy 1.2.0: more of it (2026-02-02)\n\n- two\n", "")
        self.commit("x")
        self.fault("changelog", "no entry '## Speedy 1.2.0")

    def test_wrong_tag_name_of_a_draft(self):
        self.state(releases=[{"id": 5, "tag_name": "untagged-77", "name": "Speedy 1.2.0: more of it", "body": "Better.", "draft": True, "assets": []}])
        self.assertIn('"tag_name": "v1.2.0"', self.fault("draft", "tag_name 'untagged-77', not 'v1.2.0'"))

    def test_uploaded_file_is_another(self):
        self.state(releases=[{"id": 5, "tag_name": "v1.2.0", "name": "Speedy 1.2.0: more of it", "body": "Better.", "draft": True,
                              "assets": [{"id": 1, "name": "speedy-linux-x64-rtx30.zip", "size": 3, "digest": "sha256:0"}]}])
        self.fault("sums", "speedy-linux-x64-rtx30.zip is not the tested file")

    def test_unknown_names(self):
        self.edit("src/a.cuh", "int a = CU_OLD_NAME;", 'int a = CU_NEW_NAME; cudaNewCall("CU_OTHER");')
        self.edit("engines/one/CMakeLists.txt", "alpha", "alpha gamma")
        self.commit("x")
        text = self.fault("workflow", "src/a.cuh:2: CU_NEW_NAME is not in the CUDA of")
        self.assertIn("src/a.cuh:2: cudaNewCall is not", text)
        self.assertIn("ci.yml does not know the engine part gamma", text)
        self.assertNotIn("CU_OTHER", text)

    def test_tests_left_out(self):
        self.edit(".github/workflows/ci.yml", " -DSPEEDY_BUILD_CONVERSATION_TESTS=ON", "")
        self.commit("x")
        self.fault("workflow", "without -DSPEEDY_BUILD_CONVERSATION_TESTS=ON")

    def test_a_step_we_cannot_run_is_a_fault(self):
        self.edit(".github/workflows/ci.yml", "uses: actions/checkout@v4", "uses: some/thing@v1")
        self.commit("x")
        self.fault("workflow", "action some/thing@v1")

    def test_failing_job_and_suites(self):
        self.docker("echo 'x.cu(3): error'; echo '== FAILED in step 2: build'; exit 1")
        self.edit("tools/ci/suites.sh", "echo 'serve: ok  Ran 3 tests'", "echo 'serve: FAILED'; exit 1")
        self.commit("x")
        text = self.fault("ci", "CPU: FAILED in step 2: build", "--long")
        self.assertIn("suites: serve: FAILED", text)

    def test_names_are_found_and_not_printed(self):
        (self.d / "notes.md").write_text("Better, says Sec-" + "ret.\n")
        self.edit("src/a.cuh", "//", "// se" + "cret")
        self.commit("x")
        text = self.fault("names", "2 private names or folders: src/a.cuh:1, the release text, line 1")
        self.assertNotRegex(text.lower(), "sec-?ret")

    def test_commits(self):
        self.edit("src/a.cuh", "int a", "int b")
        self.commit("x\n\nCo-" + "Authored-By: Some One <a@b.c>", "--author", "Some One <a@b.c>")
        self.assertIn("has a trailer", self.fault("commits", "is by Some One"))

    def test_tree(self):
        self.edit("src/a.cuh", "int a", "int b")
        self.fault("tree", "not clean: 1 files, first M src/a.cuh")
        git(self.src, "checkout", "-q", "-b", "other")
        self.fault("tree", "on other, the release is made from next")

    def test_zips(self):
        git(self.src, "tag", "built")
        self.edit("src/a.cuh", "int a", "int b")
        self.commit("x")
        (self.d / "assets/speedy-linux-x64-rtx30.zip").write_bytes((self.d / "assets/speedy-linux-x64-rtx40.zip").read_bytes())
        text = self.fault("zips", "changed after the zips were built: src/a.cuh", "--long", "--built-from", "built")
        self.assertIn("speedy-linux-x64-rtx30.zip: BUILD.json does not fit (version 1.2.0, archs [89])", text)
        (self.d / "assets/speedy-linux-x64-rtx30.zip").unlink()
        self.fault("zips", "missing in the downloads: speedy-linux-x64-rtx30.zip")

    def test_accept_takes_exactly_one_fault(self):
        line = "on the release page: old.zip is not a download of this release"
        self.state(releases=[{"id": 5, "tag_name": "v1.2.0", "name": "Speedy 1.2.0: more of it", "body": "Better.", "draft": True,
                              "assets": [{"id": 1, "name": "old.zip", "size": 3, "digest": "sha256:0"}, {"id": 2, "name": "new.zip", "size": 3, "digest": "sha256:0"}]}])
        text = self.fault("sums", "new.zip is not a download", "--accept", line)
        self.assertIn(f"accepted by hand: {line}", text)

    def test_checks(self):
        self.release("--long")
        for step in ("hold", "branch", "pr"):
            self.release("--go", step)
        good = self.state()["checks"]
        self.state(checks=good[:1])                                          # one has not even started
        self.assertEqual(self.release("--go", "merge")[1]["checks"], ("open", "waiting for 1: One (--wait MINUTES stays and looks again)"))
        self.state(checks=[good[0], {**good[1], "conclusion": "failure"}])
        rc, rows, _ = self.release("--go", "merge")
        self.assertIn("check failed on", rows["checks"][1])
        self.assertEqual(rows["merge"][0], "REFUSED")
        self.assertFalse([c for c in self.calls() if c.startswith("MERGE")])


if __name__ == "__main__":
    unittest.main()
