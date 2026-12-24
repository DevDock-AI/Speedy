#!/usr/bin/env python3
"""The jobs GitHub starts for a pull request, read from .github/workflows/ci.yml, and its Linux jobs run on this PC in containers.

  python tools/ci/workflow_jobs.py                                  the jobs, and which of them can run here
  python tools/ci/workflow_jobs.py --run --work DIR [--job ID ...]   run the committed state of --src in containers, no card

The steps are taken from the workflow file each time, there is no second copy of them.  A job runs in the image it names; a job for the
plain Ubuntu runner runs in IMAGE with the few programs that runner has.  A step this file does not understand is an error, never left out.
"""
from __future__ import annotations

import argparse
import itertools
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"       # the oldest CUDA the engine is built with; a newer one hides names it lacks
RUNNER = "apt-get update -qq && apt-get install -y -qq sudo git curl xz-utils ca-certificates cmake g++ python3 python3-venv python3-pip > /dev/null"
MANUAL = re.compile(r"workflow_dispatch|\binputs\.")


class Unknown(Exception):
    """Something in the workflow that this file cannot run as GitHub does."""


def fill(text, combo: dict) -> str:
    """${{ matrix.x }} and ${{ github.workspace }}; anything else inside ${{ }} is an error."""
    def one(m):
        e = m.group(1).strip()
        if e.startswith("matrix.") and e[7:] in combo:
            return str(combo[e[7:]])
        if e == "github.workspace":
            return "/w/src"
        raise Unknown(f"expression ${{{{ {e} }}}}")
    return re.sub(r"\$\{\{(.*?)\}\}", one, str(text))


def jobs(workflow: Path) -> list[dict]:
    """Every job that starts by itself on a pull request, a matrix job once per combination: id, name, linux, combo, job."""
    out = []
    for jid, job in yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"].items():
        if MANUAL.search(str(job.get("if", ""))):
            continue
        matrix = job.get("strategy", {}).get("matrix", {})
        if set(matrix) & {"include", "exclude"} or not all(isinstance(v, list) for v in matrix.values()):
            raise Unknown(f"{jid}: a matrix with include, exclude or an expression")
        for values in itertools.product(*matrix.values()):
            combo = dict(zip(matrix, values))
            tail = "-".join(re.sub(r"[^\w.]+", "_", str(v)) for v in values)
            name = fill(job.get("name", jid), combo)
            if combo and "matrix." not in str(job.get("name", "")):
                name += f" ({', '.join(map(str, values))})"
            out.append({"id": jid + (f"-{tail}" if tail else ""), "name": name, "combo": combo, "job": job,
                        "linux": str(job["runs-on"]).startswith("ubuntu")})
    return out


def steps(entry: dict) -> list[tuple[str, str]]:
    """[(name, bash text)] of one Linux job."""
    job, combo = entry["job"], entry["combo"]
    hosted = "container" not in job
    base = {"CI": "true", "GITHUB_ACTIONS": "true", "GITHUB_WORKSPACE": "/w/src", "DEBIAN_FRONTEND": "noninteractive"}
    run_defaults = job.get("defaults", {}).get("run", {})
    out = [("the programs of GitHub's runner", RUNNER)] if hosted else []
    if job.get("services") or (isinstance(job.get("container"), dict) and set(job["container"]) - {"image"}):
        raise Unknown(f"{entry['id']}: services or container options")
    path = ""
    for s in job["steps"]:
        name = s.get("name") or s.get("uses") or str(s.get("run", "")).strip().splitlines()[0]
        if "if" in s:
            raise Unknown(f"{entry['id']}: step {name!r} has a condition")
        if "uses" in s:
            action, given = s["uses"].split("@")[0], s.get("with", {})
            if action == "actions/checkout" and not given:
                continue                                                # the folder is there already
            if action == "actions/setup-node" and set(given) <= {"node-version", "cache", "cache-dependency-path"}:
                v = fill(given["node-version"], combo)
                url = f"https://nodejs.org/dist/v{v}/node-v{v}-linux-x64.tar.xz"
                out.append((f"Node {v}", f"mkdir -p /opt/node && curl -fsSL --retry 3 {shlex.quote(url)} | tar -xJ -C /opt/node --strip-components=1 && /opt/node/bin/node --version"))
                path = "/opt/node/bin:"
                continue
            raise Unknown(f"{entry['id']}: action {s['uses']} with {given}")
        text = fill(s["run"], combo)
        if re.search(r"GITHUB_(ENV|PATH|OUTPUT)\b", text):
            raise Unknown(f"{entry['id']}: step {name!r} hands values to later steps")
        shell = s.get("shell") or run_defaults.get("shell")
        if shell not in (None, "bash", "sh"):
            raise Unknown(f"{entry['id']}: shell {shell}")
        call = "bash --noprofile --norc -eo pipefail" if shell == "bash" else "sh -e" if shell == "sh" or not hosted else "bash -e"
        env = {**base, **{k: fill(v, combo) for k, v in {**job.get("env", {}), **s.get("env", {})}.items()}}
        where = s.get("working-directory") or run_defaults.get("working-directory") or "."
        head = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items()) + f'export PATH="{path}$PATH"\ncd /w/src/{shlex.quote(fill(where, combo))}\n'
        # the step's own text goes into a file of its own, as GitHub does it
        mark = "STEP_TEXT_END_7f3a"
        out.append((name, f"cat > /tmp/step.sh <<'{mark}'\n{text}\n{mark}\n{head}exec {call} /tmp/step.sh"))
    return out


def run(entry: dict, src: Path, work: Path, cpus: int, say=print) -> tuple[bool, str]:
    """Runs one job on a fresh clone of src's HEAD. (passed, one line about it); the log is work/<id>.log."""
    folder, log = work / entry["id"], work / f"{entry['id']}.log"
    todo = steps(entry)
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "steps").mkdir(parents=True)
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", "--depth", "1", src.resolve().as_uri(), str(folder / "src")], check=True)
    main = ["trap 'chown -R \"$(stat -c %u:%g /w/steps)\" /w/src' EXIT", "git config --global --add safe.directory /w/src 2>/dev/null || true"]
    for i, (name, text) in enumerate(todo, 1):
        (folder / "steps" / f"{i:02}.sh").write_text(text + "\n", encoding="utf-8")
        main.append(f"echo \"== step {i} of {len(todo)}, $(date +%T): \"{shlex.quote(name)}\n"
                    f"bash /w/steps/{i:02}.sh || {{ echo \"== FAILED in step {i}: \"{shlex.quote(name)}; exit 1; }}")
    (folder / "steps" / "all.sh").write_text("\n".join(main) + "\necho '== all steps passed'\n", encoding="utf-8")
    container = entry["job"].get("container", IMAGE)
    image = container["image"] if isinstance(container, dict) else container
    name = f"speedy-release-{entry['id']}-{os.getpid()}"
    top = os.cpu_count() or 1
    cmd = ["docker", "run", "--rm", "--name", name, "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "CUDA_VISIBLE_DEVICES=", "--cpu-shares", "128",
           "--cpuset-cpus", f"{max(0, top - cpus)}-{top - 1}", "-v", f"{folder.resolve()}:/w", "--entrypoint", "bash", image, "/w/steps/all.sh"]
    say(f"  {entry['name']}: {len(todo)} steps in {image}, log {log}")
    t = time.time()
    try:
        with open(log, "wb") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    finally:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    text = log.read_text(encoding="utf-8", errors="replace")
    ok = rc == 0 and text.rstrip().endswith("== all steps passed")
    counts = re.findall(r"tests failed out of \d+|^Ran \d+ tests|^(?:#|ℹ) pass \d+", text, re.M)
    if ok:
        shutil.rmtree(folder, ignore_errors=True)
        return True, f"{entry['name']}: passed in {(time.time() - t) / 60:.1f} min" + (f" ({', '.join(counts)})" if counts else "")
    failed = re.findall(r"^== FAILED in step .*", text, re.M)
    last = [x for x in text.splitlines() if x.strip() and not x.startswith("== ")][-3:]
    return False, f"{entry['name']}: {failed[-1][3:] if failed else f'the container ended with {rc}'} | " + " | ".join(last)[-400:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=ROOT)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--job", action="append", help="only this id (repeatable)")
    ap.add_argument("--cpus", type=int, default=4)
    a = ap.parse_args()
    bad = 0
    for e in jobs(a.src / ".github/workflows/ci.yml"):
        if a.job and e["id"] not in a.job:
            continue
        if not a.run or not e["linux"]:
            print(f"{e['id']}: {e['name']}: {f'{len(steps(e))} steps' if e['linux'] else 'only on GitHub'}")
            continue
        if not a.work:
            ap.error("--run needs --work")
        a.work.mkdir(parents=True, exist_ok=True)
        ok, line = run(e, a.src, a.work, a.cpus)
        print(("ok     " if ok else "FAILED ") + line)
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
