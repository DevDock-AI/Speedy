"""Is the new core right and fast enough on this PC?  Setup runs this once after it wrote both Qwen4 configs: it starts the server with the new
core, asks a few questions with one right answer and times two coding requests, then does the same with the engine of the earlier releases.
The new core is kept unless it does not start, answers wrong where the other engine is right, or writes clearly slower.  About three minutes
(the first start reads the model from disk); `--no-start-check` of setup skips it.  Alone:

    .venv/bin/python tools/core_check.py NEW_CONFIG OLD_CONFIG [--out FILE]        (exit code 0: the new core, 1: the earlier engine)

Nothing leaves this PC, and only the prompts below are sent to the model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
SLOWER = 0.9                      # below this part of the earlier engine's writing speed the new core is "clearly slower"
START_S = 900                     # the first start reads 36 GB of files
ASK_S = 120                       # one request
OLD_START_S = 180                 # the earlier engine gets this long to start, or three times what the new core took when that is more
LONG_S = 240                      # when the new core alone took longer than this, the other engine is timed only if `doubt` says so

QUESTIONS = (("What is 17 * 23? Answer with the number only.", r"\b391\b"),
             ("Which planet is the largest in the solar system? Answer with one word.", r"jupiter"),
             ("Write the word 'stone' backwards. Answer with that word only.", r"\benots\b"),
             ("In Python, what does len({1, 2, 2, 3}) return? Answer with the number only.", r"\b3\b"))
CODE = '''class Shelf:
    """Books on numbered shelves."""

    def __init__(self, shelves):
        self.shelves = {n: [] for n in range(1, shelves + 1)}
        self.lent = {}

    def add(self, title, shelf):
        if shelf not in self.shelves:
            raise KeyError(shelf)
        self.shelves[shelf].append(title)

    def find(self, title):
        for number, titles in self.shelves.items():
            if title in titles:
                return number
        return None

    def lend(self, title, person):
        shelf = self.find(title)
        if shelf is None:
            return False
        self.shelves[shelf].remove(title)
        self.lent[title] = (person, shelf)
        return True

    def give_back(self, title):
        if title not in self.lent:
            return False
        person, shelf = self.lent.pop(title)
        self.shelves[shelf].append(title)
        return True

    def count(self):
        return sum(len(titles) for titles in self.shelves.values())
'''
WORK = ("Write a Python class for a least-recently-used cache with get, put, delete, a size limit and an optional time to live per entry, "
        "then ten unit tests for it.",
        "Here is a Python file:\n\n" + CODE + "\nAdd a due date to lend(), a method overdue(today) that lists the late titles with their "
        "readers, and type hints everywhere. Give the whole file back.")
WORK_TOKENS = 500


class Run(NamedTuple):
    failed: str                   # why it did not start, "" when it did
    start_s: float
    right: tuple                  # one bool per question
    speed: float                  # tokens/s over both coding requests, 0 = not measured


class Verdict(NamedTuple):
    new: bool
    why: str                      # one sentence


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port: int, body: dict, seconds: float = ASK_S) -> dict:
    """One greedy Chat Completions request; thinking stays on."""
    body = {"model": "check", "temperature": 0, "reasoning_effort": "low", **body}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=seconds) as r:
        return json.load(r)


def ask(port: int, text: str, tokens: int, seconds: float = ASK_S) -> tuple:
    """(answer, tokens written, milliseconds of writing)."""
    out = post(port, {"messages": [{"role": "user", "content": text}], "max_tokens": tokens}, seconds)
    t = out.get("timings") or {}
    return out["choices"][0]["message"].get("content") or "", int(t.get("predicted_n") or 0), float(t.get("predicted_ms") or 0)


def _last_words(log: Path, begin: int) -> str:
    try:
        with open(log, "rb") as f:
            f.seek(begin)
            lines = [x.strip() for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()]
    except OSError:
        return ""
    return lines[-1] if lines else ""


def server_command(cfg: Path, port: int) -> list:
    return [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "speedy", "--config", str(cfg), "--host", "127.0.0.1",
            "--port", str(port), "--no-api-key"]


def _stop(proc) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT if os.name != "nt" else signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            pass
    if os.name != "nt":                       # the server, its engine and the picture reader are one group of their own
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    proc.kill()
    proc.wait()


class NotUp(Exception):
    """The server did not come up; the text says why."""


@contextmanager
def serving(cfg: Path, start_s: float = START_S, command=server_command):
    """This config's server on a free port of this PC, stopped at the end: (port, seconds to start, why_gone()); NotUp when it does not start."""
    settings = json.loads(cfg.read_text(encoding="utf-8-sig"))
    log = Path(settings.get("log") or cfg.with_suffix(".log"))
    begin = log.stat().st_size if log.exists() else 0
    port, t0 = _free_port(), time.monotonic()
    with tempfile.TemporaryFile() as said:
        proc = subprocess.Popen(command(cfg, port), cwd=ROOT, stdin=subprocess.DEVNULL, stdout=said, stderr=said, start_new_session=True)
        try:
            while True:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                        if json.load(r).get("loaded"):
                            break
                except (OSError, ValueError):
                    pass
                gone = proc.poll() is not None
                if gone or time.monotonic() - t0 > start_s:
                    said.seek(0)
                    words = [x.strip() for x in said.read().decode("utf-8", "replace").splitlines() if x.strip()]
                    why = _last_words(log, begin) or (words[-1] if words else "it said nothing")
                    raise NotUp(why if gone else f"it was not ready after {start_s:.0f} s ({why})")
                time.sleep(0.5)
            yield port, time.monotonic() - t0, lambda: _last_words(log, begin)
        finally:
            _stop(proc)


def run(cfg: Path, start_s: float = START_S, command=server_command) -> Run:
    """Start this config, ask, time, stop."""
    t0, up, none = time.monotonic(), 0.0, (False,) * len(QUESTIONS)
    try:
        with serving(cfg, start_s, command) as (port, up, last_words):
            right, tokens, ms = [], 0, 0.0
            try:
                for text, want in QUESTIONS:
                    right.append(re.search(want, ask(port, text, 2000)[0], re.I) is not None)
                for i, text in enumerate((WORK[0], *WORK)):         # the first one warms it up: experts move to the cards
                    _, n, t = ask(port, text, WORK_TOKENS)
                    if i:
                        tokens, ms = tokens + n, ms + t
            except (OSError, ValueError, KeyError, IndexError) as e:
                return Run(f"a request failed ({last_words() or e})", up, none, 0.0)
            return Run("", up, tuple(right), tokens / ms * 1000 if ms > 0 else 0.0)
    except NotUp as e:
        return Run(str(e), time.monotonic() - t0, none, 0.0)


def judge(new: Run, old: Run | None) -> Verdict:
    """Pure: the engine and the sentence, from the two runs (`old` None: not run)."""
    if new.failed:
        return Verdict(False, f"the new core did not work on this PC: {new.failed}")
    wrong = [i for i, ok in enumerate(new.right) if not ok]
    if old is None or old.failed:
        if len(wrong) > 1:
            return Verdict(False, f"the new core answered {len(wrong)} of {len(new.right)} test questions wrong on this PC")
        return Verdict(True, f"tested on this PC: {len(new.right) - len(wrong)} of {len(new.right)} test questions right, {new.speed:.0f} tokens/s")
    if any(old.right[i] for i in wrong):       # a question both get wrong says nothing about the core
        return Verdict(False, "the new core answered a test question wrong that the engine of the earlier releases got right on this PC")
    speeds = f"{new.speed:.0f} against {old.speed:.0f} tokens/s on this PC"
    if new.speed < SLOWER * old.speed:
        return Verdict(False, f"the new core is slower here: {speeds}")
    return Verdict(True, f"tested on this PC, answers right, {speeds} (new core against the engine of the earlier releases)")


def compare(new_cfg: Path, old_cfg: Path | None, doubt: bool = True, start_s: float = START_S, runner=None) -> tuple:
    """(verdict, new run, old run or None).  `doubt`: the new core may be slower here, so the other engine is timed however long it takes."""
    runner, t0 = runner or run, time.monotonic()
    new = runner(new_cfg, start_s)
    enough = new.failed or old_cfg is None or (not doubt and all(new.right) and time.monotonic() - t0 > LONG_S)
    old = None if enough else runner(old_cfg, min(start_s, max(OLD_START_S, 3 * new.start_s)))    # one that does not start: the new core stays
    return judge(new, old), new, old


def report(verdict: Verdict, new: Run, old: Run | None) -> str:
    def line(name, r):
        if r is None:
            return f"{name}: not run"
        return f"{name}: " + (f"failed: {r.failed}" if r.failed else f"started in {r.start_s:.0f} s, {sum(r.right)} of {len(r.right)} "
                              f"questions right, {r.speed:.1f} tokens/s")
    return "\n".join((time.strftime("%Y-%m-%d %H:%M"), f"used: {'the new core' if verdict.new else 'the engine of the earlier releases'}",
                      f"why: {verdict.why}", line("new core", new), line("engine of the earlier releases", old))) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new", type=Path)
    ap.add_argument("old", type=Path)
    ap.add_argument("--out", type=Path, help="write the result here too")
    a = ap.parse_args(argv)
    text = report(*(result := compare(a.new, a.old)))
    print(text, end="")
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    return 0 if result[0].new else 1


if __name__ == "__main__":
    sys.exit(main())
