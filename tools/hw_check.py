"""Check a release's engines on another PC or a rented one (Linux, RTX 30 or newer) and write one results file.

    python3 tools/hw_check.py --zip speedy-linux-x64-rtx50.zip                 one card: Qwen4, new core against the earlier engine
    python3 tools/hw_check.py --zip ... --accept-mistral-license               two cards: then Qwen4 on both, Muse, Mistral

    python3 tools/hw_check.py --zip ... --quick --reuse-from DIR               the short check: starts, answers right, a few speeds

`--zip`: the release's engine zip for this card family (without it the published one is downloaded). The model files come from Hugging Face,
or from --reuse-from DIR (any depth): files of the same name and size are linked, not copied. --quick trusts name and size, the full check hashes them.
Every finished step is kept in hw-check/results.json; the same command goes on where it stopped (`--again STEP` repeats one). hw-check/results.txt
is the summary to send back. A step that takes longer than its limit is stopped and the next one runs; after --hours no new step starts, and the last
line says that the rented PC can be deleted. Both hold the PC's hardware, the test prompts below and the answers to them: no names, no card numbers, no keys.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import core_check as C  # noqa: E402
import setup_qwen4 as Q  # noqa: E402

OUT = ROOT / "hw-check"
ENGINE: list = []                                        # --engine PROGRAM, for the installers that would fetch the published zip (use_zip)
REUSE: list = []                                         # --reuse-from, for every installer
QUESTIONS = (*C.QUESTIONS,
             ("What is the capital of Australia? One word.", r"canberra"),
             ("A train leaves at 14:35 and arrives at 17:10. How many minutes is the trip? Number only.", r"\b155\b"),
             ("Sort these numbers from small to large, separated by commas: 9, 4, 11, 1", r"1,\s*4,\s*9,\s*11"),
             ("Which SQL keyword removes duplicate rows from a SELECT? One word.", r"distinct"))
TEXTS = ("Explain in about 150 words how a hash table works.",
         "Write a C function that reverses a singly linked list, with a short comment on each step.",
         "Name five European rivers with the sea each one flows into, one per line.")
QUICK = (C.WORK[0], C.WORK[1], "Write a short story of about 500 words about a lighthouse keeper who finds a letter in a bottle.")   # code, edit, prose
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
    "required": ["city", "unit"]}}}


MINUTES = {"pc": 2, "qwen4-verdict": 60, "qwen4-new": 25, "qwen4-old": 25, "qwen4-two-cards": 35, "muse": 45, "mistral": 60, "qwen4-4bit": 25}
QUICK_MINUTES = 12                                       # a step of --quick


class OutOfTime(BaseException):
    """A step's time is over (not an Exception: nothing inside the step may take it for a failed request)."""


def limited(minutes: float, fn):
    """fn(), ended by OutOfTime after so many minutes; what it started is stopped on the way out."""
    def over(*_):
        raise OutOfTime(f"stopped after {minutes:g} minutes")
    before = signal.signal(signal.SIGALRM, over)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, minutes * 60))
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def picture() -> str:
    """A PNG of 256 x 256: the left half red, the right half blue."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    row = b"\0" + b"\xe0\x10\x10" * 128 + b"\x10\x20\xe0" * 128
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * 256)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def long_text(lines: int) -> str:
    """A made-up stock list (about 22 tokens a line) with one line to find."""
    rows = [f"Shelf {i:05d}: {(i * 7919) % 977} boxes of part {(i * 104729) % 99991:05d}, checked." for i in range(lines)]
    rows[lines // 3] = "Shelf note: the spare key is in the green teapot."
    return "\n".join(rows)


def exercise(cfg: Path) -> dict:
    """Everything asked of one running model."""
    r: dict = {"config": cfg.name}
    try:
        with C.serving(cfg) as (port, up, last_words):
            r["start_s"] = round(up, 1)
            def step(name, fn):
                try:
                    r[name] = fn()
                except Exception as e:                  # noqa: BLE001 - one failed step must not hide the others
                    r[name] = clean(f"FAILED: {type(e).__name__}: {e}; engine: {last_words()}")
            def questions():
                wrong = [q for q, want in QUESTIONS if not re.search(want, C.ask(port, q, 2000)[0], re.I)]
                return {"right": len(QUESTIONS) - len(wrong), "of": len(QUESTIONS), "wrong": wrong}
            def write():
                C.ask(port, C.WORK[0], 500)
                got = [C.ask(port, t, 800) for t in C.WORK]
                return [round(n / ms * 1000, 1) for _, n, ms in got if ms]
            step("questions", questions)
            step("tool_call", lambda: tool_call(port))
            step("picture", lambda: see(port))
            step("writing_tokens_per_s", write)
            step("read_8k", lambda: read(port, 350))
            step("read_32k", lambda: read(port, 1400))
            step("greedy_texts", lambda: [C.ask(port, t, 600)[0] for t in TEXTS])
            r["graphics_memory_used_mib"] = smi("memory.used")
    except C.NotUp as e:
        r["failed"] = clean(str(e))
    return r


def clean(text: str) -> str:
    """Without card numbers and this PC's folder."""
    return re.sub(r"GPU-[0-9a-f-]+", "GPU", text).replace(str(ROOT), ".").replace(str(Path.home()), "~")


def smi(what: str) -> list:
    r = subprocess.run(["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


def pc() -> dict:
    cpu = next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")), platform.machine())
    try:
        import resource                      # not on Windows
        lock = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        lock = "no limit" if lock == resource.RLIM_INFINITY else lock
    except ImportError:
        lock = None
    return {"cards": smi("name"), "memory_mib": smi("memory.total"), "compute": smi("compute_cap"), "driver": smi("driver_version")[:1],
            "pcie": smi("pcie.link.gen.max"), "pcie_lanes": smi("pcie.link.width.max"), "ram_gib": round(Q.ram_gib(), 1), "cpu": cpu,
            "threads": os.cpu_count(), "avx512": "avx512f" in Path("/proc/cpuinfo").read_text(),
            "memlock": lock, "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1e9), "speedy": Q.speedy_version()}


def use_zip(z: Path) -> None:
    """The engine and the picture reader out of our own zip, as setup would unpack the published one."""
    with zipfile.ZipFile(z) as f:
        for part, member in (("engine", "speedy"), ("vision", "speedy-vision-qwen4")):
            exe = Q.part_exe(part)
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.write_bytes(f.read(member))
            exe.chmod(0o755)
            Q.write_stamp(exe, "prebuilt")
    Q.pip_cuda_libs(False)                               # (an installer with --engine leaves them to us)
    ENGINE[:] = ["--engine", str(Q.part_exe("engine"))]


def installer(script: str, *args) -> None:
    more = [x for d in REUSE for x in ("--reuse-from", str(d))]
    p = subprocess.Popen([sys.executable, str(ROOT / "tools" / script), *args, *more], cwd=ROOT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        if p.wait():
            raise RuntimeError(f"{script} ended with code {p.returncode}")
    finally:                                             # out of time: it and the tools it started
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def qwen4(gpus: str, *more) -> tuple:
    """Install for these cards; (the new core's config, the earlier engine's)."""
    mine = ROOT / "configs" / "mine"
    installer("setup_qwen4.py", "--yes", "--core", "new", "--no-start-check", "--gpus", gpus, *more)
    found = sorted((p for p in mine.glob("strata-qwen4-*.json") if not p.name.endswith(".shared-settings.json")), key=lambda p: p.stat().st_mtime)
    new = found[-1]
    uuids = json.loads(new.read_text())["env"]["CUDA_VISIBLE_DEVICES"]
    old = next(p for p in reversed(found) if "fastcore" not in p.name and json.loads(p.read_text())["env"].get("CUDA_VISIBLE_DEVICES") == uuids)
    return new, old


def verdict(gpus: str, *more) -> dict:
    new, old = qwen4(gpus, *more)
    v, n, o = C.compare(new, old)
    return {"new_core": v.new, "why": clean(v.why), "report": clean(C.report(v, n, o)), "configs": [new.name, old.name]}


def two_cards_model(script: str, config: str, *args, check=None) -> dict:
    installer(script, *ENGINE, *args)
    return (check or exercise)(ROOT / "configs" / "mine" / config)


def tool_call(port: int) -> str:
    m = C.post(port, {"messages": [{"role": "user", "content": "What is the weather in Oslo in celsius? Use the tool."}],
                      "tools": [TOOL], "max_tokens": 2000})["choices"][0]["message"]
    call = (m.get("tool_calls") or [{}])[0].get("function", {})
    args = json.loads(call.get("arguments") or "{}")
    return "ok" if call.get("name") == "get_weather" and args.get("city", "").startswith("Oslo") and args.get("unit") == "celsius" else f"WRONG: {m}"[:400]


def see(port: int) -> str:
    m = C.post(port, {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": picture()}},
        {"type": "text", "text": "Which colour is the left half and which the right half? Answer: left, right."}]}], "max_tokens": 2000})
    text = m["choices"][0]["message"].get("content") or ""
    return "ok" if re.search(r"red.*blue", text, re.I | re.S) else f"WRONG: {text[:300]}"


def read(port: int, lines: int) -> dict:
    out = C.post(port, {"messages": [{"role": "user", "content": long_text(lines) + "\n\nWhere is the spare key? One short sentence."}],
                        "max_tokens": 2000}, 600)
    t = out.get("timings") or {}
    return {"tokens": t.get("prompt_n"), "tokens_per_s": t.get("prompt_per_second"),
            "found": "teapot" in (out["choices"][0]["message"].get("content") or "").lower()}


def together(port: int, chats: int) -> dict:
    """So many chats at once: tokens of all replies over the time from the first request to the last answer (reading included)."""
    texts = [f"{QUICK[i % len(QUICK)]} (Version {i + 1}.)" for i in range(chats)]
    t0 = time.monotonic()
    with ThreadPoolExecutor(chats) as pool:
        got = list(pool.map(lambda t: C.ask(port, t, 600, 300), texts))
    return {"tokens_per_s": round(sum(n for _, n, _ in got) / (time.monotonic() - t0), 1), "tokens": [n for _, n, _ in got]}


def quick(cfg: Path, chats: tuple = (), full: bool = True) -> dict:
    """The short check of one config. `full`: questions, tool call, picture, reading; without it the writing speed only."""
    r: dict = {"config": cfg.name}
    try:
        with C.serving(cfg) as (port, up, last_words):
            r["start_s"] = round(up, 1)
            def step(name, fn):
                try:
                    r[name] = fn()
                except Exception as e:                  # noqa: BLE001 - one failed step must not hide the others
                    r[name] = clean(f"FAILED: {type(e).__name__}: {e}; engine: {last_words()}")
            if full:
                step("questions_wrong", lambda: [q for q, want in C.QUESTIONS if not re.search(want, C.ask(port, q, 2000)[0], re.I)])
                step("tool_call", lambda: tool_call(port))
                step("picture", lambda: see(port))
            step("warm_up", lambda: C.ask(port, QUICK[0], 300)[1])
            for kind, text in zip(("code", "edit", "prose"), QUICK):
                def write(text=text):
                    _, n, ms = C.ask(port, text, 800)
                    return round(n / ms * 1000, 1)
                step(f"writing_{kind}_tokens_per_s", write)
            for n in chats:
                step(f"{n}_chats_at_once", lambda n=n: together(port, n))
            if full:
                step("read_32k", lambda: read(port, 1400))
            r["graphics_memory_used_mib"] = smi("memory.used")
    except C.NotUp as e:
        r["failed"] = clean(str(e))
    return r


def four_seats(cfg: Path) -> Path:
    """The new core's config for one card with four chats of up to 64K at once (setup writes such a config for two cards only)."""
    c = json.loads(cfg.read_text())
    c["args"] += ["--batch", "4", "--chat-context", "65536"]
    out = OUT / "four-chats.json"
    out.write_text(json.dumps(c, indent=1))
    return out


def quick_steps(one: str, both: str, mistral: bool) -> dict:
    steps = {"qwen4-new": lambda: quick(qwen4(one)[0]), "qwen4-old": lambda: quick(qwen4(one)[1], full=False),
             "qwen4-four-chats": lambda: quick(four_seats(qwen4(one)[0]), (4,), full=False)}
    if both:
        steps["qwen4-two-cards-new"] = lambda: quick(qwen4(both)[0])
        steps["qwen4-two-cards-old"] = lambda: quick(qwen4(both)[1], full=False)
        steps["qwen4-two-cards-four-chats"] = lambda: quick(qwen4(both, "--context", "4x256k")[0], (4,), full=False)
        steps["muse"] = lambda: two_cards_model("setup_muse.py", "strata-muse.json", "--gpus", both, check=lambda c: quick(c, (1, 4, 8)))
        if mistral:
            steps["mistral"] = lambda: two_cards_model("setup_mistral5.py", "strata-mistral5-nano.json", "--gpus", both, "--accept-license", check=quick)
    return steps


def summary(results: dict) -> str:
    out = []
    for name, r in results.items():
        r = dict(r)
        r.pop("greedy_texts", None)
        out.append(f"== {name}\n" + "\n".join(f"  {k}: {v}" for k, v in r.items()))
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="the release's engine zip for this card family")
    ap.add_argument("--accept-mistral-license", action="store_true", help="you have read and accept Mistral's licence: its step runs")
    ap.add_argument("--again", action="append", default=[], metavar="STEP", help="repeat a finished step")
    ap.add_argument("--only", action="append", default=[], metavar="STEP", help="run only this step (repeatable)")
    ap.add_argument("--quick", action="store_true", help="the short check (about 15 minutes for one card, 30 for two, with the model files at hand)")
    ap.add_argument("--reuse-from", action="append", default=[], type=Path, metavar="DIR", help="a folder with model files already downloaded")
    ap.add_argument("--hours", type=float, help="no longer than this in all (default 3, with --quick 1)")
    a = ap.parse_args(argv)
    if os.name == "nt":
        print("this check is for Linux; on Windows START-HERE.bat sets Speedy up")
        return 1
    try:
        return check(a)
    finally:
        print(f"\nresults: the .txt and .json files in {OUT}\nDONE, copy the results, then delete the pod", flush=True)


def check(a) -> int:
    end = time.monotonic() + (a.hours if a.hours is not None else 1.0 if a.quick else 3.0) * 3600
    REUSE[:] = [d.expanduser().resolve() for d in a.reuse_from]
    gone = [d for d in REUSE if not d.is_dir()]
    if gone:
        raise SystemExit(f"--reuse-from {gone[0]}: no such folder")
    if a.quick:
        os.environ["SPEEDY_REUSE_BY_SIZE"] = "1"
    OUT.mkdir(exist_ok=True)
    kept = OUT / ("results-quick.json" if a.quick else "results.json")
    results = json.loads(kept.read_text()) if kept.exists() else {}
    if a.zip:
        use_zip(a.zip)
    cards = sorted(Q.gpu_table().items(), key=lambda c: -c[1][1])
    if not cards:
        raise SystemExit("no NVIDIA card found (nvidia-smi)")
    one, both = str(cards[0][0]), ",".join(str(i) for i, _ in cards[:2])
    steps = {"pc": pc, "qwen4-verdict": lambda: verdict(one),
             "qwen4-new": lambda: exercise(qwen4(one)[0]), "qwen4-old": lambda: exercise(qwen4(one)[1])}
    if len(cards) > 1:
        steps["qwen4-two-cards"] = lambda: verdict(both)
        steps["muse"] = lambda: two_cards_model("setup_muse.py", "strata-muse.json", "--gpus", both)
        if a.accept_mistral_license:
            steps["mistral"] = lambda: two_cards_model("setup_mistral5.py", "strata-mistral5-nano.json", "--gpus", both, "--accept-license")
    if a.quick:
        steps = {"pc": pc, **quick_steps(one, both if len(cards) > 1 else "", a.accept_mistral_license)}
    elif cards[0][1][1] < 30:
        steps["qwen4-4bit"] = lambda: verdict(one, "--fast-4bit")
    for name, fn in steps.items():
        if (name in results and "failed" not in results[name] and name not in a.again) or (a.only and name not in a.only):
            continue
        print(f"\n######## {name} ({time.strftime('%H:%M')})", flush=True)
        t0 = time.monotonic()
        left = (end - t0) / 60
        if left <= 0:
            print("not started: the time in all (--hours) is over")
            break
        try:
            r = limited(min(QUICK_MINUTES if a.quick else MINUTES[name], left), fn)
        except (Exception, SystemExit, OutOfTime) as e:  # noqa: BLE001 - the next step may still work
            r = {"failed": clean(f"{type(e).__name__}: {e}")}
        results[name] = {**r, "minutes": round((time.monotonic() - t0) / 60, 1)}
        kept.write_text(json.dumps(results, indent=1) + "\n")
        kept.with_suffix(".txt").write_text(summary(results))
        print(summary({name: results[name]}), flush=True)
    return 0


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv[1:]):
        Q.ensure_venv(sys.argv[1:], __file__)
    sys.exit(main())
