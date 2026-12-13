#!/usr/bin/env python3
"""The fast-mac switches off and on, on a Mac that already runs Qwen4-35B-A3B with Speedy (see ../../fast-mac-test.sh).

Builds this folder's engine, then starts it several times with your own Qwen4 config, one setting per start, in the
order A B C B A C, and prints a small table.  Your Speedy folder stays as it is, except that
cmake and ninja are added to its .venv if they are missing.  Nothing is sent.

  A  the engine as it is today (switches off)
  B  STRATA_METAL_FULL_LAYERS=1 STRATA_METAL_STREAM_HOSTPIPE=1, the same expert memory as A
  C  as B, with the expert memory at 16.2 GB for Q3, so that every expert fits (0.2 GB more than A)
"""
from __future__ import annotations

import json
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fast-mac-results"
LIMIT_S = 10 * 60                                  # for the runs; the one-time build comes before
FAKE = os.environ.get("FAST_MAC_FAKE_ENGINE")      # a stand-in engine: checks this script without a Mac
ON = {"STRATA_METAL_FULL_LAYERS": "1", "STRATA_METAL_STREAM_HOSTPIPE": "1"}
CODE = ("Write a Python class LRUCache with get, put, delete and resize, using a dict and a doubly linked list, with type hints and "
        "docstrings. Then write unittest tests for every method. Only code, no explanation.")
TEXT = "Tell a story about a lighthouse keeper who finds an old map in a bottle. At least five paragraphs."


def say(s=""):
    print(s, flush=True)


def sh(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def swapouts() -> int:
    m = re.search(r"Swapouts:\s+(\d+)", sh("vm_stat"))
    return int(m.group(1)) if m else 0


def arms_for(cfg: dict) -> dict:
    arena = (cfg.get("env") or {}).get("STRATA_METAL_ARENA_GB")
    arms = {"A": {}, "B": dict(ON)}
    if arena == "16":                              # Q3 on a 32 GB Mac: setup's own value
        arms["C"] = {**ON, "STRATA_METAL_ARENA_GB": "16.2"}
    return arms


def build(speedy: Path) -> Path:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "metal"))
    for name in ("llama.cpp", "metal-cpp"):        # reuse what your Speedy folder already downloaded
        src, dst = speedy / "third_party" / name, ROOT / "third_party" / name
        if src.is_dir() and not dst.exists():
            dst.symlink_to(src)
    import setup as S
    import setup_mac as M
    if M.engine_pids():
        raise SystemExit("A Speedy engine is running. Stop it first (close its window), then run this again.")
    return M.build_engine(S.get_llama_cpp(), shape="qwen4_35b")


def tokenizer(cfg: dict):
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    tp = Path(cfg["tokenizer"])
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    tc = {}
    if (tp / "tokenizer.json").exists():
        tc = json.loads((tp / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((tp / "token_type.json").read_text()), tc.get("pre") or "qwen35", tc.get("special_ids") or None)


def prompts(tok) -> list:
    def chat(body: str) -> list:
        return tok.encode(f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    doc = tok.decode(tok.encode((ROOT / "serve" / "frontend.py").read_text(encoding="utf-8")[:40000])[:6000])
    return [("warm", chat("Say hello."), 24), ("code", chat(CODE), 256), ("text", chat(TEXT), 256),
            ("long", chat(doc + "\n\nList the functions of this file with one sentence each."), 96)]


def last_number(log: str, pattern: str):
    m = re.findall(pattern, log)
    return float(m[-1]) if m else None


def run_arm(name: str, n: int, extra: dict, cfg: dict, exe: str, tasks: list) -> dict:
    from serve.server import StrataEngine, child_env
    log = OUT / f"engine-{n}-{name}.log"
    log.unlink(missing_ok=True)
    env = {**child_env(cfg), **extra, "STRATA_METAL_PROFILE": "1"}
    for k in ON:
        if k not in extra:
            env.pop(k, None)
    sw = swapouts()
    t0 = time.time()
    eng = StrataEngine(exe, list(cfg["args"]), cwd=cfg.get("cwd"), log=str(log), env=env)
    r = {"arm": name, "load_s": time.time() - t0, "out": {}}
    try:
        for task, ids, new in tasks:
            got = [t for t in eng.generate(ids, new, {"temperature": 0}, threading.Event()) if t is not None]
            d = dict(eng.last)
            r["out"][task] = got
            if d.get("decode_ms") and len(got) > 1:
                r[task] = len(got) / (d["decode_ms"] / 1000)
            if task == "long" and d.get("prompt_ms"):
                r["read"] = (d.get("prompt_read") or d["prompt_tokens"]) / (d["prompt_ms"] / 1000)
            if task == "text":
                txt = log.read_text(encoding="utf-8", errors="replace")
                r["win2"] = last_number(txt, r"window T2\s+\d+ x\s+([\d.]+) ms")
    finally:
        eng.close()
    txt = log.read_text(encoding="utf-8", errors="replace")
    r["stops"] = last_number(txt, r"([\d.]+) host stops per window")
    r["mem"] = last_number(txt, r"after the fill: the process holds ([\d.]+) GB")
    r["swapped"] = swapouts() - sw
    if extra and not FAKE and "whole layers on:" not in txt:
        r["note"] = "the switch did not turn on (see " + log.name + ")"
    return r


def table(res: list, arms: dict) -> str:
    names = [a for a in arms if any(r["arm"] == a for r in res)]
    head = {"A": "A: off", "B": "B: on", "C": "C: on, 16.2 GB"}
    def med(a, k):
        v = [r[k] for r in res if r["arm"] == a and r.get(k) is not None]
        return statistics.median(v) if v else None
    rows = []
    for label, key, f in (("Writing code, tok/s", "code", "{:.1f}"), ("Writing text, tok/s", "text", "{:.1f}"),
                          ("Writing after a long prompt, tok/s", "long", "{:.1f}"), ("Reading 6,000 tokens, tok/s", "read", "{:.0f}"),
                          ("One 2-token step, ms", "win2", "{:.1f}"), ("Stops per step", "stops", "{:.1f}"),
                          ("Memory, GB", "mem", "{:.1f}"), ("Pages swapped out", "swapped", "{:.0f}")):
        base, cells = med("A", key), []
        for a in names:
            v = med(a, key)
            c = "40" if v is None and key == "stops" and a == "A" else "-" if v is None else f.format(v)
            if a != "A" and v and base and "tok/s" in label:
                c += f" ({100 * (v / base - 1):+.0f}%)"
            cells.append(c)
        rows.append([label] + cells)
    same = ["Same words as A"]
    ref = next((r["out"] for r in res if r["arm"] == "A"), {})
    for a in names:
        same.append("yes" if all(r["out"] == ref for r in res if r["arm"] == a) else "NO")
    rows.append(same)
    all_rows = [[""] + [head[a] for a in names]] + rows
    w = [max(len(x[i]) for x in all_rows) for i in range(len(all_rows[0]))]
    lines = ["  ".join(x[0].ljust(w[0]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(x)) for x in all_rows]
    lines.insert(1, "-" * len(lines[0]))
    lines += [f"Note, run {r['arm']}: {r['note']}" for r in res if r.get("note")]
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) != 2:
        say(__doc__)
        return 2
    speedy = Path(sys.argv[1]).resolve()
    found = [p for q in ("q3_k_xl", "q2_k_xl") if (p := speedy / f"strata-qwen4-{q}.json").exists()]
    if not found:
        say(f"No Qwen4 config in {speedy}")
        return 1
    cfg = json.loads(found[0].read_text(encoding="utf-8-sig"))
    say(f"Config: {found[0].name}")
    if not FAKE:
        if re.search(r"lowpowermode\s+1", sh("pmset", "-g")):
            say("Low Power Mode is on: the numbers will be about 13% lower. Turn it off for a fair test.")
        if "Battery Power" in sh("pmset", "-g", "batt"):
            say("The Mac is on battery: plug in the charger for a fair test.")
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    if FAKE:
        sys.path.insert(0, str(ROOT))
        exe = FAKE
    else:
        say("Building the test engine (the first time only; setup says 5-15 minutes) ...")
        exe = str(build(speedy))
        say(f"Built in {time.time() - t0:.0f} s.")
    arms = arms_for(cfg)
    tasks = prompts(tokenizer(cfg))
    order = ["A", "B", "C", "B", "A", "C"] if "C" in arms else ["A", "B", "B", "A"]
    t1 = time.time()
    res, longest = [], 0.0
    for n, a in enumerate(order, 1):
        if res and time.time() - t1 + longest > LIMIT_S:
            say("Time is up: the remaining runs are left out.")
            break
        say(f"Run {n} of {len(order)} ({a}) ...")
        s = time.time()
        res.append(run_arm(a, n, arms[a], cfg, exe, tasks))
        longest = max(longest, time.time() - s)
        r = res[-1]
        say(f"  code {r.get('code', 0):.1f}, text {r.get('text', 0):.1f}, reading {r.get('read', 0):.0f} tok/s, {time.time() - s:.0f} s")
    t = table(res, arms)
    info = f"{platform.platform()}, {sh('sysctl', '-n', 'machdep.cpu.brand_string').strip()}, {found[0].name}"
    (OUT / "result.txt").write_text(info + "\n" + t + "\n", encoding="utf-8")
    (OUT / "runs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    say("\n" + t + f"\n\nSaved in {OUT / 'result.txt'}. Nothing was sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
