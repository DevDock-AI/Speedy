#!/usr/bin/env python3
"""tools/reread_check.py - how often does a chat leave its stored tokens where the model's own reply comes back? (no engine, no GPU)

The engine keeps a chat as tokens: the prompt it read and the reply it wrote.  The next request brings that reply back as text, and the server
makes tokens of it again.  Where they differ from the stored ones, the engine reads the rest of the chat again.  This tool plays recorded TEST
sessions through the real server with an engine that repeats the recorded token ids, and compares the tokens of prompt N+1 with prompt N + reply N.

    python tools/reread_check.py --family mistral5 --tokenizer DIR SESSIONS...      (a folder of SPEEDY_CHAT_LOG_DIR, or requests*.jsonl.gz
                                                                                     of a session archive; several are read in turn)
    --thinking sent|trimmed|dropped    as the client sent it (default); without the white space at the ends of the thinking and the answer; or
                               without the thinking, as many chat clients do
    --splice off               the reply's own tokens never used: what the plain text would give
    --limit N                  at most N sessions (the longest first); --json FILE writes the numbers

It prints counts only, never a chat's text.  One line: turns whose reply came back, how many of them parted from the stored tokens, and how many
stored tokens lie behind the parting (all of them are read again; an engine that can only go back to a kept position reads more)."""
from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import gzip
import io
import json
import os
import statistics
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

FAMILIES = ("qwen", "qwen4", "mistral5", "muse", "deepseek41", "inkling2")


# ------------------------------------------------------------------------------------------------ recorded sessions
def archive_rows(path):
    """requests*.jsonl.gz: each line holds the messages that are new since the line before it."""
    chats = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = tuple(str(r.get(k)) for k in ("run", "task", "trial", "session", "parent_session", "titling"))
            have = chats.setdefault(key, [])
            messages = (have[-1]["messages"] if have else [])[:r.get("msg_offset", 0)]
            whole = len(messages) == r.get("msg_offset", 0)
            system = r.get("system")
            resp = r.get("response") or {}
            have.append({"messages": messages + (r.get("messages") or []), "ids": r.get("output_ids") if whole else None,
                         "system": system if system else (have[-1].get("system") if have else None),
                         "tools": r.get("tool_schemas") or (have[-1].get("tools") if have else None), "finish": resp.get("finish_reason")})
    for rows in chats.values():
        for r in rows:
            system = r.pop("system")
            if system and not any(m.get("role") == "system" for m in r["messages"]):
                r["messages"] = [m if isinstance(m, dict) else {"role": "system", "content": m} for m in system] + r["messages"]
        yield rows


def log_rows(folder):
    """The segments of a SPEEDY_CHAT_LOG_DIR: a chat is found by its messages, each request holds those of the one before it."""
    from serve import chat_log
    recs = [r for s in sorted(glob.glob(os.path.join(folder, "seg-*"))) for r in chat_log.load(s)]
    chats = []
    for r in sorted(recs, key=lambda r: r["time"]):
        q = r["request"]
        if not isinstance(q.get("messages"), list):
            continue
        row = {"messages": q["messages"], "ids": r["output_ids"], "tools": q.get("tools"), "finish": r.get("finish"),
               "extra": {k: q[k] for k in ("reasoning_effort", "tool_choice") if k in q}}
        for c in chats:
            if follows(c[-1]["messages"], row["messages"]):
                c.append(row)
                break
        else:
            chats.append([row])
    return chats


def follows(old, new):
    return len(new) > len(old) and new[:len(old)] == old and new[len(old)].get("role") == "assistant"


def sessions(paths):
    for p in paths:
        if os.path.isdir(p) and glob.glob(os.path.join(p, "seg-*")):
            yield from log_rows(p)
        else:
            for f in sorted(glob.glob(os.path.join(p, "requests*.jsonl.gz"))) if os.path.isdir(p) else [p]:
                yield from archive_rows(f)


# ------------------------------------------------------------------------------------------------ the server with a repeating engine
class Repeats:
    """An engine that writes the ids it is given next, whatever the prompt is."""

    def __init__(self):
        self.max_context, self.next, self.prompts = 1 << 22, [], []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        out, self.next = self.next, []                       # (a second pass of one request gets nothing)
        yield from out


def tokenizer(folder):
    import speedy_tokenizer as ST
    d = Path(folder)
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * (max(vocab.values()) + 1)
    for t, i in vocab.items():
        tokens[i] = t
    cfg = json.loads((d / "tokenizer.json").read_text(encoding="utf-8")) if (d / "tokenizer.json").exists() else {}
    return ST.Tokenizer(tokens, (d / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((d / "token_type.json").read_text()),
                        cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)


def service(family, tok, folder, template=None):
    from serve.frontend import ChatTemplate
    from serve.server import Service
    tpl = Path(template) if template else Path(folder) / "chat_template.jinja"
    if family == "deepseek41":
        from serve import dsml
        tpl = dsml.pick_template(tpl)[0]
    if not tpl.exists():
        raise SystemExit(f"no chat template: {tpl}")
    svc = Service(Repeats(), tok, ChatTemplate(tpl))
    svc.model_arch = {"qwen": "qwen4exp", "qwen4": "qwen4exp"}.get(family, family)
    svc.set_family(None if family.startswith("qwen") else family)
    svc.answer_room = False                                  # a recorded reply is repeated as it was, no limit steps in
    svc.reasoning_budget = lambda sampling: None
    svc.inkling_thinking_budget = 0
    svc.undeclared_tool_calls = "call"
    return svc


class Client:
    """Sends the recorded requests; the tool call ids are those this server gives out."""

    def __init__(self, svc):
        from serve.server import serve
        self.svc, self.httpd = svc, serve(svc, port=0)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions"
        self.ids = {}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def messages(self, rows, thinking):
        out = copy.deepcopy(rows)
        for m in out:
            for c in m.get("tool_calls") or []:
                c["id"] = self.ids.get(c.get("id"), c.get("id"))
            if m.get("tool_call_id"):
                m["tool_call_id"] = self.ids.get(m["tool_call_id"], m["tool_call_id"])
            if thinking == "dropped":
                m.pop("reasoning_content", None)
            for k in ("reasoning_content", "content") if thinking == "trimmed" and m.get("role") == "assistant" else ():
                if isinstance(m.get(k), str):
                    m[k] = m[k].strip()
        return out

    def ask(self, row, thinking):
        ids = list(row["ids"] or [])
        stop = row.get("finish") != "length"
        if stop and not (ids and ids[-1] in self.svc.stop_ids):
            ids.append(min(self.svc.stop_ids))
        eng = self.svc.engine
        eng.next, eng.prompts = ids, []
        body = {"model": "x", "messages": self.messages(row["messages"], thinking), "max_tokens": 1 << 20 if stop else max(1, len(ids)),
                **(row.get("extra") or {})}
        if row.get("tools"):
            body["tools"] = row["tools"]
        rq = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(rq, timeout=600) as r:
            reply = json.load(r)["choices"][0]["message"]
        return eng.prompts[0], ids[:-1] if ids and ids[-1] in self.svc.stop_ids else ids, reply


def same_reply(sent, given):
    """The client sent back what it was given: the same answer but for white space at its ends, the same calls."""
    def calls(m):
        out = []
        for c in m.get("tool_calls") or []:
            f = c.get("function") or {}
            a = f.get("arguments")
            with contextlib.suppress(ValueError, TypeError):
                a = json.loads(a)
            out.append((f.get("name"), a))
        return out
    text = [m.get("content") if isinstance(m.get("content"), str) else "" for m in (sent, given)]
    return text[0].strip() == text[1].strip() and calls(sent) == calls(given)


def common(a, b):
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if a[:mid] == b[:mid] else (lo, mid - 1)
    return lo


def check(svc, chats, thinking="sent", errors=None):
    """[{parted, again, held, where, edited}] of every turn whose reply came back in the next request."""
    out, client = [], Client(svc)
    try:
        for rows in chats:
            client.ids, held = {}, None
            svc.recent_reasoning.clear()
            svc.reasoning_by_call.clear()
            svc.reasoning_size[:] = [0, 0]
            for i, row in enumerate(rows):
                try:
                    prompt, gen, reply = client.ask(row, thinking)
                except (urllib.error.HTTPError, IndexError) as e:
                    if errors is not None:
                        errors.append(getattr(e, "code", type(e).__name__))
                    held = None
                    continue
                if held is not None:
                    n = common(held["ids"], prompt)
                    out.append({"parted": n < len(held["ids"]), "again": len(held["ids"]) - n, "held": len(held["ids"]), "edited": held["edited"],
                                "where": None if n >= len(held["ids"]) else "before the reply" if n < held["prompt"] else
                                "at its last token" if n == len(held["ids"]) - 1 else "in the reply"})
                held = None
                if i + 1 < len(rows) and row["ids"] and follows(row["messages"], rows[i + 1]["messages"]):
                    sent = rows[i + 1]["messages"][len(row["messages"])]
                    if len(sent.get("tool_calls") or []) == len(reply.get("tool_calls") or []):
                        for a, b in zip(sent.get("tool_calls") or [], reply.get("tool_calls") or []):
                            client.ids[a.get("id")] = b["id"]
                    held = {"ids": prompt + gen, "prompt": len(prompt), "edited": not same_reply(sent, reply)}
    finally:
        client.close()
    return out


def summary(rows):
    said = [r for r in rows if not r["edited"]]
    bad = [r for r in said if r["parted"]]
    where = {}
    for r in bad:
        where[r["where"]] = where.get(r["where"], 0) + 1
    return {"turns": len(said), "parted": len(bad), "share": round(100.0 * len(bad) / len(said), 1) if said else None,
            "again": sum(r["again"] for r in bad), "again_median": int(statistics.median(r["again"] for r in bad)) if bad else 0,
            "held": sum(r["held"] for r in said), "where": where, "edited_by_client": len(rows) - len(said)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--template")
    ap.add_argument("--thinking", choices=("sent", "trimmed", "dropped"), default="sent")
    ap.add_argument("--splice", choices=("on", "off"), default="on")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--part", default="0/1", help="I/N: every N-th session from the I-th on")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    svc = service(a.family, tokenizer(a.tokenizer), a.tokenizer, a.template)
    if a.splice == "off":
        svc._splice_restored = lambda messages, prompt, log=True: None
    chats = [c for c in sessions(a.paths) if len(c) > 1 and any(r["ids"] for r in c)]
    if a.limit:
        chats = sorted(chats, key=len, reverse=True)[:a.limit]
    i, n = map(int, a.part.split("/"))
    chats = chats[i::n]
    errors, said = [], io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):     # (the server's own lines hold chat text)
        rows = check(svc, chats, a.thinking, errors)
    s = {"family": a.family, "thinking": a.thinking, "splice": a.splice, "sessions": len(chats), **summary(rows), "refused": len(errors)}
    print(f"{s['family']}, thinking {s['thinking']}, own tokens {s['splice']}: {s['sessions']} sessions, {s['turns']} replies came back, {s['parted']} "
          f"parted from the stored tokens ({s['share']} %), {s['again']} stored tokens read again (median {s['again_median']}); where: "
          f"{json.dumps(s['where'])}; changed by the client: {s['edited_by_client']}; refused: {s['refused']}")
    if a.json:
        Path(a.json).write_text(json.dumps({**s, "rows": rows}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
