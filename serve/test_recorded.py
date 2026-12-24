"""What the server answers, byte for byte: every model family with a fake engine, on /v1/chat/completions, /v1/messages and /v1/responses, streamed
and whole, against the recorded answers in serve/fixtures/recorded/<family>.txt.  For changes that must not change an answer (moving code).

    python -m unittest serve.test_recorded              compare; a difference is shown as a diff
    python -m serve.test_recorded --record              record again (then read `git diff serve/fixtures/recorded`)

A block of a recording is one request: its name, what the engine was given (the prompt as text, or the request it was first shown for; the sampling), then the status, the content type
and the body.  Ids are numbered in the order they appear (<call 1>), times are <time>; `data: ~` is a chat chunk that begins as the first one of
its stream does, up to its delta."""
from __future__ import annotations

import base64
import contextlib
import difflib
import io
import os
import re
import struct
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from unittest import mock

from serve import test_families as F, mistral5, muse, structured
from serve.ds_pictures import DsPictures

FOLDER = Path(__file__).resolve().parent / "fixtures" / "recorded"
APIS = ("chat", "anthropic", "responses")
TOOLS = [{"name": "read", "description": "Read a file.", "parameters": {"type": "object", "required": ["path"], "properties": {
              "path": {"type": "string"}, "lines": {"type": "integer"}}}},
         {"name": "ping", "description": "Ping.", "parameters": {"type": "object", "properties": {}}}]
READ = ("read", {"path": "a.py", "lines": 20})
SCHEMA = {"type": "object", "properties": {"sum": {"type": "integer"}}, "required": ["sum"], "additionalProperties": False}


def png(w=56, h=56) -> str:
    """A grey picture as a data: URL."""
    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + part(b"IDAT", zlib.compress((b"\0" + b"\x80" * w) * h)) + part(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


class Reader:
    """A picture reader that makes three rows of every picture."""

    def __init__(self, folder):
        self.dir = Path(folder)

    def encode(self, source):
        path = self.dir / "picture.sve"
        path.write_bytes(b"rows")
        return path, 3


def reader(family, folder):
    ids = F.Words(F.FAMILIES[family].specials, F.FAMILIES[family].end).ids
    if family == "deepseek":
        return DsPictures(ids["<｜deepseek_image｜>"], tmp_dir=folder)
    if family == "mistral":
        return mistral5.MistralPictures(ids["[IMG]"], ids["[IMG_END]"], tmp_dir=folder)
    if family == "muse":
        r = muse.MusePictures(tmp_dir=folder)
        r.image_token = ids["<|image|>"]
        return r
    return Reader(folder)


# ------------------------------------------------------------------------------------------------ the requests
def history(api) -> dict:
    """A chat that goes on behind a call and its result."""
    if api == "chat":
        return {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Read a.py"},
                             {"role": "assistant", "content": "I read it.", "reasoning_content": "Look.",
                              "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}]},
                             {"role": "tool", "tool_call_id": "c1", "content": "x = 1"}, {"role": "user", "content": "So?"}]}
    if api == "anthropic":
        return {"system": "Be brief.", "messages": [
            {"role": "user", "content": "Read a.py"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Look.", "signature": ""}, {"type": "text", "text": "I read it."},
                                              {"type": "tool_use", "id": "c1", "name": "read", "input": {"path": "a.py"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "x = 1"}, {"type": "text", "text": "So?"}]}]}
    return {"instructions": "Be brief.", "input": [
        {"role": "user", "content": "Read a.py"}, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I read it."}]},
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": '{"path": "a.py"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "x = 1"}, {"role": "user", "content": "So?"}]}


def shown(api) -> dict:
    """A message with a picture."""
    if api == "chat":
        return {"messages": [{"role": "user", "content": [{"type": "text", "text": "What is it?"}, {"type": "image_url", "image_url": {"url": png()}}]}]}
    if api == "anthropic":
        return {"messages": [{"role": "user", "content": [{"type": "text", "text": "What is it?"}, {"type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": png().split(",")[1]}}]}]}
    return {"input": [{"role": "user", "content": [{"type": "input_text", "text": "What is it?"}, {"type": "input_image", "image_url": png()}]}]}


def named(api, name) -> dict:
    return {"tool_choice": {"chat": {"type": "function", "function": {"name": name}}, "anthropic": {"type": "tool", "name": name},
                            "responses": {"type": "function", "name": name}}[api]}


def schema(api) -> dict:
    if api == "chat":
        return {"response_format": {"type": "json_schema", "json_schema": {"name": "s", "strict": True, "schema": SCHEMA}}}
    return {"text": {"format": {"type": "json_schema", "name": "s", "strict": True, "schema": SCHEMA}}}


def effort(api, word) -> dict:
    return {"chat": {"reasoning_effort": word}, "anthropic": {"thinking": {"type": "disabled"}} if word == "none" else {"output_config": {"effort": word}},
            "responses": {"reasoning": {"effort": word}}}[api]


WHOLE = ("tool_choice none", "low effort, sampling", "json schema missed", "picture", "picture refused", "tool_choice nothing")


def cases(k):
    """(name, what the model says, tools, the request's other fields for an API, the APIs).  The ones in WHOLE are not asked for as streams."""
    both = [READ, ("ping", {})]
    yield "answer", k.reply("Add them.", "It is 4."), (), lambda api: {}, APIS
    yield "tool call", k.reply("Look.", "I read it.", [READ]), TOOLS, lambda api: {}, APIS
    yield "two calls after a result", k.reply("More.", "", both), TOOLS, history, APIS
    yield "undeclared tool", k.reply("Look.", "I look.", [("search", {"q": "x"})]), TOOLS, lambda api: {}, APIS
    yield "tool_choice none", k.reply("No tools.", "It is 4."), TOOLS, lambda api: {"tool_choice": {"type": "none"} if api == "anthropic" else "none"}, APIS
    yield "call cut off", k.reply("Look.", "", [("read", {"path": "a b c d e f g h i j k l m n o p q r s t u v w x y z"})]), TOOLS, \
        lambda api: {"max_output_tokens" if api == "responses" else "max_tokens": 40}, APIS
    yield "thinking off", k.reply(None, "It is 4."), (), lambda api: effort(api, "none"), APIS
    yield "low effort, sampling", k.reply("Add.", "It is 4."), (), lambda api: {**effort(api, "low"), "temperature": 0.5, "top_p": 0.9, "seed": 7}, APIS
    yield "stop string", k.reply("Add.", "It is 4. END And more."), (), lambda api: {"stop_sequences" if api == "anthropic" else "stop": ["END"]}, ("chat", "anthropic")
    yield "json schema", k.reply("Add.", '{"sum": 4}'), (), schema, ("chat", "responses")
    yield "json schema missed", k.reply("Add.", "It is 4."), (), schema, ("chat", "responses")
    yield "picture refused", k.reply("Look.", "A grey square."), (), shown, APIS


BAD = [("no JSON", "chat", b"{"), ("no messages", "chat", {"messages": []}), ("no messages", "anthropic", {"messages": []}), ("no input", "responses", {"input": []}),
       ("a role that is no text", "chat", {"messages": [{"role": 1, "content": "x"}]}), ("temperature that is no number", "chat", {"temperature": "hot"}),
       ("temperature that is no number", "responses", {"temperature": "hot"}), ("too many stop strings", "chat", {"stop": list("abcde")}),
       ("tools that are no list", "anthropic", {"tools": "read"}), ("previous_response_id", "responses", {"previous_response_id": "resp_1"}),
       ("schema with tools", "chat", {**schema("chat"), "tools": [{"type": "function", "function": TOOLS[0]}]})]


# ------------------------------------------------------------------------------------------------ the recording
_IDS = [("call", r"call_[0-9a-f]{16}_\d+"), ("chat", r"chatcmpl-[0-9a-f]{24}"), ("msg", r"msg_[0-9a-f]{24,32}"), ("resp", r"resp_[0-9a-f]{32}"),
        ("item", r"(?:rs|fc|ctc)_[0-9a-f]{32}")]
_ID = re.compile("|".join(f"(?P<{n}>{p})" for n, p in _IDS))
_TIME = re.compile(r'("(?:created|created_at|completed_at)": )\d+(?:\.\d+)?')


def settled(raw: str) -> str:
    """The body with its ids numbered and its times named, and the repeated head of the chat chunks left out."""
    seen, count = {}, {}

    def number(m):
        if m.group() not in seen:
            count[m.lastgroup] = count.get(m.lastgroup, 0) + 1
            seen[m.group()] = f"<{m.lastgroup} {count[m.lastgroup]}>"
        return seen[m.group()]
    raw = _TIME.sub(r"\1<time>", _ID.sub(number, raw))
    first = re.match(r'data: (\{"id": "<chat 1>".*?"delta": )', raw)
    return raw if first is None else raw[:first.end()] + raw[first.end():].replace("data: " + first.group(1), "data: ~")


def ask(s, title, path, body, prompts=True) -> str:
    """One request -> its block.  A prompt that was written out before is named by the request that had it."""
    s.engine.prompts, s.engine.samplings, s.engine.turns = [], [], 0
    data = body if isinstance(body, bytes) else F.json.dumps(body).encode()
    req = urllib.request.Request(s.base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        r = e
    with r:
        text = r.read().decode()
        head = f"{r.status} {r.headers.get('Content-Type')}"
    title = f"{title}: {path}"
    out = [f"=== {title}"]
    if prompts:
        for p, sampling in zip(s.engine.prompts, s.engine.samplings):
            p = F.json.dumps(s.tok.decode(p), ensure_ascii=False).replace("\\n", "\n       ")
            out += ["prompt " + (f"of {s.shown[p]}" if p in s.shown else p), "engine " + F.json.dumps(sampling, sort_keys=True, ensure_ascii=False)]
            s.shown.setdefault(p, title)
    return "\n".join([*out, head, settled(text).rstrip("\n"), ""])


def sent(sampling, max_new) -> dict:
    """What the engine is told beside the prompt (the request's own fields travel along: those are left out)."""
    keys = ("temperature", "top_p", "top_k", "min_p", "seed", "stop", "logit_bias", "repetition_penalty", "presence_penalty", "frequency_penalty")
    return {"max_new": max_new, **{k: sampling[k] for k in keys if (sampling or {}).get(k) is not None}}


def record(family: str) -> str:
    """Every request to a server of this family -> the text of its recording."""
    blocks = []

    def watch(s):
        say = s.engine.generate

        def generate(ids, max_new, sampling, cancel, embeddings=None):
            s.engine.samplings.append(sent(sampling, max_new))
            return say(ids, max_new, sampling, cancel, embeddings)
        s.engine.samplings, s.engine.generate, s.shown = [], generate, {}
        return s

    def run(s, title, said, tools, more, apis):
        s.engine.says(said)
        for api in apis:
            for stream in (False,) if title in WHOLE else (False, True):
                path, body = F.request(api, "What is 2+2?", tools, stream, max_tokens=4000)
                body.update(more(api))
                if api == "responses":
                    body.pop("messages", None)
                blocks.append(ask(s, f"{title}, {'streamed' if stream else 'whole'}", path, body, prompts=not stream))
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("SPEEDY_", "STRATA_"))}
    # (without jsonschema, which is optional: the same answers where it is installed and where it is not)
    with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(structured, "_jsonschema", False), tempfile.TemporaryDirectory() as folder:
        with F.Server(family) as s:
            watch(s)
            for title, said, tools, more, apis in cases(s.kind):
                run(s, title, said, tools, more, apis)
            for name in ("ping", "nothing"):
                forced = s.kind.reply(None, "It is 4.") if name == "nothing" else "Now.\n</think>\n\n"
                if name == "nothing" or family in ("qwen3.8", "qwen4"):
                    run(s, f"tool_choice {name}", forced, TOOLS, lambda api, name=name: named(api, name), ("chat", "anthropic"))
            s.engine.says(s.kind.reply("Add.", "It is 4."))
            for title, api, more in BAD:
                path, body = F.request(api, "What is 2+2?")
                blocks.append(ask(s, title, path, more if isinstance(more, bytes) else {**body, **more}))
            blocks.append(ask(s, "a prompt that is too long", *F.request("chat", "word " * 40000), prompts=False))
            blocks.append(ask(s, "a prompt that is too long", *F.request("responses", "word " * 40000), prompts=False))
            blocks.append(ask(s, "no such endpoint", "/v1/completions", {"model": "m", "prompt": "x"}))
            blocks.append(ask(s, "count", "/v1/messages/count_tokens", F.request("anthropic", "What is 2+2?", TOOLS)[1]))
        if family != "inkling":                          # (its engine reads no pictures: serve/inkling_kind.py)
            with F.Server(family, vision=reader(family, folder)) as s:
                run(watch(s), "picture", s.kind.reply("Look.", "A grey square."), (), shown, APIS)
    return "\n".join(blocks).replace(folder, "<folder>")


def shortened(lines, keep=400) -> list[str]:
    """Long lines of a diff cut to the part that differs (from the line at the same place on the other side)."""
    out, i = [], 0
    while i < len(lines):
        a = i
        while i < len(lines) and lines[i].startswith("-") and not lines[i].startswith("---"):
            i += 1
        b = i
        while i < len(lines) and lines[i].startswith("+") and not lines[i].startswith("+++"):
            i += 1
        old, new = lines[a:b], lines[b:i]
        if a == i:
            out.append(lines[i][:keep])
            i += 1
        for side, other in ((old, new), (new, old)):
            for k, line in enumerate(side):
                at = max(0, len(os.path.commonprefix([line[1:], other[k][1:]])) - 100) if k < len(other) and len(line) > keep else 0
                part = line[1 + at:1 + at + keep]
                out.append(line[0] + ("... " if at else "") + part + (" ..." if len(line) > 1 + at + keep else ""))
    return out


class Recorded(unittest.TestCase):
    maxDiff = None

    def same(self, family):
        with contextlib.redirect_stdout(io.StringIO()):
            now = record(family)
        path = FOLDER / f"{family}.txt"
        before = path.read_text(encoding="utf-8")
        if now != before:
            lines = list(difflib.unified_diff(before.splitlines(), now.splitlines(), f"recorded/{family}.txt", "now", n=2, lineterm=""))
            # the request each part of the difference belongs to
            title, at, old, out = "", 0, before.splitlines(), []
            for line in lines[:120]:
                m = re.match(r"@@ -(\d+)", line)
                if m:
                    at = int(m.group(1))
                    title = next((x for x in reversed(old[:at + 2]) if x.startswith("=== ")), "")
                    out.append(title)
                out.append(line)
            out = shortened(out)
            more = f"\n... {len(lines) - 120} more lines" if len(lines) > 120 else ""
            self.fail(f"{family}: the server answers otherwise than recorded (meant so? python -m serve.test_recorded --record)\n" + "\n".join(out) + more)


for _family in F.FAMILIES:
    setattr(Recorded, "test_" + _family.replace(".", "_"), lambda self, family=_family: self.same(family))


if __name__ == "__main__":
    if "--record" in sys.argv:
        FOLDER.mkdir(parents=True, exist_ok=True)
        for name in F.FAMILIES:
            with contextlib.redirect_stdout(io.StringIO()):
                text = record(name)
            (FOLDER / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
            print(f"{name}: {text.count('=== ')} requests, {len(text) // 1024} KB")
    else:
        unittest.main()
