"""A tool call announced while it is written never vanishes, however the model ends it.

Live (an agent, Qwen3.8-Flash-Next): a long `write` ended `</parameter>\\n<<parameter name>path>\\n</invoke>\\n\\n</function>\\n
</tool_call>`.  The value's end could not be found, and the reply reached the client with no text and no call ("stop").

    python -m unittest serve.test_tool_call_lost -v
"""
import json
import os
import tempfile
import unittest
import urllib.request
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate, OutputParser
from serve.server import MockEngine, Service, serve
from serve.test_toolcall_repair import CallTokenizer

ROOT = Path(__file__).resolve().parent.parent
PROPS = {"path": {"type": "string"}, "content": {"type": "string"}}
SCHEMA = {"type": "object", "properties": PROPS, "required": ["path", "content"]}
TOOL = {"name": "write", "parameters": SCHEMA}
OPEN = "<tool_call>\n<function=write>\n"
BODY = "const x = '</div>';\n" * 40
GARBLED = "\n</parameter>\n<<parameter name>path>\n</invoke>\n\n</function>\n</tool_call>"
LIVE = OPEN + "<parameter=content>\n" + BODY + GARBLED                     # path is missing
WHOLE = (OPEN + "<parameter=path>\na.js\n</parameter>\n<parameter=content>\n" + BODY
         + "\n</parameter>\n</invoke>\n</function>\n</tool_call>")            # nothing required is missing
UNCLOSED = OPEN + "<parameter=content>\n" + BODY                           # the model stopped inside the value
GOOD = OPEN + "<parameter=path>\na.js\n</parameter>\n<parameter=content>\n" + BODY + "\n</parameter>\n</function>\n</tool_call>"


def parse(text, step, reason="stop", tools=(TOOL,), **kw):
    p = OutputParser(thinking=False, tools=list(tools), stream_tools=True, **kw)
    ev = []
    for i in range(0, len(text), step):
        ev += p.feed(text[i:i + step])
    ev += p.finish(reason)
    return (p, [e.call for e in ev if e.kind == "tool_call"], "".join(e.text for e in ev if e.kind == "content"),
            "".join(e.text for e in ev if e.kind == "tool_args"))


class Parser(unittest.TestCase):
    def each(self, text, reason="stop", **kw):
        for recover in (False, True):
            for step in (1, 5, 64, 100000):
                with self.subTest(recover=recover, step=step, reason=reason):
                    yield parse(text, step, reason, recover=recover, **kw)

    def test_a_closed_call_without_a_required_argument_is_delivered(self):
        for p, calls, content, args in self.each(LIVE):
            self.assertEqual([c.name for c in calls], ["write"])
            self.assertNotIn("path", calls[0].arguments)
            self.assertTrue(calls[0].arguments["content"].startswith(BODY[:200]))
            self.assertEqual(json.loads(args), calls[0].arguments)      # streamed = final
            self.assertEqual((content, p.lost[0]["outcome"]), ("", "delivered"))

    def test_a_call_that_could_run_with_wrong_arguments_is_reported(self):
        for text in (WHOLE, UNCLOSED):
            for p, calls, content, args in self.each(text):
                self.assertEqual(calls, [])
                self.assertIn('"write"', content)
                self.assertIn("NOT run", content)
                with self.assertRaises(ValueError):                     # nothing a client could run
                    json.loads(args)

    def test_no_required_list_is_reported(self):
        tool = {"name": "write", "parameters": {"type": "object", "properties": PROPS}}
        for _, calls, content, _ in self.each(LIVE, tools=[tool]):
            self.assertEqual(calls, [])
            self.assertIn("NOT run", content)

    def test_a_cut_turn_keeps_its_finish_reason_and_no_text(self):
        for reason in ("length", "cancel"):
            for p, calls, content, _ in self.each(UNCLOSED, reason):
                self.assertEqual((calls, content, p.lost[0]["outcome"]), ([], "", "cut"))

    def test_good_calls_are_unchanged(self):
        for p, calls, content, _ in self.each(GOOD):
            self.assertEqual(calls[0].arguments, {"path": "a.js", "content": BODY})
            self.assertEqual((content, p.lost), ("", []))


class Script(MockEngine):
    def __init__(self, tok, text):
        super().__init__(tok, "x")
        self.text = text

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        yield from (self.tok.encode(self.text, parse_special=True)
                    + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]


class Routes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.faillog = os.path.join(tmp.name, "f.jsonl")
        env = mock.patch.dict(os.environ, {"STRATA_TOOLCALL_FAIL_LOG": self.faillog})
        env.start()
        self.addCleanup(env.stop)

    def ask(self, text, stream, max_tokens=4000):
        tok = CallTokenizer()
        svc = Service(Script(tok, "Plan.</think>\n\n" + text), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        out, log = {}, StringIO()
        msgs = [{"role": "user", "content": "go"}]
        reqs = {
            "chat": ("/v1/chat/completions", {"messages": msgs, "max_tokens": max_tokens,
                                              "tools": [{"type": "function", "function": TOOL}]}),
            "messages": ("/v1/messages", {"messages": msgs, "max_tokens": max_tokens,
                                          "tools": [{"name": "write", "input_schema": SCHEMA}]}),
            "responses": ("/v1/responses", {"input": "go", "store": False, "max_output_tokens": max_tokens,
                                            "tools": [{"type": "function", **TOOL}]})}
        try:
            for route, (path, body) in reqs.items():
                r = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}",
                                           data=json.dumps({"model": "m", "stream": stream, **body}).encode(),
                                           headers={"Content-Type": "application/json"})
                with redirect_stdout(log), urllib.request.urlopen(r, timeout=60) as resp:
                    raw = resp.read().decode()
                evs = [json.loads(x[6:]) for x in raw.splitlines() if x.startswith("data: {")] if stream else [json.loads(raw)]
                out[route] = getattr(self, "_" + route)(evs, stream) + (raw,)
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.log = log.getvalue()
        return out

    @staticmethod
    def _chat(evs, stream):
        text, args, fin = "", {}, None
        for e in evs:
            for ch in e["choices"]:
                m = ch["delta" if stream else "message"]
                text += m.get("content") or ""
                fin = ch.get("finish_reason") or fin
                for i, t in enumerate(m.get("tool_calls") or []):
                    k = t.get("index", i)
                    args[k] = args.get(k, "") + (t["function"].get("arguments") or "")
        return text, list(args.values()), fin

    @staticmethod
    def _messages(evs, stream):
        if not stream:
            d = evs[0]
            return ("".join(b["text"] for b in d["content"] if b["type"] == "text"),
                    [json.dumps(b["input"]) for b in d["content"] if b["type"] == "tool_use"], d["stop_reason"])
        text, args, fin = "", {}, None
        for e in evs:
            if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use":
                args[e["index"]] = ""
            elif e["type"] == "content_block_delta":
                text += e["delta"].get("text", "")
                if "partial_json" in e["delta"]:
                    args[e["index"]] += e["delta"]["partial_json"]
            elif e["type"] == "message_delta":
                fin = e["delta"]["stop_reason"]
        return text, list(args.values()), fin

    @staticmethod
    def _responses(evs, stream):
        d = evs[-1]["response"] if stream else evs[0]
        return ("".join(c["text"] for i in d["output"] if i["type"] == "message" for c in i["content"]),
                [i["arguments"] for i in d["output"] if i["type"] == "function_call" and i["status"] == "completed"],
                d["status"])

    def test_the_live_reply_arrives_as_a_call(self):
        for stream in (False, True):
            got = self.ask(LIVE, stream)
            for route, (text, args, fin, _) in got.items():
                with self.subTest(route=route, stream=stream):
                    self.assertEqual(len(args), 1)
                    self.assertEqual(list(json.loads(args[0])), ["content"])
                    self.assertEqual(text, "")
            self.assertEqual((got["chat"][2], got["messages"][2]), ("tool_calls", "tool_use"))
            self.assertIn("write (delivered)", self.log)

    def test_a_reported_call_is_visible_on_every_route(self):
        for script in (WHOLE, UNCLOSED):
            for stream in (False, True):
                got = self.ask(script, stream)
                for route, (text, args, fin, raw) in got.items():
                    with self.subTest(route=route, stream=stream):
                        self.assertIn("NOT run", text)
                        for a in args:                              # streamed pieces only: never a whole call
                            with self.assertRaises(ValueError):
                                json.loads(a)
                        self.assertNotIn(fin, ("tool_calls", "tool_use"))
                        if route != "responses":
                            self.assertIn('"reason": "unfinished"', raw.replace('":"', '": "'))
                self.assertIn("write (reported)", self.log)
        with open(self.faillog) as f:
            self.assertIn("unfinished-reported", f.read())

    def test_a_truncated_call_ends_as_length(self):
        for stream in (False, True):
            got = self.ask(UNCLOSED, stream, max_tokens=200)
            self.assertEqual((got["chat"][2], got["messages"][2], got["responses"][2]), ("length", "max_tokens", "incomplete"))
            self.assertIn("write (cut)", self.log)
            for route in ("chat", "messages"):
                self.assertIn("unfinished", got[route][3])


if __name__ == "__main__":
    unittest.main()
