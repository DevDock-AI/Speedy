"""Inkling 2 Mini: a native tool call the parser refuses (a name the request did not declare, arguments it cannot read, a
call cut off) is never returned as the internal `<tool_call>` frame.  The parser records it (native_rejected); the server
continues the turn once with a tool error rendered as the template renders a tool result (the repair retry), and when
that does not give a declared call it answers with a plain sentence (or, with undeclared_tool_calls "call", the parser
already made it a call).  Runs without the model: a byte tokenizer with Inkling's control tokens and a small template
with the same turn shapes.  With SPEEDY_INKLING_TEMPLATE (the model's chat_template.jinja) the tool-result turn is also
checked against the real template.

    python -m pytest serve/test_inkling_toolcall_repair.py
"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve import frontend as F  # noqa: E402
from serve import inkling_dialect as D  # noqa: E402
from serve import server as S  # noqa: E402

END = D.END_SAMPLING
NAMES = ("edit", "glob", "grep", "read", "shell", "websearch")
TOOLS = [{"name": n, "description": n, "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
         for n in NAMES]
OA_TOOLS = [{"type": "function", "function": t} for t in TOOLS]
AN_TOOLS = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in TOOLS]
RS_TOOLS = [{"type": "function", **t} for t in TOOLS]

THINK = "<|message_model|><|content_thinking|>look it up<|end_message|>"
BAD = ('<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"query":"preview_open"}}'
       "<|end_message|>" + END)
MALFORMED = '<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":"{q: oops"}<|end_message|>' + END
GOOD = '<|message_model|>grep<|content_invoke_tool_json|>{"name":"grep","args":{"q":"preview_open"}}<|end_message|>' + END
TEXT = "<|message_model|><|content_text|>I cannot search here.<|end_message|>" + END

# the turn shapes of Inkling's chat_template.jinja (tool declarations, the effort line, roles, native calls, tool results)
TEMPLATE = (
    '{%- if tools -%}<|message_system|>tool_declare<|content_xml|>{{ tools | tojson }}<|end_message|>{%- endif -%}'
    '<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>'
    '{%- for m in messages -%}'
    '{%- if m.role == "tool" -%}<|message_tool|>{{ m.name or "" }}<|content_text|>{{ m.content }}<|end_message|>'
    '{%- elif m.role == "assistant" -%}'
    '{%- if m.reasoning_content -%}<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>{%- endif -%}'
    '{%- if m.content -%}<|message_model|><|content_text|>{{ m.content }}<|end_message|>{%- endif -%}'
    '{%- for tc in m.tool_calls or [] -%}<|message_model|>{{ tc.function.name }}<|content_invoke_tool_json|>'
    '{"name":{{ tc.function.name | tojson }},"args":{{ tc.function.arguments | tojson }}}<|end_message|>{%- endfor -%}'
    '<|content_model_end_sampling|>'
    '{%- else -%}<|message_{{ "user" if m.role == "user" else "system" }}|><|content_text|>{{ m.content }}<|end_message|>'
    '{%- endif -%}{%- endfor -%}')


class InklingBytes(S.ByteTokenizer):
    """One id per byte; Inkling's tags (and Qwen's end markers) as control tokens (type 3)."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|message_user|>", "<|message_system|>",
                "<|message_tool|>", *sorted(D.ALL_CHANNEL_TAGS - {"<|endoftext|>"})]

    @property
    def tokens(self):
        return [bytes([i]).decode("latin-1") for i in range(256)] + list(self.SPECIALS)

    @property
    def token_types(self):
        return [1] * 256 + [3] * len(self.SPECIALS)


class Engine(S.MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts = getattr(self, "prompts", []) + [list(ids)]
        self.max_news = getattr(self, "max_news", []) + [max_new]
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


def feed(text, tools=TOOLS, **kw):
    p = F.InklingOutputParser(tools=tools, stream_tools=True, **kw)
    evs = []
    for ch in text:
        evs += p.feed(ch)
    return p, evs + p.finish("stop")


def calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


def content(evs):
    return "".join(e.text or "" for e in evs if e.kind == "content")


class ParserRejects(unittest.TestCase):
    def assertNoFrame(self, evs):
        self.assertNotIn("<tool_call>", content(evs))
        self.assertNotIn("<|", content(evs))

    def test_native_undeclared(self):
        p, evs = feed(THINK + BAD)
        self.assertEqual(calls(evs), [])
        self.assertNoFrame(evs)
        self.assertEqual([(r["name"], r["reason"], r["arguments"]) for r in p.native_rejected],
                         [("search", "undeclared", {"query": "preview_open"})])
        self.assertEqual((p.unread, p.unread_names), (1, ["search"]))

    def test_native_malformed(self):
        p, evs = feed(MALFORMED)
        self.assertEqual(calls(evs), [])
        self.assertNoFrame(evs)
        self.assertEqual([(r["name"], r["reason"]) for r in p.native_rejected], [("read", "malformed")])

    def test_native_unparseable_body(self):
        p, evs = feed('<|message_model|>read<|content_invoke_tool_json|>not json at all<|end_message|>' + END)
        self.assertNoFrame(evs)
        self.assertEqual([r["reason"] for r in p.native_rejected], ["malformed"])

    def test_truncated(self):
        p = F.InklingOutputParser(tools=TOOLS)
        evs = p.feed('<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":{"q":"pre')
        evs += p.finish("length")
        self.assertNoFrame(evs)
        self.assertEqual([r["reason"] for r in p.native_rejected], ["truncated"])

    def test_two_native_calls(self):
        p, evs = feed(GOOD[:-len(END)] + GOOD.replace("grep", "read"))
        self.assertEqual(calls(evs), [("grep", {"q": "preview_open"}), ("read", {"q": "preview_open"})])
        self.assertEqual(p.native_rejected, [])

    def test_mixed_accepted_and_rejected(self):
        p, evs = feed(GOOD[:-len(END)] + BAD)
        self.assertEqual(calls(evs), [("grep", {"q": "preview_open"})])
        self.assertNoFrame(evs)
        self.assertEqual([r["name"] for r in p.native_rejected], ["search"])
        self.assertEqual(p.accepted, 1)

    def test_after_wrap_up(self):
        p = F.InklingOutputParser(tools=TOOLS)
        evs = p.feed("<|message_model|><|content_thinking|>long thought")
        evs += p.feed(p.wrap_up)
        for piece in ["<|message_model|>", "grep", "<|content_invoke_tool_json|>", '{"name":"grep","args":{"q":"x"}}',
                      "<|end_message|>", END]:
            evs += p.feed_token(piece, is_special=piece.startswith("<|"))
        evs += p.finish("stop")
        self.assertEqual(calls(evs), [("grep", {"q": "x"})])
        self.assertIn("time to give my answer.", "".join(e.text for e in evs if e.kind == "reasoning"))

    def test_header_name_wins_over_drifted_json_name(self):
        _, evs = feed('<|message_model|>grep<|content_invoke_tool_json|>{"name":"grepp","args":{"q":"1"}}<|end_message|>' + END)
        self.assertEqual(calls(evs), [("grep", {"q": "1"})])

    def test_name_drift_resolved_like_qwen(self):
        tools = TOOLS + [{"name": "mcp__srv__lookup", "parameters": {"type": "object"}}]
        text = ('<|message_model|> functions.read <|content_invoke_tool_json|>{"name":" functions.read ","args":{"q":"1"}}<|end_message|>'
                '<|message_model|>lookup<|content_invoke_tool_json|>{"name":"mcp__lookup","args":{}}<|end_message|>'
                '<|message_model|>Shell<|content_invoke_tool_json|>{"name":"Shell","args":{"q":"ls"}}<|end_message|>' + END)
        _, evs = feed(text, tools=tools)
        self.assertEqual(calls(evs), [("read", {"q": "1"}), ("mcp__srv__lookup", {}), ("shell", {"q": "ls"})])

    def test_corrupted_name_key_upstream_7347(self):
        _, evs = feed('<|message_model|>read<|content_invoke_tool_json|>{"name"""":"read","args":{"q":"a}b"}}<|end_message|>' + END)
        self.assertEqual(calls(evs), [("read", {"q": "a}b"})])
        got = D.parse_tool("read", '{"name"""":"read","args":{"q":"1"}}', "tool_json")[1]
        self.assertEqual((got["name"], got["arguments"], got["malformed"]), ("read", {"q": "1"}, None))

    def test_one_brace_too_many_upstream_7636(self):
        _, evs = feed('<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":{"q":"1"}}}<|end_message|>' + END)
        self.assertEqual(calls(evs), [("read", {"q": "1"})])

    def test_hermes_in_text_declared(self):
        text = ('<|message_model|><|content_text|>Looking.\n<tool_call>{"name":"read","arguments":{"q":"a"}}</tool_call>'
                '<tool_call>\n{"name":"grep","arguments":{"q":"b"}}\n</tool_call><|end_message|>' + END)
        p, evs = feed(text)
        self.assertEqual(calls(evs), [("read", {"q": "a"}), ("grep", {"q": "b"})])
        self.assertEqual(content(evs).strip(), "Looking.")
        self.assertEqual(p.native_rejected, [])

    def test_hermes_in_text_function_form_declared(self):
        text = ("<|message_model|><|content_text|><tool_call>\n<function=read>\n<parameter=q>\na\n</parameter>\n</function>\n"
                "</tool_call><|end_message|>" + END)
        _, evs = feed(text)
        self.assertEqual(calls(evs), [("read", {"q": "a"})])

    def test_hermes_in_text_undeclared(self):
        for block in ('<tool_call>{"name":"search","arguments":{"q":"a"}}</tool_call>',
                      "<tool_call>\n<function=search>\n<parameter=q>\na\n</parameter>\n</function>\n</tool_call>"):
            p, evs = feed("<|message_model|><|content_text|>ok " + block + "<|end_message|>" + END)
            self.assertEqual(calls(evs), [])
            self.assertNoFrame(evs)
            self.assertNotIn("search", content(evs))
            self.assertEqual([(r["name"], r["reason"], r["source"]) for r in p.native_rejected],
                             [("search", "undeclared", "text")])

    def test_no_tools_declared(self):
        p, evs = feed(BAD, tools=None, declared_only=True)
        self.assertNoFrame(evs)
        self.assertEqual([r["reason"] for r in p.native_rejected], ["undeclared"])
        _, evs = feed(BAD, tools=None, declared_only=False)      # the Responses route without tools: a call, as for Qwen
        self.assertEqual(calls(evs), [("search", {"query": "preview_open"})])

    def test_deferred_or_call_mode_accepts(self):
        p, evs = feed(BAD, deferred=True)
        self.assertEqual(calls(evs), [("search", {"query": "preview_open"})])
        self.assertEqual(p.native_rejected, [])


class Messages(unittest.TestCase):
    def test_error_texts(self):
        self.assertEqual(D.rejected_call_error({"name": "search", "reason": "undeclared"}, list(NAMES)),
                         'Error: no tool named "search" is available. Available tools: edit, glob, grep, read, shell, '
                         "websearch. Call one of these, or answer in text.")
        self.assertIn("invalid JSON arguments", D.rejected_call_error({"name": "read", "reason": "malformed"}, []))
        text = D.rejected_call_text([{"name": "search", "reason": "undeclared", "arguments": {"query": "preview_open"}}],
                                    list(NAMES))
        self.assertEqual(text, 'The model tried to call a tool that this request does not declare: "search" (arguments: '
                               '{"query": "preview_open"}). Declared tools: edit, glob, grep, read, shell, websearch.')

    @unittest.skipUnless(os.environ.get("SPEEDY_INKLING_TEMPLATE") and Path(os.environ["SPEEDY_INKLING_TEMPLATE"]).is_file(),
                         "the model's chat_template.jinja is not on this machine (SPEEDY_INKLING_TEMPLATE)")
    def test_real_template(self):
        t = F.ChatTemplate(Path(os.environ["SPEEDY_INKLING_TEMPLATE"]))
        call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search", "arguments": {"query": "preview_open"}}}]}
        msgs = [{"role": "user", "content": "q"}, call]
        head = t.render(msgs, tools=TOOLS, reasoning_effort="none")
        full = t.render(msgs + [{"role": "tool", "tool_call_id": "c1", "content": "Error: x"}], tools=TOOLS,
                        reasoning_effort="none")
        self.assertTrue(head.endswith(END))
        # the reply as the model wrote it (without its stop token), then the turn the retry adds
        self.assertEqual(head[:-len(END)] + D.tool_result_turn("search", "Error: x"), full)
        # the prompt side: tools in the native declaration, history calls and results in native form
        self.assertIn("<|message_system|>tool_declare<|content_xml|>", head)
        self.assertIn('{"description":"edit","name":"edit"', head)
        self.assertIn('<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"query":"preview_open"}}'
                      "<|end_message|>", head)
        self.assertTrue(full.endswith("<|message_tool|>search<|content_text|>Error: x<|end_message|>"))


class Loop(unittest.TestCase):
    """Service._run with a scripted engine: the repair retry and its fallbacks."""

    def setUp(self):
        self.tok = InklingBytes()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        (Path(self.tmp.name) / "t.jinja").write_text(TEMPLATE)
        self.addCleanup(F.use_family, None)

    def service(self, scripts, repair=1, mode="text"):
        eng = Engine(self.tok, scripts)
        svc = S.Service(eng, self.tok, F.ChatTemplate(Path(self.tmp.name) / "t.jinja"), model_name="inkling-2-mini")
        svc.model_arch = "inkling2_loop"
        svc.set_family("inkling2")
        svc.inkling_repair, svc.undeclared_tool_calls = repair, mode
        return svc, eng

    def run_reply(self, svc, tools=TOOLS, max_new=2048, cancel=None, effort="none"):
        req = {"reasoning_effort": effort, "temperature": 0}
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "q"}], tools, F.effort_kwargs(effort), max_new,
                                             req=req)
        out = list(svc.run(ids, thinking, tools, max_new, req, cancel or threading.Event(), declared_only=True))
        return [x for k, x in out if k == "event"], next(x for k, x in out if k == "done"), ids

    def test_retry_succeeds(self):
        svc, eng = self.service([THINK + BAD, GOOD])
        evs, done, ids = self.run_reply(svc)
        self.assertEqual(calls(evs), [("grep", {"q": "preview_open"})])
        self.assertEqual(content(evs), "")
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "look it up")
        self.assertEqual(len(eng.prompts), 2)
        second = self.tok.decode(eng.prompts[1][len(ids):])
        self.assertEqual(second, THINK + BAD[:-len(END)] + END + '<|message_tool|>search<|content_text|>Error: no tool named '
                         '"search" is available. Available tools: edit, glob, grep, read, shell, websearch. Call one of '
                         "these, or answer in text.<|end_message|><|message_model|><|content_thinking|><|end_message|>")
        first = len(self.tok.encode(THINK + BAD, parse_special=True))
        self.assertEqual(done["completion_tokens"], first + len(self.tok.encode(GOOD, parse_special=True)))
        self.assertEqual(eng.max_news[1], eng.max_news[0] - first)     # the budget goes on
        self.assertNotIn("rejected_tool_calls", done)
        self.assertEqual(svc.totals.get("tool_calls_repaired"), 1)

    def test_retry_logs_the_marker(self):
        import io
        import contextlib
        svc, _ = self.service([THINK + BAD, GOOD])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.run_reply(svc)
        self.assertIn("Inkling tool call repair", buf.getvalue())

    def test_retry_fails_text(self):
        svc, eng = self.service([THINK + BAD, BAD])
        evs, done, _ = self.run_reply(svc)
        self.assertEqual(calls(evs), [])
        self.assertEqual(len(eng.prompts), 2)
        self.assertIn('does not declare: "search"', content(evs))
        self.assertNotIn("<tool_call>", content(evs))
        self.assertNotIn("<|", content(evs))
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["rejected_tool_calls"], [{"name": "search", "reason": "undeclared"},
                                                       {"name": "search", "reason": "undeclared"}])

    def test_retry_answers_in_text(self):
        svc, _ = self.service([THINK + BAD, TEXT])
        evs, done, _ = self.run_reply(svc)
        self.assertEqual(content(evs), "I cannot search here.")

    def test_repair_off(self):
        svc, eng = self.service([THINK + BAD, GOOD], repair=0)
        evs, done, _ = self.run_reply(svc)
        self.assertEqual(len(eng.prompts), 1)
        self.assertTrue(content(evs).startswith("The model tried to call a tool that this request does not declare"))
        self.assertEqual(done["rejected_tool_calls"], [{"name": "search", "reason": "undeclared"}])

    def test_call_mode(self):
        svc, eng = self.service([THINK + BAD], mode="call")
        evs, done, _ = self.run_reply(svc)
        self.assertEqual(calls(evs), [("search", {"query": "preview_open"})])
        self.assertEqual(len(eng.prompts), 1)

    def test_malformed_retry(self):
        svc, eng = self.service([MALFORMED, GOOD])
        evs, _, _ = self.run_reply(svc)
        self.assertEqual(calls(evs), [("grep", {"q": "preview_open"})])
        self.assertIn("Send it again as valid JSON.", self.tok.decode(eng.prompts[1]))

    def test_no_room(self):
        svc, eng = self.service([THINK + BAD, GOOD])
        need = len(self.tok.encode(THINK + BAD, parse_special=True))
        evs, done, _ = self.run_reply(svc, max_new=need + 40)
        self.assertEqual(len(eng.prompts), 1)
        self.assertIn('does not declare: "search"', content(evs))

    def test_mixed_returns_the_good_call(self):
        svc, eng = self.service([GOOD[:-len(END)] + BAD])
        evs, done, _ = self.run_reply(svc)
        self.assertEqual(calls(evs), [("grep", {"q": "preview_open"})])
        self.assertEqual(content(evs), "")
        self.assertEqual(len(eng.prompts), 1)
        self.assertEqual(done["rejected_tool_calls"], [{"name": "search", "reason": "undeclared"}])

    def test_cancel(self):
        svc, eng = self.service([THINK + BAD, GOOD])
        cancel = threading.Event()
        orig = eng.generate

        def gen(ids, max_new, sampling, c, embeddings=None):
            got = list(orig(ids, max_new, sampling, c, embeddings))
            yield from got[:-2]                    # the client leaves as the call's turn ends
            cancel.set()
        eng.generate = gen
        evs, done, _ = self.run_reply(svc, cancel=cancel)
        self.assertEqual(len(eng.prompts), 1)
        self.assertEqual(done["finish"], "cancel")
        self.assertNotIn("<tool_call>", content(evs))

    def test_thinking_on(self):
        svc, eng = self.service([THINK + BAD, THINK + GOOD])
        evs, _, _ = self.run_reply(svc, effort="medium")
        self.assertEqual(calls(evs), [("grep", {"q": "preview_open"})])
        self.assertTrue(self.tok.decode(eng.prompts[1]).endswith("<|end_message|>"))
        self.assertFalse(self.tok.decode(eng.prompts[1]).endswith("<|content_thinking|><|end_message|>"))


class Routes(unittest.TestCase):
    """Every route, streaming and not: a proper call after the retry, a clear text when it fails; never the frame."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        (Path(cls.tmp.name) / "t.jinja").write_text(TEMPLATE)
        cls.tok = InklingBytes()
        cls.eng = Engine(cls.tok, [GOOD])
        cls.svc = S.Service(cls.eng, cls.tok, F.ChatTemplate(Path(cls.tmp.name) / "t.jinja"), model_name="inkling-2-mini")
        cls.svc.model_arch = "inkling2_loop"
        cls.svc.set_family("inkling2")
        cls.svc.inkling_repair = 1
        cls.svc.undeclared_tool_calls = "text"
        cls.httpd = S.serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()
        F.use_family(None)

    def script(self, *scripts):
        end = self.tok.encode(S.IM_END, parse_special=True)
        self.eng.scripts = [self.tok.encode(x, parse_special=True) + end for x in scripts]
        self.eng.script, self.eng.turns = self.eng.scripts[0], 0

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
        return raw if body.get("stream") else json.loads(raw)

    def request(self, route, stream):
        msgs = [{"role": "user", "content": "q"}]
        if route == "chat":
            return self.post("/v1/chat/completions", {"model": "m", "messages": msgs, "tools": OA_TOOLS, "stream": stream,
                                                      "reasoning_effort": "none", "max_tokens": 2048})
        if route == "anthropic":
            return self.post("/v1/messages", {"model": "m", "messages": msgs, "tools": AN_TOOLS, "stream": stream,
                                              "max_tokens": 2048})
        return self.post("/v1/responses", {"model": "m", "input": "q", "tools": RS_TOOLS, "stream": stream,
                                           "max_output_tokens": 2048})

    def check(self, route, stream, raw, want_call):
        text = raw if stream else json.dumps(raw)
        self.assertNotIn("<tool_call>", text)
        self.assertNotIn("<|", text)
        self.assertNotIn("<\\u0001", text)
        if want_call:
            self.assertIn("grep", text)
            self.assertIn("preview_open", text)
            if route == "chat" and not stream:
                self.assertEqual(raw["choices"][0]["finish_reason"], "tool_calls")
                self.assertEqual(raw["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "grep")
            if route == "chat" and stream:
                self.assertIn('"finish_reason": "tool_calls"', text.replace('":"', '": "'))
            if route == "anthropic" and not stream:
                self.assertEqual(raw["stop_reason"], "tool_use")
            if route == "responses" and not stream:
                self.assertTrue(any(o.get("type") == "function_call" and o.get("name") == "grep" for o in raw["output"]))
        else:
            self.assertIn("does not declare", text)
            if route == "chat" and not stream:
                self.assertEqual(raw["choices"][0]["finish_reason"], "stop")
                self.assertEqual(raw["speedy_rejected_tool_calls"][0]["name"], "search")

    def test_routes(self):
        for route in ("chat", "anthropic", "responses"):
            for stream in (False, True):
                with self.subTest(route=route, stream=stream, outcome="repaired"):
                    self.script(THINK + BAD, GOOD)
                    self.check(route, stream, self.request(route, stream), True)
                with self.subTest(route=route, stream=stream, outcome="unrepaired"):
                    self.script(THINK + BAD, BAD)
                    self.check(route, stream, self.request(route, stream), False)

    def test_tool_choice_required_and_named(self):
        msgs = [{"role": "user", "content": "q"}]
        for choice in ("required", {"type": "function", "function": {"name": "grep"}}):
            with self.subTest(choice=choice):
                self.svc.undeclared_tool_calls = "call"          # the default: a forced call is still written again
                self.addCleanup(setattr, self.svc, "undeclared_tool_calls", "text")
                self.script(THINK + BAD, GOOD)
                raw = self.post("/v1/chat/completions", {"model": "m", "messages": msgs, "tools": OA_TOOLS,
                                                         "tool_choice": choice, "reasoning_effort": "none",
                                                         "max_tokens": 2048})
                text = json.dumps(raw)
                self.assertNotIn("<tool_call>", text)
                self.assertNotIn("<|", text)
                self.assertEqual(raw["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "grep")


if __name__ == "__main__":
    unittest.main()
