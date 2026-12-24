"""GLM-5.3 (glm5-next) through the server: its chat template, role-token stops, effort words, <arg_key> tool calls
(incl. streaming partials) and the engine wire adaptations - against a fake engine (no GPU, no pack, no model).

    python -m unittest serve.test_glm -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import speedy_tokenizer as ST  # noqa: E402
from serve import frontend, glm, server  # noqa: E402
from serve.frontend import ChatTemplate, OutputParser  # noqa: E402
from serve.glm import GlmOutputParser, GlmTranslator, to_glm_force  # noqa: E402
from serve.server import (FAMILY_MODEL_NAMES, MockEngine, Service, default_model_name, model_card_sampling,  # noqa: E402
                          serve)

TEMPLATE = ROOT / "serve" / "glm5_chat_template.jinja"
SPECIALS = [("[gMASK]", 3), ("<sop>", 3), ("<|endoftext|>", 3), ("<|system|>", 3), ("<|user|>", 3), ("<|assistant|>", 3),
            ("<|observation|>", 3), ("<think>", 4), ("</think>", 4), ("<|begin_of_image|>", 3), ("<|image|>", 3),
            ("<|end_of_image|>", 3)]
EOS, USER, OBS = 2, 4, 6

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "weather",
                                              "parameters": {"type": "object", "properties": {
                                                  "city": {"type": "string"}, "days": {"type": "integer"}},
                                                  "required": ["city"]}}}
LOOKUP = {"name": "lookup", "description": "", "parameters": {"type": "object", "properties": {"id": {}}}}


def mini_tokenizer() -> ST.Tokenizer:
    """The real Tokenizer class over a tiny vocabulary: GLM's special tokens, then the 256 byte tokens, no merges."""
    b2u = ST.bytes_to_unicode()
    tokens = [s for s, _ in SPECIALS] + [b2u[b] for b in range(256)]
    types = [t for _, t in SPECIALS] + [1] * 256
    return ST.Tokenizer(tokens, [], types, "gpt2", {"eos": EOS})


def call(name, *args) -> str:
    return f"<tool_call>{name}" + "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args) \
        + "</tool_call>"


class Template(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = ChatTemplate(TEMPLATE)

    def test_detected_as_glm_only(self):
        self.assertTrue(self.t._is_glm)
        self.assertFalse(self.t._is_qwen4)
        self.assertFalse(ChatTemplate(ROOT / "serve" / "chat_template.jinja")._is_glm)
        self.assertFalse(ChatTemplate(ROOT / "serve" / "fixtures" / "qwen4_chat_template.jinja")._is_glm)
        self.assertFalse(ChatTemplate(ROOT / "serve" / "fixtures" / "deepseek41" / "chat_template.jinja")._is_glm)

    def test_plain_turn(self):
        p = self.t.render([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}])
        self.assertEqual(p, "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>Be brief.<|user|>hi<|assistant|><think>")

    def test_effort_words(self):
        for kw, want in (({"reasoning_effort": "low"}, "Low"), ({"reasoning_effort": "high"}, "High"),
                         ({"reasoning_effort": "medium"}, "Max"), ({}, "Max")):
            self.assertIn(f"Reasoning Effort: {want}", self.t.render([{"role": "user", "content": "x"}], **kw))

    def test_thinking_off_closes_the_block(self):
        p = self.t.render([{"role": "user", "content": "x"}], enable_thinking=False)
        self.assertTrue(p.endswith("<|user|>x<|assistant|><think></think>"), p)
        self.assertIn("Reasoning Effort: Low", p)

    def test_tool_round_trip(self):
        msgs = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "reasoning_content": "need it",
                 "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Rome", "days": 2}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
        p = self.t.render(msgs, tools=[WEATHER])
        self.assertIn("<tools>", p)
        self.assertIn('"name": "get_weather"', p)
        self.assertIn("<|assistant|><think>need it</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome"
                      "</arg_value><arg_key>days</arg_key><arg_value>2</arg_value></tool_call>", p)
        self.assertIn("<|observation|><tool_response>sunny</tool_response>", p)
        self.assertTrue(p.endswith("<|assistant|><think>"))

    def test_caps(self):
        caps = self.t.caps
        self.assertTrue(caps["supports_tools"])
        self.assertTrue(caps["supports_tool_calls"])
        self.assertTrue(caps["supports_parallel_tool_calls"])
        self.assertTrue(caps["supports_system_role"])

    def test_effort_table_only_for_glm(self):
        before = dict(frontend.EFFORT)
        try:
            frontend.use_family("glm5")
            self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "high"})
            self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
        finally:
            frontend.use_family(None)
        self.assertEqual(frontend.EFFORT, before)


class Stops(unittest.TestCase):
    def test_role_tokens_end_the_turn(self):
        tok = mini_tokenizer()
        self.assertEqual(glm.stop_ids(tok), {EOS, USER, OBS})
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TEMPLATE))
        svc.set_family("glm5")
        self.addCleanup(frontend.use_family, None)
        self.assertEqual(svc.stop_ids, {EOS, USER, OBS})
        self.assertIs(svc.parser_cls, GlmOutputParser)

    def test_a_marker_that_is_not_special_never_stops(self):
        tok = ST.Tokenizer(["<|endoftext|>"] + [ST.bytes_to_unicode()[b] for b in range(256)], [],
                           [3] + [1] * 256, "gpt2", {"eos": 0})
        self.assertEqual(glm.stop_ids(tok), {0})

    def test_other_families_untouched(self):
        tok = mini_tokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        before = set(svc.stop_ids)
        svc.set_family(None)
        self.assertEqual(svc.stop_ids, before)
        self.assertIs(svc.parser_cls, OutputParser)


class Translator(unittest.TestCase):
    def all(self, text, step=None):
        t = GlmTranslator()
        if step is None:
            return t.feed(text) + t.flush()
        return "".join(t.feed(text[i:i + step]) for i in range(0, len(text), step)) + t.flush()

    def test_a_call_becomes_the_qwen_form(self):
        self.assertEqual(self.all(call("get_weather", ("city", "Rome"), ("days", "2"))),
                         "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n"
                         "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>\n")

    def test_the_split_of_the_stream_changes_nothing(self):
        raw = "a < b <tool_c " + call("f", ("x", "<y>"), ("z", "1")) + " done"
        whole = self.all(raw)
        for step in range(1, 12):
            self.assertEqual(self.all(raw, step), whole, step)

    def test_text_passes(self):
        self.assertEqual(self.all("if a<b and c>d: <b>x</b>"), "if a<b and c>d: <b>x</b>")

    def test_missing_closers(self):
        self.assertEqual(self.all("<tool_call>f<arg_key>x</arg_key><arg_value>1</tool_call>"),
                         "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n")
        self.assertEqual(self.all("<tool_call>f<arg_key>x</arg_key><arg_value>1</arg_value>"),
                         "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n")
        self.assertEqual(self.all("<tool_call>f<arg_key>x</arg_key><arg_value>1"), "<tool_call>\n<function=f>\n<parameter=x>\n1")   # may be half a value

    def test_no_argument_call(self):
        self.assertEqual(self.all("<tool_call>ping</tool_call>"),
                         "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n")

    def test_qwen_form_passes_through(self):
        q = "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(self.all(q), q)

    def test_held_partial_tag(self):
        t = GlmTranslator()
        self.assertEqual(t.feed("hi <tool_"), "hi ")
        self.assertEqual(t.held, "<tool_")
        self.assertEqual(t.feed("x"), "<tool_x")


class Parser(unittest.TestCase):
    TOOLS = [WEATHER["function"], LOOKUP]

    def run_parser(self, text, thinking=True, step=7):
        p = GlmOutputParser(thinking=thinking, tools=self.TOOLS, stream_tools=True)
        evs = []
        for i in range(0, len(text), step):
            evs += p.feed(text[i:i + step])
        evs += p.finish("stop")
        return evs

    def test_reasoning_then_two_calls_streamed(self):
        raw = call("get_weather", ("city", "Zagreb"), ("days", "3")) + call("lookup", ("id", "123"))
        for step in (1, 3, 1000):
            evs = self.run_parser("Think < ok.</think>" + raw, step=step)
            self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "Think < ok.")
            calls = [e.call for e in evs if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls],
                             [("get_weather", {"city": "Zagreb", "days": 3}), ("lookup", {"id": 123})])
            self.assertEqual("".join(e.text for e in evs if e.kind == "tool_args"),
                             '{"city":"Zagreb","days":3}{"id":123}')
            self.assertEqual(sum(e.kind == "tool_start" for e in evs), 2)

    def test_string_schema_keeps_digits(self):
        evs = self.run_parser(call("get_weather", ("city", "007")), thinking=False)
        self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [{"city": "007"}])

    def test_json_value(self):
        evs = self.run_parser(call("lookup", ("id", '{"a": [1, 2]}')), thinking=False)
        self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [{"id": {"a": [1, 2]}}])

    def test_content_before_the_call(self):
        evs = self.run_parser("Checking.\n" + call("lookup", ("id", "x")), thinking=False)
        self.assertEqual("".join(e.text for e in evs if e.kind == "content").strip(), "Checking.")
        self.assertEqual(sum(e.kind == "tool_call" for e in evs), 1)

    def test_no_tag_text_leaks_while_streaming(self):
        raw = "Ok " + call("lookup", ("id", "5"))
        p = GlmOutputParser(thinking=False, tools=self.TOOLS, stream_tools=True)
        content = ""
        for ch in raw:
            content += "".join(e.text for e in p.feed(ch) if e.kind == "content")
        content += "".join(e.text for e in p.finish("stop") if e.kind == "content")
        self.assertNotIn("<", content)
        self.assertEqual(content.strip(), "Ok")

    def test_clean_counts_a_held_tag(self):
        p = GlmOutputParser(thinking=False, tools=self.TOOLS)
        p.feed("hello <tool_c")
        self.assertFalse(p.clean)

    def test_forced_opening(self):
        self.assertEqual(to_glm_force("<tool_call>\n<function=get_weather>\n"), "<tool_call>get_weather")
        self.assertEqual(to_glm_force("<tool_call>\n<function="), "<tool_call>")
        self.assertIsNone(to_glm_force(None))
        p = GlmOutputParser(thinking=False, tools=self.TOOLS, stream_tools=True)
        evs = p.feed(to_glm_force("<tool_call>\n<function=get_weather>\n"))
        evs += p.feed("<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>") + p.finish("stop")
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Rome"})])


class GlmEngine(MockEngine):
    """Replays a scripted completion as ids, then <|user|> (GLM's end of turn); keeps what it was asked."""

    def __init__(self, tok, script, end=USER):
        super().__init__(tok, script)
        self.script = tok.encode(script, parse_special=True) + [end]
        self.last = {}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        got = 0
        try:
            for t in super().generate(ids, max_new, sampling, cancel, embeddings):
                got += 1
                yield t
        finally:
            self.last = {"generated": got, "prompt_tokens": len(ids), "prompt_ms": 5.0, "decode_ms": got * 1.0,
                         "finish": "stop"}


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = mini_tokenizer()

    def start(self, script, end=USER):
        engine = GlmEngine(self.tok, script, end)
        svc = Service(engine, self.tok, ChatTemplate(TEMPLATE), model_name=default_model_name({"arch": "glm5-next"}))
        svc.model_arch = "glm5-next"
        svc.set_family("glm5")
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(frontend.use_family, None)
        self.engine = engine
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, body, raw=False):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read().decode()
                return r.status, (data if raw else json.loads(data))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_model_name_and_card(self):
        self.assertEqual(default_model_name({"arch": "glm5-next"}), "glm-5.3-flash")
        self.assertEqual(default_model_name({"arch": "glm5-next", "model_name": "x"}), "x")
        self.assertNotIn("glm5-next", FAMILY_MODEL_NAMES)
        self.assertEqual(model_card_sampling("glm5-next", True), {"temperature": 1.0, "top_p": 0.95})

    def test_plain_chat(self):
        self.start("The user greets me.</think>Hello!")
        status, r = self.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 400})
        self.assertEqual(status, 200, r)
        self.assertTrue(self.tok.decode(self.engine.last_prompt).endswith("<|user|>hi<|assistant|><think>"))
        msg = r["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "The user greets me.")
        self.assertEqual(msg["content"].strip(), "Hello!")
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")

    def test_tool_call_stream(self):
        self.start("Need weather.</think>" + call("get_weather", ("city", "Rome"), ("days", "2")), end=OBS)
        status, raw = self.post({"messages": [{"role": "user", "content": "weather?"}], "tools": [WEATHER],
                                 "max_tokens": 400, "stream": True}, raw=True)
        self.assertEqual(status, 200)
        chunks = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
        deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
        args = "".join(tc["function"].get("arguments") or "" for d in deltas for tc in d.get("tool_calls") or [])
        names = [tc["function"]["name"] for d in deltas for tc in d.get("tool_calls") or [] if tc["function"].get("name")]
        self.assertEqual(names, ["get_weather"])
        self.assertEqual(json.loads(args), {"city": "Rome", "days": 2})
        self.assertNotIn("<arg_key>", "".join(d.get("content") or "" for d in deltas))
        self.assertEqual([c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and
                          c["choices"][0].get("finish_reason")], ["tool_calls"])


class Wire(unittest.TestCase):
    def test_glm_runner_has_no_session_files(self):
        e = server.SpeedyEngine.__new__(server.SpeedyEngine)
        e.glm_engine = True
        with self.assertRaises(server.SessionRefused):
            e._session_file("save", "/tmp/x")

    def test_glm_flag_from_args(self):
        e = server.SpeedyEngine("speedy", ["--glm-pack", "/p/glm", "--serve"], lazy=True)
        self.assertTrue(e.glm_engine)
        self.assertEqual(e.model_path, "/p/glm")
        e = server.SpeedyEngine("speedy", ["--native", "/p/q", "--serve"], lazy=True)
        self.assertFalse(e.glm_engine)


class CutCalls(unittest.TestCase):
    TOOLS = [{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}]
    WANT = {"path": "a.py", "content": "line one\nline two"}

    def test_half_a_call_is_never_handed_out(self):
        """A reply that ends anywhere inside a call: no call with a part of its arguments, however it ended."""
        text = "Plan.</think>Ok.\n" + call("write", *self.WANT.items())
        first = text.index("<tool_call>") + len("<tool_call>write") + 1
        for stream in (False, True):
            for step in (1, 7, len(text)):
                for end in range(first, len(text) + 1):
                    for reason in ("length", "cancelled", "stop"):
                        p = GlmOutputParser(thinking=True, tools=self.TOOLS, stream_tools=stream)
                        ev = [e for i in range(0, end, step) for e in p.feed(text[i:min(i + step, end)])] + p.finish(reason)
                        got = [e.call.arguments for e in ev if e.kind == "tool_call"]
                        if end == len(text):
                            self.assertEqual(got, [self.WANT], (stream, step, reason))
                        elif reason != "stop":
                            self.assertEqual(got, [], (stream, step, end, reason))
                        else:      # the model ended the reply between two arguments or left the closing tag out
                            self.assertIn(got, ([], [{"path": "a.py"}], [self.WANT]), (stream, step, end))


class Pictures(unittest.TestCase):
    """A picture sits between GLM's own markers; its <|image|> becomes one per image token, in user turns and tool results."""

    def prepare(self, msgs):
        class Reader:
            def __init__(self, d):
                self.dir = Path(d)

            def encode(self, source):
                p = self.dir / f"{source}.sve"
                p.write_bytes(b"rows")
                return p, 3 if source == "a.png" else 5

        tok = mini_tokenizer()
        with tempfile.TemporaryDirectory() as d:
            svc = Service(MockEngine(tok, "ok", max_context=65536), tok, ChatTemplate(TEMPLATE), vision=Reader(d))
            svc.set_family(glm.FAMILY)
            self.addCleanup(frontend.use_family, None)
            ids, _, _ = svc.prepare(msgs, None, {})
            svc.embeddings.path.unlink(missing_ok=True)
        return tok, ids

    def test_user_picture_and_quoted_marker(self):
        tok, ids = self.prepare([{"role": "user", "content": [
            {"type": "text", "text": "the docs write <|begin_of_image|><|image|><|end_of_image|>"},
            {"type": "image", "source": "a.png"}, {"type": "image", "source": "b.png"}]}])
        start, pad, end = (tok.special_tokens[t] for t in ("<|begin_of_image|>", "<|image|>", "<|end_of_image|>"))
        self.assertEqual(ids.count(pad), 8)
        self.assertEqual(ids.count(start), 2)
        i = ids.index(start)
        self.assertEqual(ids[i:i + 5], [start, pad, pad, pad, end])
        self.assertIn("the docs write <|begin_of_image|><|image|><|end_of_image|>", tok.decode(ids))

    def test_tool_result_picture(self):
        tok, ids = self.prepare([
            {"role": "user", "content": "look at a.png"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": "a.png"}]}])
        self.assertEqual(ids.count(tok.special_tokens["<|image|>"]), 3)
        self.assertIn("<tool_response><|begin_of_image|>", tok.decode(ids))


class ThinkEndAfterQuote(unittest.TestCase):
    """GLM-5.3's answer follows `</think>` with no line break: a quote that ends the thinking is not a mention."""

    def run_parser(self, text, step):
        p = GlmOutputParser(thinking=True)
        out = []
        for i in range(0, len(text), step):
            out += p.feed(text[i:i + step])
        out += p.finish("stop")
        return tuple("".join(e.text for e in out if e.kind == k) for k in ("reasoning", "content"))

    def check(self, text, reasoning, content):
        for step in (1, 3, 7, len(text)):
            with self.subTest(step=step):
                r, c = self.run_parser(text, step)
                self.assertEqual((r.strip(), c.strip()), (reasoning, content))

    def test_quote_then_answer(self):
        for q in ("\"", "'", "`"):
            self.check(f"- the code is {q}amber-2500{q}</think>Based on the text: amber.", f"- the code is {q}amber-2500{q}",
                       "Based on the text: amber.")

    def test_plain_end(self):
        self.check("17*23 = 391</think>391", "17*23 = 391", "391")

    def test_quoted_mention_stays_reasoning(self):
        for q in ("\"", "'", "`"):
            self.check(f"The tag {q}</think>{q} ends it.</think>Done.", f"The tag {q}</think>{q} ends it.", "Done.")

    def test_escaped_mention_stays_reasoning(self):
        self.check("It writes \"\\n</think>\\n\\n\" here.</think>Done.", "It writes \"\\n</think>\\n\\n\" here.", "Done.")


if __name__ == "__main__":
    unittest.main()
