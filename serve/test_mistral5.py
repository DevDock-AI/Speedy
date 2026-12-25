"""Mistral 5 Nano (serve/mistral5.py): its replies, prompts, pictures, engine arguments and refusals."""
from __future__ import annotations

import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import speedy_tokenizer as ST  # noqa: E402
from serve import frontend, responses, mistral5 as M  # noqa: E402
from serve import server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mistral5"
# a tokenizer folder made from the model's GGUF (tools/speedy_tokenizer.py --gguf ... --out ...): the full checks against
# mistral_common's own prompts and ids run with it
REAL = Path(os.environ.get("SPEEDY_MISTRAL5_TOKENIZER", "/nonexistent"))
TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
         {"name": "ping", "parameters": {"type": "object", "properties": {}}}]
MINI = ("{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}{% if tools %}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]"
        "{% endif %}[MODEL_SETTINGS]{{ reasoning_effort }}[/MODEL_SETTINGS][INST]{{ m.content if m.content is string else m.content | tojson }}"
        "[/INST]{% elif m.role == 'assistant' %}{% if m.reasoning_content %}[THINK]{{ m.reasoning_content }}[/THINK]{% endif %}{{ m.content }}"
        "{% for c in m.tool_calls or [] %}[TOOL_CALLS]{{ c.function.name }}[ARGS]{{ c.function.arguments | tojson }}{% endfor %}"
        "{% if not m.prefix %}{{ eos_token }}{% endif %}{% elif m.role == 'tool' %}[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]"
        "{% else %}[SYSTEM_PROMPT]{{ m.content }}[/SYSTEM_PROMPT]{% endif %}{% endfor %}")


def mini_template():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.jinja"
        p.write_text(MINI, encoding="utf-8")
        return ChatTemplate(p)


def read(pieces, reason="stop", **kw):
    """pieces: text, or ("tag",) for a control token -> (reasoning, content, calls, events)."""
    kw.setdefault("tools", TOOLS)
    kw.setdefault("stream_tools", True)
    p = M.MistralOutputParser(**kw)
    evs = []
    for x in pieces:
        evs += p.feed_token(x[0], is_special=True) if isinstance(x, tuple) else p.feed_token(x, is_special=False)
    evs += p.finish(reason)
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], evs, p)


T, E, C, A = (M.THINK,), (M.THINK_END,), (M.CALLS,), (M.ARGS,)


class Reply(unittest.TestCase):
    def test_thinking_then_answer(self):
        r, c, calls, _, p = read([T, "let me ", "see", E, "It is ", "4."])
        self.assertEqual((r, c, calls), ("let me see", "It is 4.", []))
        self.assertEqual(p.state, "content")

    def test_a_reply_without_thinking_is_the_answer(self):
        self.assertEqual(read(["Hello"])[:2], ("", "Hello"))
        self.assertEqual(read([C, "ping", A, "{}"])[2], [("ping", {})])

    def test_the_arguments_go_out_when_they_are_read(self):
        _, c, calls, evs, _ = read([T, "x", E, C, "get", "_weather", A, '{"ci', 'ty": "Par', 'is"', "}"])
        self.assertEqual((c, calls), ("", [("get_weather", {"city": "Paris"})]))
        kinds = [e.kind for e in evs]
        self.assertEqual(kinds, ["reasoning", "tool_start", "tool_args", "tool_call"])
        self.assertEqual("".join(e.text for e in evs if e.kind == "tool_args"), '{"city": "Paris"}')
        self.assertEqual(len({e.call.id for e in evs if e.call}), 1)

    def test_not_streamed(self):
        evs = read([C, "ping", A, '{"a": [1, {"b": "}"}]}'], stream_tools=False)[3]
        self.assertEqual([(e.kind, e.call.arguments) for e in evs], [("tool_call", {"a": [1, {"b": "}"}]})])

    def test_parallel_calls_have_their_own_ids(self):
        _, _, calls, evs, _ = read([C, "ping", A, "{}", C, "get_weather", A, '{"city": "Rome"}'])
        self.assertEqual(calls, [("ping", {}), ("get_weather", {"city": "Rome"})])
        self.assertEqual(len({e.call.id for e in evs if e.kind == "tool_call"}), 2)

    def test_every_split_of_the_arguments(self):
        want = {"city": 'a "q" \\ {x} </tool_call> [ARGS] é', "n": [1, 2.5, None, True, {"k": "}"}]}
        text = json.dumps(want, ensure_ascii=False)
        for i in range(len(text)):
            _, c, calls, evs, _ = read([C, "get_weather", A, text[:i], text[i:]])
            self.assertEqual((c, calls), ("", [("get_weather", want)]))
            self.assertEqual("".join(e.text for e in evs if e.kind == "tool_args"), text)

    def test_raw_line_break_in_a_string(self):
        _, _, calls, evs, _ = read([C, "ping", A, '{"code": "a\n\tb"}'])
        self.assertEqual(calls, [("ping", {"code": "a\n\tb"})])
        self.assertEqual(json.loads("".join(e.text for e in evs if e.kind == "tool_args")), {"code": "a\n\tb"})

    def test_empty_arguments_are_a_call_without_arguments(self):
        self.assertEqual(read([C, "ping", A])[2], [("ping", {})])
        self.assertEqual(read([C, "ping", A, C, "ping", A, "{}"])[2], [("ping", {}), ("ping", {})])

    def test_the_tags_as_ordinary_text_stay_text(self):
        self.assertEqual(read(["write [TOOL_CALLS]ping[ARGS]{} to call"])[1:3], ("write [TOOL_CALLS]ping[ARGS]{} to call", []))
        self.assertEqual(read([T, "about [/THINK] tags", E, "ok"])[:2], ("about [/THINK] tags", "ok"))

    def test_a_call_inside_the_thinking_is_a_thought(self):
        r, c, calls, _, _ = read([T, "maybe ", C, "ping", A, "{}", E, "no"])
        self.assertEqual((r, c, calls), ("maybe [TOOL_CALLS]ping[ARGS]{}", "no", []))

    def test_an_undeclared_tool_is_text(self):
        _, c, calls, _, p = read([C, "rm", A, '{"a": 1}'])
        self.assertEqual((c, calls), ('[TOOL_CALLS]rm[ARGS]{"a": 1}', []))
        self.assertEqual(p.unread_names, ["rm"])

    def test_alias_of_a_declared_tool(self):
        self.assertEqual(read([C, "functions.ping", A, "{}"])[2], [("ping", {})])

    def test_a_cut_call_never_runs(self):
        _, c, calls, _, p = read([C, "ping", A, '{"a": "b'])
        self.assertEqual(calls, [])
        self.assertIn("NOT run", c)
        self.assertEqual(p.lost[0]["outcome"], "reported")
        _, c, calls, _, _ = read([C, "ping", A, '{"a": "b'], reason="length")
        self.assertEqual((c, calls), ("", []))
        self.assertEqual(read([C, "pi"], reason="length")[1:3], ("[TOOL_CALLS]pi", []))

    def test_arguments_that_are_no_json(self):
        tools = [{"name": n, "parameters": {"type": "object", "properties": {}, "required": q}}
                 for n, q in (("nav", ["tabId", "url"]), ("Write", ["file_path", "content"]), ("Free", []))]
        url = r'https://a.b/?q=1&s=\"x: 5\"'                         # (inside a string: never touched)
        good = ("nav", {"tabId": 404, "url": 'https://a.b/?q=1&s="x: 5"'})
        ok = '{"tabId": 404, "url": "%s"}' % url
        cut = lambda t, k: [t[i:i + k] for i in range(0, len(t), k)]
        for bad, want in [
                ('{"tabId": 404", "url": "%s"}' % url, good),
                ('{"url": "%s", "tabId": 404"}' % url, good),
                ('{"tabId": -1.5e3", "url": [1", 2, true", null"], "z": false"}',
                 ("nav", {"tabId": -1500.0, "url": [1, 2, True, None], "z": False})),
                ('{"file_path": "/a", "content": "x[1]\\ \\ty"}', ("Write", {})),
                ('{"file_path": "/a", "content": "say "hi""}', ("Write", {})),
                ('{"file_path": "/a", "content": "a } b" c"}', ("Write", {})),
                ('{"file_path": "/a", "content": "x', ("Write", {})),
                ("hello", ("Write", {}))]:
            for step in (1, 7, 999):
                for stream in (True, False):
                    _, c, calls, evs, p = read(["I look.", C, want[0], A] + cut(bad, step), tools=tools, stream_tools=stream)
                    self.assertEqual((c, calls), ("I look.", [want]), bad)
                    self.assertEqual(len(p.notes), 1)
                    if stream:
                        self.assertEqual(json.loads("".join(e.text for e in evs if e.kind == "tool_args")), want[1])
                        self.assertEqual(len({e.call.id for e in evs if e.call}), 1)
        bad = '{"tabId": 404", "url": "%s"}' % url
        self.assertEqual(read([C, "nav", A, bad, C, "nav", A, ok], tools=tools)[1:3], ("", [good, good]))
        self.assertEqual(read([C, "nav", A, ok], tools=tools)[4].notes, [])
        for n, bad, kw in [("Write", '{"file_path": "/a", "content": "x', {"reason": "length"}), ("nav", bad, {"reason": "length"}),
                           ("Free", '{"a": "b', {}), ("Other", '{"a": "b', {}), ("Write", '{"a": "b', {"tools": None, "declared_only": True})]:
            self.assertEqual(read([C, n, A, bad], **{"tools": tools, **kw})[2], [], n)

    def test_a_list_left_open(self):
        """A list that is still open where its object ends: closed there, when the rest is JSON then and holds only declared arguments."""
        tools = [{"name": "todo", "parameters": {"type": "object", "required": ["op"], "properties": {"op": {"type": "string"}, "list": {"type": "array"}, "o": {"type": "object"}}}}]
        steps = [{"phase": "Fix ]}", "items": ["Read", "Edit [x"]}, {"phase": "Test", "items": ["Run"]}]
        for bad, want in [
                ('{"op":"init","list":[{"phase":"Fix ]}","items":["Read","Edit [x"},{"phase":"Test","items":["Run"}]}', {"op": "init", "list": steps}),
                ('{"op":"init","list":[{"phase":"Fix ]}","items":["Read","Edit [x"},{"phase":"Test","items":["Run"]}]}', {"op": "init", "list": steps}),
                ('{"op": "init", "list": ["a", "b" }', {"op": "init", "list": ["a", "b"]}),
                ('{"op": "init", "list": [[1, 2], [3}', {"op": "init", "list": [[1, 2], [3]]}),
                ('{"op": "init", "list": [}', {"op": "init", "list": []}),
                ('{"list": ["a", "b"}, "op": "init"}', {}),                 # would end the object early
                ('{"o": {"list": ["a"}, "op": "init", "x": 1}', {}),        # an argument that nobody declared: another reading
                ('{"op": "init", "list": ["a", }', {}),                     # something is missing
                ('{"op": "init", "list": ["a", "b"', {}),
                ('{"op": "init", "list": ["a", {"b": }', {})]:
            for step in (1, 999):
                for stream in (True, False):
                    for close in ([], [C, "todo", A, '{"op": "x"}']):
                        _, c, calls, evs, p = read([C, "todo", A, *[bad[i:i + step] for i in range(0, len(bad), step)], *close], tools=tools, stream_tools=stream)
                        self.assertEqual((c, calls[0]), ("", ("todo", want)), bad)
                        self.assertEqual((len(calls), len(p.notes)), (1 + bool(close), 1))
            self.assertEqual(read([C, "todo", A, bad], tools=tools, reason="length")[2], [])         # cut off: never run

    def test_no_object_after_args(self):
        _, c, calls, _, _ = read([C, "ping", A, "hello"], stream_tools=False)
        self.assertEqual((c, calls), ("[TOOL_CALLS]ping[ARGS]hello", []))

    def test_text_after_a_call(self):
        self.assertEqual(read([C, "ping", A, "{} done"])[1:3], (" done", [("ping", {})]))

    def test_stray_end_and_second_block(self):
        self.assertEqual(read([T, "a", E, E, "b", T, "c", E, "d"])[:2], ("ac", "bd"))

    def test_server_text_is_read_with_its_tags(self):
        p = M.MistralOutputParser(tools=TOOLS)
        p.feed_token(M.THINK, is_special=True)
        self.assertEqual(p.state, "reasoning")
        self.assertTrue(p.clean)
        evs = p.feed(M.WRAP_UP)
        self.assertEqual(([e.kind for e in evs], p.state), (["reasoning"], "content"))
        p.feed(M.force_text("<tool_call>\n<function=ping>\n"))
        self.assertFalse(p.clean)
        self.assertEqual([e.kind for e in p.feed("{}")], ["tool_call"])

    def test_force_text(self):
        self.assertEqual(M.force_text("<tool_call>\n<function=ping>\n"), "[TOOL_CALLS]ping[ARGS]")
        self.assertEqual(M.force_text("<tool_call>\n"), "[TOOL_CALLS]")
        self.assertIsNone(M.force_text(None))


class Prompt(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_levels(self):
        frontend.use_family(M.FAMILY)
        for word, level, written in (("none", "low", "low"), ("low", "low", "low"), ("medium", "medium", "high"), ("high", "high", "high"),
                                     ("xhigh", "max", "max"), ("max", "max", "max"), (False, "low", "low"), (None, "high", "high")):
            kw = frontend.effort_kwargs(word)
            self.assertEqual(M.level_of(kw), level, word)
            self.assertIn(f"[MODEL_SETTINGS]{written}[/", mini_template().render([{"role": "user", "content": "x"}], None, **kw))
        with self.assertRaises(ValueError):
            frontend.effort_kwargs("extreme")

    def test_other_families_are_not_touched(self):
        for family in (None, "deepseek41", "glm5", "inkling2"):
            frontend.use_family(family)
            self.assertEqual(frontend.effort_kwargs("low").get("reasoning_effort"), "low")
        frontend.use_family(None)
        self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
        self.assertFalse(ChatTemplate(ROOT / "serve" / "chat_template.jinja")._is_mistral5)
        self.assertFalse(ChatTemplate(ROOT / "serve" / "glm5_chat_template.jinja")._is_mistral5)

    def test_render(self):
        t = mini_template()
        self.assertTrue(t._is_mistral5)
        text = t.render([{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [
            {"function": {"name": "ping", "arguments": '{"a":1}'}}]}, {"role": "tool", "content": "ok"}], TOOLS[1:])
        self.assertIn('[{"type": "function", "function": {"name": "ping"', text)
        self.assertTrue(text.startswith("<s>"))
        self.assertTrue(text.endswith('[THINK]r[/THINK][TOOL_CALLS]ping[ARGS]{"a": 1}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]'))
        self.assertTrue(t.render([{"role": "user", "content": "x"}, {"role": "assistant", "content": "The"}]).endswith("[/INST]The"))
        self.assertTrue(all(t.caps.values()), t.caps)


@unittest.skipUnless((REAL / "chat_template.jinja").is_file(), "SPEEDY_MISTRAL5_TOKENIZER names no tokenizer folder of the model")
class RealTemplate(unittest.TestCase):
    """The template inside the model's GGUF file, with what the three APIs make of a request."""

    @classmethod
    def setUpClass(cls):
        cls.t = ChatTemplate(REAL / "chat_template.jinja")

    def test_a_picture_in_a_tool_result(self):
        url = "data:image/png;base64,AAAA"
        call = {"id": "abcdefghi", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
        text = {"type": "text", "text": "seen"}
        for messages in (
                frontend.openai_to_messages({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "abcdefghi", "content": [text, {"type": "image_url", "image_url": {"url": url}}]}]})[0],
                frontend.anthropic_to_messages({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "abcdefghi", "name": "ping", "input": {}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "abcdefghi", "content": [text, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]}]})[0],
                responses.input_messages({"input": [{"role": "user", "content": "x"}, {"type": "function_call", "call_id": "abcdefghi", "name": "ping", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "abcdefghi", "output": [{"type": "input_text", "text": "seen"}, {"type": "input_image", "image_url": url}]}]})):
            prompt = self.t.render(messages)
            self.assertTrue(prompt.endswith("[TOOL_RESULTS]seen[IMG][/TOOL_RESULTS]"), prompt)
            self.assertNotIn("AAAA", prompt)

    def test_a_later_system_message_keeps_its_place(self):
        first = [{"role": "system", "content": "S"}, {"role": "user", "content": "a"}]
        more = [{"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}, {"role": "system", "content": "NOTE"}]
        for make in (lambda ms: frontend.openai_to_messages({"messages": ms})[0], lambda ms: frontend.anthropic_to_messages({"system": "S", "messages": ms[1:]})[0],
                     lambda ms: responses.input_messages({"input": ms})):
            before, after = self.t.render(make(first)), self.t.render(make(first + more))
            self.assertEqual(after, before + "b</s>[INST]c\n\nNOTE[/INST]")          # (the saved chat goes on)


@unittest.skipUnless((REAL / "chat_template.jinja").is_file(), "SPEEDY_MISTRAL5_TOKENIZER names no tokenizer folder of the model")
class AgainstMistralCommon(unittest.TestCase):
    """The prompts and token ids of Mistral's own library (mistral_common), for the same requests."""

    @classmethod
    def setUpClass(cls):
        vocab = json.loads((REAL / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        conf = json.loads((REAL / "tokenizer.json").read_text(encoding="utf-8"))
        cls.tok = ST.Tokenizer(tokens, (REAL / "merges.txt").read_text(encoding="utf-8").split("\n"),
                               json.loads((REAL / "token_type.json").read_text()), conf["pre"], conf["special_ids"])
        cls.template = ChatTemplate(REAL / "chat_template.jinja")

    def test_prompts_and_ids(self):
        seen = 0
        for name in ("render", "render2", "render3"):
            for key, x in json.loads((FIXTURES / f"mistral_common_{name}.json").read_text(encoding="utf-8")).items():
                if "text" not in x or key in ("three_assistants", "assistant_only_think"):   # (an empty turn is left out here, #843)
                    continue
                kw = {"reasoning_effort": x["effort"]} if x.get("effort") else {}
                if x.get("response_format"):
                    kw["response_format"] = x["response_format"]
                self.assertEqual(self.template.render(x["messages"], x["tools"], **kw), x["text"], key)
                if "tokens" in x:
                    self.assertEqual(self.tok.encode(x["text"], parse_special=True), x["tokens"], key)
                seen += 1
        self.assertGreater(seen, 35)

    def test_call_arguments(self):
        for key, x in json.loads((FIXTURES / "mistral_common_tool_args.json").read_text(encoding="utf-8")).items():
            if "tail" not in x or not isinstance(x["arguments"], (str, dict)):
                continue
            text = self.template.render([{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "function": {"name": "f", "arguments": x["arguments"]}}]}, {"role": "tool", "tool_call_id": "a", "content": "r"}])
            args = text[text.index("[ARGS]") + 6:text.index("</s>")]
            self.assertEqual(json.loads(args) if key not in ("number_string", "quoted_string", "array_string") else None,
                             json.loads(x["tail"][x["tail"].index("[ARGS]") + 6:x["tail"].index("</s>")])
                             if key not in ("number_string", "quoted_string", "array_string") else None, key)

    def test_ids(self):
        self.assertEqual(M.stop_ids(self.tok), {2})
        self.assertEqual(M.tag_ids(self.tok), {34, 35, 9, 32})


class Tokenizer(unittest.TestCase):
    def test_split_rule(self):
        t = ST.Tokenizer(["a"], [], None, "tekken-num3")
        self.assertEqual(t._split("camelCase 1234567 x=12"), ["camel", "Case", " ", "1", "234", "567", " x", "=", "12"])


def png(w, h):
    from PIL import Image
    f = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 40)).save(f, "PNG")
    return f.getvalue()


class Pictures(unittest.TestCase):
    def test_span(self):
        self.assertEqual(M.MistralPictures.cells(448, 448), (16, 16))
        self.assertEqual(M.MistralPictures.span(448, 448), 16 * 16 + 15)
        self.assertEqual(M.MistralPictures.cells(3080, 1540), (55, 28))        # 1540 wide at most
        self.assertEqual(M.MistralPictures.cells(29, 1), (2, 1))

    def test_build(self):
        with tempfile.TemporaryDirectory() as d:
            v = M.MistralPictures(10, 13, 64, d)
            ids, path = v.build([1, 3, 10, 7, 10, 4], [png(56, 28), png(4000, 1000)])
            blob = Path(path).read_bytes()
            self.assertEqual(ids[:6], [1, 3, 10, 10, 13, 7])
            self.assertEqual(ids[-2:], [13, 4])
            self.assertLessEqual(ids.count(10), 2 + 64)
            self.assertEqual(blob[:4] + blob[4:8], b"DSI1" + struct.pack("<i", 2))
            start, w, h = struct.unpack("<qii", blob[8:24])
            self.assertEqual((start, w, h), (2, 56, 28))
            start, w, h = struct.unpack("<qii", blob[24 + 56 * 28 * 3:][:16])
            self.assertEqual((start, ids[start - 1], M.MistralPictures.span(w, h)), (6, 7, ids.count(10) - 2))
            with self.assertRaises(ValueError):
                v.build([1, 10], [])


def gguf(path, arch):
    a = arch.encode()
    Path(path).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + struct.pack("<Q", 20) + b"general.architecture"
                           + struct.pack("<IQ", 8, len(a)) + a)


class Engine(unittest.TestCase):
    def test_known_by_its_file(self):
        with tempfile.TemporaryDirectory() as d:
            gguf(f"{d}/m.gguf", "nemochonk")
            gguf(f"{d}/q.gguf", "qwen4exp")
            self.assertTrue(M.is_mistral5({"exe": "speedy", "args": ["--native", f"{d}/m.gguf"]}))
            self.assertTrue(M.is_mistral5({"exe": "speedy", "args": ["--native", "m.gguf"], "cwd": d}))
            self.assertFalse(M.is_mistral5({"exe": "speedy", "args": ["--native", f"{d}/q.gguf"]}))
            self.assertFalse(M.is_mistral5({"exe": "speedy", "arch": "qwen4exp", "args": ["--native", f"{d}/m.gguf"]}))
            self.assertFalse(M.is_mistral5({"exe": "speedy", "args": ["--native", f"{d}/none.gguf"]}))
            self.assertFalse(M.is_mistral5({"exe": "speedy", "args": ["--pack", "p"]}))
            e = S.SpeedyEngine("speedy", ["--native", f"{d}/m.gguf", "--max-context", "4096"], lazy=True)
            self.assertTrue(e.mistral_engine)
            with self.assertRaises(S.SessionRefused):
                e._session_file("save", f"{d}/s")
            self.assertFalse(S.SpeedyEngine("speedy", ["--native", f"{d}/q.gguf"], lazy=True).mistral_engine)

    def test_fast_engine(self):
        """The fast engine is known by its INFO line: the common keys, and only a repetition penalty is refused."""
        class E:
            info = {"model": "mistral5", "logit_bias": 1}
        class Nc:
            info = {"arch": "nemochonk"}
        self.assertTrue(M.is_fast(E()))
        self.assertFalse(M.is_fast(Nc()) or M.is_fast(None) or M.is_fast(object()))
        self.assertEqual(M.fast_keys({}), " top_k=0")
        self.assertEqual(M.fast_keys({"top_k": 200}), " top_k=200")
        self.assertEqual(M.fast_keys({"top_k": True}), " top_k=0")
        for ok in ({"logprobs": True}, {"logit_bias": {"5": 1}}, {"presence_penalty": 0.5}, {"repetition_penalty": 1.0}):
            M.check_request(ok, E())
            if "repetition_penalty" not in ok:
                with self.assertRaises(ValueError):
                    M.check_request(ok, Nc())
        for bad in ({"repetition_penalty": 1.1}, {"repeat_penalty": 0.9}):
            with self.assertRaises(ValueError):
                M.check_request(bad, E())
        with tempfile.TemporaryDirectory() as d:
            gguf(f"{d}/m.gguf", "nemochonk")
            e = S.SpeedyEngine("speedy", ["--native", f"{d}/m.gguf"], lazy=True)
            self.assertTrue(e.mistral_engine)
            e.info["model"] = "mistral5"
            self.assertFalse(e.mistral_engine)

    def test_args(self):
        cfg = {"arch": "nemochonk", "gpu": [1, 0], "args": ["--native", "m", "--mtp-gguf", "d", "--mtp-depth", "2"]}
        self.assertEqual(S.engine_args(cfg), cfg["args"] + ["--gpu-ids", "0", "--peer-device", "1", "--peer-direct", "1"])
        self.assertEqual(S.engine_args({**cfg, "gpu": 0}), cfg["args"])
        self.assertEqual(S.engine_args({**cfg, "gpu": 0, "mtp": False}), ["--native", "m", "--mtp", "0"])
        self.assertEqual(S.default_model_name(cfg), M.MODEL_NAME)
        self.assertEqual(S.model_card_sampling("nemochonk", True), {"temperature": 1.0, "min_p": 0.005})

    def test_sampling_keys(self):
        self.assertEqual(M.sampling_keys({}), "")
        self.assertEqual(M.sampling_keys({"temperature": 0, "top_p": 0.5}), "")
        self.assertEqual(M.sampling_keys({"temperature": 1.0, "top_p": 0.9, "min_p": 0.005, "top_k": 20, "seed": 7, "presence_penalty": 1}),
                         " temperature=1.0 top_p=0.9 min_p=0.005 top_k=20 seed=7")
        seeds = set()
        for ask in ({}, {"seed": None}, {"seed": -1}, {"seed": True}):       # no seed: another one for every request, not the engine's fixed one
            for _ in range(5):
                keys, _, seed = M.sampling_keys({"temperature": 0.7, **ask}).rpartition(" seed=")
                self.assertEqual(keys, " temperature=0.7 min_p=0.0")
                self.assertTrue(0 < int(seed) < 2 ** 63)
                seeds.add(seed)
        self.assertEqual(len(seeds), 20)
        self.assertEqual({M.sampling_keys({"temperature": 0.7, "seed": 0}) for _ in range(5)}, {" temperature=0.7 min_p=0.0 seed=9223372036854775807"})     # 0 is a seed: the same answer again

    def test_refused(self):
        for req in ({"logprobs": True}, {"logit_bias": {"5": 1}}, {"presence_penalty": 0.5}, {"repeat_penalty": 1.1}):
            with self.assertRaises(ValueError):
                M.check_request(req)
        M.check_request({"presence_penalty": 0, "repetition_penalty": 1.0, "logprobs": False, "temperature": 1})


if __name__ == "__main__":
    unittest.main()
