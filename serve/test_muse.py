"""Muse Glimmer 1.5 (serve/muse.py): its replies and prompts.  The prompt checks need the model's chat_template.jinja (MUSE_DIR)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve import frontend, muse as M  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "muse"
REAL = Path(os.environ.get("MUSE_DIR") or os.devnull) / "INT4"
TOOLS = [{"name": "write_file", "parameters": {"type": "object", "required": ["path", "text"], "properties": {
             "path": {"type": "string"}, "text": {"type": "string"}, "lines": {"type": "array"}, "mode": {"type": "integer"}, "force": {"type": "boolean"}}}},
         {"name": "ping", "parameters": {"type": "object", "properties": {}}}]
S, B, E, T = (M.START,), (M.MESSAGE,), (M.EOM,), (M.EOT,)


def read(pieces, reason="stop", cls=M.MuseOutputParser, **kw):
    """pieces: text, or ("tag",) for a control token -> (reasoning, content, calls, events, parser)."""
    kw.setdefault("tools", TOOLS)
    kw.setdefault("stream_tools", True)
    p, evs = cls(**kw), []
    for x in pieces:
        evs += p.feed_token(x[0], is_special=True) if isinstance(x, tuple) else p.feed_token(x, is_special=False)
    evs += p.finish(reason)
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], evs, p)


def call(name, **params):
    return (f'<atem:function_calls>\n<atem:invoke name="{name}">\n' + "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
            + "</atem:invoke>\n</atem:function_calls>")


class Reply(unittest.TestCase):
    def test_thinking_then_answer(self):
        r, c, calls, _, p = read([" to=", "self", B, "let me ", "see", E, S, "assistant", " to=user", B, "It is ", "4."])
        self.assertEqual((r, c, calls, p.state, p.clean), ("let me see", "It is 4.", [], "content", True))

    def test_state_while_reading(self):
        p = M.MuseOutputParser()
        self.assertEqual((p.state, p.clean), ("reasoning", False))
        p.feed(" to=self<|message|>x")
        self.assertEqual((p.state, p.clean), ("reasoning", True))
        p.feed("<|eom|><|start|>assistant to=pi")
        self.assertFalse(p.clean)
        p.feed("ng<|message|>")
        self.assertEqual((p.state, p.clean), ("call", False))

    def test_commentary_and_call(self):
        r, c, calls, evs, _ = read([" to=self", B, "x", E, S, "assistant to=commentary", B, "I write it.", E, S, "assistant to=write_file", B,
                                    call("write_file", path="a.py", text='def f():\n    return "<b>"\n', mode="420", force="true", lines='["a", 1]')])
        self.assertEqual((r, c), ("x", "I write it."))
        self.assertEqual(calls, [("write_file", {"path": "a.py", "text": 'def f():\n    return "<b>"\n', "mode": 420, "force": True, "lines": ["a", 1]})])
        self.assertEqual([e.kind for e in evs if e.call], ["tool_start", "tool_args", "tool_call"])
        self.assertEqual(json.loads("".join(e.text for e in evs if e.kind == "tool_args")), calls[0][1])

    def test_every_split(self):
        text = call("write_file", path=" a b ", text="1\n\n2")
        for i in range(len(text)):
            self.assertEqual(read([" to=write_file", B, text[:i], text[i:], T])[2], [("write_file", {"path": " a b ", "text": "1\n\n2"})])

    def test_parallel(self):
        evs = read([" to=ping", B, call("ping"), E, S, "assistant to=ping", B, call("ping"), T], stream_tools=False)[3]
        self.assertEqual([e.kind for e in evs], ["tool_call"] * 2)
        self.assertEqual(len({e.call.id for e in evs}), 2)
        two = call("ping").replace("</atem:function_calls>", "") + call("write_file", path="a", text="b").split("\n", 1)[1]
        self.assertEqual([c[0] for c in read([" to=ping", B, two])[2]], ["ping", "write_file"])

    def test_a_value_that_speaks_of_the_tags(self):
        v = 'write </atem:parameter> behind it, then </atem:invoke> and <|eot|>'
        self.assertEqual(read([" to=write_file", B, call("write_file", path="a", text=v), T])[2], [("write_file", {"path": "a", "text": v})])

    def test_names_and_attributes(self):
        self.assertEqual(M.read_calls(call("a&quot;b", **{"x": "&lt;"})), ([('a"b', {"x": "&lt;"})], True))
        self.assertEqual(read([" to=ping", B, call("other"), T])[2], [("ping", {})])     # the recipient is a declared tool

    def test_undeclared_is_text(self):
        r, c, calls, _, p = read([" to=rm", B, call("rm", x="1"), T])
        self.assertEqual((calls, c, p.unread_names), ([], call("rm", x="1"), ["rm"]))

    def test_other_forms(self):
        self.assertEqual(read([" to=ping", B, T])[2], [("ping", {})])
        self.assertEqual(read([" to=write_file", B, '{"path": "a", "text": "b"}', T])[2], [("write_file", {"path": "a", "text": "b"})])

    def test_broken_arguments(self):
        broken = '<atem:function_calls>\n<atem:invoke name="write_file">\n<atem:parameter name="path">a.py</atem:parameter>\n<atem:parameter name="text">half'
        r, c, calls, _, p = read([" to=write_file", B, broken, T])
        self.assertEqual((c, calls), ("", [("write_file", {})]))                          # the client's error makes the model write it again
        self.assertTrue(p.notes)
        for reason in ("length", "cancelled"):                                           # cut off: never run
            _, c, calls, _, p = read([" to=write_file", B, broken], reason=reason)
            self.assertEqual((c, calls, p.lost[0]["outcome"]), ("", [], "cut"))
        self.assertEqual(read([" to=write_file", B, broken], reason="length", stream_tools=False)[1], broken)

    def test_a_call_that_stops_behind_its_json(self):
        """The closing tags left out behind a whole list or object: the call it is.  Everything else that lacks them stays unread."""
        tools = [{"name": "edit", "parameters": {"type": "object", "required": ["path", "edits"], "properties": {
            "path": {"type": "string"}, "edits": {"type": "array"}, "more": {"type": ["object", "null"]}}}}]
        head = '<atem:function_calls>\n<atem:invoke name="edit">\n<atem:parameter name="path">a.py</atem:parameter>\n'
        edits = [{"old": "</atem:parameter>", "new": "x ] }"}, {"old": "b", "new": ""}]
        whole, want = head + '<atem:parameter name="edits">' + json.dumps(edits), [("edit", {"path": "a.py", "edits": edits})]
        ends = ("", "\n", "</atem:invoke>", "\n</atem:invoke>\n</atem:function_calls>", "\n</atem:function_calls>")
        for end in ends:
            for stream in (True, False):
                for close in ([T], [E], []):
                    r, c, calls, evs, p = read([" to=edit", B, whole + end, *close], tools=tools, stream_tools=stream)
                    self.assertEqual((c, calls), ("", want), (end, stream, close))
                    self.assertTrue(p.notes)
        both = read([" to=edit", B, whole, E, S, "assistant to=edit", B, whole, T], tools=tools)[2]     # two edits in one reply
        self.assertEqual(both, want * 2)
        self.assertEqual(read([" to=edit", B, head + '<atem:parameter name="more">{"a": 1}', T], tools=tools)[2], [("edit", {"path": "a.py", "more": {"a": 1}})])
        no = [("edit", {})]
        self.assertEqual(read([" to=edit", B, whole[:-1], T], tools=tools)[2], no)                      # half a list
        self.assertEqual(read([" to=edit", B, head + '<atem:parameter name="edits">"x"', T], tools=tools)[2], no)
        self.assertEqual(read([" to=edit", B, head + '<atem:parameter name="edits">{"a": 1}', T], tools=tools)[2], no)       # not the declared kind
        self.assertEqual(read([" to=edit", B, '<atem:function_calls>\n<atem:invoke name="edit">\n<atem:parameter name="path">["a"]', T], tools=tools)[2], no)
        self.assertEqual(read([" to=edit", B, whole + "\n" + whole, T], tools=tools)[2], no)            # two openers: no guess
        for reason in ("length", "cancelled"):
            self.assertEqual(read([" to=edit", B, whole], reason=reason, tools=tools)[2], [])           # cut off: never run

    def test_tags_as_text(self):
        self.assertEqual(read([" to=user", B, "the tag <|eom|> and ", "<|start|>"])[1], "the tag <|eom|> and <|start|>")

    def test_a_call_in_the_thinking_is_a_thought(self):
        self.assertEqual(read([" to=self", B, call("ping"), T])[:3], (call("ping"), "", []))

    def test_a_call_behind_the_words(self):
        c1, want = call("write_file", path="a", text="b"), [("write_file", {"path": "a", "text": "b"})]
        for to in (" to=user", " to=commentary"):
            for end in ([T], [E, S, "assistant"], []):
                self.assertEqual(read([to, B, "I write it.", c1, *end])[1:3], ("I write it.", want))
        for i in range(len(c1)):
            self.assertEqual(read([" to=user", B, "x", c1[:i], c1[i:], T])[1:3], ("x", want))
        self.assertEqual([c[0] for c in read([" to=user", B, call("ping"), "\n", c1, T])[2]], ["ping", "write_file"])

    def test_a_name_twice(self):
        for to in (" to=user", " to=ping.ping", " to=ping"):
            self.assertEqual(read([to, B, call("ping.ping"), T])[1:3], ("", [("ping", {})]))
        self.assertEqual(read([" to=user", B, call("a.ping"), T])[1:3], (call("a.ping"), []))
        both = [{"name": n, "parameters": {"type": "object", "properties": {}}} for n in ("ping", "ping.ping")]
        self.assertEqual(read([" to=user", B, call("ping.ping"), T], tools=both)[2], [("ping.ping", {})])

    def test_a_call_that_is_shown_stays_text(self):
        for text in ("Like this: " + call("ping") + " and so on", "```\n" + call("ping"), "```\n" + call("ping") + "\n```", call("rm", x="1"),
                     "the tag <atem:function_calls>", "a < b", "ends with <atem:func"):
            for i in range(len(text)):
                self.assertEqual(read([" to=user", B, text[:i], text[i:], T])[1:3], (text, []))
        self.assertEqual(read([" to=user", B, "x", call("ping")], reason="length")[1:3], ("x" + call("ping"), []))   # cut off: never run
        self.assertEqual(read([" to=user", B, call("ping"), T], tools=[])[1:3], (call("ping"), []))

    def test_no_head(self):
        self.assertEqual(read(["Hello"])[1], "Hello")
        self.assertEqual(read([" to=us"])[1], "")
        self.assertEqual(read([B, "Hello"])[1], "Hello")

    def test_two_messages_to_the_user(self):
        self.assertEqual(read([" to=commentary", B, "a", E, S, "assistant to=user", B, "b"])[1], "a\n\nb")

    def test_budget_texts(self):
        p = M.MuseOutputParser(tools=TOOLS)
        p.feed(" to=self<|message|>x")
        evs = p.feed(p.wrap_up)
        self.assertFalse(p.clean)
        self.assertIn("long enough", evs[0].text)
        p.feed(" to=user<|message|>")
        self.assertEqual((p.state, p.clean), ("content", True))
        p = M.MuseOutputParser(tools=TOOLS)
        p.feed(" to=self<|message|>x" + p.wrap_up_short)
        self.assertEqual((p.state, p.clean), ("content", True))
        p = M.MuseOutputParser(tools=TOOLS)
        evs = p.feed(" to=self<|message|>x" + M.NEXT + M.force_text("<tool_call>\n<function=ping>\n") + "</atem:invoke>\n</atem:function_calls>") + p.finish()
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["ping"])


class Levels(unittest.TestCase):
    def test_words(self):
        for word, level in (("low", "low"), ("medium", "medium"), ("high", "high"), ("max", "xhigh"), ("none", "low"), (None, "high"), ("?", "high")):
            self.assertEqual(M.level_of({"reasoning_effort": word}), level)
        self.assertEqual(M.level_of({"enable_thinking": False}), "low")
        self.assertEqual((M.BUDGET["low"], M.BUDGET["medium"], M.BUDGET["high"]), (2048, 4096, 8192))


@unittest.skipUnless((REAL / "chat_template.jinja").is_file(), "the model is not here")
class Prompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = ChatTemplate(REAL / "chat_template.jinja")

    def test_known(self):
        self.assertTrue(self.t._is_muse)
        self.assertEqual({k: v for k, v in self.t.caps.items() if not v}, {})

    def test_reference_prompts(self):
        """fixtures/muse/prompts.json: chats and the SHA-256 of what transformers' apply_chat_template writes for them (tools/muse_golden.py)."""
        rows = json.loads((FIXTURES / "prompts.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(rows), 20)
        for r in rows:
            text = self.t.render(r["messages"], tools=r["tools"], reasoning_effort=r["effort"])
            self.assertEqual((len(text), hashlib.sha256(text.encode()).hexdigest()), (r["chars"], r["sha256"]), r["name"])

    def test_a_reply_comes_back_as_it_was_written(self):
        """What the model wrote, read by the parser and sent back by a client, is rendered to the same text: the next turn starts from the stored chat."""
        user = {"role": "user", "content": "go"}
        head = self.t.render([user], tools=TOOLS)
        for reply in (" to=self<|message|>hm\n\nyes<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>",
                      " to=self<|message|>x<|eom|><|start|>assistant to=commentary<|message|>I look.<|eom|><|start|>assistant to=ping<|message|>" + call("ping") + "<|eot|>",
                      " to=self<|message|>x<|eom|><|start|>assistant to=write_file<|message|>" + call("write_file", path="a", text="1\n  2\n", mode="7", force="true")
                      + "<|eom|><|start|>assistant to=ping<|message|>" + call("ping") + "<|eot|>"):
            p = M.MuseOutputParser(tools=TOOLS)
            evs = p.feed(reply) + p.finish()
            m = {"role": "assistant", "content": "".join(e.text for e in evs if e.kind == "content"), "reasoning_content": "".join(e.text for e in evs if e.kind == "reasoning"),
                 "tool_calls": [{"id": e.call.id, "function": {"name": e.call.name, "arguments": json.dumps(e.call.arguments)}} for e in evs if e.kind == "tool_call"]}
            m = {k: v for k, v in m.items() if v}
            self.assertTrue(self.t.render([user, m, user], tools=TOOLS).startswith(head + reply), reply)

    def test_an_answer_that_goes_on(self):
        text = self.t.render([{"role": "user", "content": "x"}, {"role": "assistant", "content": "The answer"}])
        self.assertTrue(text.endswith("<|start|>assistant to=user<|message|>The answer"))

    def test_broken_history(self):
        text = self.t.render([{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "ping", "arguments": '{"a'}}]},
                              {"role": "tool", "tool_call_id": "1", "content": "r"}, {"role": "tool", "content": "s"}], tools=TOOLS)
        self.assertIn('<atem:parameter name="arguments">{"a</atem:parameter>', text)
        self.assertIn("<|start|>tool ping<|message|>", text)


class Pictures(unittest.TestCase):
    def test_sizes(self):
        for size, cells in (((448, 448), (16, 16)), ((1280, 720), (46, 26)), ((1920, 1080), (69, 39)), ((64, 64), (3, 3)), ((1, 1), (1, 1)), ((20000, 3), (715, 1))):
            self.assertEqual(M.MusePictures.cells(*size), cells, size)
        for size in ((3840, 2160), (8000, 8000), (200000, 1), (1, 200000), (5000, 90)):
            w, h = M.MusePictures.cells(*size)
            self.assertTrue(w >= 1 and h >= 1 and w * h <= 4096, size)
        self.assertEqual(M.MusePictures().run(56, 28), [200080, 200092, 200092, 200081])


class Others(unittest.TestCase):
    def test_effort_words_of_other_families(self):
        try:
            frontend.use_family(M.FAMILY)
            self.assertEqual(frontend.effort_kwargs("max").get("reasoning_effort"), "xhigh")
        finally:
            frontend.use_family(None)


FAKE = Path(os.environ.get("MUSE_FAKE_ENGINE", ROOT / "build" / "speedy-muse-fake"))
CALL = (" to=self<|message|>I look at the file.<|eom|><|start|>assistant to=commentary<|message|>I read it.<|eom|><|start|>assistant to=read_file<|message|>"
        + call("read_file", path="a.py") + "<|eot|>")
TRIMMED = CALL.replace("I look at the file.", "I look at the file.\n\n")
THOUGHT = " to=self<|message|>It is a sign.\n\nOne short sentence.\n\n<|eom|><|start|>assistant to=user<|message|>A white plus sign.<|eot|>"
ANSWER = " to=self<|message|>" + "Now I know what it says. " * 20 + "<|eom|><|start|>assistant to=user<|message|>It prints **hello** 日本.<|eot|>"


@unittest.skipUnless(FAKE.is_file() and (REAL / "tokenizer.json").is_file(), "the engine without cards (speedy-muse-fake) or the model is not here")
class Served(unittest.TestCase):
    """The whole server over an engine that writes given replies and checks every row against the text (tests/fastcore/muse_fake_engine.cpp)."""

    ARGS = ["--serve", "--model", str(REAL), "--drafter", "drafter", "--max-context", "200000", "--batch", "4", "--conversation-ram-gb", "1"]

    def run_with(self, extra, body, replies=(CALL, ANSWER)):
        import socket
        import subprocess
        import tempfile
        import time
        import urllib.request
        import muse_tokenizer
        import speedy_tokenizer as ST
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            muse_tokenizer.convert(REAL, d / "tokenizer")
            ids = json.loads((d / "tokenizer/vocab.json").read_text(encoding="utf-8"))
            tok = ST.Tokenizer(sorted(ids, key=ids.get), (d / "tokenizer/merges.txt").read_text(encoding="utf-8").split("\n"),
                               json.loads((d / "tokenizer/token_type.json").read_text()), "o200k")
            (d / "replies.txt").write_text("\n".join(" ".join(map(str, tok.encode(r, parse_special=True))) for r in replies))
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            (d / "cfg.json").write_text(json.dumps({"arch": "muse", "exe": str(FAKE), "cwd": str(d), "tokenizer": str(d / "tokenizer"), "log": str(d / "log"), "host": "127.0.0.1",
                "args": self.ARGS,
                "env": {"MUSE_FAKE_REPLIES": str(d / "replies.txt"), "CUDA_VISIBLE_DEVICES": "", **({"MUSE_FAKE_TEXTS": extra["slot_save_path"] + "/texts"} if "slot_save_path" in extra else {})}, **extra}))
            with open(d / "out", "w") as out:
                p = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--engine", "speedy", "--config", str(d / "cfg.json"), "--port", str(port)], stdout=out,
                                     stderr=subprocess.STDOUT, env={**os.environ, "HOME": str(d), "CUDA_VISIBLE_DEVICES": ""})

            def ask(messages, **kw):
                r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps({"messages": messages, "tools": FILE_TOOL, **kw}).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(r, timeout=60) as f:
                    text = f.read().decode()
                return text if kw.get("stream") else json.loads(text)
            try:
                for _ in range(120):
                    try:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).close()
                        break
                    except OSError:
                        self.assertIsNone(p.poll(), (d / "out").read_text()[-2000:])
                        time.sleep(0.5)
                ask.port = port
                body(ask)
                return (d / "out").read_text() + ((d / "log").read_text(errors="replace") if (d / "log").is_file() else "")
            finally:
                p.terminate()
                p.wait(30)

    def test_an_agents_turns(self):
        self.agents_turns([])

    def test_an_agents_turns_with_trees_of_drafts(self):
        self.agents_turns(["--draft-trees", "1"])

    def agents_turns(self, options):
        def body(ask):
            ms = [{"role": "user", "content": "What does a.py do?"}]
            a = ask(ms)
            m = a["choices"][0]["message"]
            self.assertEqual((m["reasoning_content"], m["content"], a["choices"][0]["finish_reason"]), ("I look at the file.", "I read it.", "tool_calls"))
            self.assertEqual(json.loads(m["tool_calls"][0]["function"]["arguments"]), {"path": "a.py"})
            ms += [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": 'print("hello")'}]
            b = ask(ms)
            self.assertEqual(b["choices"][0]["message"]["content"], "It prints **hello** 日本.")
            self.assertEqual(b["usage"]["prompt_tokens_details"]["cached_tokens"], a["usage"]["total_tokens"] - 1)     # all but the end token, which no step read
            self.assertIn('"reasoning_content"', ask(ms, stream=True))
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(6) as ex:                  # more than there are seats
                for r in ex.map(lambda i: ask([{"role": "user", "content": f"q{i} " * 300}]), range(6)):
                    self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")
        out = self.run_with({"args": self.ARGS + options}, body)
        self.assertIn("default reasoning effort (default): high", out)
        self.assertIn("thinking budget: by level (Muse Glimmer 1.5: low 2048, medium 4096, high 8192", out)

    def test_pictures(self):
        import urllib.error
        red, green, blue = picture((1280, 720), (200, 0, 0)), picture((1280, 720), (0, 200, 0)), picture((64, 64), (0, 0, 200))

        def body(ask):
            text = {"type": "text", "text": "What is this?"}
            bare = ask([{"role": "user", "content": [text]}])["usage"]["prompt_tokens"]
            ms = [{"role": "user", "content": [red, blue, text]}]
            a = ask(ms)
            self.assertEqual(a["usage"]["prompt_tokens"], bare + 1196 + 9 + 4)
            m = a["choices"][0]["message"]
            ms += [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "x"}, {"role": "user", "content": [text, green]}]
            b = ask(ms)
            self.assertGreaterEqual(b["usage"]["prompt_tokens_details"]["cached_tokens"], 1196)
            self.assertEqual(b["choices"][0]["message"]["content"], "It prints **hello** 日本.")
            swapped = [{"role": "user", "content": [green, blue, text]}] + ms[1:]
            self.assertLess(ask(swapped)["usage"]["prompt_tokens_details"]["cached_tokens"], 1196)      # another picture of the same size is not taken for the first
            with self.assertRaises(urllib.error.HTTPError) as e:
                ask([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])
            self.assertEqual(e.exception.code, 400)
        out = self.run_with({}, body)
        self.assertIn("pictures: on", out)
        self.assertIn("pictures: off", self.run_with({"vision": False}, lambda ask: None))

    def test_a_chat_goes_on_from_the_tokens_the_model_wrote(self):
        """The end of the thinking, ".\\n\\n", is one token and "." another; a client gets it trimmed, or drops the thinking."""
        def body(ask):
            for sent in (True, False):
                ms = [{"role": "user", "content": f"What is it? {sent}"}]
                a = ask(ms)
                m = a["choices"][0]["message"]
                self.assertEqual((m["reasoning_content"].strip(), m["content"]), ("It is a sign.\n\nOne short sentence.", "A white plus sign."))
                b = ask(ms + [m if sent else {"role": "assistant", "content": m["content"]}, {"role": "user", "content": "Sure?"}])
                self.assertEqual(b["usage"]["prompt_tokens_details"]["cached_tokens"], a["usage"]["total_tokens"] - 1, sent)
        self.run_with({}, body, (THOUGHT, ANSWER))

    def test_also_when_the_chat_quotes_control_tokens(self):
        """A turn quoted in a message stays text, and the model's own turn after it is still found."""
        def body(ask):
            quote = "The log says </think> and <|start|>assistant" + THOUGHT[:THOUGHT.index("<|eom|>")].rstrip() + "<|eom|><|eot|>. "
            ms = [{"role": "user", "content": quote + "What is it?"}]
            a = ask(ms)
            m = a["choices"][0]["message"]
            b = ask(ms + [m, {"role": "user", "content": quote + "Sure?"}])
            self.assertEqual(b["usage"]["prompt_tokens_details"]["cached_tokens"], a["usage"]["total_tokens"] - 1)
        self.run_with({}, body, (THOUGHT, ANSWER))

    def test_answers_under_a_schema(self):
        """An engine that knows nothing of the schemas writes valid JSON for each, behind its free thinking; a reply without one, beside them, stays as it was."""
        from concurrent.futures import ThreadPoolExecutor

        def body(ask):
            plain = [{"role": "user", "content": "What does it print?"}]
            def one(i):
                if i % 3 == 2:
                    return i, ask(plain, tools=None)["choices"][0]["message"]["content"]
                k = i - i // 3
                form = {"type": "json_object"} if k == len(SCHEMAS) else {"type": "json_schema", "json_schema": {"name": "a", "strict": True, "schema": SCHEMAS[k]}}
                r = ask([{"role": "user", "content": f"Question {k}"}], tools=None, response_format=form, max_tokens=6000)["choices"][0]
                self.assertEqual((r["finish_reason"], r["message"]["reasoning_content"].strip()), ("stop", ("Now I know what it says. " * 20).strip()), k)
                return i, r["message"]["content"]
            with ThreadPoolExecutor(6) as ex:
                for i, text in ex.map(one, [i for i in range(3 * (len(SCHEMAS) + 1)) if i - i // 3 <= len(SCHEMAS)]):
                    if i % 3 == 2:
                        self.assertEqual(text, "It prints **hello** 日本.")
                    else:
                        k = i - i // 3
                        self.assertTrue(fits(json.loads(text), SCHEMAS[k] if k < len(SCHEMAS) else {"type": "object"}, SCHEMAS[k] if k < len(SCHEMAS) else {}), (k, text[:300]))
        out = self.run_with({"args": self.ARGS + ["--draft-trees", "1"]}, body, (ANSWER,))
        self.assertNotIn("grammar off", out)
        self.assertNotIn("structured output failed", out)      # every one at the first try
        self.assertGreater(out.count(" forced"), len(SCHEMAS))

    def test_a_chat_in_a_file(self):
        import tempfile
        import urllib.error
        import urllib.request

        def slot(ask, action, name="a.chat", number=0):
            r = urllib.request.Request(f"http://127.0.0.1:{ask.port}/slots/{number}?action={action}", json.dumps({"filename": name}).encode(), {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(r, timeout=60) as f:
                    return f.status, json.loads(f.read())
            except urllib.error.HTTPError as x:
                return x.code, json.loads(x.read())

        def as_sent(m):                                              # clients trim the thinking
            return {**m, "reasoning_content": m["reasoning_content"].strip()}
        with tempfile.TemporaryDirectory() as d:
            kept = {}

            def write(ask):
                self.assertEqual(slot(ask, "save")[0], 400)          # no chat yet
                ms = [{"role": "user", "content": "What is it?"}]
                a = ask(ms)
                kept.update(ms=ms + [as_sent(a["choices"][0]["message"]), {"role": "user", "content": "Sure?"}], n=a["usage"]["total_tokens"] - 1)
                code, r = slot(ask, "save")
                self.assertEqual((code, r["n_saved"], r["n_written"]), (200, kept["n"], (Path(d) / "a.chat").stat().st_size))

            def read(ask):
                (Path(d) / "b.chat").write_bytes(b"x" * 5000)
                self.assertEqual([slot(ask, "restore", n)[0] for n in ("none.chat", "b.chat")], [404, 400])
                code, r = slot(ask, "restore")
                self.assertEqual((code, r["n_restored"]), (200, kept["n"]))
                self.assertEqual(ask(kept["ms"])["usage"]["prompt_tokens_details"]["cached_tokens"], kept["n"])      # also behind the thinking's trimmed end
                self.assertEqual(slot(ask, "save", number=1)[0], 400)

            def shown(colour):
                return [{"role": "user", "content": [picture((1280, 720), colour), {"type": "text", "text": "What is it?"}]}]

            def write_picture(ask):
                a = ask(shown((200, 0, 0)))
                kept.update(ms=[as_sent(a["choices"][0]["message"]), {"role": "user", "content": "Sure?"}], n=a["usage"]["total_tokens"] - 1)
                self.assertEqual(slot(ask, "save", "p.chat")[1]["n_saved"], kept["n"])

            def read_picture(ask):
                self.assertEqual(slot(ask, "restore", "p.chat")[1]["n_restored"], kept["n"])
                self.assertLess(ask(shown((0, 200, 0)) + kept["ms"])["usage"]["prompt_tokens_details"]["cached_tokens"], 1196)      # another picture of the same size
                self.assertEqual(ask(shown((200, 0, 0)) + kept["ms"])["usage"]["prompt_tokens_details"]["cached_tokens"], kept["n"])

            def write_calls(ask):
                ms = [{"role": "user", "content": "What does a.py do?"}]
                for k in range(3):
                    a = ask(ms)
                    m = as_sent(a["choices"][0]["message"])
                    ms += [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": f"line {k}"}] if k < 2 else [m, {"role": "user", "content": "Sure?"}]
                kept.update(ms=ms, n=a["usage"]["total_tokens"] - 1)
                self.assertEqual(slot(ask, "save")[1]["n_saved"], kept["n"])
            for replies, bodies in (((THOUGHT, ANSWER), (write, read, write_picture, read_picture)), ((TRIMMED, TRIMMED, THOUGHT), (write_calls, read))):
                for body in bodies:
                    self.run_with({"slot_save_path": d}, body, replies)

    def test_the_thinking_limit(self):
        def body(ask):
            m = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}, {"role": "user", "content": "z"}]
            r = ask(m)["choices"][0]["message"]
            self.assertIn("long enough", r["reasoning_content"])
        self.assertIn("thinking budget reached", self.run_with({"reasoning_budget_tokens": 40}, body))


def picture(size, colour):
    import base64
    import io
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", size, colour).save(b, "PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}


def fits(v, s, root) -> bool:
    """The part of JSON Schema that SCHEMAS use."""
    if "$ref" in s:
        return fits(v, root["$defs"][s["$ref"].split("/")[-1]], root)
    if "anyOf" in s:
        return any(fits(v, x, root) for x in s["anyOf"])
    if "enum" in s:
        return any(v == x and type(v) is type(x) for x in s["enum"])
    if "const" in s:
        return v == s["const"]
    kinds = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool, "null": type(None)}
    t = s.get("type")
    if t is None:
        return True
    if not any(isinstance(v, kinds[x]) and (x == "boolean" or not isinstance(v, bool)) for x in (t if isinstance(t, list) else [t])):
        return False
    if isinstance(v, dict):
        p = s.get("properties", {})
        more = s.get("additionalProperties", True)
        return all(k in v for k in s.get("required", [])) and all(fits(x, p[k], root) if k in p else more is not False and (more is True or fits(x, more, root)) for k, x in v.items())
    if isinstance(v, list):
        return s.get("minItems", 0) <= len(v) <= s.get("maxItems", 1 << 30) and all(fits(x, s.get("items", {}), root) for x in v)
    if isinstance(v, str):
        return s.get("minLength", 0) <= len(v) <= s.get("maxLength", 1 << 30) and re.search(s.get("pattern", ""), v) is not None
    return s.get("minimum", v) <= v <= s.get("maximum", v) if isinstance(v, int) else True


def obj(required=None, **p):
    return {"type": "object", "properties": p, "required": list(p) if required is None else required, "additionalProperties": False}


STR, INT, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
SCHEMAS = [
    obj(name=STR), obj(name=STR, age=INT), obj(ok=BOOL, why=STR), obj(kind={"enum": ["one", "two", "three"]}), obj(level={"enum": [1, 2, 3]}, mixed={"enum": ["a", 1, None, True]}),
    obj(tags={"type": "array", "items": STR, "minItems": 1, "maxItems": 3}), obj(rows={"type": "array", "items": obj(id=INT, state={"enum": ["open", "closed"]}), "minItems": 2, "maxItems": 4}),
    obj(a=obj(b=obj(c=obj(d={"enum": ["deep"]})))), obj(user=obj(name=STR, mail=obj(home=STR, work={"type": ["string", "null"]}))), obj(["must"], must=INT, may=STR),
    obj(value={"anyOf": [INT, {"type": "null"}, obj(text=STR)]}), obj(kind={"const": "fixed"}, n=INT), obj(n={"type": "integer", "minimum": 1, "maximum": 10}), obj(code={"type": "string", "pattern": "^[A-Z]{3}-[0-9]{2}$"}),
    obj(short={"type": "string", "minLength": 2, "maxLength": 5}), obj(numbers={"type": "array", "items": INT, "minItems": 1, "maxItems": 5}), {"type": "object", "additionalProperties": INT},
    {**obj(name=STR, children={"type": "array", "items": {"$ref": "#/$defs/leaf"}, "maxItems": 3}), "$defs": {"leaf": obj(leaf=BOOL)}},
    obj(grid={"type": "array", "items": {"type": "array", "items": {"enum": [0, 1]}, "minItems": 3, "maxItems": 3}, "minItems": 3, "maxItems": 3}),
    obj(schlüssel=STR, **{"with space": BOOL, 'quote"d': INT}),
]
FILE_TOOL = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]

if __name__ == "__main__":
    unittest.main()
