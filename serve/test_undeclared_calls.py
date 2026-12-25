"""A call of a tool the request did not declare: a tool call for the client by default, text with "undeclared_tool_calls": "text", in every
model family's spelling, on the three chat APIs, streamed or not - and never a call without declared tools, with tool_choice "none", or out of
a code block.

    python -m unittest serve.test_undeclared_calls -v
"""
import unittest

from serve import test_families as F

TOOLS = [{"name": "read", "description": "read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
APIS = [(api, stream) for api in ("chat", "responses", "anthropic") for stream in (False, True)]
CALL = ("search", {"query": "browser screenshot"})


class Undeclared(unittest.TestCase):
    def each(self, replies, check, tools=TOOLS, choice=None, families=F.FAMILIES, **settings):
        """`replies(kind)`: what the model says, one reply or several; each is asked for on every API."""
        for name in families:
            with F.Server(name, inkling_repair=0, **settings) as s:
                said = replies(s.kind)
                for reply in [said] if isinstance(said, str) else said:
                    s.engine.says(reply)
                    for api, stream in APIS:
                        with self.subTest(family=name, api=api, stream=stream, reply=reply):
                            path, body = F.request(api, "Look it up.", tools, stream, choice=choice)
                            status, raw = s.post(path, body)
                            self.assertEqual(status, 200, raw)
                            calls, text, _ = F.calls_and_text(api, raw, stream)
                            check(name, calls, text, raw)

    def test_it_is_a_call(self):
        def check(name, calls, text, raw):
            self.assertEqual((calls, text.strip()), ([CALL], "I will look."), raw)
            self.assertNotIn("speedy_rejected_tool_calls", raw)
            self.assertTrue(any(w in raw for w in ('"tool_calls"', '"tool_use"', '"function_call"')))
        self.each(lambda k: k.reply("Which tool?", "I will look.", [CALL]), check)

    def test_beside_a_declared_one(self):
        both = [("read", {"path": "a.py"}), CALL]
        for order in (both, both[::-1]):
            self.each(lambda k: k.reply("Two.", "", order), lambda name, calls, text, raw: self.assertEqual(calls, order, raw))

    def test_text_when_the_config_says_so(self):
        def check(name, calls, text, raw):
            self.assertEqual(calls, [], raw)
            self.assertIn("I will look.", text)
            if name != "inkling":                       # (its calls have a form of their own that is never shown: serve/inkling_dialect.py)
                self.assertIn("search", text)
        self.each(lambda k: k.reply("Which tool?", "I will look.", [CALL]), check, undeclared_tool_calls="text")

    def test_never_without_declared_tools(self):
        for tools, choice in (((), None), (TOOLS, "none")):
            self.each(lambda k: [k.reply("Which tool?", "I will look.", [c]) for c in (CALL, ("read", {"path": "a"}))],
                      lambda name, calls, text, raw: self.assertEqual(calls, [], raw), tools=tools, choice=choice)

    def test_never_from_a_code_block(self):
        """(Mistral's call tag is a control token, so its spelling in text is text anyway; Inkling's calls have a channel of their own.)"""
        shown = ("A call:\n\n```\n{}\n```\n", "A call:\n\n~~~xml\n{}\n~~~\nand so on.", "A call:\n\n```\n{}", "A call:\n\n~~~\n{}", "It is `{}` here.")
        self.each(lambda k: [k.reply("Show it.", s.format((F._qwen_call if k.family in ("mistral5", "inkling2") else k.call)(*c)))
                             for s in shown for c in (CALL, ("read", {"path": "a"}))],
                  lambda name, calls, text, raw: self.assertEqual(calls, [], raw))

    def test_prose_about_the_format_is_text(self):
        said = ("Write <tool_call> and <function=x> to call a tool.", "Inside <tool_call> <b> is no tool.", "<tool_call>\n<b>bold</b>")
        self.each(lambda k: [k.reply("Say it.", t) for t in said], lambda name, calls, text, raw: self.assertEqual(calls, [], raw),
                  families=["qwen3.8", "qwen4", "muse", "mistral", "deepseek"])


class DeclaredFirst(unittest.TestCase):
    """The recipient or the channel names a declared tool and the call itself another: the declared one is meant, as before."""

    def test_muse(self):
        def check(status_raw, want):
            calls, _, _ = F.calls_and_text("chat", status_raw[1], False)
            self.assertEqual([c[0] for c in calls], want)
        with F.Server("muse") as s:
            path, body = F.request("chat", "Go.", TOOLS)
            s.engine.says(" to=read<|message|>" + F._muse_call("other", {"path": "a"}))
            check(s.post(path, body), ["read"])
            s.engine.says(" to=user<|message|>" + F._muse_call("", {"path": "a"}))      # no name and no recipient: no call
            check(s.post(path, body), [])

    def test_inkling(self):
        with F.Server("inkling") as s:
            s.engine.says('<|message_model|>read<|content_invoke_tool_json|>{"name": "other", "args": {"path": "a"}}<|end_message|>')
            path, body = F.request("chat", "Go.", TOOLS)
            self.assertEqual(F.calls_and_text("chat", s.post(path, body)[1], False)[0], [("read", {"path": "a"})])


if __name__ == "__main__":
    unittest.main()
