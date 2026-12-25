"""An answer that explains the call format: the example of a tool the request did not declare is text, complete, and nothing of it is sent as a
call; a real call of such a tool still is one.  Every family, the three chat APIs, streamed and whole, and any size of the pieces.

    python -m unittest serve.test_shown_calls -v
"""
import json
import re
import unittest

from serve import test_families as F
from serve import test_undeclared_calls as U
from serve.dsml import DsmlOutputParser
from serve.frontend import OutputParser
from serve.glm import GlmOutputParser
from serve.mistral5 import MistralOutputParser

TOOLS = U.TOOLS
WHOLE = "<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>"
OPEN = "<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n"
READ = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
SHOWN = [f"Each call looks like this:\n\n{WHOLE}\n\nThe server reads it. End.",
         f"Two of them:\n{WHOLE}\n{WHOLE}\nand so on. End.",
         f"In short:\n{OPEN}... one for each argument. After that comes the end tag. End.",
         "It starts with <tool_call>\n<function=NAME> and then come the arguments. End.",
         "Use <tool_call> <function=NAME> <b>here</b>. End.",
         "It starts with <tool_call>\n<function:NAME> and then the arguments. End.",
         "It starts with <tool_call>\nfunction=NAME> and then the arguments. End.",
         f"It is never closed: {OPEN}",
         "It is cut inside a value: <tool_call>\n<function=NAME>\n<parameter=ARG>\nVAL"]


def read(cls, text, size, reason="stop"):
    p = cls(thinking=False, tools=TOOLS, stream_tools=True, recover=True, declared_only=True, deferred=True)
    events = [e for i in range(0, len(text), size) for e in p.feed(text[i:i + size])] + p.finish(reason)
    sent = {}
    for e in events:
        if e.kind == "tool_start":
            sent[e.call.id] = [e.call.name, ""]
        elif e.kind == "tool_args":
            sent[e.call.id][1] += e.text
    calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
    return "".join(e.text for e in events if e.kind == "content"), calls, [(n, a) for n, a in sent.values()], p


class Parser(unittest.TestCase):
    def each(self, text, check, reason="stop", families=(OutputParser, DsmlOutputParser, GlmOutputParser)):
        for cls in families:
            for size in (1, 3, 17, len(text)):
                with self.subTest(parser=cls.__name__, size=size, text=text):
                    check(*read(cls, text, size, reason))

    def test_an_example_is_text(self):
        def check(said, calls, sent, p):
            self.assertEqual((said, calls, sent, p.lost, p.undeclared), (text, [], [], [], []))
        for text in SHOWN:
            for reason in ("stop", "length"):
                self.each(text, check, reason)

    def test_a_call_after_an_example_is_a_call(self):
        def check(said, calls, sent, p):
            self.assertEqual((said.rstrip("\n"), calls), (SHOWN[0] + end, want))
            self.assertEqual([(n, json.loads(a)) for n, a in sent], want)
        for tail, end, want in ((READ, "", [("read", {"path": "a.py"})]), (WHOLE, "", [("NAME", {"ARG": "VALUE"})]),
                                (WHOLE + "\n" + READ, "", [("NAME", {"ARG": "VALUE"}), ("read", {"path": "a.py"})])):
            self.each(SHOWN[0] + "\n\n" + tail, check)

    def test_nothing_is_sent_before_it_is_known(self):
        p = OutputParser(thinking=False, tools=TOOLS, stream_tools=True, recover=True, declared_only=True, deferred=True)
        self.assertEqual([e.text for e in p.feed(f"I will look.\n{WHOLE}\n")], ["I will look."])
        kinds = [e.kind for e in p.finish("stop")]
        self.assertEqual((kinds[0], kinds[-1]), ("tool_start", "tool_call"))
        p = OutputParser(thinking=False, tools=TOOLS, stream_tools=True, recover=True, declared_only=True, deferred=True)
        self.assertEqual([e.kind for e in p.feed(READ[:40])][:1], ["tool_start"])            # a declared one is sent as it is written

    def test_text_is_not_kept_back_longer_than_needed(self):
        p = OutputParser(thinking=False, tools=TOOLS, stream_tools=True, recover=True, declared_only=True, deferred=True)
        self.assertEqual("".join(e.text for e in p.feed(SHOWN[3])), SHOWN[3])

    def test_mistral(self):
        """(Its call tag is a control token: a call is never a quote, but one that cannot be read is text.)"""
        def broken(said, calls, sent, p):
            self.assertEqual((said, calls, sent), (text, [], []))

        def whole(said, calls, sent, p):
            self.assertEqual((said, calls), ("Go.", [("NAME", {"a": 1})]))
            self.assertEqual([(n, json.loads(a)) for n, a in sent], calls)
        for text in ('[TOOL_CALLS]NAME[ARGS]{"a": ', '[TOOL_CALLS]NAME[ARGS]{"a": b c}', "[TOOL_CALLS]NAME[ARGS]and so on"):
            for size in (len("[TOOL_CALLS]"), len(text)):
                broken(*read(Pieces, text, size))
        whole(*read(Pieces, 'Go.[TOOL_CALLS]NAME[ARGS]{"a": 1}', 99))


class Pieces(MistralOutputParser):
    """The tags arrive whole, as tokens do."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.kept = ""

    def feed(self, delta):
        self.kept += delta
        return []

    def finish(self, reason=None):
        out = [e for part in re.findall(r"\[[A-Z_]+\]|.", self.kept, re.S) for e in MistralOutputParser.feed(self, part)]
        return out + super().finish(reason)


class Apis(unittest.TestCase):
    """The same through the server."""
    each = U.Undeclared.each

    def test_an_example_is_text(self):
        def check(name, calls, text, raw):
            self.assertEqual(calls, [], raw)
            self.assertIn("NAME", text)
            self.assertTrue(text.rstrip().endswith("End."), raw)
            self.assertNotIn("malformed", text)
        self.each(lambda k: [k.reply("Explain it.", t) for t in SHOWN if t.endswith("End.")], check)

    def test_in_the_familys_own_form(self):
        def check(name, calls, text, raw):
            self.assertEqual(calls, [], raw)
            self.assertIn("search", text)
            self.assertTrue(text.rstrip().endswith("End."), raw)
        self.each(lambda k: k.reply("Explain it.", f"A call:\n\n{k.call(*U.CALL)}\n\nThe server reads it. End."), check,
                  families=["qwen3.8", "qwen4", "deepseek", "glm"])


if __name__ == "__main__":
    unittest.main()
