"""Thinking off: one `</think>` as the very first text of a reply is dropped; every other one is text."""
import unittest

from serve.frontend import OutputParser
from serve.glm import GlmOutputParser

TOOLS = [{"name": "read_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
CALL = "<tool_call>\n<function=read_file>\n<parameter=path>\n/a.txt\n</parameter>\n</function>\n</tool_call>"
SIZES = (0, 1, 2, 3, 7, 8, 9)   # characters per piece of a streamed reply; 0: the whole reply at once


def run(text, size, thinking=False, tools=None, **kw):
    p = OutputParser(thinking=thinking, tools=tools, **kw)
    events = []
    size = size or max(1, len(text))
    for i in range(0, len(text), size):
        events += p.feed(text[i:i + size])
    events += p.finish("stop")
    return ("".join(e.text for e in events if e.kind == "content"),
            "".join(e.text for e in events if e.kind == "reasoning"),
            [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])


def each(texts):
    """Every text in every piece size, without and with tools."""
    return [(text, size, tools) for text in texts for size in SIZES for tools in (None, TOOLS)]


class LeadingThinkClose(unittest.TestCase):
    def test_the_first_one_is_dropped(self):
        want = {
            "</think>ZMJ-6673": "ZMJ-6673",
            "\n\n</think>\n\nZMJ-6673": "ZMJ-6673",
            " \n </think>Yes.": "Yes.",
            "</think>": "",
            "</think>one</think>two": "one</think>two",
            "</think></think>x": "</think>x",
            "</think>\n\n    indented": "    indented",
            '</think>"</think>" closes it.': '"</think>" closes it.',
        }
        for text, size, tools in each(want):
            with self.subTest(text=text, size=size, tools=bool(tools)):
                self.assertEqual(run(text, size, tools=tools), (want[text], "", []))

    def test_any_other_one_stays(self):
        for text, size, tools in each((
                "The tag is </think> here.", '"</think>" closes it.', "`</think>`", "a</think>b", "Text\n</think>\nmore",
                "```\n</think>\n```", "</thinking> is another tag", "</thin", "  </thin", "<think></think>x", "  \n ", "",
                "\n  plain", "</ul>")):
            with self.subTest(text=text, size=size, tools=bool(tools)):
                self.assertEqual(run(text, size, tools=tools), (text, "", []))

    def test_before_a_tool_call(self):
        for head in ("</think>", "\n</think>\n\n", "</think>I will read it.\n"):
            for size in SIZES:
                for stream_tools in (False, True):
                    with self.subTest(head=head, size=size, stream_tools=stream_tools):
                        content, reasoning, calls = run(head + CALL, size, tools=TOOLS, stream_tools=stream_tools)
                        self.assertEqual(content.strip(), "I will read it." if "read" in head else "")
                        self.assertEqual((reasoning, calls), ("", [("read_file", {"path": "/a.txt"})]))

    def test_with_thinking_on_nothing_changes(self):
        for size in SIZES:
            with self.subTest(size=size):
                self.assertEqual(run("why</think>\n\nanswer", size, thinking=True), ("answer", "why", []))
        self.assertFalse(OutputParser(thinking=True).opening)

    def test_counted_once_and_nothing_is_held_back_later(self):
        p = OutputParser(thinking=False)
        self.assertEqual([e.text for e in p.feed("</think>Hi")], ["Hi"])
        self.assertTrue(p.clean)
        self.assertEqual("".join(e.text for e in p.feed(" </think> x") + p.finish("stop")), " </think> x")
        self.assertEqual((p.opening_close, p.stray_think), (1, 0))

    def test_other_families_keep_their_own_rules(self):
        self.assertFalse(GlmOutputParser(thinking=False).opening)


if __name__ == "__main__":
    unittest.main()
