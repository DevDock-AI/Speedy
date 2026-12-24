"""An orphan tool-call tail at the end of the answer is dropped: closing tags with no call open (`</parameter>`,
`</function>`, `</tool_call>`), or a lone `<tool_call>` that no call follows.  Real calls stay calls; a tag inside code,
a tag named after a word and a space, text after the tags, a turn cut by max tokens and a request with no tools keep the
text as written.  Every case is fed whole and 1, 2 and 7 characters at a time.

    python -m unittest serve.test_parser_orphan_tail
"""
import unittest

from serve.frontend import OutputParser

TOOLS = [{"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}]
TAIL = "\n</parameter>\n</function>\n</tool_call>"


def run(text, step, tools=TOOLS, thinking=False, reason=None, recover=True):
    p = OutputParser(thinking=thinking, tools=tools, recover=recover)
    ev = []
    for k in range(0, max(len(text), 1), step):
        ev += p.feed(text[k:k + step])
    ev += p.finish(reason)
    return "".join(e.text or "" for e in ev if e.kind == "content"), [e.call.name for e in ev if e.kind == "tool_call"]


class OrphanTail(unittest.TestCase):
    def check(self, text, content, calls=(), **kw):
        for step in (1, 2, 7, 100000):
            for recover in (False, True):
                self.assertEqual(run(text, step, recover=recover, **kw), (content, list(calls)), (text, step, recover))

    def test_closing_tags_on_their_own_lines_are_dropped(self):
        self.check("Done, the file is fixed." + TAIL, "Done, the file is fixed.")
        self.check("Done, the file is fixed." + TAIL + "\n\n", "Done, the file is fixed.")

    def test_closing_tags_glued_to_the_prose_are_dropped(self):
        self.check("Done, the file is fixed.</function></tool_call>", "Done, the file is fixed.")

    def test_after_thinking(self):
        self.check("ok</think>\n\nAll set." + TAIL, "All set.", thinking=True)

    def test_a_lone_opener_at_the_end_is_dropped(self):
        self.check("Done, the file is fixed.\n<tool_call>", "Done, the file is fixed.")
        self.check("Done, the file is fixed.\n<tool_call>\n", "Done, the file is fixed.")

    def test_a_real_call_stays_a_call(self):
        self.check("Reading.\n<tool_call>\n<function=read>\n<parameter=path>\na.py" + TAIL, "Reading.", ["read"])

    def test_text_after_the_tags_keeps_them(self):
        text = "Done." + TAIL + "\nand more text."
        self.check(text, text)

    def test_quotes_and_code_stay(self):
        for text in ("Use `</tool_call>` to end a call.", "The closing tag is </tool_call>",
                     "```\n</parameter>\n</function>\n</tool_call>\n```", "Example:\n```xml" + TAIL):
            self.check(text, text)

    def test_a_named_opener_and_a_shown_call_stay(self):
        self.check("The format starts with <tool_call>", "The format starts with <tool_call>")
        text = "Bad call:\n<tool_call>\n<function=unknown>\n<parameter=path>\na.py" + TAIL
        self.check(text, text)

    def test_no_tools_no_change(self):
        self.check("Done." + TAIL, "Done." + TAIL, tools=None)

    def test_a_turn_cut_by_max_tokens_keeps_it(self):
        self.check("Done." + TAIL, "Done." + TAIL, reason="length")


if __name__ == "__main__":
    unittest.main()
