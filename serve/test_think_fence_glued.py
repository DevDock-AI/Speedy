"""serve/test_think_fence_glued.py - a closed code fence glued to `</think>` ends the thinking.

A model writes a draft code block in its thinking, closes the fence and the tag in one piece, then the answer:
"```</think>```python ...".  The tag between two backtick runs was taken for a quote, the answer stayed reasoning
and the reply was empty.  Three backticks or more before the tag are a fence; one backtick stays a quote.

    python -m unittest serve.test_think_fence_glued -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import THINK_END as END, OutputParser  # noqa: E402


def parse(*pieces):
    p = OutputParser(thinking=True)
    ev = []
    for piece in pieces:
        ev += p.feed(piece)
    ev += p.finish()
    return {kind: "".join(e.text for e in ev if e.kind == kind) for kind in ("reasoning", "content")}


class FenceGluedToThinkEnd(unittest.TestCase):
    def check(self, text, reasoning, content):
        self.assertEqual(parse(text), {"reasoning": reasoning, "content": content}, text)

    def check_every_split(self, text, reasoning, content):
        want = {"reasoning": reasoning, "content": content}
        for k in range(len(text) + 1):
            self.assertEqual(parse(text[:k], text[k:]), want, (text, k))
        self.assertEqual(parse(*text), want, (text, "char by char"))

    def test_a_closed_code_fence_glued_to_the_tag_ends_the_thinking(self):
        fence = "`" * 3
        draft = fence + "python\ndef f(n):\n    return n > 1\n" + fence
        answer = fence + "python\ndef f(n):\n    return n > 1\n" + fence
        self.check(draft + END + answer, draft, answer)
        self.check("Simple.\n" + draft + END + "\n\n" + answer, "Simple.\n" + draft, answer)
        self.check(draft + END + "x", draft, "x")
        self.check("code: " + fence + END + "ok", "code: " + fence, "ok")
        self.check(draft + END + "Text", draft, "Text")

    def test_a_fence_glued_tag_at_the_end_of_the_turn_is_still_the_end(self):
        fence = "`" * 3
        self.check(fence + "python\nx\n" + fence + END, fence + "python\nx\n" + fence, "")

    def test_the_fence_forms_at_every_split(self):
        f3, f4 = "`" * 3, "`" * 4
        body = "python\ndef f(n):\n    return n > 1\n"
        for text, reasoning, content in (
                (f3 + body + f3 + END + f3 + body + f3, f3 + body + f3, f3 + body + f3),
                (f3 + body + f3 + END + "Text", f3 + body + f3, "Text"),
                (f3 + body + f3 + END + "\n\n" + f3 + body + f3, f3 + body + f3, f3 + body + f3),
                (f3 + body + f4 + END + "ok", f3 + body + f4, "ok"),
                ("x " + f3 + END + "ok", "x " + f3, "ok")):
            with self.subTest(text=text[:30]):
                self.check_every_split(text, reasoning, content)

    def test_one_backtick_before_the_tag_is_still_a_quote(self):
        text = "plan call `" + END + "x` and on\n" + END + "\n\nanswer"
        self.check(text, "plan call `" + END + "x` and on\n", "answer")


if __name__ == "__main__":
    unittest.main()
