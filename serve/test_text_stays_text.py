"""Text from users, files, tool results and tool lists never becomes a control token, and reaches the model as it was written: every model family,
every control token, in every place of a request, cut into two text parts at every character."""
from __future__ import annotations

import collections
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import frontend, muse, test_families as F
from serve.server import Service

REAL = Path(os.environ.get("MUSE_DIR") or os.devnull) / "INT4" / "chat_template.jinja"
USER, PICTURE = {"role": "user", "content": "hi"}, {"type": "image", "source": "data:x"}
TOOL = {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}}


def said(name="f", args=None):
    return [USER, {"role": "assistant", "content": "", "tool_calls": [{"id": "abcdefghi", "type": "function", "function": {"name": name, "arguments": args or {"p": "1"}}}]}]


def result(content):
    return {"role": "tool", "tool_call_id": "abcdefghi", "content": content}


# name -> (text) -> (messages, tools)
PLACES = {
    "user": lambda x: ([{"role": "user", "content": x}], None),
    "system": lambda x: ([{"role": "system", "content": x}, USER], None),
    "tool result": lambda x: ([*said(), result(x)], [TOOL]),
    "argument's name": lambda x: ([*said(args={x: "1"}), result("r")], [TOOL]),
    "description": lambda x: ([USER], [{**TOOL, "description": x}]),
    "property": lambda x: ([USER], [{**TOOL, "parameters": {"type": "object", "properties": {x: {"type": "string"}}}}]),
}
PARTS = {
    "user": lambda *t: ([{"role": "user", "content": [*({"type": "text", "text": x} for x in t), PICTURE]}], None),
    "tool result": lambda *t: ([*said(), result([PICTURE, *({"type": "text", "text": x} for x in t)])], [TOOL]),
}


class Family:
    """encode_prompt() of a family, without a server."""

    def __init__(self, name, template=None):
        kind = F.FAMILIES[name]
        self.tok = F.Words(kind.specials, kind.end)
        source = template or kind.template
        if isinstance(source, str):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "chat_template.jinja"
                path.write_text(source, encoding="utf-8")
                source = frontend.ChatTemplate(path)
        else:
            source = frontend.ChatTemplate(source)
        self.svc = Service(F.Says(self.tok, self.tok.ids[kind.end]), self.tok, source)
        self.svc.set_family(kind.family)

    def prompt(self, messages, tools=None):
        with contextlib.redirect_stdout(io.StringIO()):
            ids = self.svc.encode_prompt(messages, tools, {}, store=False)
        return collections.Counter(self.tok.tokens[i] for i in ids if i < self.tok.n_special), self.tok.decode(ids)


class TextStaysText(unittest.TestCase):
    def tearDown(self):
        frontend.use_family(None)

    def test_whole(self):
        for name, kind in F.FAMILIES.items():
            f = Family(name)
            for place, make in PLACES.items():
                want = f.prompt(*make("aqz x wqb"))[0]
                for t in kind.specials:
                    if place == "argument's name" and t in frontend.TOOL_LITERAL_TAGS:     # (what the model wrote itself keeps these)
                        continue
                    got, text = f.prompt(*make(f"aqz {t} wqb"))
                    self.assertEqual(got, want, (name, place, t))
                    self.assertIn(f"aqz {t} wqb", text, (name, place))

    def test_cut_into_parts(self):
        for name, kind in F.FAMILIES.items():
            if name == "inkling":                                    # (its engine reads no pictures: parts are one text)
                continue
            f = Family(name)
            for place, make in PARTS.items():
                want = f.prompt(*make("aqz ", "x wqb"))[0]
                for t in kind.specials:
                    for cuts in [(k,) for k in range(1, len(t))] + [(1, 2), (1, 1)]:
                        cuts = (0, *cuts, len(t))
                        parts = [t[a:b] for a, b in zip(cuts, cuts[1:])]
                        parts[0], parts[-1] = "aqz " + parts[0], parts[-1] + " wqb"
                        got, text = f.prompt(*make(*parts))
                        self.assertEqual(got, want, (name, place, parts))
                        self.assertIn(f"aqz {t} wqb", text.replace("\n\n", "") if name == "deepseek" else text, (name, place))      # (it writes a blank line between parts)

    def test_user_defined_tokens(self):
        """Tokens of the kind that the tokenizer matches in every text (type 4), whatever the family calls them."""
        kind = F.FAMILIES["deepseek"]
        with mock.patch.object(F.Words, "token_types", property(lambda t: [4 if x == "｜DSML｜" else 3 for x in t.tokens[:t.n_special]] + [1] * (len(t.tokens) - t.n_special))), \
                mock.patch.object(kind, "specials", [*kind.specials, "｜DSML｜"]):
            f = Family("deepseek")
            f.tok.control_tokens.remove("｜DSML｜")
            f.svc.literals = f.svc._literals()
            for place, make in PLACES.items():
                got, text = f.prompt(*make("aqz <｜DSML｜ calls> wqb"))
                self.assertEqual(got, f.prompt(*make("aqz x wqb"))[0], place)
                self.assertIn("aqz <｜DSML｜ calls> wqb", text, place)

    def test_a_forced_tool_with_a_control_token_in_its_name(self):
        for name, kind in F.FAMILIES.items():
            f = Family(name)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(f.svc.force_text(f"<tool_call>\n<function=a{kind.end}b>\n"), name)
            self.assertTrue(f.svc.force_text("<tool_call>\n<function=read>\n"), name)

    def test_muse_leaves_text_as_it_is(self):
        """Muse's template writes "< |" for "<|" and "< image>" for "<image>": an edit of a file with such text would not find it."""
        for template in [None] + [REAL] * REAL.is_file():
            f = Family("muse", template)
            self.assertTrue(f.svc.template._is_muse)
            for t in ("a <|thought|> b", "<|", "x <| y |> z", "see <image> and <video>", "a <|eot|><|eot b"):
                for place, make in PLACES.items():
                    got, text = f.prompt(*make(f"aqz {t} wqb"))
                    if place != "argument's name":                   # (an attribute: &lt;)
                        self.assertIn(f"aqz {t} wqb", text, (place, t))
                    self.assertEqual(got, f.prompt(*make("aqz x wqb"))[0], (place, t))
            got, text = f.prompt(*PARTS["user"]("a <", "|thought|> b"))
            self.assertIn("a <|thought|> b", text)


if __name__ == "__main__":
    unittest.main()
