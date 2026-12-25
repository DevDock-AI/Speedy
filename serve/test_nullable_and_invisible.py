"""Tool parameters that may be null, and characters nobody sees in a tool's name, in every model family's spelling of a call.

    python -m unittest serve.test_nullable_and_invisible -v
"""
import json
import unittest

from serve import test_families as F
from serve.frontend import _declared_type, coerce_value

NULLABLE = {"list": lambda t: {"type": [t, "null"]}, "anyOf": lambda t: {"anyOf": [{"type": t}, {"type": "null"}]},
            "oneOf": lambda t: {"oneOf": [{"type": "null"}, {"type": t}]}, "nullable": lambda t: {"type": t, "nullable": True}}


def tool(spec, name="note"):
    return [{"name": name, "description": "", "parameters": {"type": "object", "required": ["text", "count", "tags"], "properties": {
        "text": spec("string"), "count": spec("integer"), "tags": spec("array")}}}]


class Nullable(unittest.TestCase):
    def test_every_family_and_api(self):
        """null stays null (left out, a required parameter would be missing), and text stays the text it is."""
        for args in ({"text": None, "count": None, "tags": None}, {"text": "42", "count": 7, "tags": ["a"]}, {"text": '"quoted" words', "count": 0, "tags": []},
                     {"text": '"all quoted"', "count": 1, "tags": [None]}, {"text": "[1, 2]", "count": -1, "tags": [{"a": None}]}, {"text": "None of it", "count": 1, "tags": []}):
            for family in F.FAMILIES:
                with F.Server(family) as s:
                    s.engine.says(s.kind.reply("Think.", "", [("note", args)]))
                    for form, spec in NULLABLE.items():
                        for api in ("chat", "responses", "anthropic"):
                            for stream in (False, True):
                                with self.subTest(family=family, form=form, api=api, stream=stream, args=args):
                                    path, body = F.request(api, "Go.", tool(spec), stream)
                                    status, raw = s.post(path, body)
                                    self.assertEqual(status, 200, raw)
                                    self.assertEqual(F.calls_and_text(api, raw, stream)[0], [("note", args)], raw)

    def test_types(self):
        self.assertEqual(_declared_type({"type": ["string"]}), "string")
        self.assertEqual(_declared_type({"enum": ["1", "2", None]}), ["string", "null"])
        self.assertEqual(coerce_value("1", _declared_type({"enum": ["1", "2", None]})), "1")
        self.assertIsNone(_declared_type({"enum": [1, None]}))
        self.assertEqual(coerce_value("None", ["string", "null"]), "None")
        self.assertIsNone(coerce_value("None", ["integer", "null"]))
        self.assertIsNone(coerce_value("null", ["string", "null"]))
        self.assertEqual(coerce_value("null", "string"), "null")

    def test_a_value_that_quotes_the_format(self):
        """The rules for text that holds the call format itself hold for a nullable text too."""
        text = "Write\n<parameter=text>\nx\n</parameter>\nand\n<parameter=text>\ny\n</parameter>\nlike this"
        got = []
        for spec in ({"type": "string"}, {"type": ["string", "null"]}):
            tools = [{"name": "note", "description": "", "parameters": {"type": "object", "properties": {"text": spec}}}]
            with F.Server("qwen4") as s:
                s.engine.says(s.kind.reply("Think.", "", [("note", {"text": text})]))
                for stream in (False, True):
                    path, body = F.request("chat", "Go.", tools, stream)
                    got.append(F.calls_and_text("chat", s.post(path, body)[1], stream)[0])
        self.assertEqual(got, [got[0]] * 4)
        self.assertEqual(got[0], [("note", {"text": text})])


class Invisible(unittest.TestCase):
    HIDDEN = ("re\u200bad", "\ufeffread", "read\u200d", "r\u2060ead", "\u202aread\u202c", "re\u00adad")

    def ask(self, s, written, declared, stream):
        s.engine.says(s.kind.reply("Think.", "", [(written, {"text": "a", "count": 1, "tags": []})]))
        path, body = F.request("chat", "Go.", tool(NULLABLE["list"], declared), stream)
        return [c[0] for c in F.calls_and_text("chat", s.post(path, body)[1], stream)[0]]

    def test_names(self):
        for family in F.FAMILIES:
            for mode in ("call", "text"):
                with F.Server(family, undeclared_tool_calls=mode, inkling_repair=0) as s:
                    for stream in (False, True):
                        for h in self.HIDDEN:
                            with self.subTest(family=family, mode=mode, stream=stream, name=ascii(h)):
                                self.assertEqual(self.ask(s, h, "read", stream), ["read"])      # the model wrote it
                                self.assertEqual(self.ask(s, "read", h, stream), [h])           # the client declared it: its own spelling goes back
                                self.assertEqual(self.ask(s, h, "write", stream), ["read"] if mode == "call" else [])
                        self.assertEqual(self.ask(s, "\u200b\u200b", "read", stream), [])        # nothing is left of it: no name
                        self.assertEqual(self.ask(s, "čitaj", "čitaj", stream), ["čitaj"])      # letters stay


if __name__ == "__main__":
    unittest.main()
