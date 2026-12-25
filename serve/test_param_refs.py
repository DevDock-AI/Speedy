"""A parameter whose schema says its type by way of `$ref` or `allOf` is read by that type: text stays the text it is."""
from __future__ import annotations

import unittest

from serve import dsml, frontend, glm, muse, test_families as F
from serve.frontend import OutputParser

DEFS = {"Text": {"type": "string"}, "Again": {"$ref": "#/$defs/Text"}, "Maybe": {"type": "string", "nullable": True}, "N": {"type": "integer"},
        "Loop": {"$ref": "#/$defs/Pool"}, "Pool": {"$ref": "#/$defs/Loop"}, "Tree": {"anyOf": [{"$ref": "#/$defs/Tree"}, {"$ref": "#/$defs/Tree"}]},
        "a/b c": {"type": "string"}, "Word": {"enum": ["true", "1.10"]}, "Obj": {"type": "object"}}
TEXT = [{"$ref": "#/$defs/Text"}, {"$ref": "#/$defs/Again"}, {"$ref": "#/$defs/Text", "description": "an id"}, {"$ref": "#/$defs/a~1b%20c"}, {"$ref": "#/$defs/Word"},
        {"allOf": [{"$ref": "#/$defs/Text"}], "default": "x"}, {"allOf": [{"description": "x"}, {"type": "string"}]}, {"allOf": [{"type": ["string", "null"]}, {"type": "string"}]},
        {"$ref": "#/$defs/Maybe"}, {"anyOf": [{"$ref": "#/$defs/Text"}, {"type": "null"}]}, {"oneOf": [{"allOf": [{"$ref": "#/$defs/Again"}]}]}]


def tool(prop):
    return [{"name": "f", "parameters": {"type": "object", "properties": {"x": prop}, "required": ["x"], "$defs": DEFS}}]


PARSERS = {"qwen4": OutputParser, "deepseek": dsml.DsmlOutputParser, "glm": glm.GlmOutputParser, "muse": muse.MuseOutputParser}


def read(family, prop, value, stream, step=None):
    p = PARSERS[family](thinking=False, tools=tool(prop), stream_tools=stream, recover=True)
    text = F.FAMILIES[family].call("f", {"x": value})
    if family == "deepseek":
        text = text.replace('string="true"', 'string="false"')           # (the model says it itself; here it does not)
    if family == "muse":
        text = " to=f<|message|>" + text
    evs = []
    for i in range(0, len(text), step or len(text)) if family != "muse" else [0]:
        evs += p.feed(text[i:i + (step or len(text))] if family != "muse" else text)
    evs += p.finish()
    sent = "".join(e.text for e in evs if e.kind == "tool_args")
    call = next(e.call for e in evs if e.kind == "tool_call")
    if stream:
        assert frontend.json.loads(sent) == call.arguments, (sent, call.arguments)
    return call.arguments


class Refs(unittest.TestCase):
    def test_text(self):
        for family in PARSERS:
            for prop in TEXT:
                for value in ("1.10", "true", "00123456789012345678901234567890", '{"a": 1}', "plain"):
                    for stream, step in ((False, None), (True, None), (True, 3)):
                        self.assertEqual(read(family, prop, value, stream, step), {"x": value}, (family, prop, stream, step))

    def test_null_is_still_null(self):
        self.assertEqual(read("qwen4", {"anyOf": [{"$ref": "#/$defs/Text"}, {"type": "null"}]}, "null", True), {"x": None})

    def test_other_types(self):
        for family in PARSERS:
            self.assertEqual(read(family, {"$ref": "#/$defs/N"}, "7", True), {"x": 7})
            self.assertEqual(read(family, {"$ref": "#/$defs/Obj"}, '{"a": 1}', True), {"x": {"a": 1}})
            self.assertEqual(read(family, {"allOf": [{"type": "number"}, {"type": "integer"}]}, "7", True), {"x": 7})

    def test_what_leads_nowhere_reads_as_before(self):
        for prop in ({"$ref": "#/$defs/None"}, {"$ref": "#/$defs/Loop"}, {"$ref": "#/$defs/Tree"}, {"$ref": "https://x/y.json"}, {"$ref": 3}, {"$ref": "#"}, {"allOf": 3}, {}):
            self.assertEqual(read("qwen4", prop, "7", True), read("qwen4", {}, "7", True), prop)

    def test_the_request_is_not_changed(self):
        t = tool(TEXT[0])
        before = frontend.json.dumps(t)
        p = OutputParser(tools=t)
        self.assertEqual(frontend.json.dumps(t), before)
        self.assertEqual(p.schemas["f"]["parameters"]["properties"]["x"]["type"], "string")
        plain = tool({"type": "string"})
        self.assertIs(OutputParser(tools=plain).schemas["f"], plain[0])


if __name__ == "__main__":
    unittest.main()
