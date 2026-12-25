"""NaN, Infinity and 1e999 are no JSON: in a tool call's arguments they stay the text the model wrote, alone and inside lists and objects."""
import json
import unittest

from serve import frontend, inkling_dialect, mistral5, muse, test_families as F, test_param_refs as T


def strict(text):
    def refuse(word):
        raise AssertionError("no JSON: " + word)
    return json.loads(text, parse_constant=refuse)


class Finite(unittest.TestCase):
    VALUES = {"NaN": "NaN", "Infinity": "Infinity", "-Infinity": "-Infinity", "1e999": "1e999", "-1.5E+400": "-1.5E+400", "[1, NaN, 2.5]": [1, "NaN", 2.5],
              '{"a": [1e999, "NaN"]}': {"a": ["1e999", "NaN"]}, "1.5e3": 1500.0, "[0.1]": [0.1]}

    def test_call_forms(self):
        for family in T.PARSERS:
            for text, want in self.VALUES.items():
                for prop in ({"type": "number"}, {"type": ["number", "null"]}, {"type": "array"}, {"type": "object"}):
                    for stream, step in ((False, None), (True, None), (True, 1)):
                        got = T.read(family, prop, text, stream, step)
                        json.dumps(got, allow_nan=False)
                        self.assertEqual(got, {"x": want}, (family, text, prop))
            self.assertEqual(T.read(family, {"type": "number"}, '"1e999"', True), {"x": "1e999"})      # a number in quotes
            self.assertEqual(T.read(family, {"type": "array"}, "[1, NaN", True), {"x": [1, "NaN"]})     # a damaged list
            self.assertEqual(T.read(family, {"type": "array"}, '"[1, NaN]"', True), {"x": [1, "NaN"]})  # a list in a string

    def test_json_forms(self):
        for text, want in self.VALUES.items():
            args, want = f'{{"x": {text}}}', {"x": want}
            for stream in (True, False):
                p = mistral5.MistralOutputParser(tools=T.tool({}), stream_tools=stream)
                evs = p.feed(f"[TOOL_CALLS]f[ARGS]{args}") + p.finish()
                self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [want])
                for e in evs:
                    if e.kind == "tool_args":
                        self.assertEqual(strict(e.text), want)
                p = frontend.InklingOutputParser(tools=T.tool({}), stream_tools=stream)
                evs = p.feed(F.FAMILIES["inkling"].call("f", {}).replace("{}", args)) + p.finish()
                self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [want])
                self.assertTrue(all(strict(e.text) == want for e in evs if e.kind == "tool_args"))
                p = muse.MuseOutputParser(tools=T.tool({}), stream_tools=stream)
                self.assertEqual([e.call.arguments for e in p.feed(" to=f<|message|>" + args) + p.finish() if e.kind == "tool_call"], [want])
            self.assertEqual(frontend.json_tool_call(f'{{"name": "f", "arguments": {args}}}', {"f": {}}).arguments, want)
            self.assertEqual(frontend.json_tool_call(json.dumps({"name": "f", "arguments": args}), {"f": {}}).arguments, want)
        self.assertEqual(mistral5.mend_args('{"x": 5", "y": NaN}'), {"x": 5, "y": "NaN"})
        self.assertEqual(inkling_dialect.parse_tool("f", '{"name": "f", "args": {"x": NaN}}} tail', "tool_json")[1]["arguments"], {"x": "NaN"})

    def test_a_whole_mistral_call_goes_out_as_written(self):
        p = mistral5.MistralOutputParser(tools=T.tool({}), stream_tools=True)
        evs = p.feed('[TOOL_CALLS]f[ARGS]{"x":  1.50, "s": "NaN 1e999"}')
        self.assertEqual("".join(e.text for e in evs if e.kind == "tool_args"), '{"x":  1.50, "s": "NaN 1e999"}')


if __name__ == "__main__":
    unittest.main()
