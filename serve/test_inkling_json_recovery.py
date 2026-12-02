"""An Inkling JSON tool call with an extra `}` or trailing text keeps its arguments."""
import json
import unittest

from serve.inkling_dialect import _parse_tool_body


def call(body):
    out = _parse_tool_body("", body, "tool_json")
    return json.loads(out[len("<tool_call>\n"):-len("\n</tool_call>")].replace("<\\/", "</"))


class JsonRecovery(unittest.TestCase):
    def test_extra_brace(self):
        self.assertEqual(call('{"name": "f", "arguments": {"a": 1}}}'), {"name": "f", "arguments": {"a": 1}})

    def test_trailing_text(self):
        self.assertEqual(call('{"name": "f", "arguments": {"a": 1}} and then {x}'),
                         {"name": "f", "arguments": {"a": 1}})

    def test_leading_text(self):
        self.assertEqual(call('call: {"name": "f", "arguments": {"a": 1}}}'), {"name": "f", "arguments": {"a": 1}})

    def test_valid_unchanged(self):
        body = '{"name": "f", "arguments": {"a": "x</b>"}}'
        self.assertEqual(_parse_tool_body("", body, "tool_json"),
                         '<tool_call>\n{"name": "f", "arguments": {"a": "x<\\/b>"}}\n</tool_call>')


if __name__ == "__main__":
    unittest.main()
