"""Malformed message shapes are a 400 (ValueError), never a crash while the prompt is built; an enum of strings
without a type is a string parameter."""
import json
import unittest

from serve.frontend import OutputParser, anthropic_to_messages, openai_to_messages, parse_tool_call


class MalformedRequests(unittest.TestCase):
    def test_chat(self):
        bad = [
            {"messages": [{"content": "missing role"}]},
            {"messages": [{"role": None, "content": "null role"}]},
            {"messages": [{"role": "", "content": "empty role"}]},
            {"messages": [{"role": 123, "content": "int role"}]},
            {"messages": [{"role": "user", "content": 12345}]},
            {"messages": [{"role": "user", "content": [{"type": "text", "text": 42}]}]},
            {"messages": [{"role": "assistant", "content": "hi", "reasoning_content": 99}]},
            {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": [1, 2]},
            {"messages": [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": 123, "arguments": "{}"}}]}]},
            {"messages": [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"arguments": "{}"}}]}]},
        ]
        for req in bad:
            with self.subTest(req=req), self.assertRaises(ValueError):
                openai_to_messages(req)

    def test_messages(self):
        bad = [
            {"messages": [{"content": "missing role"}]},
            {"messages": [{"role": "", "content": "empty role"}]},
            {"messages": [{"role": "user", "content": 123}]},
            {"messages": [{"role": "user", "content": [123]}]},
            {"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": 123}]}]},
            {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "name": None, "input": {}}]}]},
            {"messages": [{"role": "user", "content": [{"type": "text", "text": ["x"]}]}]},
            {"system": 123, "messages": [{"role": "user", "content": "hi"}]},
        ]
        for req in bad:
            with self.subTest(req=req), self.assertRaises(ValueError):
                anthropic_to_messages(req)

    def test_valid_shapes_unchanged(self):
        msgs, _, _ = openai_to_messages({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text"}]},
            {"role": "assistant", "content": None, "reasoning_content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}]})
        self.assertEqual(msgs[0]["content"], "a")
        self.assertNotIn("reasoning_content", msgs[1])
        msgs, tools, _ = anthropic_to_messages({"system": [{"type": "text", "text": "s"}], "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": None},
                                              {"type": "tool_use", "id": "t1", "name": "read", "input": {}}]}],
            "tools": [{"name": "read", "description": None, "input_schema": None}]})
        self.assertEqual(msgs[0], {"role": "system", "content": "s"})
        self.assertEqual(tools, [{"name": "read", "description": "", "parameters": {}}])


class StringEnum(unittest.TestCase):
    def args(self, schema, raw, stream=False):
        tool = {"name": "cfg", "parameters": {"type": "object", "properties": {"x": schema}}}
        body = f"<function=cfg>\n<parameter=x>\n{raw}\n</parameter>\n</function>"
        if not stream:
            return parse_tool_call(body, tool).arguments
        p = OutputParser(thinking=False, tools=[tool], stream_tools=True)
        text, evs = f"<tool_call>\n{body}\n</tool_call>", []
        for c in text:
            evs += p.feed(c)
        evs += p.finish()
        return json.loads("".join(e.text for e in evs if e.kind == "tool_args"))

    def test_string_enum_keeps_the_word(self):
        for stream in (False, True):
            for raw in ("true", "false", "123", "null"):
                self.assertEqual(self.args({"enum": ["true", "false", "123", "null"]}, raw, stream), {"x": raw})

    def test_mixed_or_typed_enum_is_decoded(self):
        for stream in (False, True):
            self.assertEqual(self.args({"enum": ["fast", 1, True]}, "1", stream), {"x": 1})
            self.assertEqual(self.args({"enum": ["fast", 1, True]}, "true", stream), {"x": True})
            self.assertEqual(self.args({"type": ["string", "null"], "enum": ["fast", None]}, "null", stream),
                             {"x": None})
            self.assertEqual(self.args({"type": "integer", "enum": [1, 2]}, "2", stream), {"x": 2})


if __name__ == "__main__":
    unittest.main()
