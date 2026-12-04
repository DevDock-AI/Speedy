"""Qwen4-35B-A3B's chat template (the GGUF's own, serve/fixtures/qwen4_chat_template.jinja) in serve/ (from Strata #7782):
detection, effort mapping ("Reasoning effort is set to X.", default high), the same XML tool calls as Signal, and
Signal's template unchanged."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, OutputParser, _qwen4_template_kwargs, _qwen4_thinking_enabled  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
Q4 = ROOT / "serve" / "fixtures" / "qwen4_chat_template.jinja"
SIGNAL = ROOT / "serve" / "chat_template.jinja"
USER = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "read a file",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


class Detect(unittest.TestCase):
    def test_qwen4_detected_signal_not(self):
        q4 = ChatTemplate(Q4)
        self.assertTrue(q4._is_qwen4)
        self.assertTrue(q4._qwen4_strict_effort)       # the template refuses "medium"
        self.assertFalse(ChatTemplate(SIGNAL)._is_qwen4)


class Effort(unittest.TestCase):
    def setUp(self):
        self.t = ChatTemplate(Q4)

    def sys_line(self, **kw):
        return self.t.render(USER, **kw).split("<|im_end|>")[0]

    def test_default_high(self):
        self.assertEqual(self.sys_line(), "<|im_start|>system\nReasoning effort is set to high.")
        self.assertTrue(self.t.render(USER).endswith("<|im_start|>assistant\n<think>"))

    def test_mapping(self):
        for given, want in (("low", "low"), ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh"),
                            ("medium", "high"), ("none", "off"), ("off", "off")):
            with self.subTest(given=given):
                self.assertEqual(self.sys_line(reasoning_effort=given),
                                 "<|im_start|>system\nReasoning effort is set to %s." % want)

    def test_thinking_off(self):
        out = self.t.render(USER, enable_thinking=False)
        self.assertIn("Reasoning effort is set to off.", out)
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertEqual(_qwen4_template_kwargs({"enable_thinking": False})["reasoning_effort"], "off")


class ThinkState(unittest.TestCase):
    """411887d78: the think state comes from the normalized settings; effort "off" never overrides enable_thinking=True."""

    def test_state(self):
        self.assertTrue(_qwen4_thinking_enabled({}))
        self.assertFalse(_qwen4_thinking_enabled({"reasoning_effort": "none"}))
        self.assertFalse(_qwen4_thinking_enabled({"enable_thinking": False}))
        self.assertTrue(_qwen4_thinking_enabled({"reasoning_effort": "low"}))
        self.assertIsNot(_qwen4_template_kwargs({"enable_thinking": True, "reasoning_effort": "off"}).get("enable_thinking"), False)

    def test_non_dict_arguments(self):
        from serve.frontend import _qwen4_prepare_messages
        m = [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": None}}]}]
        self.assertIsInstance(_qwen4_prepare_messages(m)[0]["tool_calls"][0]["function"]["arguments"], dict)


class Tools(unittest.TestCase):
    def test_history_call_is_signal_xml(self):
        t = ChatTemplate(Q4)
        msgs = USER + [{"role": "assistant", "content": "",
                        "tool_calls": [{"id": "c1", "type": "function",
                                        "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}}]},
                       {"role": "tool", "tool_call_id": "c1", "content": "print(1)"}]
        out = t.render(msgs, tools=TOOLS)       # a JSON-string arguments field is accepted (made a dict first)
        self.assertIn("<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>", out)
        self.assertIn("read_file", out.split("<|im_end|>")[0])     # tools are declared in the system turn

    def test_parser_reads_the_call(self):
        raw = "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
        p = OutputParser(thinking=False, tools=[TOOLS[0]["function"]])
        ev = p.feed(raw) + p.finish()
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments, {"path": "a.py"})


class SignalUnchanged(unittest.TestCase):
    def test_signal_render_is_the_raw_template(self):
        t = ChatTemplate(SIGNAL)
        for kw in ({}, {"enable_thinking": False}, {"reasoning_effort": "low"}, {"reasoning_effort": "medium"}):
            with self.subTest(kw=kw):
                self.assertEqual(t.render(USER, tools=TOOLS, **kw),
                                 t.template.render(messages=USER, tools=TOOLS, add_generation_prompt=True, **kw))


if __name__ == "__main__":
    unittest.main()
