"""The ids of the tool calls a chat gets never repeat: not within an answer, not across the answers of one chat, not when the model writes the very
same call again, on every API and for every model family.  And the next request still starts with what the engine holds.

    python -m unittest serve.test_call_ids -v
"""
import unittest

from serve import test_families as F
from serve.test_families import calls_and_text

TOOLS = [{"name": "read", "description": "", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
TWICE = [("read", {"path": "a.py"}), ("read", {"path": "a.py"})]


def go_on(api, body, raw, stream, ids):
    """The request a client sends next: the answer as it got it, a result for each call."""
    if api == "chat":
        body["messages"] += [{"role": "assistant", "content": None, "reasoning_content": "Look.",
                              "tool_calls": [{"id": i, "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}} for i in ids]},
                             *({"role": "tool", "tool_call_id": i, "content": "x = 1"} for i in ids)]
    elif api == "anthropic":
        body["messages"] += [{"role": "assistant", "content": [{"type": "thinking", "thinking": "Look.", "signature": ""},
                                                               *({"type": "tool_use", "id": i, "name": "read", "input": {"path": "a.py"}} for i in ids)]},
                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": "x = 1"} for i in ids]}]
    else:
        if isinstance(body["input"], str):
            body["input"] = [{"role": "user", "content": body["input"]}]
        body["input"] += [*({"type": "function_call", "call_id": i, "name": "read", "arguments": '{"path": "a.py"}'} for i in ids),
                          *({"type": "function_call_output", "call_id": i, "output": "x = 1"} for i in ids)]


class CallIds(unittest.TestCase):
    def test_a_chat_of_the_same_calls(self):
        for family in F.FAMILIES:
            for api in ("chat", "anthropic", "responses"):
                for stream in (False, True):
                    with self.subTest(family=family, api=api, stream=stream), F.Server(family) as s:
                        s.engine.says(s.kind.reply("Look.", "", TWICE))
                        path, body = F.request(api, "Read it.", TOOLS, stream)
                        seen = []
                        for turn in range(4):
                            status, raw = s.post(path, body)
                            self.assertEqual(status, 200, raw)
                            calls, _, ids = calls_and_text(api, raw, stream)
                            self.assertEqual(calls, TWICE, raw)
                            seen += ids
                            go_on(api, body, raw, stream, ids)
                        self.assertTrue(all(seen))
                        self.assertEqual(len(set(seen)), 8, seen)
                        if family in ("qwen3.8", "qwen4", "deepseek", "glm") and api != "responses":       # (their own templates; Codex sends no thinking back)
                            texts = [s.tok.decode(p) for p in s.engine.prompts]
                            for a, b in zip(texts, texts[1:]):
                                self.assertTrue(b.startswith(a + "Look."), (a[-200:], b[len(a) - 50:len(a) + 200]))

    def test_a_call_written_again_by_the_repair(self):
        with F.Server("qwen4", toolcall_repair=1) as s:
            good = s.kind.reply("Look.", "", TWICE)
            s.engine.says("Look.\n</think>\n\n<tool_call>\n<read a.py>\n</tool_call>", good.split("</think>\n\n")[1], good)
            seen = []
            for stream in (False, True, False):
                path, body = F.request("chat", "Read it.", TOOLS, stream)
                seen += calls_and_text("chat", s.post(path, body)[1], stream)[2]
            self.assertGreaterEqual(len(seen), 5)
            self.assertEqual(len(set(seen)), len(seen), seen)


if __name__ == "__main__":
    unittest.main()
