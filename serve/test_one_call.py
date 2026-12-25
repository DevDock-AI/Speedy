"""A client that asks for one tool call at a time (`disable_parallel_tool_use`, `parallel_tool_calls: false`) gets one, and the model stops there."""
import json
import unittest

from serve import test_families as F

TOOL = {"name": "look", "description": "d", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
CALLS = [("look", {"q": "one"}), ("look", {"q": "two"}), ("look", {"q": "three"})]
ASK = {"chat": {"parallel_tool_calls": False}, "messages": {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}, "responses": {"parallel_tool_calls": False}}


class OneCall(unittest.TestCase):
    def test_every_family(self):
        for name in F.FAMILIES:
            with F.Server(name) as s:
                for api, ask in ASK.items():
                    for stream in (False, True):
                        for more, n in ((ask, 1), ({}, 3)):
                            with self.subTest(name, api=api, stream=stream, n=n):
                                s.engine.says(s.kind.reply("plan", "Let me look.", CALLS))
                                status, raw = s.post(*F.request(api, "go", [TOOL], stream=stream, **more))
                                self.assertEqual(status, 200, raw)
                                calls, text, _ = F.calls_and_text(api, raw, stream)
                                self.assertEqual(calls, CALLS[:n])
                                self.assertEqual(text.strip(), "Let me look.")
                                self.assertNotIn("speedy_rejected_tool_calls", raw)
                                if api != "responses":
                                    self.assertIn('"tool_calls"' if api == "chat" else '"tool_use"', raw[raw.rindex("_reason"):] if stream else raw)
                                if n == 1:
                                    self.assertLess(s.engine.last["generated"], len(s.engine.script) - 8)      # it was stopped, not only cut

    def test_a_forced_call(self):
        with F.Server("qwen4") as s:
            opening = "<tool_call>\n<function=look>\n"                    # (the server writes it)
            s.engine.says("plan\n</think>\n\n", s.kind.reply(None, "", CALLS)[len(opening):])
            status, raw = s.post(*F.request("messages", "go", [TOOL], tool_choice={"type": "any", "disable_parallel_tool_use": True}))
            self.assertEqual((status, F.calls_and_text("messages", raw, False)[0]), (200, CALLS[:1]), raw)

    def test_no_call_is_a_plain_answer(self):
        with F.Server("qwen4") as s:
            s.engine.says(s.kind.reply("plan", "Nothing to look up."))
            status, raw = s.post(*F.request("messages", "go", [TOOL], **ASK["messages"]))
            self.assertEqual((status, json.loads(raw)["stop_reason"]), (200, "end_turn"))
            self.assertEqual(F.calls_and_text("messages", raw, False)[1], "Nothing to look up.")


if __name__ == "__main__":
    unittest.main()
