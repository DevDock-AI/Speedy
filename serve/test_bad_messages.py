"""A request that is refused does not load the model first, and a conversation without a message is refused on chat and Messages."""
import json
import unittest

from serve import test_families as F

GOOD = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}
BAD = [("/v1/messages", b) for b in ({}, {"messages": []}, {"messages": [], "system": "You are."}, {**GOOD, "temperature": "hot"}, {"messages": [{"role": 1}]},
                                     {**GOOD, "tools": "read"}, {**GOOD, "stop_sequences": 3}, {**GOOD, "messages": "hi"})]
BAD += [("/v1/chat/completions", {}), ("/v1/chat/completions", {"messages": []}), ("/v1/responses", {})]


class BadMessages(unittest.TestCase):
    def test_refused_without_loading(self):
        for name in ("qwen4", "mistral"):
            with F.Server(name) as s:
                loads, load = [], s.svc.load
                s.svc.load = lambda: (loads.append(1), load())[1]
                s.engine.says("ok")
                for path, body in BAD:
                    with self.subTest(name, path=path, body=body):
                        status, raw = s.post(path, body)
                        self.assertEqual(status, 400, raw)
                        self.assertIn("message", json.loads(raw)["error"])
                        self.assertEqual((loads, s.engine.prompts), ([], []))
                self.assertEqual(s.post("/v1/messages", GOOD)[0], 200)
                self.assertEqual(loads, [1])


if __name__ == "__main__":
    unittest.main()
