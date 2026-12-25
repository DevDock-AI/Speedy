"""reasoning_close_retry: a reply that stops inside its thinking is closed the way its own model closes it, and the answer follows."""
import re
import unittest

from serve import muse, test_families as F

CLOSES = {"mistral": "[/THINK]", "muse": muse.NEXT + " to=user" + muse.MESSAGE}
PLAN, ANSWER = "two and two is four", "The answer is 4."


class CloseRetry(unittest.TestCase):
    def test_every_family(self):
        for name in F.FAMILIES:
            with F.Server(name, reasoning_close_retry=True) as s:
                open_thinking = re.split(r"\n?</think>|\[/THINK\]|<\|end_message\|>", s.kind.reply(PLAN, ""))[0]
                for api in ("chat", "messages", "responses"):
                    for stream in (False, True):
                        with self.subTest(name, api=api, stream=stream):
                            s.engine.prompts = []
                            s.engine.says(open_thinking, ANSWER)
                            status, raw = s.post(*F.request(api, "2+2?", stream=stream, **({"thinking": {"type": "enabled", "budget_tokens": 1500}} if api == "messages" else {})))
                            self.assertEqual(status, 200, raw)
                            self.assertEqual(F.calls_and_text(api, raw, stream)[1].strip(), ANSWER)
                            self.assertEqual(len(s.engine.prompts), 2)
                            again = s.tok.decode(s.engine.prompts[1])
                            self.assertTrue(again.endswith(PLAN + CLOSES.get(name, again[again.rindex(PLAN) + len(PLAN):])), again[-80:])
                            self.assertEqual("</think>" in again[again.rindex(PLAN):], name not in ("mistral", "muse", "inkling"))
                            self.assertNotIn("</think>", raw)


if __name__ == "__main__":
    unittest.main()
