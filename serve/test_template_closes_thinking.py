"""A template that closes the thinking itself (it writes <think></think> before the answer): the answer is the answer, not thinking."""
import tempfile
import unittest
from pathlib import Path

from serve import frontend, test_families as F

TOOL = {"name": "look", "description": "d", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}


def closed(name):
    """The family's template with its last <think> closed at once."""
    path = F.FAMILIES[name].template
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "chat_template.jinja"
        out.write_text(path.read_text(encoding="utf-8") + "{% if add_generation_prompt %}\n</think>\n\n{% endif %}", encoding="utf-8")
        t = frontend.ChatTemplate(out)
    return t


class Closed(unittest.TestCase):
    def test_the_answer_is_the_answer(self):
        for name in ("qwen3.8", "qwen4", "glm"):
            with F.Server(name) as s:
                s.svc.template = closed(name)
                for api in ("chat", "messages", "responses"):
                    for stream in (False, True):
                        with self.subTest(name, api=api, stream=stream):
                            s.engine.says("It is 4.")
                            status, raw = s.post(*F.request(api, "2+2?", stream=stream))
                            self.assertEqual((status, F.calls_and_text(api, raw, stream)[1]), (200, "It is 4."), raw)
                            self.assertTrue(s.tok.decode(s.engine.prompts[-1]).rstrip().endswith("</think>"))
                            s.engine.says(s.kind.call("look", {"q": "x"}))
                            status, raw = s.post(*F.request(api, "go", [TOOL], stream=stream))
                            self.assertEqual(F.calls_and_text(api, raw, stream)[0], [("look", {"q": "x"})], raw)

    def test_a_forced_call(self):
        with F.Server("qwen4") as s:
            s.svc.template = closed("qwen4")
            opening = "<tool_call>\n<function=look>\n"
            s.engine.says(s.kind.call("look", {"q": "x"})[len(opening):])
            status, raw = s.post(*F.request("messages", "go", [TOOL], tool_choice={"type": "any"}))
            self.assertEqual((status, F.calls_and_text("messages", raw, False)[0]), (200, [("look", {"q": "x"})]), raw)
            self.assertTrue(s.tok.decode(s.engine.prompts[-1]).endswith(opening))

    def test_a_tag_in_the_question_closes_nothing(self):
        for name in F.FAMILIES:
            with F.Server(name) as s:
                s.engine.says(s.kind.reply("plan", "It is 4."))
                status, raw = s.post(*F.request("chat", "what is </think>"))
                m = F.json.loads(raw)["choices"][0]["message"]
                self.assertEqual((status, m["content"], m["reasoning_content"].strip()), (200, "It is 4.", "plan"), raw)


if __name__ == "__main__":
    unittest.main()
