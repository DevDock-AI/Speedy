"""1204 speed A/B switches (the first on by default since 12-24, the second off).

SPEEDY_REUSE_SENT_THINKING=1: a turn sent back WITH thinking that equals what this server wrote gets the remembered
copy (so the exact generated ids can be reused instead of a fresh encode).
SPEEDY_TOOLS_WRAPPED=1: tools rendered in the official {"type": "function", "function": ...} wrapper.

    python -m unittest serve.test_speed_ab_1204
"""
import os
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, _Written, env_on, wrap_tools

ROOT = Path(__file__).resolve().parents[1]
TOOL = {"name": "list", "description": "d", "parameters": {"type": "object", "properties": {}}}


def service(**env):
    with mock.patch.dict(os.environ, env):
        tok = ByteTokenizer()
        return Service(MockEngine(tok, "x", max_context=8192), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))


class Switches(unittest.TestCase):
    def test_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("SPEEDY_REUSE_SENT_THINKING", "SPEEDY_TOOLS_WRAPPED"):
                os.environ.pop(k, None)
            svc = service()
        self.assertTrue(svc.reuse_sent_thinking)
        self.assertFalse(svc.tools_wrapped)
        self.assertEqual([env_on("X", {"X": v}) for v in ("1", "on", "0", "", "no")], [True, True, False, False, False])


class SentThinking(unittest.TestCase):
    def turn(self, svc, sent):
        ids = svc.tok.encode("<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think>\n")
        svc._remember_reasoning(ids, "my plan", "the answer", None, "my plan", gen_ids=[1, 2, 3])
        msgs = [{"role": "user", "content": "q1"},
                {"role": "assistant", "content": "the answer", "reasoning_content": sent},
                {"role": "user", "content": "q2"}]
        svc._restore_reasoning(msgs, log=False)
        return msgs[1]["reasoning_content"]

    def test_equal_thinking_gets_the_remembered_copy(self):
        r = self.turn(service(SPEEDY_REUSE_SENT_THINKING="1"), "\nmy plan  ")
        self.assertIsInstance(r, _Written)
        self.assertEqual(r.gen_ids, [1, 2, 3])

    def test_other_thinking_or_flag_off_stays(self):
        r = self.turn(service(SPEEDY_REUSE_SENT_THINKING="1"), "their plan")
        self.assertNotIsInstance(r, _Written)
        self.assertEqual(r, "their plan")
        r = self.turn(service(SPEEDY_REUSE_SENT_THINKING="0"), "my plan")
        self.assertNotIsInstance(r, _Written)


class ToolsWrapped(unittest.TestCase):
    def test_wrap(self):
        w = {"type": "function", "function": TOOL}
        self.assertEqual(wrap_tools([TOOL, w]), [w, w])
        self.assertEqual(wrap_tools(None), None)

    def render(self, svc):
        return svc.tok.decode(svc.encode_prompt([{"role": "user", "content": "hi"}], [TOOL], {}, store=False))

    def test_rendered_with_wrapper_only_when_on(self):
        on = self.render(service(SPEEDY_TOOLS_WRAPPED="1"))
        self.assertIn('{"type": "function", "function": {"name": "list"', on)
        off = self.render(service(SPEEDY_TOOLS_WRAPPED="0"))
        self.assertNotIn('"type": "function"', off)
        self.assertIn('{"name": "list"', off)


if __name__ == "__main__":
    unittest.main()
