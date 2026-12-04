"""Lost tool call retry (opt-in, STRATA_TOOLCALL_LOST_RETRY): a reply that ends ("stop") inside a tool call is written
again from that `<tool_call>` with the same tool name, so the client gets a valid call instead of a stop.  Nothing of
the broken call is sent; what came before it (an earlier, whole call too) is sent once.

Live (HW1 step 12, Qwen3.8-Flash-Next): a `write` call ended `</parameter>\\n</\\n</invoke>\\n</function>\\n</tool_call>`
and then <|im_end|>; the parser could not read it and the reply came back as "[The call of the tool ... malformed]".

    python -m unittest serve.test_lost_call_retry
"""
import json
import os
import unittest
from unittest import mock

from serve.server import apply_config_env, lost_retry_tries, Service
from serve.test_toolcall_repair import CallTokenizer, MockEngine, Repair, ROOT, THINK
from serve.frontend import ChatTemplate

OPENW = "<tool_call>\n<function=read>\n"
CUT = OPENW + "<parameter=path>\na.js\n</parameter>\n</\n</invoke>\n</function>\n</tool_call>"   # live shape
GOODTAIL = "<parameter=path>\na.js\n</parameter>\n</function>\n</tool_call>"


class LostEngine(MockEngine):
    """The first answer is `first`; a prompt that ends with the retried opening gets `retry`."""

    def __init__(self, tok, first, retry):
        super().__init__(tok, "x")
        self.first, self.retry, self.prompts = first, retry, []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        out = self.retry if self.tok.decode(ids).endswith(OPENW) else self.first
        for t in (self.tok.encode(out, parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class LostRetry(unittest.TestCase):
    post = Repair.post

    def start(self, first, retry=None, tries=1):
        Repair.start(self, first, retry, 0)
        self.engine = LostEngine(self.tok, first, retry)
        self.svc.engine = self.engine
        self.svc.toolcall_lost_retry = tries

    def test_off_by_default(self):
        self.assertEqual(Service(LostEngine(CallTokenizer(), "", ""), CallTokenizer(),
                                 ChatTemplate(ROOT / "serve/chat_template.jinja")).toolcall_lost_retry, 0)
        self.assertEqual([lost_retry_tries(v) for v in (None, "", "0", "1", "2", "9", "x")], [0, 0, 0, 1, 2, 2, 0])

    def test_off_reports_as_before(self):
        self.start(THINK + "Reading.\n\n" + CUT, GOODTAIL, tries=0)
        c = self.post(False)
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertIn("malformed", c["message"]["content"])

    def test_cut_call_is_written_again(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.start(THINK + "Reading.\n\n" + CUT, GOODTAIL)
                c = self.post(stream)
                self.assertEqual(len(self.engine.prompts), 2)
                self.assertTrue(self.tok.decode(self.engine.prompts[1]).endswith("Reading.\n\n" + OPENW))
                self.assertEqual(self.engine.prompts[1][:len(self.engine.prompts[0])], self.engine.prompts[0])
                calls = c["message"]["tool_calls"] if not stream else c["calls"]
                fn = [(t["function"] if not stream else t) for t in calls]
                self.assertEqual([(f["name"], json.loads(f["arguments"])) for f in fn], [("read", {"path": "a.js"})])
                content = (c["message"].get("content") if not stream else c["content"]) or ""
                self.assertNotIn("malformed", content)
                self.assertEqual(content.count("Reading."), 1)       # the text before the call is sent once
                self.assertIn("lost call retry, try 1", self.log)
                self.assertEqual(c["finish_reason" if not stream else "finish"], "tool_calls")

    def test_retry_that_fails_again_is_reported_once(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.start(THINK + "Reading.\n\n" + CUT, CUT[len(OPENW):], tries=2)
                c = self.post(stream)
                self.assertEqual(len(self.engine.prompts), 3)       # 1 + 2 tries, never more
                content = (c["message"].get("content") if not stream else c["content"]) or ""
                self.assertEqual(content.count("malformed"), 1)
                self.assertEqual(content.count("Reading."), 1)
                calls = (c["message"].get("tool_calls") if not stream else c["calls"]) or []
                self.assertEqual(calls, [])                         # no partial call reaches the client

    def test_earlier_whole_call_is_sent_once(self):
        whole = "<tool_call>\n<function=list>\n<parameter=path>\n/tmp\n</parameter>\n</function>\n</tool_call>\n"
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.start(THINK + whole + CUT, GOODTAIL)
                c = self.post(stream)
                calls = c["message"]["tool_calls"] if not stream else c["calls"]
                names = [(t["function"] if not stream else t)["name"] for t in calls]
                self.assertEqual(names, ["list", "read"])
                self.assertEqual(len(self.engine.prompts), 2)


class ConfigEnv(unittest.TestCase):
    def test_preset_env_reaches_serve(self):
        env = {}
        done = apply_config_env({"env": {"STRATA_UNDECLARED_TOOL_CALLS": "call", "STRATA_TOOLCALL_LOST_RETRY": 1,
                                         "CUDA_VISIBLE_DEVICES": "0", "STRATA_API_KEY": "k"}}, env)
        self.assertEqual(env, {"STRATA_UNDECLARED_TOOL_CALLS": "call", "STRATA_TOOLCALL_LOST_RETRY": "1"})
        self.assertEqual(sorted(done), sorted(env))

    def test_process_env_wins(self):
        env = {"STRATA_UNDECLARED_TOOL_CALLS": "text"}
        apply_config_env({"env": {"STRATA_UNDECLARED_TOOL_CALLS": "call"}}, env)
        self.assertEqual(env["STRATA_UNDECLARED_TOOL_CALLS"], "text")

    def test_no_env_block(self):
        for cfg in ({}, {"env": None}, {"env": []}):
            self.assertEqual(apply_config_env(cfg, {}), [])

    def test_undeclared_setting_sees_preset(self):
        from serve.server import undeclared_tool_calls_setting
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_UNDECLARED_TOOL_CALLS", None)
            apply_config_env({"env": {"STRATA_UNDECLARED_TOOL_CALLS": "call"}})
            self.assertEqual(undeclared_tool_calls_setting({}), "call")


if __name__ == "__main__":
    unittest.main()
