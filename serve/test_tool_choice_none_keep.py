"""tool_choice "none" (SPEEDY_TOOL_CHOICE_NONE_KEEP_TOOLS on by default): the tools stay in the prompt (the conversation's
cached prefix), no call is read from the reply, and the `<tool_call>` token is banned where the engine samples."""
import json
import os
import unittest
import urllib.request
from unittest import mock

from serve.server import OutputParser, Service
from serve import test_server as ts


class CallWriter(ts.CallingEngine):
    """Answers with a tool call whatever it is asked, and records the sampling it got."""

    def __init__(self, tok):
        super().__init__(tok)
        self.samplings = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.samplings.append(dict(sampling or {}))
        text = "</think>\n\n<tool_call>\n<function=search>\n" + self.ARGS
        for t in (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            yield t


class KeepToolsForNone(unittest.TestCase):
    TOOLS = ts.ForcedToolChoice.TOOLS
    tearDown, openai, call_of = ts.ForcedToolChoice.tearDown, ts.ForcedToolChoice.openai, ts.ForcedToolChoice.call_of

    def setUp(self):
        ts.ForcedToolChoice.setUp(self)
        self.env = mock.patch.dict(os.environ, {"SPEEDY_TOOL_CHOICE_NONE_KEEP_TOOLS": "1"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())

    def test_none_renders_the_same_prompt_as_auto(self):
        for extra in ({"tool_choice": "auto"}, {"tool_choice": "none"}):
            code, b = self.openai(**extra)
            self.assertEqual(code, 200, b)
            self.assertEqual(b["choices"][0]["message"]["content"], ts.CallingEngine.ANSWER)
        auto, none = self.engine.prompts
        self.assertEqual(auto, none)
        self.assertIn("search the web", self.tok.decode(none))

    def test_on_by_default(self):
        self.env.stop()
        with mock.patch.dict(os.environ):
            os.environ.pop("SPEEDY_TOOL_CHOICE_NONE_KEEP_TOOLS", None)
            self.openai(tool_choice="auto")
            self.openai(tool_choice="none")
        auto, none = self.engine.prompts
        self.assertEqual(auto, none)
        self.env.start()

    def test_zero_turns_it_off(self):
        with mock.patch.dict(os.environ, {"SPEEDY_TOOL_CHOICE_NONE_KEEP_TOOLS": "0"}):
            self.openai(tool_choice="auto")
            self.openai(tool_choice="none")
        auto, none = self.engine.prompts
        self.assertNotEqual(auto, none)
        self.assertNotIn("search the web", self.tok.decode(none))

    def _writer(self):
        self.engine = CallWriter(self.tok)
        self.svc.engine = self.engine
        self.svc.undeclared_tool_calls = "call"      # our presets: an undeclared call is a call - not under "none"

    def test_a_call_written_anyway_is_text(self):
        self._writer()
        for stream in (False, True):
            code, b = self.openai(tool_choice="none", stream=stream)
            finish, calls, _ = self.call_of(code, b, stream)
            self.assertEqual((finish, calls), ("stop", []))
        code, b = self.openai(tool_choice="auto")
        self.assertEqual(self.call_of(code, b, False)[1], [("search", {"q": "2+2"})])

    def test_messages_route(self):
        self._writer()
        body = {"model": "m", "max_tokens": 400, "messages": [{"role": "user", "content": "2+2?"}],
                "tools": [{"name": "search", "description": "search the web",
                           "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}]}
        auto = self.post("/v1/messages", {**body, "tool_choice": {"type": "auto"}})
        none = self.post("/v1/messages", {**body, "tool_choice": {"type": "none"}})
        self.assertEqual(self.engine.prompts[0], self.engine.prompts[1])
        self.assertTrue(any(c["type"] == "tool_use" for c in auto["content"]))
        self.assertFalse(any(c["type"] == "tool_use" for c in none["content"]))
        count = self.post("/v1/messages/count_tokens", {**body, "tool_choice": {"type": "none"}})
        self.assertEqual(count["input_tokens"], len(self.engine.prompts[1]))

    def test_responses_route(self):
        self._writer()
        body = {"model": "m", "input": "2+2?", "max_output_tokens": 400,
                "tools": [{"type": "function", "name": "search", "description": "search the web",
                           "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]}
        auto = self.post("/v1/responses", {**body, "tool_choice": "auto"})
        none = self.post("/v1/responses", {**body, "tool_choice": "none"})
        self.assertEqual(self.engine.prompts[0], self.engine.prompts[1])
        self.assertTrue(any(o["type"] == "function_call" for o in auto["output"]))
        self.assertFalse(any(o["type"] == "function_call" for o in none["output"]))

    def test_no_ban_without_a_special_opener(self):
        self._writer()                       # the ByteTokenizer has no `<tool_call>` token: nothing is banned
        self.openai(tool_choice="none")
        self.assertNotIn("logit_bias", self.engine.samplings[-1])


class BanIds(unittest.TestCase):
    class Tok:
        tokens = list(range(100))

        def encode(self, text, parse_special=False):
            return [42] if parse_special else [1, 2, 3]

    def svc(self, info, batch=0):
        s = Service.__new__(Service)
        s.engine = mock.Mock(info=info, batch=batch, split_engine=False)
        s.tok, s.parser_cls, s.inkling = self.Tok(), OutputParser, False
        return s

    def test_special_opener_is_banned_when_the_engine_takes_a_bias(self):
        self.assertEqual(self.svc({"logit_bias": 1}).tool_call_ban_ids(), (42,))

    def test_no_bias_support_or_batch_no_ban(self):
        self.assertEqual(self.svc({}).tool_call_ban_ids(), ())
        self.assertEqual(self.svc({"logit_bias": 1}, batch=4).tool_call_ban_ids(), ())
        self.assertFalse(self.svc({"logit_bias": 1}, batch=4)._constrain_supported())

    def test_batch_slots_with_rules_of_their_own_get_the_ban(self):
        s = self.svc({"logit_bias": 1, "slot_rules": 1}, batch=4)
        self.assertEqual(s.tool_call_ban_ids(), (42,))
        self.assertTrue(s._constrain_supported())
        self.assertFalse(self.svc({"slot_rules": 1}, batch=4)._constrain_supported())

    def test_the_ban_reaches_the_engine(self):
        tok = ts.ByteTokenizer()
        engine = CallWriter(tok)
        svc = Service(engine, tok, ts.ChatTemplate(
            ts.ROOT / "serve/chat_template.jinja"))
        with mock.patch.object(Service, "tool_call_ban_ids", return_value=(7,)):
            list(svc.run(tok.encode("hi"), False, None, 50, {"_no_tool_calls": True}, mock.Mock(is_set=lambda: False)))
        self.assertEqual(engine.samplings[-1]["logit_bias"], {7: -100.0})


if __name__ == "__main__":
    unittest.main()
