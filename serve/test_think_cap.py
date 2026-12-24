"""CPU-only: an engine that ends a pass at the thinking budget by itself (INFO think_cap=1) gives the same replies as one
the server has to stop: python -m unittest serve.test_think_cap."""
import unittest

from serve import test_server
from serve.server import ByteTokenizer, SpeedyEngine
from serve.test_server import ThinkingBudget, ThinkingEngine


class Tok(ByteTokenizer):
    """<think> and </think> are one token each, as in the real vocabulary."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")


class CappedEngine(ThinkingEngine):
    """Honours _think_cap as the engine does: the pass ends after that many tokens unless the close token came."""
    ignore = False

    def __init__(self, tok):
        super().__init__(tok)
        self.info = {"think_cap": 1}
        self.caps, self.sent = [], 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        cap = None if self.ignore else (sampling or {}).get("_think_cap")
        self.caps.append(cap)
        n = 0
        for t in super().generate(ids, max_new, sampling, cancel, embeddings):
            n += 1
            self.sent += 1
            if cap and t == cap[1]:
                cap = None
            yield t
            if cap and n >= cap[0]:
                return


class ThinkCap(ThinkingBudget):
    def setUp(self):
        real, test_server.ByteTokenizer = test_server.ByteTokenizer, Tok
        try:
            super().setUp()
        finally:
            test_server.ByteTokenizer = real

    def run_with(self, ignore, **kw):
        self.engine = self.svc.engine = CappedEngine(self.tok)
        self.engine.ignore = ignore
        code, b = self.openai(**kw)
        self.assertEqual(code, 200, b)
        if not ignore and kw.get("reasoning_budget_tokens", 10 ** 6) < 180:
            self.assertIsNotNone(self.engine.caps[0])          # the cap was really sent
        return b["choices"][0], b["usage"]

    def test_the_same_reply(self):
        for nudge in (None, [0.2, 0.5]):
            self.svc.reasoning_nudge = nudge
            for budget in (1, 20, 100, 183, 184, 185, 1000):
                for most in (400, 4000):
                    kw = {"reasoning_budget_tokens": budget, "max_tokens": most}
                    with self.subTest(nudge=nudge, **kw):
                        self.assertEqual(self.run_with(False, **kw), self.run_with(True, **kw))

    def test_nothing_is_written_past_the_cut(self):
        self.run_with(False, reasoning_budget_tokens=20)
        self.assertEqual(self.engine.caps[0][0], 20)
        self.assertIsNone(self.engine.caps[1])
        self.assertEqual(len(self.engine.prompts), 2)

    def test_the_name_mask_works_after_the_cut(self):
        seen = []

        class Engine(CappedEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                seen.append((sampling or {}).get("_tool_name_constraint"))
                return super().generate(ids, max_new, sampling, cancel, embeddings)

        self.engine = self.svc.engine = Engine(self.tok)
        self.engine.info = {"think_cap": 1, "tool_name_constraint": 2}
        self.svc.tool_name_constraint = True
        tools = [{"type": "function", "function": {"name": "glob", "parameters": {"type": "object", "properties": {}}}}]
        for nudge, want in ((None, "10"), ([0.5], "110")):      # thinking, (a nudge: still thinking,) closed by the server
            seen.clear()
            self.svc.reasoning_nudge = nudge
            code, b = self.openai(reasoning_budget_tokens=20, max_tokens=4000, tools=tools)
            self.assertEqual(code, 200, b)
            self.assertEqual("".join((r or "||").split("|")[1] or "-" for r in seen), want)

    def test_key(self):
        self.assertEqual(SpeedyEngine.think_key({}), "")
        self.assertEqual(SpeedyEngine.think_key({"_think_cap": (20, 7)}), " think_cap=20:7")


del ThinkingBudget   # the base tests run once, in test_server
