"""serve/test_inkling_ckpt_position.py - Inkling follow-ups routed by the engine's real prompt-end checkpoint
(in front of a trailing --tail-role-token level turn), no engine needed.

    python -m unittest serve.test_inkling_ckpt_position -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import inkling_dialect  # noqa: E402
from serve.server import StrataEngine  # noqa: E402

SYS = 9000            # the tail role token (<|message_system|>)
LEVEL = [SYS, 501, 502, 503]   # a trailing level turn


def engine(batch=2, tail=SYS, inkling=True):
    e = object.__new__(StrataEngine)
    e.batch = batch
    e.slot_order = list(range(batch))
    e.slot_busy = [False] * batch
    e.slot_held = [[] for _ in range(batch)]
    e.slot_used = [0.0] * batch
    e.slot_gs = 0
    e.slot_groups = 1
    e.slot_group = [0] * batch
    e.inkling_engine = inkling
    e.tail_role_token = tail
    e.slot_plen = {}
    return e


def hold(e, slot, prompt, decoded):
    e.slot_held[slot] = list(prompt) + list(decoded)
    e.slot_plen[slot] = len(prompt)
    e.slot_used[slot] = 1.0 + slot


class Rule(unittest.TestCase):
    def test_default_is_last_token(self):
        ids = list(range(100))
        self.assertEqual(inkling_dialect.ckpt_position(ids), 99)
        self.assertEqual(inkling_dialect.ckpt_position(ids, SYS), 99)

    def test_in_front_of_trailing_turn(self):
        ids = list(range(100)) + LEVEL
        self.assertEqual(inkling_dialect.ckpt_position(ids, SYS), 99)

    def test_turn_too_far_or_in_head_is_not_a_tail(self):
        far = list(range(100)) + [SYS] + list(range(200, 270))
        self.assertEqual(inkling_dialect.ckpt_position(far, SYS), len(far) - 1)
        head = list(range(10)) + [SYS, 1, 2]
        self.assertEqual(inkling_dialect.ckpt_position(head, SYS), len(head) - 1)

    def test_engine_arguments(self):
        self.assertEqual(inkling_dialect.tail_role_token_of(["--x", "1", "--tail-role-token", "77"]), 77)
        self.assertEqual(inkling_dialect.tail_role_token_of(["--x", "1"]), -1)
        self.assertEqual(inkling_dialect.tail_role_token_of(["--tail-role-token"]), -1)


class SlotChoice(unittest.TestCase):
    def test_follow_up_after_level_turn_keeps_its_slot(self):
        e = engine()
        hist = list(range(1, 2001))
        hold(e, 0, list(range(5000, 7000)), [1, 2])              # another chat, used longer ago
        hold(e, 1, hist + LEVEL, [42, 43, 44])                   # this chat, at a non-default level
        nxt = hist + [600, 601, 602] + LEVEL                     # history without the old level turn
        self.assertEqual(e.pick_slot(nxt), 1)

    def test_old_rule_would_miss(self):
        e = engine(tail=-1)                                      # no --tail-role-token: checkpoint at prompt_len - 1
        hist = list(range(1, 2001))
        hold(e, 1, hist + LEVEL, [42])
        self.assertEqual(StrataEngine.pick_slot(e, hist + [600] + LEVEL), 0)  # no held prefix: least recent/empty

    def test_default_level_follow_up(self):
        e = engine()
        hist = list(range(1, 2001))
        hold(e, 0, list(range(5000, 7000)), [1])
        hold(e, 1, hist, [42, 43])
        self.assertEqual(e.pick_slot(hist[:-1] + [700, 701]), 1)


if __name__ == "__main__":
    unittest.main()
