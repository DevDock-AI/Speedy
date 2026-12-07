"""serve/test_qwen4_tag_ids.py - STRATA_QWEN4_TAG_IDS=1: only Qwen4's tag TOKENS are tags; a tag spelled in text is text.

    python -m unittest serve.test_qwen4_tag_ids -v
"""
import os
import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import OutputParser  # noqa: E402
from serve.server import QWEN4_TAGS, Detokenizer, _detok_restore, _detok_state, unmark_tags  # noqa: E402


class Tok:
    """Ids 0-3: the four tags as control tokens (type 3); 4 + b: the byte b (type 1)."""
    def __init__(self):
        self.tokens = list(QWEN4_TAGS) + [chr(b) for b in range(256)]
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.token_types = [3] * 4 + [1] * 256

    def token_bytes(self, i):
        return QWEN4_TAGS[i].encode() if i < 4 else bytes([i - 4])

    def plain(self, s):
        return [4 + b for b in s.encode()]


def run(ids, tok, width=1):
    d, p, evs = Detokenizer(tok), OutputParser(thinking=True), []
    for t in ids:
        evs += [unmark_tags(e) for e in p.feed(d.push(t))]
    evs += [unmark_tags(e) for e in p.feed(d.flush())] + [unmark_tags(e) for e in p.finish("stop")]
    return evs


def joined(evs, kind):
    return "".join(e.text for e in evs if e.kind == kind)


class TagIds(unittest.TestCase):
    def setUp(self):
        self.tok = Tok()
        p = unittest.mock.patch.dict(os.environ, {"STRATA_QWEN4_TAG_IDS": "1"})
        p.start()
        self.addCleanup(p.stop)

    def test_spelled_end_think_stays_reasoning(self):
        t = self.tok
        ids = t.plain("the tag </think> ends it") + [1] + t.plain("\n\nanswer")
        evs = run(ids, t)
        self.assertEqual(joined(evs, "reasoning"), "the tag </think> ends it")
        self.assertEqual(joined(evs, "content").strip(), "answer")

    def test_spelled_tool_call_in_content_is_text(self):
        t = self.tok
        ids = t.plain("plan") + [1] + t.plain("\n\nwrite <tool_call> in the prompt")
        evs = run(ids, t)
        self.assertEqual(joined(evs, "content").strip(), "write <tool_call> in the prompt")
        self.assertFalse([e for e in evs if e.kind == "tool_call"])

    def test_real_tag_tokens_still_work_and_partial_held_text_comes_back(self):
        t = self.tok
        evs = run(t.plain("a") + [1] + t.plain("\n\nx < y and <tool"), t)
        self.assertEqual(joined(evs, "content").strip(), "x < y and <tool")

    def test_state_round_trip_keeps_the_held_text(self):
        d = Detokenizer(self.tok)
        self.assertEqual(d.push(self.tok.plain("<")[0]), "")
        self.assertTrue(d.pending())
        st = _detok_state(d)
        d.flush()
        _detok_restore(d, st)
        self.assertEqual(d.held, "<")

    def test_off_without_switch_or_control_types(self):
        with unittest.mock.patch.dict(os.environ, {"STRATA_QWEN4_TAG_IDS": "0"}):
            self.assertFalse(Detokenizer(self.tok).tag_ids)
        t = Tok()
        t.token_types = [1] * 260
        self.assertFalse(Detokenizer(t).tag_ids)


if __name__ == "__main__":
    unittest.main()
