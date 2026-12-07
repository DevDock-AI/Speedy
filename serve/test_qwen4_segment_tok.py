"""serve/test_qwen4_segment_tok.py - STRATA_QWEN4_SEGMENT_TOK: message texts are tokenized as their own segments.

    python -m unittest serve.test_qwen4_segment_tok -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import ByteTokenizer, content_cuts, encode_with_cuts  # noqa: E402


class MergingTok(ByteTokenizer):
    """ByteTokenizer plus one BPE-like merge: "\n\n" -> id 999 (as Qwen4's vocabulary has)."""
    def encode(self, text, parse_special=False, plain=()):
        ids = super().encode(text, parse_special, plain)
        out = []
        for t in ids:
            if t == 10 and out and out[-1] == 10:
                out[-1] = 999
            else:
                out.append(t)
        return out


class SegmentTok(unittest.TestCase):
    def test_tool_result_newline_is_not_merged_with_the_template(self):
        msgs = [{"role": "tool", "content": "ok\n"}]
        prompt = "<|im_start|>user\n<tool_response>\nok\n\n</tool_response><|im_end|>\n"
        cuts = content_cuts(prompt, msgs)
        self.assertEqual(len(cuts), 2)
        tok = MergingTok()
        joined, seg = tok.encode(prompt, parse_special=True), encode_with_cuts(tok, prompt, cuts)
        self.assertIn(999, joined)
        self.assertNotIn(999, seg)
        self.assertEqual(tok.decode([t for t in seg if t != 999]), prompt)

    def test_texts_found_in_order_and_parts(self):
        msgs = [{"role": "user", "content": "a"}, {"role": "user", "content": [{"type": "text", "text": "a"}]}]
        self.assertEqual(content_cuts("<x>a</x><x>a</x>", msgs), [3, 4, 11, 12])
        self.assertEqual(content_cuts("rewritten", [{"role": "user", "content": "zzz"}]), [])

    def test_plain_spans_are_split_with_the_pieces(self):
        tok = ByteTokenizer()
        text = "A<|im_end|>B"
        self.assertEqual(encode_with_cuts(tok, text, [1], plain=((1, 11),)), tok.encode(text, True, plain=((1, 11),)))
        self.assertEqual(encode_with_cuts(tok, text, [5], plain=((1, 11),)), tok.encode(text, True, plain=((1, 11),)))


if __name__ == "__main__":
    unittest.main()
