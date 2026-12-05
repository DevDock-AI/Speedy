"""Warn-only lines: a --layer-split that asks for more GPUs than are visible, and --mtp with no drafts offered."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as S  # noqa: E402


class SplitGpus(unittest.TestCase):
    def test_two_card_split_on_one_visible_card_warns(self):
        w = S.split_gpus_warning(["--layer-split", "26"], {"CUDA_VISIBLE_DEVICES": "GPU-a"})
        self.assertIn("asks for 2 GPUs", w)
        self.assertIn("shows 1", w)

    def test_matching_or_unknown_is_quiet(self):
        self.assertIsNone(S.split_gpus_warning(["--layer-split", "26"], {"CUDA_VISIBLE_DEVICES": "a,b"}))
        self.assertIsNone(S.split_gpus_warning(["--layer-split", "10,20,30"], {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}))
        self.assertIsNone(S.split_gpus_warning(["--layer-split", "auto"], {"CUDA_VISIBLE_DEVICES": "0"}))
        self.assertIsNone(S.split_gpus_warning(["--layer-split", "26"], {}))
        self.assertIsNone(S.split_gpus_warning(["--max-context", "4096"], {"CUDA_VISIBLE_DEVICES": "0"}))

    def test_three_card_split_on_two(self):
        self.assertIn("asks for 3 GPUs", S.split_gpus_warning(["--layer-split", "20,32"], {"CUDA_VISIBLE_DEVICES": "0,1"}))


class MtpDrafts(unittest.TestCase):
    def test_warns_once_after_three_long_requests_without_drafts(self):
        w = S.MtpDraftWatch(["--mtp", "/x", "--spec", "2"])
        self.assertIsNone(w.observe(100, 0))
        self.assertIsNone(w.observe(10, 0))          # short: not counted
        self.assertIsNone(w.observe(100, None))      # the engine did not say
        self.assertIsNone(w.observe(100, 0))
        self.assertIn("0 drafts in 3 requests", w.observe(100, 0))
        self.assertIsNone(w.observe(100, 0))         # once

    def test_quiet_when_drafts_flow_or_no_mtp(self):
        w = S.MtpDraftWatch(["--mtp", "/x"])
        self.assertIsNone(w.observe(100, 40))
        for _ in range(5):
            self.assertIsNone(w.observe(100, 0))
        w = S.MtpDraftWatch(["--spec", "0"])
        for _ in range(5):
            self.assertIsNone(w.observe(100, 0))


if __name__ == "__main__":
    unittest.main()
