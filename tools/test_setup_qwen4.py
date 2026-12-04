"""Speedy 0.6.5: the Qwen4 installer's config and dry run.  python -m unittest tools.test_setup_qwen4"""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import setup_qwen4 as sq  # noqa: E402


class Qwen4Setup(unittest.TestCase):
    def preset(self):
        return json.loads(sq.PRESET.read_text(encoding="utf-8"))

    def test_preset_is_generic(self):
        text = sq.PRESET.read_text(encoding="utf-8")
        for bad in ("/srv/", "/root/", "GPU-", "STRATA_CHAT_LOG_DIR", "STRATA_DRAFT_STATS_LOG"):
            self.assertNotIn(bad, text)
        p = self.preset()
        a = p["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "524288")
        self.assertEqual(a[a.index("--vram-reserve-later-mib") + 1], "919")
        self.assertEqual(a[a.index("--spec") + 1], "2")
        self.assertNotIn("STRATA_ROUTE_PRIOR", p["env"])          # the engine default, as measured
        self.assertEqual(p["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0,
                                         "presence_penalty": 0.0})

    def test_fill(self):
        cfg = sq.fill_preset(self.preset(), Path("/opt/speedy"), Path("/m"), Path("/l"), ["GPU-a", "GPU-b"], True)
        s = json.dumps(cfg)
        self.assertNotIn("<", s)
        self.assertEqual(cfg["env"]["CUDA_VISIBLE_DEVICES"], "GPU-a,GPU-b")
        self.assertIn("/m/qwen4-35b-a3b/mtp-rt-q8", cfg["args"])
        self.assertEqual(cfg["vision"]["mmproj"], "/m/qwen4-35b-a3b/mmproj/mmproj-F16.gguf")

    def test_fill_no_vision(self):
        cfg = sq.fill_preset(self.preset(), Path("/s"), Path("/m"), Path("/l"), ["a", "b"], False)
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])

    def test_two_card_preset_needs_two(self):
        with self.assertRaises(SystemExit):
            sq.fill_preset(self.preset(), Path("/s"), Path("/m"), Path("/l"), ["a"], True)

    def test_pick_preset(self):
        self.assertEqual(sq.pick_preset([("a", 19.6), ("b", 9.7)]), (sq.PRESET, [("a", 19.6), ("b", 9.7)]))
        self.assertEqual(sq.pick_preset([("a", 23.6)])[0], sq.PRESET_1X)
        self.assertEqual(sq.pick_preset([("a", 9.7), ("b", 9.7)])[0], None)
        self.assertEqual(sq.pick_preset([("a", 15.6)])[0], None)

    def test_one_card_preset(self):
        p = json.loads(sq.PRESET_1X.read_text(encoding="utf-8"))
        self.assertNotIn("--layer-split", p["args"])
        self.assertNotIn("--trim-stage-weights", p["args"])
        two = self.preset()
        self.assertEqual(p["sampling"], two["sampling"])
        self.assertIn("--mtp", p["args"])
        cfg = sq.fill_preset(p, Path("/s"), Path("/m"), Path("/l"), ["GPU-a", "GPU-b"], True)
        self.assertEqual(cfg["env"]["CUDA_VISIBLE_DEVICES"], "GPU-a")
        self.assertIn("vision", cfg)

    def test_dry_run(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(sq.main(["--dry-run", "--build", "--gpus", "a", "--models-dir", "/nonexistent-models"]), 0)
        out = buf.getvalue()
        for want in ("iq_pack.py", "--compat-bf16", "--n-layer 40", "mtp_qwen4_rt.py", "STRATA_SHAPE=qwen4_35b",
                     "strata-vision"):
            self.assertIn(want, out)


class SetupMenu(unittest.TestCase):
    def test_default_where_measured_setup_fits(self):
        sys.path.insert(0, str(ROOT))
        import setup
        self.assertIn("qwen4", setup.QWEN4_FAMILY)
        self.assertTrue(setup.qwen4_recommended(False, [{"vram_gb": 20.0}, {"vram_gb": 10.0}]))
        self.assertTrue(setup.qwen4_recommended(False, [{"vram_gb": 24.0}]))           # one 20 GB+ card
        self.assertFalse(setup.qwen4_recommended(True, [{"vram_gb": 24.0}]))           # AMD: not built for HIP
        self.assertFalse(setup.qwen4_recommended(False, [{"vram_gb": 10.0}, {"vram_gb": 10.0}]))
        self.assertFalse(setup.qwen4_recommended(False, [{"vram_gb": 16.0}]))


if __name__ == "__main__":
    unittest.main()
