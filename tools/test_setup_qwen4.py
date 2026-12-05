"""Speedy 0.6.5: the Qwen4 installer's config and dry run.  python -m unittest tools.test_setup_qwen4"""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = str(Path("/m"))   # "/m" on Linux, "\\m" on Windows: the setup writes the platform's own path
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
        self.assertEqual(a[a.index("--max-context") + 1], "1048576")
        self.assertEqual(p["env"]["STRATA_PREFILL_MAX"], "4096")      # keeps the prompt buffers off the expert slots at 1M
        self.assertEqual(a[a.index("--vram-reserve-later-mib") + 1], "919")
        self.assertEqual(a[a.index("--spec") + 1], "2")
        self.assertEqual(p["env"].get("STRATA_ROUTE_PRIOR"), "0")  # off: closer to llama.cpp (0.6.8)
        self.assertEqual(p["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0,
                                         "presence_penalty": 0.0})

    def test_512k_card_is_the_1m_card_minus_context(self):
        p, k = self.preset(), json.loads(sq.PRESET_512K.read_text(encoding="utf-8"))
        a = k["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "524288")
        a[a.index("--max-context") + 1] = "1048576"
        k["env"]["STRATA_PREFILL_MAX"] = "4096"
        k["log"] = k["log"].replace("512k", "1m")
        self.assertEqual(k, p)

    def test_quants(self):
        self.assertEqual(sq.shard("Q3_K_XL", 2), "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")
        self.assertEqual(sq.pack_name("Q2_K_XL"), "pack-ud-q2kxl")
        cfg = sq.fill_preset(self.preset(), Path("/s"), Path("/m"), Path("/l"), ["a", "b"], True, quant="Q3_K_XL")
        a = cfg["args"]
        self.assertEqual(a[a.index("--native") + 1], M + "/qwen4-35b-a3b/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf")
        self.assertEqual(a[a.index("--ple-gguf") + 1], M + "/qwen4-35b-a3b/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")
        self.assertEqual(a[a.index("--pack") + 1], M + "/qwen4-35b-a3b/pack-ud-q3kxl")
        self.assertEqual(cfg["tokenizer"], M + "/qwen4-35b-a3b/pack-ud-q3kxl/tokenizer")
        self.assertEqual(cfg["vision"]["model"], a[a.index("--native") + 1])
        self.assertIn(M + "/qwen4-35b-a3b/mtp-rt-q8", a)                       # drafter and profile do not depend on the quant
        self.assertNotIn("Q4_K_XL", json.dumps(cfg))

    def test_ple_link(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sq, "PLE_SHARD", (4096, None)):
            m = Path(d)
            src = m / sq.shard("Q4_K_XL", 2)
            src.parent.mkdir(parents=True)
            with open(src, "wb") as f:
                f.write(b"\0" * 4096)
            src.with_name(src.name + ".done").write_text("ok\n")
            with redirect_stdout(io.StringIO()):
                sq.get_ple(m, "Q2_K_XL", False)
            dst = m / sq.shard("Q2_K_XL", 2)
            self.assertEqual(dst.stat().st_size, sq.PLE_SHARD[0])
            self.assertTrue(dst.with_name(dst.name + ".done").exists())

    def test_fill(self):
        cfg = sq.fill_preset(self.preset(), Path("/opt/speedy"), Path("/m"), Path("/l"), ["GPU-a", "GPU-b"], True)
        s = json.dumps(cfg)
        self.assertNotIn("<", s)
        self.assertEqual(cfg["env"]["CUDA_VISIBLE_DEVICES"], "GPU-a,GPU-b")
        self.assertIn(M + "/qwen4-35b-a3b/mtp-rt-q8", cfg["args"])
        self.assertEqual(cfg["vision"]["mmproj"], M + "/qwen4-35b-a3b/mmproj/mmproj-F16.gguf")

    def test_fill_no_vision(self):
        cfg = sq.fill_preset(self.preset(), Path("/s"), Path("/m"), Path("/l"), ["a", "b"], False)
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--vision", cfg["args"])

    def test_two_card_preset_needs_two(self):
        with self.assertRaises(SystemExit):
            sq.fill_preset(self.preset(), Path("/s"), Path("/m"), Path("/l"), ["a"], True)

    def test_qwen4_cards_turn_route_prior_off(self):
        for f in sorted(sq.CARDS.glob("*/strata-qwen4-*.json")):
            self.assertEqual(json.loads(f.read_text())["env"].get("STRATA_ROUTE_PRIOR"), "0", f.name)

    def test_pick_preset(self):
        self.assertEqual(sq.pick_preset([("a", 19.6), ("b", 9.7)]), (sq.PRESET, [("a", 19.6), ("b", 9.7)]))
        self.assertEqual(sq.pick_preset([("a", 19.6), ("b", 9.7)], "512k")[0], sq.PRESET_512K)
        self.assertEqual(sq.pick_preset([("a", 19.6), ("b", 9.7)], "1m")[0], sq.PRESET)
        self.assertEqual(sq.pick_preset([("a", 23.6)], "1m")[0], sq.PRESET_1X)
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

    def test_dry_run_q2(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(sq.main(["--dry-run", "--build", "--quant", "Q2_K_XL", "--gpus", "a,b",
                                      "--models-dir", "/nonexistent-models"]), 0)
        out = buf.getvalue()
        for want in ("Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf",
                     "pack-ud-q2kxl", "strata-qwen4-35b-a3b-q2_k_xl-1m-20g10-vision.json"):
            self.assertIn(want, out)
        self.assertNotIn("UD-Q4_K_XL", out)


class WindowsPaths(unittest.TestCase):
    def test_fill_keeps_backslash_paths(self):
        preset = json.loads(sq.PRESET_512K.read_text(encoding="utf-8"))
        cfg = sq.fill_preset(preset, Path("C:\\Speedy"), Path("D:\\models"), Path("C:\\Speedy\\logs"),
                             ["a", "b"], True)
        text = json.dumps(cfg)
        self.assertNotIn("<MODELS_DIR>", text)
        self.assertTrue(any("D:\\models" in str(v) for v in cfg.get("args", [])))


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
