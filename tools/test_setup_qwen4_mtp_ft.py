"""tools/test_setup_qwen4_mtp_ft.py - the tuned MTP drafter + draft vocabulary from Hugging Face (no net).

    python -m unittest tools.test_setup_qwen4_mtp_ft -v
"""
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_qwen4 as sq  # noqa: E402

_RAM = mock.patch.object(sq, "ram_gib", lambda: 128.0)


def setUpModule():
    _RAM.start()


def tearDownModule():
    _RAM.stop()


def dry(args, env=None):
    buf = io.StringIO()
    with redirect_stdout(buf), mock.patch.dict("os.environ", env or {}, clear=False):
        if not env:
            import os
            os.environ.pop("SPEEDY_MTP_DRAFTER", None)
        assert sq.main(["--dry-run", "--build", "--models-dir", "/nonexistent-models", *args]) == 0
    return buf.getvalue()


class DownloadPlan(unittest.TestCase):
    def test_plan_is_pinned_and_checked(self):
        self.assertRegex(sq.MTP_FT_REV, r"^[0-9a-f]{40}$")
        plan = sq.mtp_ft_plan(Path("/m/qwen4-35b-a3b"))
        names = [d.name for _, d, _, _ in plan]
        self.assertEqual(set(names), {"dense.bin", "dense.txt", "experts.bin", "experts.txt", sq.MTP_FT_VOCAB})
        self.assertEqual(names[-1], "experts.txt")          # the file step 4 looks for comes last
        for url, dst, size, digest in plan:
            self.assertEqual(url, f"https://huggingface.co/{sq.MTP_FT_REPO}/resolve/{sq.MTP_FT_REV}/{dst.name}")
            self.assertEqual(dst.parent, Path("/m/qwen4-35b-a3b") / sq.MTP_FT_DIR)
            self.assertGreater(size, 0)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(sq.MTP_FT_FILES["dense.bin"][0], round(sq.MTP_GIB * 2 ** 30))   # VRAM plan holds

    def test_drafter_v11_1207(self):
        # v1.1 (Qwen 2026-12-07 MTP weights + fine-tune): its own folder, so a v1.0 download is never reused
        self.assertEqual(sq.MTP_FT_DIR, "mtp-rt-q8-1207-ft")
        self.assertEqual(sq.MTP_FT_FILES["dense.bin"][1], "84cd12c386b5fcaadbf39214d71d6e6c7cea0faa271fcb834b755dbd1e02aeb9")
        self.assertEqual(sq.MTP_FT_FILES["experts.bin"][1], "ce12b1ecc17ca63297eaa2c10a1a64da1393767c07b9e0d59899ddf6638ed512")

    def test_every_quant_gets_it_by_default(self):
        for q, gpus in (("Q4_K_XL", "a"), ("Q4_K_XL", "a,b"), ("Q3_K_XL", "a,b"), ("Q2_K_XL", "a,b"),
                        ("Q6_K", "a,b"), ("Q8_0", "a,b"), ("orca", "a,b")):
            out = dry(["--quant", q, "--gpus", gpus])
            for f in sq.MTP_FT_FILES:
                self.assertIn(f"download {f}", out, q)
            self.assertNotIn("mtp_qwen4_rt.py", out, q)        # no stock drafter build
            self.assertNotIn("mtp-Qwen4-35B-A3B-Q8_0.gguf", out, q)

    def test_generated_preset_gets_it(self):
        out = dry(["--gpus", "a,b,c", "--vram-gb", "12,12,8", "--generate"])
        self.assertIn("download dense.bin", out)
        self.assertIn("generated", out)

    def test_opt_out_builds_stock(self):
        out = dry(["--gpus", "a,b"], {"SPEEDY_MTP_DRAFTER": "stock"})
        self.assertNotIn("download dense.bin", out)
        self.assertIn("mtp-Qwen4-35B-A3B-Q8_0.gguf", out)
        self.assertIn("mtp_qwen4_rt.py", out)

    def test_failure_falls_back_to_stock(self):
        with tempfile.TemporaryDirectory() as t:
            m = Path(t)
            bad = m / sq.MTP_FT_DIR / "dense.bin"

            def boom(url, dst, size, digest, dry_):
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"x")
                raise SystemExit(f"{dst}: SHA-256 does not match")
            with mock.patch.object(sq, "download", boom), redirect_stdout(io.StringIO()) as out:
                self.assertFalse(sq.get_mtp_ft(m, False))
            self.assertFalse(bad.exists())                      # a bad file is never kept
            self.assertIn("stock drafter", out.getvalue())
            net = mock.Mock(side_effect=OSError("network unreachable"))
            with mock.patch.object(sq, "download", net), redirect_stdout(io.StringIO()):
                self.assertFalse(sq.get_mtp_ft(m, False))

    def test_retries_reach_the_drafter(self):
        with tempfile.TemporaryDirectory() as t:
            calls = []
            with mock.patch.object(sq, "_fetch", lambda url, dst, size: calls.append(url) or (_ for _ in ()).throw(
                    ConnectionError("drop"))), mock.patch.dict("os.environ", {"SPEEDY_DL_RETRIES": "2",
                                                                         "SPEEDY_DL_PAUSE_SCALE": "0"}), \
                    redirect_stdout(io.StringIO()):
                self.assertFalse(sq.get_mtp_ft(Path(t), False))
            self.assertEqual(len(calls), 3)                     # 1 + 2 retries, then the stock drafter


class Presets(unittest.TestCase):
    def fill(self, preset, quant="Q4_K_XL", gpus=("a", "b")):
        cfg = sq.fill_preset(json.loads(preset.read_text(encoding="utf-8")), Path("/s"), Path("/m"), Path("/l"),
                             list(gpus), True, quant=quant)
        return sq.use_mtp_ft(cfg, Path("/m"))

    def arg(self, cfg, flag):
        a = cfg["args"]
        return a[a.index(flag) + 1] if flag in a else None

    def test_measured_presets(self):
        d = Path("/m") / "qwen4-35b-a3b" / sq.MTP_FT_DIR
        for preset, q in ((sq.PRESET, "Q4_K_XL"), (sq.PRESET_512K, "Q8_0"), (sq.PRESET_1X, "Q4_K_XL"),
                          (sq.PRESET_ORCA, sq.ORCA)):
            cfg = self.fill(preset, q)
            self.assertEqual(self.arg(cfg, "--mtp"), str(d), preset)
            self.assertEqual(self.arg(cfg, "--mtp-draft-vocab"), str(d / sq.MTP_FT_VOCAB), preset)
            self.assertEqual(cfg["args"].count("--mtp-draft-vocab"), 1)
            self.assertFalse(re.findall(r"<[A-Z0-9_]+>", json.dumps(cfg)))

    def test_generated_without_draft_layer_stays_off(self):
        p = sq.plan_any([("a", 6.0)], "Q4_K_XL", "1m", 32.0)
        base = sq.generate_preset(json.loads(sq.base_preset("Q4_K_XL", "1m").read_text(encoding="utf-8")), p)
        cfg = sq.use_mtp_ft(sq.fill_preset(base, Path("/s"), Path("/m"), Path("/l"), ["a"], True), Path("/m"))
        self.assertNotIn("--mtp", cfg["args"])
        self.assertNotIn("--mtp-draft-vocab", cfg["args"])

    def test_checked_in_presets_stay_stock(self):
        for preset in (sq.PRESET, sq.PRESET_512K, sq.PRESET_1X, sq.PRESET_ORCA):
            self.assertNotIn("--mtp-draft-vocab", json.loads(preset.read_text(encoding="utf-8"))["args"])


if __name__ == "__main__":
    unittest.main()
