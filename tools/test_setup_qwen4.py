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
from unittest import mock as _mock  # noqa: E402

# the measured presets are picked only with enough RAM (QA 12-05): pin it, so a small CI runner gets the same answers
_RAM = _mock.patch.object(sq, "ram_gib", lambda: 128.0)


def setUpModule():
    _RAM.start()


def tearDownModule():
    _RAM.stop()


class Qwen4Setup(unittest.TestCase):
    def preset(self):
        return json.loads(sq.PRESET.read_text(encoding="utf-8"))

    def test_preset_is_generic(self):
        text = sq.PRESET.read_text(encoding="utf-8")
        for bad in ("/srv/", "/root/", "GPU-", "SPEEDY_CHAT_LOG_DIR", "SPEEDY_DRAFT_STATS_LOG"):
            self.assertNotIn(bad, text)
        p = self.preset()
        a = p["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "1048576")
        self.assertEqual(p["env"]["SPEEDY_PREFILL_MAX"], "8192")      # 0.7.1: 8192 on 20 GB + 10 GB (CUDA0 keeps its buffers)
        self.assertEqual(a[a.index("--prefill") + 1], "auto:8192")
        self.assertEqual(a[a.index("--vram-reserve-later-mib") + 1], "919")
        self.assertEqual(a[a.index("--spec") + 1], "2")
        self.assertEqual(p["env"].get("SPEEDY_ROUTE_PRIOR"), "0")  # off: closer to llama.cpp (0.6.8)
        self.assertEqual(p["sampling"], {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0,
                                         "presence_penalty": 0.0})

    def test_512k_card_is_the_1m_card_minus_context(self):
        p, k = self.preset(), json.loads(sq.PRESET_512K.read_text(encoding="utf-8"))
        a = k["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "524288")
        a[a.index("--max-context") + 1] = "1048576"
        k["env"]["SPEEDY_PREFILL_MAX"] = "8192"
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
            env = json.loads(f.read_text())["env"]
            if f.name.endswith("-fastcore.json"):           # the new core has a switch of its own, off unless set
                self.assertIn(env.get("SPEEDY_FC_ROUTE_PRIOR", "0"), ("", "0"), f.name)
            else:
                self.assertEqual(env.get("SPEEDY_ROUTE_PRIOR"), "0", f.name)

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
        with redirect_stdout(buf), _mock.patch.dict("os.environ", {"SPEEDY_MTP_DRAFTER": "stock"}):
            self.assertEqual(sq.main(["--dry-run", "--build", "--gpus", "a", "--models-dir", "/nonexistent-models",
                                      "--engine", "/nonexistent-engine/speedy"]), 0)
        out = buf.getvalue()
        for want in ("iq_pack.py", "--compat-bf16", "--n-layer 40", "mtp_qwen4_rt.py", "SPEEDY_SHAPE=qwen4_35b",
                     "speedy-vision"):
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

    def test_orca_card_is_the_1m_card_with_its_own_files(self):
        o = json.loads(sq.PRESET_ORCA.read_text(encoding="utf-8"))
        base = self.preset()
        self.assertEqual(o["env"], base["env"])
        self.assertEqual(o["sampling"], base["sampling"])
        f = "<MODELS_DIR>/qwen4-35b-a3b/orca/" + sq.ORCA_FILE[0]
        a = o["args"]
        self.assertEqual(a[a.index("--native") + 1], f)
        self.assertEqual(a[a.index("--ple-gguf") + 1], f)                 # one file: the PLE table is inside it
        self.assertEqual(a[a.index("--mtp") + 1], "<MODELS_DIR>/qwen4-35b-a3b/mtp-rt-orca-q8")
        self.assertEqual(a[a.index("--max-context") + 1], "1048576")
        self.assertEqual(len(a), len(base["args"]))
        self.assertEqual(o["vision"]["model"], f)
        self.assertNotIn("UD-", json.dumps(o))
        cfg = sq.fill_preset(o, Path("/s"), Path("/m"), Path("/l"), ["a", "b"], True, quant=sq.ORCA)
        self.assertEqual(cfg["args"][cfg["args"].index("--native") + 1],
                         str(Path("/m")) + "/qwen4-35b-a3b/orca/" + sq.ORCA_FILE[0])

    def test_dry_run_orca(self):
        buf = io.StringIO()
        with redirect_stdout(buf), _mock.patch.dict("os.environ", {"SPEEDY_MTP_DRAFTER": "stock"}):
            self.assertEqual(sq.main(["--dry-run", "--build", "--quant", "orca", "--gpus", "a,b",
                                      "--models-dir", "/nonexistent-models"]), 0)
        out = buf.getvalue()
        for want in (sq.ORCA_FILE[0], "pack-orca", "mtp-rt-orca-q8", "mmproj-F16.gguf",
                     "strata-qwen4-35b-a3b-orca-1m-20g10-vision.json"):
            self.assertIn(want, out)
        for bad in ("UD-", "mtp-Qwen4-35B-A3B-Q8_0.gguf", "00002-of-00002"):
            self.assertNotIn(bad, out)
        m = Path("/nonexistent-models").resolve() / "qwen4-35b-a3b"
        self.assertIn(f"--gguf {m / 'orca' / sq.ORCA_FILE[0]} --out {m / 'mtp-rt-orca-q8'}", out)

    def test_dry_run_q6_q8(self):
        for q, want in (("Q6_K", ("Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf", "pack-ud-q6k",
                                  "strata-qwen4-35b-a3b-q6_k-512k-20g10-vision.json", "(21.8 GB)")),
                        ("Q8_0", ("Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", "pack-q80",
                                  "strata-qwen4-35b-a3b-q8_0-512k-20g10-vision.json", "(21.8 GB)"))):
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(sq.main(["--dry-run", "--build", "--quant", q, "--gpus", "a,b",
                                          "--models-dir", "/nonexistent-models"]), 0)
            out = buf.getvalue()
            for w in want:
                self.assertIn(w, out)
            self.assertNotIn("Q4_K_XL", out)
        cfg = sq.fill_preset(json.loads(sq.PRESET_512K.read_text(encoding="utf-8")), Path("/s"), Path("/m"),
                             Path("/l"), ["a", "b"], True, quant="Q8_0")
        a = cfg["args"]
        self.assertEqual(a[a.index("--native") + 1],
                         str(Path("/m")) + "/qwen4-35b-a3b/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf")
        self.assertEqual(a[a.index("--pack") + 1], str(Path("/m")) + "/qwen4-35b-a3b/pack-q80")
        buf = io.StringIO()
        with redirect_stdout(buf):                      # one card: a generated preset, no longer a refusal
            self.assertEqual(sq.main(["--dry-run", "--build", "--quant", "Q6_K", "--gpus", "a", "--vram-gb", "24",
                                      "--models-dir", "/nonexistent-models"]), 0)
        self.assertIn("generated preset", buf.getvalue())

    def test_orca_one_card_is_generated_and_1m_only(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(sq.main(["--dry-run", "--build", "--quant", "orca", "--gpus", "a", "--vram-gb", "24",
                                      "--models-dir", "/nonexistent-models"]), 0)
            with self.assertRaises(SystemExit):
                sq.main(["--dry-run", "--quant", "orca", "--context", "512k", "--gpus", "a,b",
                         "--models-dir", "/nonexistent-models"])

    def test_hf_token(self):
        import os
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {"HF_HOME": d}, clear=False):
                os.environ.pop("HF_TOKEN", None)
                os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
                self.assertIsNone(sq.hf_token())
                Path(d, "token").write_text("abc\n", encoding="utf-8")
                self.assertEqual(sq.hf_token(), "abc")
                os.environ["HF_TOKEN"] = "xyz"
                self.assertEqual(sq.hf_token(), "xyz")

    def test_orca_url_is_pinned(self):
        self.assertEqual(sq.hf_url(sq.ORCA_FILE[0], sq.ORCA_REPO, sq.ORCA_REV),
                         "https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF/resolve/"
                         + sq.ORCA_REV + "/" + sq.ORCA_FILE[0])
        self.assertRegex(sq.ORCA_FILE[2], "^[0-9a-f]{64}$")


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


class AnyHardware(unittest.TestCase):
    """Any NVIDIA card(s), any VRAM: the measured presets where they fit, else a generated one; never a VRAM refusal."""

    def plan(self, sizes, ram=64.0, quant="Q4_K_XL", context="1m"):
        return sq.plan_any([(f"GPU-{i}", v) for i, v in enumerate(sizes)], quant, context, ram)

    def config(self, sizes, ram=64.0, quant="Q4_K_XL", models=Path("/m")):
        p = self.plan(sizes, ram, quant)
        base = json.loads(sq.base_preset(quant, "1m").read_text(encoding="utf-8"))
        cfg = sq.fill_preset(sq.generate_preset(base, p), Path("/s"), models, Path("/l"),
                             [u for u, _ in p["cards"]], True, quant=quant)
        return p, cfg

    def arg(self, cfg, flag):
        a = cfg["args"]
        return a[a.index(flag) + 1] if flag in a else None

    def test_prompt_chunk_8192_on_8gb_class_and_up(self):
        # 0.7.1: the chunk is a ceiling the engine's loan scales down itself, so 8192 on every 8 GB-class card or more
        # (lone 10 GB RTX 3080: prompt +78-94 % vs 2048, decode unchanged, no OOM to 128K)
        for cards in ([20.0, 10.0], [24.0, 24.0], [16.0, 16.0], [12.0, 12.0], [10.0, 10.0], [24.0], [12.0], [10.0], [8.0]):
            self.assertEqual(self.plan(cards)["prefill_max"], 8192, cards)
        for cards in ([20.0, 10.0], [10.0], [8.0]):
            p, cfg = self.config(cards)
            self.assertEqual(self.arg(cfg, "--prefill"), "auto:8192", cards)
            self.assertEqual(cfg["env"]["SPEEDY_PREFILL_MAX"], "8192", cards)

    def test_measured_cases_unchanged(self):
        self.assertEqual(sq.pick_preset([("a", 20.0), ("b", 10.0)])[0], sq.PRESET)
        self.assertEqual(sq.pick_preset([("a", 20.0)])[0], sq.PRESET_1X)
        self.assertEqual(sq.pick_preset([("a", 24.0), ("b", 24.0)])[0], sq.PRESET)
        self.assertEqual(sq.pick_preset([("a", 32.0)])[0], sq.PRESET_1X)
        self.assertEqual(sq.pick_preset([("a", 24.0)])[0], sq.PRESET_1X)
        for small in ([("a", 12.0), ("b", 12.0)], [("a", 12.0)], [("a", 16.0)], [("a", 8.0)], [("a", 8.0), ("b", 8.0)]):
            self.assertIsNone(sq.pick_preset(small)[0], small)

    def test_generated_20_10_matches_the_measured_split(self):
        p, cfg = self.config([20.0, 10.0])
        self.assertEqual(p["split"], [26])
        measured = json.loads(sq.PRESET.read_text(encoding="utf-8"))["args"]
        for flag in ("--layer-split", "--vram-reserve-mib", "--vram-reserve-later-mib", "--kv-resident", "--max-context"):
            self.assertEqual(self.arg(cfg, flag), measured[measured.index(flag) + 1], flag)

    def test_two_12gb_cards_issue_38(self):
        p, cfg = self.config([12.0, 12.0])
        self.assertEqual(p["split"], [20])
        self.assertEqual(self.arg(cfg, "--layer-split"), "20")
        self.assertEqual(cfg["env"]["CUDA_VISIBLE_DEVICES"], "GPU-0,GPU-1")
        self.assertEqual(self.arg(cfg, "--expert-cache"), "auto")
        self.assertIn("--mtp", cfg["args"])
        self.assertTrue(all(r >= sq.MIN_CACHE_GIB for r in p["room_gib"]))
        self.assertIn("generated", cfg)

    def test_one_card_sizes(self):
        for v, ctx_max in ((12.0, 524288), (16.0, 1048576), (24.0, 1048576), (32.0, 1048576)):
            p, cfg = self.config([v])
            self.assertEqual(p["split"], [])
            self.assertNotIn("--layer-split", cfg["args"])
            self.assertNotIn("--trim-stage-weights", cfg["args"])
            self.assertLessEqual(p["context"], ctx_max)
            self.assertEqual(cfg["env"]["CUDA_VISIBLE_DEVICES"], "GPU-0")

    def test_8gb_card_starts_small(self):
        p, cfg = self.config([8.0], ram=32.0)
        self.assertTrue(p["mtp"])                         # measured: an "8 GB" card runs with the drafter (76-92 tok/s)
        self.assertIn("--mtp", cfg["args"])
        self.assertIsNone(self.arg(cfg, "--vram-reserve-mib"))   # the engine lowers its own reserve (#496)
        self.assertEqual(p["kv_resident"], 4096)
        self.assertLessEqual(p["context"], 131072)

    def test_6gb_card_drops_the_draft_layer_keeps_spec(self):
        p, cfg = self.config([6.0], ram=32.0)
        self.assertFalse(p["mtp"])
        self.assertNotIn("--mtp", cfg["args"])
        self.assertGreaterEqual(int(self.arg(cfg, "--spec")), 2)  # a native pack needs it
        self.assertGreaterEqual(min(p["room_gib"]), sq.MIN_CACHE_GIB)
        self.assertTrue(any("MTP" in n for n in p["notes"]))

    def test_a_card_too_small_for_the_dense_weights_says_so(self):
        for v in (4.0, 5.0):
            with self.assertRaises(SystemExit) as e:
                self.plan([v], ram=64.0)
            self.assertIn("GB of VRAM", str(e.exception))

    def test_every_generated_preset_keeps_what_a_native_pack_needs(self):
        for sizes in ([8.0], [10.0], [12.0], [16.0], [24.0], [8.0, 8.0], [12.0, 12.0], [24.0, 12.0, 8.0], [12.0] * 4):
            for q in ("Q4_K_XL", "Q2_K_XL", "Q8_0", "orca"):
                _, cfg = self.config(sizes, ram=128.0, quant=q)
                self.assertGreaterEqual(int(self.arg(cfg, "--spec")), 2, (sizes, q))
                self.assertTrue(self.arg(cfg, "--prefill"), (sizes, q))
                self.assertTrue(self.arg(cfg, "--native"), (sizes, q))
                self.assertTrue(self.arg(cfg, "--mtp"), (sizes, q))

    def test_8gb_little_ram_warns_never_refuses(self):
        p = self.plan([8.0], ram=24.0)
        self.assertEqual(p["ple_io"], "mmap")
        self.assertEqual(p["context"], sq.CONTEXTS[-1])
        self.assertTrue(any("RAM" in n for n in p["notes"]))

    def test_only_refuses_when_nothing_holds_it(self):
        with self.assertRaises(SystemExit):
            self.plan([6.0], ram=8.0)

    def test_two_8gb_cards(self):
        p, cfg = self.config([8.0, 8.0], ram=32.0)
        self.assertEqual(p["split"], [20])
        self.assertEqual(p["ple_io"], "mmap")

    def test_three_and_four_cards(self):
        p, cfg = self.config([8.0, 12.0, 24.0])
        self.assertEqual([v for _, v in p["cards"]], [24.0, 12.0, 8.0])
        self.assertEqual(len(p["split"]), 2)
        self.assertEqual(self.arg(cfg, "--layer-split"), ",".join(map(str, p["split"])))
        self.assertEqual(cfg["env"]["CUDA_VISIBLE_DEVICES"].count(","), 2)
        p = self.plan([12.0] * 4)
        self.assertEqual(p["split"], [10, 20, 30])

    def test_more_than_eight_cards(self):
        p = self.plan([24.0] * 10, ram=256)
        self.assertEqual(len(p["cards"]), sq.MAX_CARDS)
        self.assertEqual(len(p["split"]), sq.MAX_CARDS - 1)

    def test_split_points_rise(self):
        for sizes in ([20, 10], [12, 12], [48, 4], [4, 48], [8, 8, 8, 8, 8, 8, 8, 8]):
            ks = sq.split_points([float(v) for v in sizes])
            self.assertEqual(len(ks), len(sizes) - 1)
            self.assertTrue(all(b > a for a, b in zip(ks, ks[1:])))
            self.assertGreaterEqual(ks[0], 2)
            self.assertLess(ks[-1], sq.N_LAYER)

    def test_q6_q8_orca_generated(self):
        for q in ("Q6_K", "Q8_0", "orca"):
            p, cfg = self.config([12.0, 12.0], ram=96.0, quant=q)
            self.assertEqual(p["split"], [20])
            if q == "orca":
                self.assertIn("pack-orca", self.arg(cfg, "--pack"))
            else:
                self.assertIn(sq.pack_name(q), self.arg(cfg, "--pack"))

    def test_windows_paths(self):
        p, cfg = self.config([12.0, 12.0], models=Path("D:\\models"))
        self.assertTrue(any("D:\\models" in str(v) for v in cfg["args"]))
        self.assertNotIn("<", json.dumps(cfg["env"]))

    def test_dry_run_two_12gb(self):
        from unittest import mock
        buf = io.StringIO()
        with mock.patch.object(sq, "ram_gib", lambda: 64.0), redirect_stdout(buf):
            self.assertEqual(sq.main(["--dry-run", "--build", "--gpus", "a,b", "--vram-gb", "12,12",
                                      "--models-dir", "/nonexistent-models"]), 0)
        out = buf.getvalue()
        self.assertIn("untested hardware, generated preset", out)
        self.assertIn("layer split 20", out)
        self.assertIn("strata-qwen4-35b-a3b-generated-2gpu-vision.json", out)

    def test_generate_flag_uses_all_cards(self):
        from unittest import mock
        buf = io.StringIO()
        with mock.patch.object(sq, "ram_gib", lambda: 64.0), redirect_stdout(buf):
            sq.main(["--dry-run", "--build", "--gpus", "a,b,c", "--vram-gb", "24,12,8", "--models-dir", "/x"])
        self.assertIn("measured preset on 2 of your 3 cards", buf.getvalue())
        buf = io.StringIO()
        with mock.patch.object(sq, "ram_gib", lambda: 64.0), redirect_stdout(buf):
            sq.main(["--dry-run", "--build", "--generate", "--gpus", "a,b,c", "--vram-gb", "24,12,8", "--models-dir", "/x"])
        self.assertIn("generated-3gpu", buf.getvalue())


class ModelsDirReuse(unittest.TestCase):
    def test_existing_gguf_is_linked_not_downloaded(self):
        import hashlib
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            other = Path(d, "lmstudio", "unsloth", "Qwen4-35B-A3B-GGUF")
            other.mkdir(parents=True)
            data = b"gguf-bytes" * 100
            (other / "x.gguf").write_bytes(data)
            dst = Path(d, "qwen4-35b-a3b", "UD-Q4_K_XL", "x.gguf")
            with mock.patch.object(sq, "SEARCH_DIRS", [Path(d)]), \
                    mock.patch.object(sq.urllib.request, "urlopen", side_effect=AssertionError("downloaded")), \
                    redirect_stdout(io.StringIO()):
                sq.download("https://huggingface.co/x", dst, len(data), hashlib.sha256(data).hexdigest(), False)
            self.assertEqual(dst.read_bytes(), data)
            self.assertTrue(dst.with_name("x.gguf.done").exists())

    def test_wrong_sha_is_not_reused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            Path(d, "x.gguf").write_bytes(b"abc")
            with redirect_stdout(io.StringIO()):
                self.assertIsNone(sq.find_existing("x.gguf", 3, "0" * 64, Path(d, "y", "x.gguf"), [Path(d)]))




class PfFusedDefault(unittest.TestCase):
    """0.7.1: fused int8 prompt kernels on for sm_86+ (tested 2x RTX 3080), off for older/unknown/AMD, user value wins."""
    def cfg(self):
        return json.loads(sq.PRESET.read_text(encoding="utf-8"))

    def test_presets_carry_both_keys(self):
        for p in (sq.PRESET, sq.PRESET_512K, sq.PRESET_ORCA):
            env = json.loads(p.read_text(encoding="utf-8"))["env"]
            self.assertEqual((env["SPEEDY_PF_FUSED"], env["SPEEDY_PF_FUSED_KQD"]), ("1", "1"))

    def test_sm86_and_newer_get_both(self):
        for caps in ([8.6, 8.6], [8.9], [12.0, 8.6]):
            env = sq.set_pf_fused({"env": {}}, caps, environ={})["env"]
            self.assertEqual((env["SPEEDY_PF_FUSED"], env["SPEEDY_PF_FUSED_KQD"]), ("1", "1"))

    def test_older_unknown_amd_off(self):
        for caps in ([7.5], [8.6, 7.5], [6.0], []):        # [] = no nvidia-smi (AMD, CPU)
            env = sq.set_pf_fused(self.cfg(), caps, environ={})["env"]
            self.assertNotIn("SPEEDY_PF_FUSED", env)
            self.assertNotIn("SPEEDY_PF_FUSED_KQD", env)

    def test_user_value_kept(self):
        env = sq.set_pf_fused(self.cfg(), [8.6], environ={"SPEEDY_PF_FUSED": "0"})["env"]
        self.assertEqual(env["SPEEDY_PF_FUSED"], "0")
        env = sq.set_pf_fused({"env": {}}, [7.5], environ={"SPEEDY_PF_FUSED": "1"})["env"]
        self.assertEqual(env["SPEEDY_PF_FUSED"], "1")
        self.assertNotIn("SPEEDY_PF_FUSED_KQD", env)

    def test_server_shell_value_beats_config(self):
        sys.path.insert(0, str(ROOT / "serve"))
        import server  # noqa: E402
        cfg = {"env": {"SPEEDY_PF_FUSED": "1", "SPEEDY_PF_FUSED_KQD": "1", "SPEEDY_PREFILL_MAX": "8192"}}
        shell = {k: v for k, v in server.os.environ.items() if not k.startswith("SPEEDY_")}
        with _mock.patch.dict(server.os.environ, {**shell, "SPEEDY_PF_FUSED": "0", "SPEEDY_PF_FUSED_KQD": "0",
                                                  "SPEEDY_PREFILL_MAX": "1"}, clear=True):
            env = server.child_env(cfg)
        self.assertEqual((env["SPEEDY_PF_FUSED"], env["SPEEDY_PF_FUSED_KQD"]), ("0", "0"))
        self.assertEqual(env["SPEEDY_PREFILL_MAX"], "8192")          # other keys: the config still wins
        with _mock.patch.dict(server.os.environ, shell, clear=True):
            env = server.child_env(cfg)
        self.assertEqual((env["SPEEDY_PF_FUSED"], env["SPEEDY_PF_FUSED_KQD"]), ("1", "1"))

if __name__ == "__main__":
    unittest.main()
