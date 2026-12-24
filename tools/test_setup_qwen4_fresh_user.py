"""QA 12-05: the Qwen4 installer on hardware and input a new user may have - clear messages, never a traceback or a
silently wrong config.  python -m unittest tools.test_setup_qwen4_fresh_user"""
import argparse
import io
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import setup_qwen4 as sq  # noqa: E402


def quiet(fn, *a, **k):
    with redirect_stdout(io.StringIO()) as out:
        r = fn(*a, **k)
    return r, out.getvalue()


class Cards(unittest.TestCase):
    def test_biggest_card_first_whatever_the_order_typed(self):
        # 12 GB typed first used to get the 20 GB card's role in the measured 2-card preset
        self.assertEqual(sq.parse_cards("A,B", "12,20"), [("B", 20.0), ("A", 12.0)])
        preset, used = sq.pick_preset(sq.parse_cards("A,B", "12,20"))
        self.assertEqual(used[0], ("B", 20.0))

    def test_bad_vram_is_a_message(self):
        for bad in ("abc", "0", "-4", "12,x"):
            with self.assertRaises(SystemExit) as e:
                sq.parse_cards("A,B", bad)
            self.assertIn("--vram-gb", str(e.exception))

    def test_count_mismatch_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            sq.parse_cards("A,B,C", "20,10")   # used to drop card C silently
        self.assertIn("3 cards", str(e.exception))

    def test_vram_without_gpus_is_refused(self):
        with self.assertRaises(SystemExit):
            sq.parse_cards(None, "12")
        self.assertIsNone(sq.parse_cards(None, None))

    def test_one_value_for_all(self):
        self.assertEqual(sq.parse_cards("A,B", "8"), [("A", 8.0), ("B", 8.0)])


class Main(unittest.TestCase):
    def test_no_gpu_stops_before_any_download(self):
        with mock.patch.object(sq, "gpu_list", return_value=[]), mock.patch.object(sq, "download") as dl:
            with self.assertRaises(SystemExit) as e:
                quiet(sq.main, ["--yes", "--models-dir", "/nonexistent-models"])
        self.assertIn("no NVIDIA card", str(e.exception))
        dl.assert_not_called()

    def test_small_disk_stops_before_any_download(self):
        du = mock.Mock(free=5e9)
        with mock.patch.object(sq, "gpu_list", return_value=[("G", 24.0)]), \
                mock.patch.object(sq.shutil, "disk_usage", return_value=du), mock.patch.object(sq, "download") as dl:
            with self.assertRaises(SystemExit) as e:
                quiet(sq.main, ["--yes", "--models-dir", "/nonexistent-models"])
        self.assertIn("not enough disk space", str(e.exception))
        dl.assert_not_called()

    def test_low_ram_gets_a_generated_preset_not_the_measured_one(self):
        with mock.patch.object(sq, "ram_gib", return_value=32.0):
            _, out = quiet(sq.main, ["--dry-run", "--yes", "--gpus", "G", "--vram-gb", "24", "--models-dir", "/m"])
        self.assertIn("generated", out)
        self.assertIn("less than the measured preset needs", out)
        with mock.patch.object(sq, "ram_gib", return_value=128.0):
            _, out = quiet(sq.main, ["--dry-run", "--yes", "--gpus", "G", "--vram-gb", "24", "--models-dir", "/m"])
        self.assertNotIn("generated", out)

    def test_start_command_quotes_a_path_with_spaces(self):
        self.assertEqual(sq.quote_path("/home/a user/x.json"), '"/home/a user/x.json"')
        if not sq.WIN:
            self.assertEqual(sq.quote_path("/home/u/x.json"), "/home/u/x.json")

    def test_network_errors_are_messages(self):
        with mock.patch.object(sq, "main", side_effect=urllib.error.URLError("Name or service not known")):
            with self.assertRaises(SystemExit) as e:
                sq._entry([])
        self.assertIn("network problem", str(e.exception))
        err = urllib.error.HTTPError("https://huggingface.co/x", 404, "nf", {}, None)
        with mock.patch.object(sq, "main", side_effect=err):
            with self.assertRaises(SystemExit) as e:
                sq._entry([])
        self.assertIn("HTTP 404", str(e.exception))

    def test_missing_tool_and_failed_step_are_messages(self):
        with mock.patch.object(sq.subprocess, "run", side_effect=FileNotFoundError()):
            with self.assertRaises(SystemExit) as e:
                quiet(sq.run, ["cmake", "-S", "."], False)
        self.assertIn("CMake", str(e.exception))
        with mock.patch.object(sq.subprocess, "run", side_effect=subprocess.CalledProcessError(2, "cmake")):
            with self.assertRaises(SystemExit) as e:
                quiet(sq.run, ["cmake", "--build", "b"], False)
        self.assertIn("exit 2", str(e.exception))


class SetupHandOver(unittest.TestCase):
    def test_models_dir_and_build_are_handed_on(self):
        import setup
        a = argparse.Namespace(yes=True, models_dir="/big disk/models", build=True, gpus=None, gpu=None)
        cmd = setup.qwen4_cmd(a)
        self.assertEqual(cmd[cmd.index("--models-dir") + 1], "/big disk/models")
        self.assertIn("--build", cmd)
        cmd, _ = quiet(setup.qwen4_cmd, argparse.Namespace(yes=False, models_dir=None, build=False, gpus="0,1", gpu=None))
        self.assertEqual(cmd[cmd.index("--gpus") + 1], "0,1")         # nvidia-smi numbers, turned into UUIDs there
        cmd, _ = quiet(setup.qwen4_cmd, argparse.Namespace(yes=False, models_dir=None, build=False, gpus=None, gpu=1))
        self.assertEqual(cmd[cmd.index("--gpus") + 1], "1")
        cmd, _ = quiet(setup.qwen4_cmd, argparse.Namespace(yes=False, models_dir=None, build=False, gpus="all", gpu=None))
        self.assertNotIn("--gpus", cmd)

    def test_quant_and_reuse_reach_the_installer_issue_38(self):
        import setup
        a = argparse.Namespace(yes=True, models_dir=None, build=False, gpus=None, gpu=None, quant="Q8_0",
                               reuse_from=["/old/models", "/lmstudio"], gguf_dir="/lmstudio")
        cmd = setup.qwen4_cmd(a)
        self.assertEqual(cmd[cmd.index("--quant") + 1], "Q8_0")
        self.assertEqual([cmd[i + 1] for i, x in enumerate(cmd) if x == "--reuse-from"], ["/old/models", "/lmstudio"])
        import subprocess
        root = Path(__file__).resolve().parents[1]
        for q in ("Q8_0", "Q6_K", "orca"):          # setup.sh hands every argument to setup.py: it must parse --quant
            r = subprocess.run([sys.executable, str(root / "setup.py"), "--family", "qwen", "--quant", q],
                               capture_output=True, text=True, timeout=120)
            self.assertNotIn("unrecognized arguments", r.stderr, q)
            self.assertIn("is a Qwen4 option", r.stderr, q)

    def test_gguf_file_reaches_qwen4_issue_51(self):
        import setup
        cmd = setup.qwen4_cmd(argparse.Namespace(yes=True, models_dir=None, build=False, gpus=None, gpu=None, quant=None,
                                                 reuse_from=[], gguf_dir=None, gguf="/m/A-00001-of-00002.gguf", ple_gguf="/m/ng.gguf"))
        self.assertEqual(cmd[cmd.index("--gguf") + 1], "/m/A-00001-of-00002.gguf")
        self.assertEqual(cmd[cmd.index("--ple-gguf") + 1], "/m/ng.gguf")
        self.assertNotIn("--reuse-from", cmd)
        import subprocess
        root = Path(__file__).resolve().parents[1]
        r = subprocess.run([sys.executable, str(root / "setup.py"), "--family", "qwen", "--gguf", "/x.gguf"],
                           capture_output=True, text=True, timeout=120)   # was silently taken as --gguf-dir
        self.assertIn("is a Qwen4 option", r.stderr)
        r = subprocess.run([sys.executable, str(root / "setup.py"), "--ple-gguf", "/x.gguf"],
                           capture_output=True, text=True, timeout=120)
        self.assertIn("goes with --gguf", r.stderr)

    def test_install_qwen4_installs_requirements_issue_51(self):
        """./setup.sh --gguf on a fresh clone: the pack step needs numpy, so .venv gets requirements.txt first."""
        import setup
        from unittest import mock
        ns = argparse.Namespace(yes=True, models_dir=None, build=False, gpus=None, gpu=None, quant=None, reuse_from=[],
                                gguf_dir=None, gguf="/m/A.gguf", ple_gguf=None, dry_run=False)
        order = []
        with mock.patch.object(setup, "pip_install", lambda pk, what, *a: order.append(("pip", tuple(pk)))), \
                mock.patch.object(setup.subprocess, "run", lambda cmd, **k: order.append(("run", cmd)) or mock.Mock(returncode=0)):
            self.assertEqual(setup.install_qwen4(ns), 0)
        self.assertEqual([o[0] for o in order], ["pip", "run"])
        self.assertTrue(any(p.startswith("numpy") for p in order[0][1]), order[0][1])
        order.clear()
        ns.dry_run = True
        with mock.patch.object(setup, "pip_install", lambda pk, what, *a: order.append(("pip",))), \
                mock.patch.object(setup.subprocess, "run", lambda cmd, **k: order.append(("run",)) or mock.Mock(returncode=0)):
            setup.install_qwen4(ns)
        self.assertEqual(order, [("run",)])                     # --dry-run changes nothing

    def test_reuse_from_is_searched(self):
        import setup_qwen4 as sq2
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.object(sq2, "ram_gib", return_value=64.0):         # not the testing PC's, which may be too small for Q8_0
                quiet(sq2.main, ["--dry-run", "--gpus", "a,b", "--quant", "Q8_0", "--models-dir", t + "/m",
                                 "--reuse-from", t + "/old"])
            self.assertIn(Path(t + "/old").resolve(), sq2.SEARCH_DIRS)

    def test_one_folder_option_for_every_family(self):
        import setup
        for fam in ("qwen", "swift", None):            # Qwen3.8-Flash-Next families: --reuse-from is --gguf-dir
            a = argparse.Namespace(family=fam, gguf_dir=None, reuse_from=["/own"])
            setup.own_folder_aliases(a)
            self.assertEqual(a.gguf_dir, "/own", fam)
        a = argparse.Namespace(family="qwen4", gguf_dir="/own", reuse_from=[])
        setup.own_folder_aliases(a)
        self.assertEqual(a.reuse_from, ["/own"])

    def test_cuda_wheels_match_setup_py(self):
        import setup
        self.assertEqual(sq.CUDA_WHEELS, setup.CUDA_WHEELS)
        buf = io.StringIO()
        with redirect_stdout(buf):
            sq.main(["--dry-run", "--gpus", "a,b", "--models-dir", "/nonexistent-models"])
        self.assertIn("nvidia-cublas==", buf.getvalue())          # the ready-made engine gets its cuBLAS

    def test_gguf_dir_reaches_qwen4(self):
        import setup
        cmd = setup.qwen4_cmd(argparse.Namespace(yes=False, models_dir=None, build=False, gpus=None, gpu=None,
                                                 quant=None, reuse_from=[], gguf_dir="/own"))
        self.assertEqual(cmd[cmd.index("--reuse-from") + 1], "/own")

    def test_own_folder_under_other_names(self):
        """A folder of the person's own: the PLE shard under another quant's name, the picture reader under its own
        name; found by SHA-256 (sizes/hashes patched small).  A wrong hash is never taken."""
        import hashlib
        import setup_qwen4 as sq2
        with tempfile.TemporaryDirectory() as t:
            own = Path(t) / "lmstudio" / "unsloth"
            own.mkdir(parents=True)
            ple = own / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            ple.write_bytes(b"ple-bytes")
            mm = own / "Qwen4-35B-A3B-mmproj-F16.gguf"
            mm.write_bytes(b"mm-bytes")
            h = lambda b: hashlib.sha256(b).hexdigest()
            dst = Path(t) / "m" / sq2.shard("Q8_0", 2)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(sq2.find_existing(dst.name, 9, h(b"ple-bytes"), dst, [Path(t) / "lmstudio"]), ple)
                self.assertEqual(sq2.find_existing(sq2.VISION_FILE, 8, h(b"mm-bytes"), Path(t) / "x", [Path(t) / "lmstudio"]), mm)
                self.assertIsNone(sq2.find_existing(dst.name, 9, h(b"other"), dst, [Path(t) / "lmstudio"]))
                self.assertIsNone(sq2.find_existing(sq2.shard("Q8_0", 1), 9, h(b"ple-bytes"), dst, [Path(t) / "lmstudio"]))

    def test_gpu_numbers_become_uuids(self):
        from unittest import mock
        with mock.patch.object(sq, "gpu_table", lambda: {0: ("GPU-a", 12.0), 1: ("GPU-b", 20.0)}):
            self.assertEqual(sq.parse_cards("0,1", None), [("GPU-b", 20.0), ("GPU-a", 12.0)])
            self.assertEqual(sq.parse_cards("0", "8"), [("GPU-a", 8.0)])
            with self.assertRaises(SystemExit):
                sq.parse_cards("3", None)

    def test_gpu_uuid_without_vram_uses_detected_vram(self):
        # a 10 GB card named by UUID without --vram-gb used to be taken for 20 GB (the 1x 20 GB 512K preset)
        from unittest import mock
        with mock.patch.object(sq, "gpu_table", lambda: {0: ("GPU-ten", 10.0), 1: ("GPU-big", 24.0)}):
            cards = sq.parse_cards("GPU-ten", None)
            self.assertEqual(cards, [("GPU-ten", 10.0)])
            self.assertEqual(sq.pick_preset(cards), (None, []))          # not the measured 20 GB preset
            self.assertEqual(sq.plan_any(cards)["cards"], [("GPU-ten", 10.0)])   # a generated 10 GB plan
            self.assertEqual(sq.parse_cards("GPU-ten,GPU-big", None), [("GPU-big", 24.0), ("GPU-ten", 10.0)])
        err = io.StringIO()
        with mock.patch.object(sq, "gpu_table", lambda: {}), redirect_stderr(err):
            self.assertEqual(sq.parse_cards("GPU-x", None), [("GPU-x", 20.0)])   # no detection: the old guess, warned
        self.assertIn("WARNING", err.getvalue())

    def test_second_run_starts_the_qwen4_config(self):
        import setup
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            mine = Path(d, "configs", "mine")
            mine.mkdir(parents=True)
            (mine / "strata-qwen4-35b-a3b-1m-20g10-vision.json").write_text("{}")
            with mock.patch.object(setup, "ROOT", Path(d)):
                self.assertEqual([p.name for p in setup.qwen4_installed()], ["strata-qwen4-35b-a3b-1m-20g10-vision.json"])
                with mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(returncode=0)) as run:
                    self.assertEqual(quiet(setup.start_qwen4, setup.qwen4_installed()[0], 8090)[0], 0)
                c = run.call_args[0][0]
                self.assertEqual(c[c.index("--config") + 1], str(mine / "strata-qwen4-35b-a3b-1m-20g10-vision.json"))
                self.assertEqual(c[c.index("--port") + 1], "8090")

    def test_check_names_qwen4(self):
        import setup
        self.assertIn("measured preset", setup.qwen4_check_line([{"vram_gb": 24}]))
        self.assertIn("generated", setup.qwen4_check_line([{"vram_gb": 8}]))
        self.assertIn("needs an NVIDIA card", setup.qwen4_check_line([]))


class Driver(unittest.TestCase):
    def test_an_old_driver_stops_with_a_clear_message(self):
        from unittest import mock
        with mock.patch.object(sq, "driver_version", lambda: 550), mock.patch.object(sq, "gpu_list", lambda: [("GPU-a", 24.0)]):
            with self.assertRaises(SystemExit) as e:
                quiet(sq.main, ["--dry-run", "--models-dir", "/nonexistent-models"])
        self.assertIn("driver 550 is too old", str(e.exception))

    def test_driver_version_parse(self):
        from unittest import mock
        with mock.patch.object(sq.subprocess, "run", return_value=mock.Mock(stdout="580.97\n")):
            self.assertEqual(sq.driver_version(), 580)
        with mock.patch.object(sq.subprocess, "run", side_effect=OSError):
            self.assertIsNone(sq.driver_version())


class Hashes(unittest.TestCase):
    def test_llama_cpp_zip_is_pinned(self):
        self.assertRegex(sq.QWEN4_LLAMA_CPP_ZIP_SHA256, "^[0-9a-f]{64}$")

    def test_release_digest_reads_the_api(self):
        import json as _j
        from unittest import mock
        body = _j.dumps({"assets": [{"name": "z.zip", "size": 5, "digest": "sha256:" + "a" * 64}]}).encode()
        resp = mock.MagicMock()
        resp.__enter__.return_value.read.return_value = body
        with mock.patch.object(sq.urllib.request, "urlopen", return_value=resp):
            self.assertEqual(sq.release_digest("0.6.9", "z.zip"), (5, "a" * 64))
            self.assertIsNone(sq.release_digest("0.6.9", "other.zip"))
        with mock.patch.object(sq.urllib.request, "urlopen", side_effect=OSError("offline")):
            self.assertIsNone(sq.release_digest("0.6.9", "z.zip"))

    def test_a_wrong_engine_zip_is_deleted_and_stops(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            def fake_download(url, dst, size, digest, dry):
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"bad")
                raise SystemExit("SHA-256 does not match")
            with mock.patch.object(sq, "ROOT", Path(d)), mock.patch.object(sq, "release_digest", lambda v, a: (3, "0" * 64)), \
                    mock.patch.object(sq, "download", fake_download):
                with self.assertRaises(SystemExit) as e:
                    quiet(sq.prebuilt, "86", False)
                self.assertIn("deleted", str(e.exception))
                self.assertEqual(list(Path(d, "build-qwen4").glob("*.zip")), [])


if __name__ == "__main__":
    unittest.main()


class SetupShTwoCards(unittest.TestCase):
    """0.7.1 QA blocker: `./setup.sh --family qwen4` on 20 GB + 10 GB handed the installer only the main card
    (`--gpus 1`), so it wrote the 1-GPU 512K preset.  setup.py's own GPU detection runs here on two fake cards."""

    CARDS = [{"index": 0, "name": "NVIDIA GeForce RTX 3080", "vram_gb": 10.0, "arch": "86", "driver": "580.97"},
             {"index": 1, "name": "NVIDIA GeForce RTX 3080", "vram_gb": 20.0, "arch": "86", "driver": "580.97"}]
    TABLE = {0: ("GPU-small", 10.0), 1: ("GPU-big", 20.0)}

    def setup_cmd(self, *argv):
        import os
        import setup
        got, out = [], io.StringIO()
        # the host's own RAM, CPU, PCIe link and page file are mocked too: a CI runner (16 GB, no nvidia-smi) must not
        # decide whether setup.py gets as far as the installer
        with tempfile.TemporaryDirectory() as t, \
                mock.patch.object(setup, "ram_gb", return_value=64.0), \
                mock.patch.object(setup, "cpu_info", return_value=("Test CPU", True, False)), \
                mock.patch.object(setup, "pcie_link", return_value=None), \
                mock.patch.object(setup, "page_file_gb", return_value=None), \
                mock.patch.dict(os.environ, {"HOME": t, "XDG_CONFIG_HOME": t + "/cfg", "XDG_DATA_HOME": t + "/data"}), \
                mock.patch.object(setup, "gpus", return_value=[dict(c) for c in self.CARDS]), \
                mock.patch.object(setup, "gpu_info", side_effect=lambda i=None: dict(self.CARDS[1 if i is None else int(i)])), \
                mock.patch.object(setup, "card_speeds", return_value={0: 100, 1: 100}), \
                mock.patch.object(setup, "install_qwen4", side_effect=lambda a: got.append(setup.qwen4_cmd(a)) or 0), \
                mock.patch.object(sys, "argv", ["setup.py", "--family", "qwen4", "--yes", "--no-start",
                                                "--models-dir", t + "/models", *argv]):
            try:
                with redirect_stdout(out), redirect_stderr(out):
                    setup.main()
            except SystemExit:
                pass
        self.assertEqual(len(got), 1, "setup.py did not hand over to the Qwen4 installer; its output:\n" + out.getvalue())
        return got[0]

    def test_both_cards_reach_the_installer_and_pick_20g10(self):
        cmd = self.setup_cmd()
        self.assertIn("--gpus", cmd)
        self.assertEqual(sorted(cmd[cmd.index("--gpus") + 1].split(",")), ["0", "1"])
        with mock.patch.object(sq, "gpu_table", return_value=self.TABLE):
            preset, used = sq.pick_preset(sq.parse_cards(cmd[cmd.index("--gpus") + 1], None))
        self.assertEqual(preset, sq.PRESET)
        self.assertIn("20g10", str(preset))
        self.assertEqual([u for u, _ in used], ["GPU-big", "GPU-small"])

    def test_an_explicit_single_card_stays_single(self):
        cmd = self.setup_cmd("--gpu", "1")
        self.assertEqual(cmd[cmd.index("--gpus") + 1], "1")


def sparse_reuse_folder(root: Path) -> Path:
    """Every Q4_K_XL file setup_qwen4 needs, at its real size but sparse (no disk used), under root/old."""
    old = root / "old"
    names = [(sq.shard("Q4_K_XL", 1), sq.QUANTS["Q4_K_XL"][0]), (sq.shard("Q4_K_XL", 2), sq.ple("Q4_K_XL")[0])]
    names += [(k, v[0]) for k, v in sq.FILES.items()]
    for n, size in names:
        f = old / n
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
        if sys.platform == "win32":                    # else NTFS allocates the whole size
            subprocess.run(["fsutil", "sparse", "setflag", str(f)], check=True, capture_output=True)
        with open(f, "r+b") as fh:                    # one byte at the end: truncate() on Windows writes all the zeros
            fh.seek(size - 1)
            fh.write(b"\0")
    return old


class ReuseFromDisk(unittest.TestCase):
    """0.7.1 QA: a --reuse-from folder holding every file still stopped with "not enough disk space ... 43 GB needed"."""

    def test_files_to_link_need_no_new_space(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(sq, "SEARCH_DIRS", []) as dirs:
            dirs.append(sparse_reuse_folder(Path(t)))
            need = sq.need_disk_gb("Q4_K_XL", False, True, Path(t) / "models" / "qwen4-35b-a3b")
        self.assertLess(need, 2.0)                     # only the pack is left to make

    def test_without_reuse_everything_counts(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(sq, "SEARCH_DIRS", []):
            need = sq.need_disk_gb("Q4_K_XL", False, True, Path(t) / "models")
        self.assertGreater(need, 35.0)

    def test_a_copy_across_file_systems_counts(self):
        src, probe = mock.Mock(), mock.Mock()
        src.stat.return_value.st_dev, probe.stat.return_value.st_dev = 1, 2
        with mock.patch.object(sq, "WIN", True):
            self.assertTrue(sq.reuse_needs_space(src, probe))     # Windows: no symlink right, adopt() copies
        with mock.patch.object(sq, "WIN", False):
            self.assertFalse(sq.reuse_needs_space(src, probe))    # a symbolic link
        probe.stat.return_value.st_dev = 1
        with mock.patch.object(sq, "WIN", True):
            self.assertFalse(sq.reuse_needs_space(src, probe))    # a hard link
        self.assertTrue(sq.reuse_needs_space(None, probe))


class DryRunReuse(unittest.TestCase):
    """0.7.1 QA: --dry-run skipped the reuse lookup and said "download (24.7 GB)" for files --reuse-from would link."""

    def test_dry_run_reports_reuse(self):
        with tempfile.TemporaryDirectory() as t:
            old = sparse_reuse_folder(Path(t))
            _, out = quiet(sq.main, ["--dry-run", "--yes", "--gpus", "A,B", "--vram-gb", "20,10",
                                     "--models-dir", t + "/models", "--reuse-from", str(old)])
        self.assertIn("would reuse", out)
        self.assertNotIn("download " + sq.shard("Q4_K_XL", 1), out)
        self.assertNotIn("download mmproj-F16.gguf", out)


class DryRunWords(unittest.TestCase):
    def test_dry_run_says_would_write(self):
        with tempfile.TemporaryDirectory() as t:
            _, out = quiet(sq.main, ["--dry-run", "--yes", "--gpus", "A,B", "--vram-gb", "20,10", "--models-dir", t])
        self.assertIn("would write", out)
        self.assertNotIn("  wrote ", out)


class SetupShPassThrough(unittest.TestCase):
    """0.7.1 QA: ./setup.sh had no --dry-run and dropped --engine before the Qwen4 installer."""

    def test_engine_and_dry_run_reach_the_installer(self):
        import setup
        cmd = setup.qwen4_cmd(argparse.Namespace(yes=False, models_dir=None, build=False, gpus=None, gpu=None,
                                                 engine="/my/speedy-qwen4", dry_run=True))
        self.assertEqual(cmd[cmd.index("--engine") + 1], "/my/speedy-qwen4")
        self.assertIn("--dry-run", cmd)
        r = subprocess.run([sys.executable, str(ROOT / "setup.py"), "--family", "qwen4", "--dry-run", "--engine", "/x", "--help"],
                           capture_output=True, text=True, timeout=120)
        self.assertNotIn("unrecognized arguments", r.stderr)
        r = subprocess.run([sys.executable, str(ROOT / "setup.py"), "--family", "qwen", "--dry-run"],
                           capture_output=True, text=True, timeout=120)
        self.assertIn("is a Qwen4 option", r.stderr)


class Banner(unittest.TestCase):
    def test_qwen4_banner_names_qwen4(self):
        import setup
        self.assertEqual(setup.family_title("qwen4"), "Qwen4-35B-A3B")
        self.assertEqual(setup.family_title(None), "Qwen3.8-Flash-Next")
        self.assertEqual(setup.family_title("qwen"), "Qwen3.8-Flash-Next")
