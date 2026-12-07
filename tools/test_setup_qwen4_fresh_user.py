"""QA 12-05: the Qwen4 installer on hardware and input a new user may have - clear messages, never a traceback or a
silently wrong config.  python -m unittest tools.test_setup_qwen4_fresh_user"""
import argparse
import io
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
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

    def test_reuse_from_is_searched(self):
        import setup_qwen4 as sq2
        with tempfile.TemporaryDirectory() as t:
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
