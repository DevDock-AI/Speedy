"""tools/setup_mistral5.py: licence, files, cards, config. Mocked: no GPU, no network, no model.
python -m unittest tools.test_setup_mistral5"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import setup_mistral5 as M  # noqa: E402
import speedy_tokenizer  # noqa: E402


class SetupMistral(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name).resolve()
        (self.d / "speedy").write_text("x")
        self.got, self.said = [], []

    def main(self, *argv, table=None, free=10**12):
        table = {0: ("a", 9.8), 1: ("b", 19.7)} if table is None else table
        with mock.patch.object(M, "ROOT", self.d), mock.patch.object(M.Q, "gpu_table", lambda: table), \
                mock.patch.object(M.Q, "say", self.said.append), mock.patch.object(M.Q, "ram_gib", lambda: 64.0), \
                mock.patch.object(M.Q, "download", lambda url, dst, *a: self.got.append((url, dst, a[2]))), \
                mock.patch.object(M.Q, "hf_cache_dir", lambda: self.d / "none"), \
                mock.patch.object(M.shutil, "disk_usage", lambda p: mock.Mock(free=free)), \
                mock.patch.object(speedy_tokenizer, "extract", lambda g, o: None), \
                mock.patch.object(M.Q, "prebuilt", side_effect=AssertionError("no download here")):
            M.main([*argv, "--engine", str(self.d / "speedy")])
        return json.loads((self.d / "configs" / "mine" / M.CONFIG).read_text())

    def test_two_cards(self):
        cfg = self.main("--accept-license")
        self.assertEqual((cfg["gpu"], cfg["arch"]), ([1, 0], "nemochonk"))
        a = cfg["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "131072")
        self.assertEqual(a[-8:], ["--gpu-ids", "0", "--peer-device", "1", "--peer-direct", "1", "--batch", "1"])
        self.assertEqual(len(self.got), 4)
        self.assertTrue(all(u.startswith(f"https://huggingface.co/{M.REPO}/resolve/{M.REV}/") for u, _, _ in self.got))

    def test_small_card_text_only(self):
        cfg = self.main("--accept-license", "--gpus", "0", "--no-pictures", "--no-drafter")
        self.assertEqual(cfg["gpu"], 0)
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "32768")
        self.assertFalse({"--mmproj", "--mtp-gguf", "--peer-device"} & set(cfg["args"]))
        self.assertEqual(len(self.got), 2)

    def test_the_licence_is_the_persons(self):
        with mock.patch.object(M.sys, "stdin", mock.Mock(isatty=lambda: False)), self.assertRaises(SystemExit) as e:
            self.main()
        self.assertIn("--accept-license", str(e.exception))
        with mock.patch.object(M.sys, "stdin", mock.Mock(isatty=lambda: True)), mock.patch("builtins.input", lambda q: "no"), \
                self.assertRaises(SystemExit):
            self.main()
        self.assertEqual(self.got, [])
        self.assertIn("1 billion USD", "".join(self.said))

    def test_no_room_no_card(self):
        with self.assertRaises(SystemExit) as e:
            self.main("--accept-license", free=20e9)
        self.assertIn("--models-dir", str(e.exception))
        with self.assertRaises(SystemExit):
            self.main("--accept-license", table={})
        with self.assertRaises(SystemExit):
            self.main("--accept-license", "--gpus", "7")
        self.assertEqual(self.got, [])

    @unittest.skipIf(os.name == "nt", "the stand-in engine is a shell script, and this setup is for Linux")
    def test_an_older_engine_is_refused(self):
        e = self.d / "speedy"
        for text, code, ok in (("flash_next, qwen4_35b", 0, False), ("flash_next, mistral5 (Mistral 5 Nano)", 0, True), ("", 127, True)):
            e.write_text(f"#!/bin/sh\necho '{text}'\nexit {code}\n")
            e.chmod(0o755)
            if ok:
                self.main("--accept-license")
            else:
                with self.assertRaises(SystemExit) as x:
                    self.main("--accept-license")
                self.assertIn("without Mistral 5 Nano", str(x.exception))

    def test_setup_py_installs_the_packages_first(self):
        import setup as S
        a = mock.Mock(gguf_dir=None, context=None, gpu=None, gpus="all", engine=None, reuse_from=["/m"], accept_license=True, dry_run=False)
        steps = []
        with mock.patch.object(S, "pip_install", lambda *x: steps.append("pip")), \
                mock.patch.object(S.subprocess, "run", lambda c: steps.append(c) or mock.Mock(returncode=0)):
            self.assertEqual(S.install_mistral5(a), 0)
        self.assertEqual(steps[0], "pip")
        self.assertEqual(steps[1][2:], ["--reuse-from", "/m", "--accept-license"])

    def test_presets_match_what_setup_writes(self):
        for name, n in (("20g10", 2), ("24g", 1), ("10g", 1)):
            p = json.loads((ROOT / "configs" / "mistral5" / f"mistral5-nano-{name}.json").read_text())
            c = M.config(Path("e"), Path("f"), 1, list(range(n)), [], True, True)
            self.assertEqual([x for x in p["args"] if x.startswith("--")], [x for x in c["args"] if x.startswith("--")], name)
            self.assertEqual(p["arch"], c["arch"])


if __name__ == "__main__":
    unittest.main()
