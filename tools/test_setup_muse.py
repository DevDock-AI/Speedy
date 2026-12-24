"""tools/setup_muse.py: not ready yet and says so; files, cards, both configs. Mocked: no GPU, no network, no model.
python -m unittest tools.test_setup_muse"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import muse_tokenizer  # noqa: E402
import setup_muse as M  # noqa: E402


class SetupMuse(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name).resolve()
        self.got, self.said = [], []

    def main(self, *argv, table=None, ready=("strata-muse.json", "strata-muse-1m.json"), knows=True):
        table = {0: ("a", 9.8), 1: ("b", 19.7)} if table is None else table
        with mock.patch.object(M, "ROOT", self.d), mock.patch.object(M, "READY", {n: n in ready for n in M.CONFIGS}), mock.patch.object(M.Q, "gpu_table", lambda: table), \
                mock.patch.object(M.Q, "say", self.said.append), mock.patch.object(M, "knows_muse", lambda *a: knows), \
                mock.patch.object(M.Q, "download", lambda url, dst, size, *a: self.got.append((url, dst, size))), \
                mock.patch.object(M.Q, "hf_cache_dir", lambda: self.d / "none"), mock.patch.object(muse_tokenizer, "convert", lambda s, o: None), \
                mock.patch.object(M.shutil, "disk_usage", lambda p: mock.Mock(free=10**12)), mock.patch.object(M.sys, "platform", "linux"):
            M.main([*argv, "--engine", str(self.d / "speedy")])
        return {n: json.loads((self.d / "configs" / "mine" / n).read_text()) for n in M.CONFIGS if (self.d / "configs" / "mine" / n).exists()}

    def test_it_says_that_it_is_not_ready(self):
        with self.assertRaises(SystemExit) as e:
            self.main(ready=())
        self.assertIn("not ready", str(e.exception))
        self.assertEqual(self.got, [])

    def test_both_are_ready(self):
        self.assertEqual(M.READY, {"strata-muse.json": True, "strata-muse-1m.json": True})

    def test_each_config_has_its_own_switch(self):
        self.assertEqual(list(self.main(ready=("strata-muse.json",))), ["strata-muse.json"])
        self.assertNotIn("strata-muse-1m.json", self.said[-1])

    def test_both_configs(self):
        got = self.main()
        a = got["strata-muse.json"]["args"]
        self.assertEqual([a[a.index(f) + 1] for f in ("--max-context", "--batch", "--pool-tokens")], ["200000", "8", "800000"])
        self.assertEqual(a[a.index("--draft-trees") + 1], "1")      # the engine's own default is off: 163 instead of 186 tokens/s for one chat
        a = got["strata-muse-1m.json"]["args"]
        self.assertEqual(a[a.index("--draft-trees") + 1], "1")
        self.assertEqual([a[a.index(f) + 1] for f in ("--max-context", "--batch", "--pool-tokens")], ["1000000", "1", "1000000"])
        self.assertEqual(got["strata-muse-1m.json"]["env"], {"SPEEDY_ENGINE_FILES_WAIT_S": "300"})
        for name, model in (("strata-muse.json", "muse"), ("strata-muse-1m.json", "muse-1m")):
            self.assertEqual((got[name]["arch"], got[name]["model_name"], got[name]["gpu"]), ("muse", model, [1, 0]))
        self.assertEqual(len(self.got), len(M.MODEL) + len(M.DRAFTER))
        self.assertTrue(any("usage policy" in s for s in self.said))

    def test_the_server_starts_the_engine_with_these_options_only(self):
        """It added --layer-split for the two cards, which Muse's engine refuses: no installed Muse could start."""
        from serve import server
        for name, cfg in self.main().items():
            self.assertEqual(cfg["gpu"], [1, 0])
            for card in ("rtx50", "other"):                      # (on some cards the server picks another drafter for the other models)
                with mock.patch.object(server, "_CARD_CLASS", [card]):
                    self.assertEqual(server.engine_args(json.loads(json.dumps(cfg))), cfg["args"], (name, card))
            self.assertEqual(server.ordered_gpus(cfg, scores={0: 9000, 1: 5000}), [1, 0])     # the bigger card first, whatever is faster
            self.assertFalse(server.layer_split_of(cfg))

    def test_rtx_20_is_told_before_the_download(self):
        with mock.patch.object(M.Q, "cuda_arch", lambda: "75"), mock.patch.object(M.Q, "need_driver", lambda: None), \
                mock.patch.object(M.sys, "platform", "linux"), mock.patch.object(M.Q, "download", lambda *a: self.got.append(a)), \
                self.assertRaises(SystemExit) as e:
            M.main([])
        self.assertIn("needs RTX 30 cards or newer", str(e.exception))
        self.assertEqual(self.got, [])

    def test_other_pairs(self):
        for big, small, chats, pool in ((23.6, 7.9, "8", "800000"), (15.6, 15.6, "8", "800000"), (15.6, 7.9, "8", "400000"), (11.8, 11.8, "4", "200000")):
            got = self.main(table={0: ("a", small), 1: ("b", big)})
            self.assertEqual("strata-muse-1m.json" in got, False, (big, small))        # needs 20 + 10 GB
            a = got["strata-muse.json"]["args"]
            self.assertEqual((a[a.index("--batch") + 1], a[a.index("--pool-tokens") + 1]), (chats, pool), (big, small))
        for table in ({0: ("a", 31.5)}, {0: ("a", 11.8), 1: ("b", 7.9)}, {0: ("a", 9.8), 1: ("b", 9.8)}):
            with self.assertRaises(SystemExit):
                self.main(table=table)
        self.assertEqual([M.chat_ram(r) for r in (0, 15.4, 31.2, 62.6, 125)], [20, 3, 7, 15, 20])

    def test_cards_and_an_older_engine(self):
        with self.assertRaises(SystemExit) as e:
            self.main(table={0: ("a", 19.7)})
        self.assertIn("two NVIDIA cards", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            self.main(knows=False)
        self.assertIn("without Muse", str(e.exception))


if __name__ == "__main__":
    unittest.main()
