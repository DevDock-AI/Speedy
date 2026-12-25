"""Qwen3.8-Flash-Next on the new core: who gets it, its config, the choice after the test, and what the server runs.
python -m unittest tools.test_flash_next_core"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "serve")]
import core_check  # noqa: E402
import engine_pick  # noqa: E402
import flash_next_core as F  # noqa: E402
import server  # noqa: E402

PAIR = [(20.0, 8.6), (10.0, 8.6)]
OLD = {"exe": "/e/speedy", "args": ["--native", "m.gguf"], "cwd": "/e", "tokenizer": "/t", "model_name": "q", "log": "/l/speedy-q.log", "lib_dirs": ["/c"],
       "port": 8080, "host": "0.0.0.0", "gpu": [0, 1], "layer_split": "auto", "env": {"SPEEDY_EXPDEC": "1"},
       "vision": {"exe": "/e/speedy-vision", "mmproj": "/m/mm.gguf", "model": "m.gguf", "gpu": True, "max_tokens": 1024}}
NO_OPTIONS = types.SimpleNamespace(parallel=None, replicas=None, gpu=None, split_serve=None, lora=[], lora_scaled=[], batch_groups=None)


class FlashNextCore(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.old, self.new = Path(d.name) / "strata-q.json", Path(d.name) / "mine" / "strata-q-fastcore.json"
        self.old.write_text(json.dumps(OLD), encoding="utf-8")

    def config(self, cards=(("A", 20.0), ("B", 10.0)), context=0, old=OLD):
        return F.config(old, Path("/m/x-00001-of-00004.gguf"), Path("/mtp/rt-tuned"), list(cards), context, Path("/l/new.log"))

    def test_who_gets_it(self):
        def no(size="UD-Q4_K_XL", context=0, cards=PAIR, system="linux", ram=125.0):
            return engine_pick.flash_next_no(size, context, cards, system, ram)
        self.assertEqual(no(), "")
        self.assertEqual(no(cards=[(24.0, 8.9), (32.0, 12.0)]), "")
        for change in ({"size": "UD-IQ4_XS"}, {"context": 262144}, {"system": "windows"}, {"ram": 62.0}, {"cards": PAIR[:1]},
                       {"cards": [(10.0, 8.6), (10.0, 8.6)]}, {"cards": [(24.0, 7.5), (20.0, 8.6)]}):
            self.assertTrue(no(**change), change)

    def test_config(self):
        cfg = self.config()
        self.assertEqual(cfg["env"]["CUDA_VISIBLE_DEVICES"], "A,B")
        self.assertNotIn("SPEEDY_FC_KV_ARCHIVE_GB", cfg["env"])           # the program plans it from the free RAM
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "229376")
        self.assertNotIn("gpu", cfg["vision"])                             # the cards have no room for the picture reader
        for key in ("SPEEDY_FC_AUX", "SPEEDY_FC_EC_PRIOR"):
            self.assertTrue(Path(cfg["env"][key]).exists(), key)
        self.assertEqual(Path(cfg["env"]["SPEEDY_FC_EC_PRIOR"]).stat().st_size, 48 * 512 * 4)
        even = self.config([("A", 24.0), ("B", 24.0)], 65536)["args"]
        self.assertEqual((even[even.index("--split") + 1], even[even.index("--max-context") + 1]), ("0.5,0.5", "65536"))
        self.assertNotIn("vision", self.config(old={k: v for k, v in OLD.items() if k != "vision"}))

    def test_choice_and_server(self):
        run = core_check.Run("", 1.0, (True,) * 4, 100.0)
        for new_speed, right, kept in ((120.0, (True,) * 4, True), (50.0, (True,) * 4, True), (120.0, (False,) * 4, False)):
            self.old.write_text(json.dumps(OLD), encoding="utf-8")
            new = run._replace(speed=new_speed, right=right)
            result = (core_check.judge(new, run), new, run)
            said = []
            with mock.patch.object(core_check, "compare", return_value=result):
                self.assertEqual(F.add(self.old, self.new, self.config(), True, said.append), kept)
            cfg = json.loads(self.old.read_text(encoding="utf-8"))
            self.assertEqual("new_core" in cfg, kept)
            self.assertTrue(kept or any("wrong" in x for x in said))
            runs = server.new_core_settings(cfg, NO_OPTIONS)
            self.assertEqual("fastcore" in runs["args"], kept)
            self.assertEqual(runs["host"], "0.0.0.0")                      # the person's own settings stay
            self.assertEqual("layer_split" in runs, not kept)
        lora = types.SimpleNamespace(**{**vars(NO_OPTIONS), "gpu": "0"})
        self.assertNotIn("fastcore", server.new_core_settings(cfg, lora)["args"])
        self.new.unlink()
        self.assertNotIn("fastcore", server.new_core_settings(cfg, NO_OPTIONS)["args"])


if __name__ == "__main__":
    unittest.main()
