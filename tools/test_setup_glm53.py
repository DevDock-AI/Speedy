"""tools/setup_glm53.py: the GLM-5.3-Flash pack + config. Mocked: no GPU, no network, no model.
python -m unittest tools.test_setup_glm53"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import setup_glm53 as G  # noqa: E402


@unittest.skipIf(sys.platform != "linux", "Linux only")
class SetupGlm(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name).resolve()
        for i in (1, 2):
            (self.d / f"GLM-{i:05d}-of-00002.gguf").write_text("x")
        self.first = self.d / "GLM-00001-of-00002.gguf"
        for n in ("mmproj.gguf", "speedy", "speedy-vision"):
            (self.d / n).write_text("x")
        self.ran = []

    def main(self, *argv, cards=2):
        with mock.patch.object(G, "ROOT", self.d), mock.patch.object(G.Q, "gpu_table", lambda: {i: ("u", 10.0) for i in range(cards)}), \
                mock.patch.object(G.Q, "get_llama_cpp", lambda dry: self.d / "llama"), mock.patch.object(G.Q, "say", lambda m: None), \
                mock.patch.object(G.Q, "run", self.run_step), mock.patch.object(G.Q, "prebuilt", side_effect=AssertionError("no download here")):
            rc = G.main([*argv, "--engine", str(self.d / "speedy")])
        return rc, json.loads((self.d / "configs" / "mine" / "strata-glm53-flash.json").read_text())

    def run_step(self, cmd, dry, env=None):
        self.ran.append([str(c) for c in cmd])
        Path(cmd[cmd.index("--out") + 1]).mkdir(exist_ok=True)
        self.assertIn("MAYA_GGUF_PY", env)

    def test_two_cards_text_only(self):
        rc, cfg = self.main("--gguf", str(self.first))
        self.assertEqual((rc, cfg["gpu"], cfg["arch"]), (0, [0, 1], "glm5-next"))
        self.assertIn("--layer-split", cfg["args"])
        self.assertNotIn("vision", cfg)
        self.main("--gguf", str(self.first))
        self.assertEqual(len(self.ran), 1, "the pack is made once")

    def test_pictures_and_one_card(self):
        _, cfg = self.main("--gguf", str(self.first), "--mmproj", str(self.d / "mmproj.gguf"), "--reader", str(self.d / "speedy-vision"),
                           "--gpus", "1")
        self.assertEqual(cfg["gpu"], 1)
        self.assertNotIn("--layer-split", cfg["args"])
        self.assertIn("--vision", cfg["args"])
        self.assertEqual(cfg["vision"]["model"], str(self.first))

    def test_linked_files_keep_their_names(self):
        """The Hugging Face cache: the GGUFs are links to files named by hash; the pack goes beside the links."""
        c = self.d / "cache"
        c.mkdir()
        for i in (1, 2):
            (c / f"M-{i:05d}-of-00002.gguf").symlink_to(self.d / f"GLM-{i:05d}-of-00002.gguf")
        _, cfg = self.main("--gguf", str(c / "M-00001-of-00002.gguf"))
        self.assertEqual(cfg["args"][1], str(c / "pack"))

    def test_expert_profile_is_used(self):
        p = self.d / "engines" / "glm53" / "data" / "expert-profile-glm.bin"
        p.parent.mkdir(parents=True)
        p.write_text("x")
        _, cfg = self.main("--gguf", str(self.first))
        self.assertEqual(cfg["args"][cfg["args"].index("--expert-profile") + 1], str(p))

    def test_wrong_files_are_named(self):
        for argv in (["--gguf", str(self.d / "GLM-00002-of-00002.gguf")], ["--gguf", str(self.d / "none.gguf")],
                     ["--gguf", str(self.first), "--gpus", "7"]):
            with self.assertRaises(SystemExit):
                self.main(*argv)
        (self.d / "GLM-00002-of-00002.gguf").unlink()
        with self.assertRaisesRegex(SystemExit, "GLM-00002-of-00002.gguf"):
            self.main("--gguf", str(self.first))

    def test_the_pack_tool_has_every_file_it_imports(self):
        r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import maya_names; "
                            "import ast, pathlib; ast.parse((pathlib.Path(sys.argv[1]) / '_paths.py').read_text())",
                            str(ROOT / "engines" / "glm53" / "tools")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
