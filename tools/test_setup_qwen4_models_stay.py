"""setup.py never moves model files away from a config in configs/mine (Qwen4, GLM-5.3-Flash), and points a config an earlier
version left behind at them.  Fake files in temporary folders.  python -m unittest tools.test_setup_qwen4_models_stay"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

CARD = {"index": 0, "name": "NVIDIA GeForce RTX 3090", "vram_gb": 24.0, "arch": "86", "driver": "580.97"}
COMMANDS = {"start": [], "update": ["--update"], "family": ["--family", "qwen4", "--yes"]}


def each_command(fn):
    fn.each = True
    return fn


def per_command(cls):
    """A test for each command (start, update, family) from every @each_command one."""
    for key, fn in list(vars(cls).items()):
        if getattr(fn, "each", False):
            delattr(cls, key)
            for name, argv in COMMANDS.items():
                setattr(cls, f"{key}_{name}", lambda self, fn=fn, name=name, argv=argv: fn(self, name, argv))
    return cls


@per_command
class Stay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(os.path.realpath(tmp.name))
        self.root, self.data = self.base / "Speedy", self.base / "Strata-data"
        home = str(self.base / "home")
        env = {k: home for k in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "APPDATA", "LOCALAPPDATA")}
        self.ran = []
        for p in (mock.patch.object(setup, "ROOT", self.root), mock.patch.dict(os.environ, env),
                  mock.patch.object(setup, "pip_install"), mock.patch.object(setup, "update_installed_engine"),
                  mock.patch.object(setup, "upgrade_to_052", return_value=[]),
                  mock.patch.object(setup, "engine_version", return_value=(99, 0, 0)),
                  mock.patch.object(setup, "refresh_shared_draft_vocab"), mock.patch.object(setup, "start", return_value=0),
                  mock.patch.object(setup, "ram_gb", return_value=64.0),
                  mock.patch.object(setup, "cpu_info", return_value=("Test CPU", True, False)),
                  mock.patch.object(setup, "pcie_link", return_value=None), mock.patch.object(setup, "page_file_gb", return_value=None),
                  mock.patch.object(setup, "gpus", return_value=[dict(CARD)]),
                  mock.patch.object(setup, "gpu_info", side_effect=lambda i=None: dict(CARD)),
                  mock.patch.object(setup, "card_speeds", return_value={0: 100}),
                  mock.patch.object(setup.subprocess, "run", self.child)):
            p.start()
            self.addCleanup(p.stop)
        self.file(self.root / "tools" / "setup_qwen4.py")

    def child(self, cmd, **kw):
        self.ran.append([str(c) for c in cmd])
        return mock.Mock(returncode=0, stdout="", stderr="")

    def file(self, p: Path) -> Path:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(p.name)
        return p

    def install(self, models: Path, name="strata-qwen4-35b-a3b-1m-20g10-vision.json") -> Path:
        """The config the installer writes, with every file it names under `models`."""
        d = models / "qwen4-35b-a3b"
        self.file(d / "UD-Q4_K_XL" / "s2.gguf")
        (d / "UD-Q3_K_XL").mkdir()
        (d / "UD-Q3_K_XL" / "s2.gguf").symlink_to(d / "UD-Q4_K_XL" / "s2.gguf")     # shard 2 is shared between quants
        cfg = {"exe": str(self.root / "build-qwen4" / "speedy"), "args": [
            "--native", str(self.file(d / "UD-Q3_K_XL" / "s1.gguf")), "--ple-gguf", str(d / "UD-Q3_K_XL" / "s2.gguf"),
            "--pack", str(self.file(d / "pack" / "native_experts.txt").parent), "--mtp", str(self.file(d / "mtp" / "dense.bin").parent),
            "--expert-profile", str(self.file(d / "expert-profile-40x256.bin"))],
            "tokenizer": str(self.file(d / "pack" / "tokenizer" / "t.json").parent),
            "vision": {"exe": "x", "mmproj": str(self.file(d / "mmproj" / "m.gguf")), "model": str(d / "UD-Q3_K_XL" / "s1.gguf")}}
        out = self.file(self.root / "configs" / "mine" / name)
        out.write_text(json.dumps(cfg))
        return out

    def flash_next(self):
        self.file(self.root / "models" / "flash" / "f.gguf")
        self.file(self.root / "strata-iq3_s.json").write_text(json.dumps(
            {"model_name": "Q", "exe": str(self.file(self.root / "engine" / setup.EXE)),
             "args": ["--native", str(self.root / "models" / "flash" / "f.gguf")]}))

    def paths(self, cfg: Path) -> list:
        c = json.loads(cfg.read_text())
        return [*(x for x in c["args"] if not x.startswith("--")), c["tokenizer"], c["vision"]["mmproj"], c["vision"]["model"]]

    def all_there(self, cfg: Path):
        self.assertEqual([p for p in self.paths(cfg) if not Path(p).exists()], [])

    def go(self, argv):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["setup.py", *argv]), redirect_stdout(out), redirect_stderr(out):
            rc = setup.main()
        self.assertEqual(rc, 0, out.getvalue())
        return out.getvalue()

    def installer_models_dir(self) -> str:
        cmd = next(c for c in self.ran if "setup_qwen4.py" in c[1])
        return cmd[cmd.index("--models-dir") + 1]

    @each_command
    def test_direct_install(self, name, argv):
        cfg = self.install(self.root / "models")
        before = cfg.read_bytes()
        self.go(argv)
        self.all_there(cfg)
        self.assertEqual(cfg.read_bytes(), before)
        if name == "family":                       # and the installer looks for them there: no second download
            self.assertEqual(self.installer_models_dir(), str(self.root / "models"))

    @each_command
    def test_beside_another_model(self, name, argv):
        self.flash_next()
        cfg = self.install(self.root / "models")
        self.go(argv)
        self.all_there(cfg)
        self.assertTrue(Path(json.loads((self.root / "strata-iq3_s.json").read_text())["args"][1]).exists())

    @each_command
    def test_glm_config(self, name, argv):
        if name == "start":
            self.skipTest("a plain start of GLM alone is the first setup's questions")
        cfg = self.install(self.root / "models", "strata-glm53-flash.json")
        self.go(argv)
        self.all_there(cfg)

    @each_command
    def test_setup_sh_route_is_untouched(self, name, argv):
        cfg = self.install(self.data / "models")
        before = cfg.read_bytes()
        self.go(argv)
        self.all_there(cfg)
        self.assertEqual(cfg.read_bytes(), before)
        self.assertEqual(len(list(cfg.parent.iterdir())), 1)
        if name == "family":
            self.assertEqual(self.installer_models_dir(), str(self.data / "models"))

    def test_move_data_does_not_break_the_config(self):
        cfg = self.install(self.data / "models")
        self.go(["--family", "qwen4", "--yes", "--data-dir", str(self.base / "new"), "--move-data"])
        self.all_there(cfg)

    def test_without_such_a_config_files_are_gathered_as_before(self):
        self.flash_next()
        self.go(["--update"])
        self.assertTrue((self.data / "models" / "flash" / "f.gguf").exists())

    def hit(self) -> Path:
        """What 0.7.3 left: the files in Strata-data, the config naming <Speedy>/models."""
        cfg = self.install(self.root / "models")
        link = self.root / "models" / "qwen4-35b-a3b" / "UD-Q3_K_XL" / "s2.gguf"
        link.unlink()
        os.link(link.parents[1] / "UD-Q4_K_XL" / "s2.gguf", link)      # one drive: the installer's link is a hard one
        self.data.mkdir()
        (self.root / "models").rename(self.data / "models")
        return cfg

    @each_command
    def test_a_config_left_behind_is_repaired(self, name, argv):
        cfg = self.hit()
        before = cfg.read_bytes()
        out = self.go(argv)
        self.all_there(cfg)
        self.assertIn("were moved to", out)
        self.assertEqual([b.read_bytes() for b in cfg.parent.glob("*.bak-*")], [before])
        self.assertEqual(setup.qwen4_installed(), [cfg])           # the backup is no second config

    @each_command
    def test_not_repaired_when_a_file_is_missing_there(self, name, argv):
        cfg = self.hit()
        (self.data / "models" / "qwen4-35b-a3b" / "expert-profile-40x256.bin").unlink()
        before = cfg.read_bytes()
        self.go(argv)
        self.assertEqual(cfg.read_bytes(), before)


class StartPort(unittest.TestCase):
    """A plain ./setup.sh opens the port the README names: the server's own default is another one."""

    def port(self, text, asked=None):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "say", lambda *a, **k: None), \
                mock.patch.object(setup.subprocess, "run") as run:
            cfg = Path(d) / "strata-qwen4-x.json"
            cfg.write_text(text)
            setup.start_qwen4(cfg, asked)
            cmd = run.call_args[0][0]
            return cmd[cmd.index("--port") + 1]

    def test_the_port(self):
        self.assertEqual(self.port("{}"), "8080")
        self.assertEqual(self.port('{"port": 9000}'), "9000")
        self.assertEqual(self.port('{"port": 9000}', 8123), "8123")


if __name__ == "__main__":
    unittest.main()
