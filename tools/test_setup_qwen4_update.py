"""An update replaces the Qwen4 engine: tools/setup_qwen4.py's version stamps, setup.py --update and speedy-update with a
Qwen4 install.  Downloads and builds are fakes in temporary folders.  python -m unittest tools.test_setup_qwen4_update"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT), str(ROOT / "serve")]
import setup  # noqa: E402
import setup_qwen4 as sq  # noqa: E402
import update as upd  # noqa: E402
from serve.version import SPEEDY_VERSION  # noqa: E402

ENV = {"SPEEDY_QWEN4_NO_VENV": "1"}


class Install(unittest.TestCase):
    """A Speedy folder in a temporary directory with an engine, a picture reader and a Qwen4 config."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(os.path.realpath(tmp.name)) / "Speedy"
        self.engine = self.root / "build-qwen4" / ("speedy" + sq.EXE)
        self.reader = self.root / "build-vision-qwen4" / "bin" / ("speedy-vision" + sq.EXE)
        self.downloads, self.steps, self.net, self.build_ok = [], [], True, True
        home = str(self.root.parent / "home")
        for p in (mock.patch.object(sq, "ROOT", self.root), mock.patch.object(setup, "ROOT", self.root),
                  mock.patch.object(sq, "release_digest", return_value=None),
                  mock.patch.object(sq.urllib.request, "urlopen", side_effect=self.head),
                  mock.patch.object(sq, "download", self.download), mock.patch.object(sq, "run", self.run_step),
                  mock.patch.object(sq, "cuda_arch", return_value="86"),
                  mock.patch.object(sq, "compute_caps", return_value=[8.6], create=True),
                  mock.patch.object(sq, "card_caps", lambda cards: [(v, 0.0) for _, v in cards]),   # "A", "B": no cards of this PC
                  mock.patch.object(sq, "gpu_list", return_value=[]),
                  mock.patch.object(sq, "driver_version", return_value=None),
                  mock.patch.object(setup, "pip_install"),
                  mock.patch.object(setup, "update_installed_engine"),
                  mock.patch.object(setup.subprocess, "run", self.child),
                  mock.patch.dict(os.environ, {**ENV, "HOME": home, "XDG_CONFIG_HOME": home, "XDG_DATA_HOME": home,
                                               "XDG_STATE_HOME": home, "APPDATA": home, "LOCALAPPDATA": home})):
            p.start()
            self.addCleanup(p.stop)
        self.put(self.engine, "old engine")
        self.put(self.reader, "old reader")
        self.cfg = self.config()

    def put(self, p: Path, text: str) -> Path:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def config(self, name="strata-qwen4-35b-a3b-1m-20g10-vision.json", exe=None) -> Path:
        model = self.put(self.root / "models" / "qwen4-35b-a3b" / "m.gguf", "model")
        return self.put(self.root / "configs" / "mine" / name, json.dumps(
            {"exe": str(exe or self.engine), "args": ["--native", str(model), "--my-own", "1"],
             "vision": {"exe": str(self.reader)}}))

    # -- the fakes
    def head(self, req, timeout=None):
        if not self.net:
            raise OSError("offline")
        return mock.MagicMock()

    def download(self, url, dst, size, digest, dry):
        self.downloads.append(url.rsplit("/", 1)[1])
        if not self.net:
            raise OSError("offline")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dst, "w") as z:
            z.writestr("speedy-qwen4" + sq.EXE, "new engine, downloaded")
            z.writestr("speedy-vision-qwen4" + sq.EXE, "new reader, downloaded")

    def run_step(self, cmd, dry, env=None):
        cmd = [str(c) for c in cmd]
        self.steps.append(cmd)
        if cmd[:2] == ["cmake", "--build"]:
            exe = self.engine if cmd[cmd.index("--target") + 1] == "speedy" else self.reader
            self.put(exe, "half" if not self.build_ok else "new, compiled")
            if not self.build_ok:
                exe.unlink()                           # a linker that fails removes its output
                raise SystemExit("this step failed")

    def child(self, cmd, **kw):
        """setup.py's subprocess: the installer, run here so the fakes apply."""
        self.assertEqual([Path(cmd[1]).name, *cmd[2:]], ["setup_qwen4.py", "--update-engine"])
        return mock.Mock(returncode=sq.main(cmd[2:]))

    # -- what is run
    def quiet(self, fn, *a):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = fn(*a)
        return rc, out.getvalue()

    def update(self):
        """setup.py --update, the whole way through main()."""
        (self.root / "tools").mkdir(exist_ok=True)
        (self.root / "tools" / "setup_qwen4.py").touch()
        with mock.patch.object(sys, "argv", ["setup.py", "--update"]), \
                mock.patch("builtins.input", side_effect=AssertionError("an update asks nothing")):
            return self.quiet(setup.main)

    def install(self, *argv):
        """./setup.sh --family qwen4 again, its model and pack steps left out."""
        cards = self.root / "configs" / "cards" / "rtx3080-20gb"
        if not cards.exists():
            shutil.copytree(ROOT / "configs" / "cards" / "rtx3080-20gb", cards)
        with mock.patch.object(sq, "get_ple"), mock.patch.object(sq, "get_mtp_ft", return_value=True), \
                mock.patch.object(sq, "get_llama_cpp", return_value=self.root / "llama"), \
                mock.patch.object(sq, "need_disk_gb", return_value=0), \
                mock.patch.object(sq, "FILES", {}), mock.patch.object(sq, "ram_gib", return_value=0.0), \
                mock.patch.object(sq, "cuda_lib_dirs", return_value=[]), \
                mock.patch.object(sq, "PRESET", self.root / sq.PRESET.relative_to(ROOT)):
            real = sq.download
            with mock.patch.object(sq, "download", lambda url, *a: None if url.endswith(".gguf") else real(url, *a)):
                return self.quiet(sq.main, ["--yes", "--core", "old", "--gpus", "A,B", "--vram-gb", "20,10", "--models-dir",
                                            str(self.root / "models"), *argv])

    def texts(self):
        return self.engine.read_text(), self.reader.read_text()

    def builds(self):
        return [s[s.index("--target") + 1] for s in self.steps if s[:2] == ["cmake", "--build"]]


NEW = ("new engine, downloaded", "new reader, downloaded")
OLD = ("old engine", "old reader")


class SetupAgain(Install):
    def test_engine_without_a_stamp_is_replaced_then_kept(self):
        self.assertEqual(self.install()[0], 0)
        self.assertEqual(self.texts(), NEW)
        self.assertEqual(len(self.downloads), 1)       # one zip for both
        self.assertEqual(self.builds(), [])
        self.assertEqual(self.install()[0], 0)         # the same version: nothing to do
        self.assertEqual(len(self.downloads), 1)

    def test_another_versions_stamp_is_replaced(self):
        self.install()
        s = sq.stamp_path(self.engine)
        s.write_text(json.dumps({**json.loads(s.read_text()), "version": "0.0.1"}))
        _, out = self.install()
        self.assertIn("from v0.0.1", out)
        self.assertEqual(len(self.downloads), 2)

    def test_a_stamp_of_another_file_does_not_count(self):
        self.install()
        self.engine.write_text("put there by an older Speedy")
        self.install()
        self.assertEqual(self.texts(), NEW)

    def test_failed_download_keeps_the_old_engine(self):
        self.net = False
        rc, out = self.install()
        self.assertEqual(self.texts(), OLD)
        self.assertEqual(self.builds(), [])            # a ready-made engine's owner may have no compiler
        self.assertIn("could NOT be updated", out)
        self.assertIn(sq.UPDATE_CMD, out)

    def test_compiled_engine_is_compiled_again(self):
        for d in ("build-qwen4", "build-vision-qwen4"):
            (self.root / d / "CMakeCache.txt").write_text("")
        self.install()
        self.assertEqual(self.texts(), ("new, compiled",) * 2)
        self.assertEqual((self.downloads, self.builds()), ([], ["speedy", "speedy-vision"]))
        self.assertEqual([p.name for p in self.engine.parent.glob("*.keep")], [])
        self.install()
        self.assertEqual(len(self.builds()), 2)

    def test_failed_build_keeps_the_old_engine(self):
        for d in ("build-qwen4", "build-vision-qwen4"):
            (self.root / d / "CMakeCache.txt").write_text("")
        self.build_ok = False
        _, out = self.install()
        self.assertEqual(self.texts(), OLD)
        self.assertIn("could NOT be updated", out)

    def test_own_engine_is_not_touched(self):
        own = self.put(self.root.parent / "mine" / "speedy", "my engine")
        self.assertEqual(self.install("--engine", str(own))[0], 0)
        self.assertEqual(own.read_text(), "my engine")
        self.assertEqual(self.texts(), ("old engine", NEW[1]))     # the reader is ours
        self.assertEqual(json.loads(self.cfg.read_text())["exe"], str(own))

    def test_a_running_engine_on_windows_is_kept(self):
        with mock.patch.object(sq, "locked", return_value=True):
            _, out = self.install()
        self.assertEqual((self.texts(), self.downloads), (OLD, []))
        self.assertIn("stop the model", out)

    def test_a_damaged_zip_is_deleted_and_the_old_engine_kept(self):
        def bad(url, dst, *a):
            dst.write_bytes(b"not a zip")
        with mock.patch.object(sq, "download", bad):
            self.assertEqual(self.quiet(sq.refresh, "engine", False)[0], False)
        self.assertEqual(self.texts(), OLD)
        self.assertEqual(list(self.engine.parent.glob("*.zip")), [])


    def test_an_engine_under_the_earlier_name_is_updated(self):
        old = {}
        for part, new in (("engine", self.engine), ("vision", self.reader)):
            old[part] = sq.old_part_exe(part)
            if old[part] == new:
                self.skipTest("this tree still has the earlier name")
            new.rename(old[part])
        cfg = json.loads(self.cfg.read_text())
        cfg["exe"], cfg["vision"]["exe"] = str(old["engine"]), str(old["vision"])
        self.cfg.write_text(json.dumps(cfg))
        self.assertEqual(sq.used_parts(), ({"engine", "vision"}, []))
        self.assertTrue(sq.needs_update())
        self.net = False                                   # a failure: what was there still works
        with redirect_stdout(io.StringIO()):
            self.assertEqual(sq.update_engine(), 1)
        self.assertEqual(old["engine"].read_text(), "old engine")
        self.net = True
        with redirect_stdout(io.StringIO()):
            self.assertEqual(sq.update_engine(), 0)
        self.assertFalse(sq.needs_update())
        for part, new in (("engine", self.engine), ("vision", self.reader)):
            self.assertNotIn("old", new.read_text())
            self.assertEqual(sq.speedy_oldnames.exe(str(old[part])), str(new))   # what the server starts for that config
            self.assertIn("old", old[part].read_text())                          # the way back


class SetupUpdate(Install):
    def test_qwen4_only(self):
        before = self.cfg.read_bytes()
        rc, out = self.update()
        self.assertEqual((rc, self.texts()), (0, NEW), out)
        self.assertEqual(self.cfg.read_bytes(), before)
        self.assertTrue((self.root / "models" / "qwen4-35b-a3b" / "m.gguf").exists())   # not moved from under the config
        self.assertIn("Speedy is updated", out)
        self.assertEqual(self.update()[0], 0)
        self.assertEqual(len(self.downloads), 1)

    def test_beside_another_model(self):
        self.put(self.root / "engine" / setup.EXE, "x")
        self.put(self.root / "strata-iq3_s.json", json.dumps({"model_name": "Q", "exe": str(self.root / "engine" / setup.EXE),
                                                             "args": ["--native", "x"]}))
        with mock.patch.object(setup, "engine_version", return_value=(99, 0, 0)):
            rc, out = self.update()
            self.assertEqual((rc, self.texts()), (0, NEW), out)
            setup.update_installed_engine.assert_called_once()
            self.net = False
            self.engine.write_text("old engine")
            rc, out = self.update()
        self.assertEqual(rc, 1)
        self.assertIn("Qwen4 engine was NOT updated", out)
        self.assertNotIn("Speedy is updated", out)

    def test_failed_download_is_reported(self):
        self.net = False
        rc, out = self.update()
        self.assertEqual((rc, self.texts()), (1, OLD))
        self.assertIn("NOT", out)
        self.assertNotIn("Speedy is updated", out)
        self.assertLessEqual(len(self.downloads), 1)            # the reader is in the same zip: not tried again

    def test_failed_cuda_packages_keep_the_old_engine(self):
        with mock.patch.object(sq, "pip_cuda_libs", side_effect=SystemExit("no network")):
            rc, _ = self.update()
        self.assertEqual((rc, self.texts()), (1, OLD))

    def test_own_engine_is_not_touched(self):
        own = self.put(self.root.parent / "mine" / "speedy", "my engine")
        self.config(exe=own)
        rc, out = self.update()
        self.assertEqual((rc, own.read_text(), self.engine.read_text()), (0, "my engine", "old engine"))
        self.assertIn("your own engine, not touched", out)

    def test_unknown_card_keeps_the_old_engine(self):
        with mock.patch.object(sq, "compute_caps", return_value=[]):
            self.assertEqual(self.update()[0], 1)
        self.assertEqual((self.texts(), self.downloads), (OLD, []))

    def test_glm_uses_the_same_engine(self):
        self.cfg.unlink()
        self.config("strata-glm53-flash.json")
        self.assertEqual(self.update()[0], 0)
        self.assertEqual(self.texts(), NEW)


@unittest.skipIf(sq.WIN, "a shell script stands in for cmake")
class SpeedyUpdate(unittest.TestCase):
    """speedy-update on a small git checkout, its children real processes: setup.py / setup_qwen4.py are stand-ins
    that write the new engine or fail."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.r = Path(os.path.realpath(tmp.name)) / "repo"
        self.engine = self.r / "build-qwen4" / "speedy"
        for d in ("tools", "serve", "build-qwen4", "configs/mine"):
            (self.r / d).mkdir(parents=True)
        self.git("init", "-q", "-b", "main")
        (self.r / ".gitignore").write_text("build*/\nconfigs/mine/\n.speedy-update/\n__pycache__/\nfail\nran\n")
        shutil.copy(ROOT / "tools" / "setup_qwen4.py", self.r / "tools")
        shutil.copy(ROOT / "tools" / "engine_pick.py", self.r / "tools")
        shutil.copy(ROOT / "tools" / "core_check.py", self.r / "tools")
        (self.r / "serve" / "version.py").write_text('SPEEDY_VERSION = "0.0.1"\n')
        self.commit("one")
        self.first = upd.git("rev-parse", "HEAD", root=self.r)
        child = ("import pathlib, sys\nr = pathlib.Path({root!r})\nopen(r / 'ran', 'a').write({name!r} + ' ')\n"
                 "if (r / 'fail').exists(): sys.exit(1)\n(r / 'build-qwen4' / 'speedy').write_text('NEW')\n")
        (self.r / "setup.py").write_text(child.format(root=str(self.r), name="setup"))
        tool = (self.r / "tools" / "setup_qwen4.py")
        tool.write_text(tool.read_text(encoding="utf-8").replace(
            'if __name__ == "__main__":', 'if __name__ == "__main__":\n    exec(' + repr(child.format(root=str(self.r), name="qwen4"))
            + ")\n    sys.exit(0)", 1), encoding="utf-8")
        self.commit("two")
        self.git("tag", "v9.0.0")
        self.git("reset", "-q", "--hard", self.first)
        self.git("remote", "add", "origin", str(self.r))
        self.engine.write_text("OLD")
        (self.r / "configs" / "mine" / "strata-qwen4-a.json").write_text(json.dumps({"exe": str(self.engine)}))

    def git(self, *a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=self.r, check=True, capture_output=True)

    def commit(self, name):
        self.git("add", "-A")
        self.git("commit", "-qm", name)

    def quiet(self, fn, *a, **k):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = fn(*a, **k)
        return rc, out.getvalue()

    def go(self):
        return self.quiet(upd.update_git, {"tag": "v9.0.0", "version": "9.0.0"}, True, self.r)

    def test_a_failed_engine_is_no_success(self):
        (self.r / "fail").touch()
        rc, out = self.go()
        self.assertEqual(rc, 1)
        self.assertNotIn("Updated to", out)
        self.assertIn(upd.SETUP_UPDATE, out)

    def test_update_and_rollback(self):
        rc, out = self.go()
        self.assertEqual((rc, self.engine.read_text()), (0, "NEW"), out)
        sq.stamp_path(self.engine).write_text("{}")
        self.assertEqual(self.quiet(upd.rollback, self.r, True)[0], 0)
        self.assertEqual(self.engine.read_text(), "OLD")
        self.assertFalse(sq.stamp_path(self.engine).exists())      # it had none
        self.assertEqual(upd.git("rev-parse", "HEAD", root=self.r), self.first)

    def test_build_folder_beside_qwen4(self):
        (self.r / "build").mkdir()
        (self.r / "build" / "CMakeCache.txt").touch()
        path = self.r.parent / "bin"
        path.mkdir()
        (path / "cmake").write_text("#!/bin/sh\nexit 0\n")
        (path / "cmake").chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{path}{os.pathsep}{os.environ['PATH']}"}):
            rc, out = self.go()
        self.assertEqual((rc, self.engine.read_text(), (self.r / "ran").read_text()), (0, "NEW", "qwen4 "), out)

    def test_current_files_with_an_old_engine(self):
        latest = {"tag": "v" + SPEEDY_VERSION, "version": SPEEDY_VERSION, "url": "u", "notes": "", "assets": []}
        with mock.patch.object(upd, "ROOT", self.r), mock.patch.object(upd.update_check, "fetch_latest", return_value=latest), \
                mock.patch.object(upd, "qwen4_needs_update", return_value=True), \
                mock.patch.object(upd, "update_qwen4", side_effect=[False, True]):
            self.assertEqual(self.quiet(upd.main, ["--check"])[0], 10)
            self.assertEqual(self.quiet(upd.main, ["--yes"])[0], 1)
            self.assertEqual(self.quiet(upd.main, ["--yes"])[0], 0)


if __name__ == "__main__":
    unittest.main()
