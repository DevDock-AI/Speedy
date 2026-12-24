"""What an install made under the earlier name still has keeps working (speedy_control/oldnames.py): environment
names, a config's "env" table, start commands, program file names, run config names and the per-user folders."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speedy_control import oldnames as o  # noqa: E402

OLD, OLDU = o.OLD, o.OLD.upper()


class Names(unittest.TestCase):
    def test_old_environment_names_are_read_and_the_new_name_wins(self):
        env = {OLDU + "_API_KEY_FILE": "/k", OLDU + "_BOTH": "old", "SPEEDY_BOTH": "new", "OTHER": "1"}
        took = o.adopt_env(env)
        self.assertEqual(env["SPEEDY_API_KEY_FILE"], "/k")
        self.assertEqual(env["SPEEDY_BOTH"], "new")
        self.assertEqual(took, [OLDU + "_API_KEY_FILE"])
        self.assertEqual(o.adopt_env(env), [])                       # a second run finds nothing to do

    def test_a_config_env_table_from_an_earlier_version(self):
        cfg = {"env": {OLDU + "_PF_FUSED": "1", OLDU + "_X": "old", "SPEEDY_X": "new", "CUDA_VISIBLE_DEVICES": "0"},
               "vision": {"env": {OLDU + "_V": "2"}}}
        o.config(cfg)
        self.assertEqual(cfg["env"], {"SPEEDY_PF_FUSED": "1", "SPEEDY_X": "new", "CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual(cfg["vision"]["env"], {"SPEEDY_V": "2"})
        same = {"SPEEDY_A": "1"}
        self.assertIs(o.env_keys(same), same)
        self.assertIsNone(o.env_keys(None))

    def test_a_start_command_written_for_an_earlier_version(self):
        self.assertEqual(o.argv(["--engine", OLD, "--config", "c.json"]), ["--engine", "speedy", "--config", "c.json"])
        self.assertEqual(o.argv(["--engine=" + OLD]), ["--engine=speedy"])
        self.assertEqual(o.argv(["--engine", "mock", "--model-name", OLD]), ["--engine", "mock", "--model-name", OLD])

    def test_the_program_a_config_names(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = os.path.join(d, OLD), os.path.join(d, "speedy")
            self.assertEqual(o.exe(old), old)                        # neither file: as given
            Path(old).write_text("old")
            self.assertEqual(o.exe(old), old)                        # only the old program is there: it runs
            self.assertEqual(o.exe(new), old)                        # a new-name config, the program still has the old name
            Path(new).write_text("new")
            self.assertEqual(o.exe(old), new)                        # both: never the left-over old one
            self.assertEqual(o.exe(new), new)
            Path(os.path.join(d, "speedy-qwen4")).write_text("q")
            self.assertEqual(o.exe(os.path.join(d, OLD + "-qwen4")), os.path.join(d, "speedy-qwen4"))
        self.assertEqual(o.exe("component:" + OLD + "-engine"), "component:" + OLD + "-engine")
        self.assertIsNone(o.exe(None))

    def test_run_config_names(self):
        with tempfile.TemporaryDirectory() as d:
            for n in (OLD + "-a.json", "speedy-b.json", "other.json"):
                (Path(d) / n).write_text("{}")
            self.assertEqual(sorted(p.name for p in o.config_files(d)), sorted([OLD + "-a.json", "speedy-b.json"]))
        self.assertTrue(o.is_config_name(OLD + "-x.json") and o.is_config_name("speedy-x.json"))
        self.assertFalse(o.is_config_name("x.json"))


@unittest.skipIf(os.name == "nt", "links are made with mklink /J there; the POSIX side is tested here")
class Folders(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.env = {"HOME": str(self.home)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_old_folders_are_taken_over_once_and_both_names_stay(self):
        cfg = self.home / ".config" / OLD
        cfg.mkdir(parents=True)
        (cfg / "settings.json").write_text('{"data_dir": "/d"}')
        (self.home / ".local" / "share" / OLD / "components").mkdir(parents=True)
        r = o.adopt_folders(self.env, home=self.home, windows=False)
        self.assertEqual(r[str(cfg)], "moved")
        new = self.home / ".config" / "speedy"
        self.assertTrue(new.is_dir() and not new.is_symlink() and cfg.is_symlink())
        self.assertEqual((new / "settings.json").read_text(), '{"data_dir": "/d"}')
        self.assertEqual((cfg / "settings.json").read_text(), '{"data_dir": "/d"}')     # the old path still works
        self.assertEqual((new / ".before-rename" / "settings.json").read_text(), '{"data_dir": "/d"}')
        self.assertTrue((self.home / ".local" / "share" / "speedy" / "components").is_dir())
        self.assertEqual(r[str(self.home / ".cache" / OLD)], "none")
        again = o.adopt_folders(self.env, home=self.home, windows=False)
        self.assertEqual(again[str(cfg)], "done")

    def test_two_folders_after_a_take_over_are_left_alone(self):
        for n in (OLD, "speedy"):
            (self.home / ".config" / n).mkdir(parents=True)
            (self.home / ".config" / n / "settings.json").write_text(n)
        (self.home / ".config" / "speedy" / ".renamed-from.json").write_text("{}")
        self.assertEqual(o.adopt_folder(self.home / ".config" / OLD, self.home / ".config" / "speedy"), "both")
        self.assertEqual((self.home / ".config" / OLD / "settings.json").read_text(), OLD)
        self.assertEqual((self.home / ".config" / "speedy" / "settings.json").read_text(), "speedy")

    def test_a_new_folder_made_before_the_take_over_steps_aside(self):
        for n in (OLD, "speedy"):
            (self.home / ".config" / n).mkdir(parents=True)
            (self.home / ".config" / n / "settings.json").write_text(n)
        self.assertEqual(o.adopt_folder(self.home / ".config" / OLD, self.home / ".config" / "speedy"), "moved")
        self.assertEqual((self.home / ".config" / "speedy" / "settings.json").read_text(), OLD)   # the history wins
        aside = [p for p in (self.home / ".config").iterdir() if ".before-takeover-" in p.name]
        self.assertEqual([(p / "settings.json").read_text() for p in aside], ["speedy"])

    def test_a_folder_that_cannot_be_moved_is_used_where_it_is(self):
        old, new = self.home / ".config" / OLD, self.home / ".config" / "speedy"
        old.mkdir(parents=True)
        (old / "settings.json").write_text("x")
        real = os.rename

        def no_rename(a, b):
            raise PermissionError("in use")
        os.rename = no_rename
        try:
            self.assertEqual(o.adopt_folder(old, new), "linked")
        finally:
            os.rename = real
        self.assertTrue(new.is_symlink() and old.is_dir() and not old.is_symlink())
        self.assertEqual((new / "settings.json").read_text(), "x")

    def test_a_failed_link_puts_the_folder_back(self):
        old, new = self.home / ".config" / OLD, self.home / ".config" / "speedy"
        old.mkdir(parents=True)
        (old / "settings.json").write_text("x")
        real, calls = o._link, []

        def link(a, b):
            calls.append((a, b))
            if len(calls) == 1:
                raise OSError("no links here")
            real(a, b)
        o._link = link
        try:
            self.assertEqual(o.adopt_folder(old, new), "linked")
        finally:
            o._link = real
        self.assertTrue(old.is_dir() and not old.is_symlink() and new.is_symlink())
        self.assertEqual((old / "settings.json").read_text(), "x")

    def two_at_once(self, patches: str) -> tuple:
        """Eight times two programs that start together: what they returned; the settings and the key are there each time, under both names."""
        code = ("import os, sys, time, shutil\nfrom pathlib import Path\nfrom speedy_control import oldnames as o\n" + patches +
                "\nbase = Path(sys.argv[1])\nwhile not (base / 'go').exists(): pass\n"
                "r = o.adopt_folder(base / o.OLD, base / 'speedy')\nprint(r, (base / 'speedy' / 'key').read_text())\n")
        said = []
        for i in range(8):
            base = self.home / str(i)
            (base / OLD / "sub").mkdir(parents=True)
            for n in ("settings.json", "key", "sub/x"):
                (base / OLD / n).write_text("k1")
            env = {**self.env, "PATH": os.environ["PATH"], "PYTHONPATH": str(Path(o.__file__).resolve().parents[1]), "PYTHONDONTWRITEBYTECODE": "1"}
            both = [subprocess.Popen([sys.executable, "-c", code, str(base)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
            time.sleep(0.3)
            (base / "go").write_text("")
            got = [p.communicate(timeout=60)[0].split() for p in both]
            self.assertEqual([g[1:] for g in got], [["k1"], ["k1"]], got)
            for name in (OLD, "speedy"):
                self.assertEqual([(base / name / n).read_text() for n in ("settings.json", "key", "sub/x")], ["k1"] * 3)
            self.assertEqual([p.name for p in base.iterdir() if p.name not in (OLD, "speedy", "go")], [])          # no lock, no half copy
            said.append(sorted(g[0] for g in got))
        return said

    def test_two_programs_at_once(self):
        self.assertEqual(self.two_at_once(""), [["done", "moved"]] * 8)

    def test_two_programs_at_once_where_only_a_copy_is_possible(self):
        slow = ("real, copy = os.rename, shutil.copytree\n"
                "def rename(a, b):\n    if Path(a).name == o.OLD: raise PermissionError('in use')\n    real(a, b)\n"
                "def link(a, b): raise OSError('no links here')\n"
                "def tree(*a, **k):\n    time.sleep(0.1)\n    return copy(*a, **k)\n"
                "os.rename, o._link, shutil.copytree = rename, link, tree\n")
        self.assertEqual(self.two_at_once(slow), [["both", "copied"]] * 8)

    def test_a_lock_left_by_a_program_that_died(self):
        old, new = self.home / OLD, self.home / "speedy"
        old.mkdir()
        lock = self.home / ".speedy.take-over.lock"
        lock.write_text("gone")
        os.utime(lock, (time.time() - 3600,) * 2)
        self.assertEqual(o.adopt_folder(old, new), "moved")
        self.assertFalse(lock.exists())

    def test_a_lock_in_use_is_waited_for_and_never_broken(self):
        old, new = self.home / OLD, self.home / "speedy"
        old.mkdir()
        lock = self.home / ".speedy.take-over.lock"
        lock.write_text("busy")
        wait, o.LOCK_WAIT_S = o.LOCK_WAIT_S, 0.3
        try:
            self.assertEqual(o.adopt_folder(old, new), "failed")
        finally:
            o.LOCK_WAIT_S = wait
        self.assertTrue(lock.exists() and old.is_dir() and not new.exists())

    def test_the_switch_that_leaves_the_folders_alone(self):
        (self.home / ".config" / OLD).mkdir(parents=True)
        self.assertEqual(o.adopt_folders({"HOME": str(self.home), "SPEEDY_KEEP_OLD_FOLDERS": "1"}, home=self.home, windows=False), {})
        self.assertFalse((self.home / ".config" / "speedy").exists())


if __name__ == "__main__":
    unittest.main()
