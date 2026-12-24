"""0.2.3 RC stress test, #4 (H03): a Terminal that cannot hand over to a newer Control is told so instead of being told "updated"."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from speedy_cli import handover

ROOT = Path(__file__).resolve().parents[2]


class OldLauncherIsToldTheTruth(unittest.TestCase):
    """The Terminals before 0.2.1.3 have no hand-over. Their updater test-starts the staged Control with `--version`, with
    SPEEDY_NO_ACQUIRE=1 and without SPEEDY_HANDOVER: this Control refuses that start in one plain sentence."""

    def staged_tree(self, parent=".s"):
        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="speedy-stage-"))) / parent / "ab12"
        base.mkdir(parents=True)
        shutil.copy2(ROOT / "speedy.py", base / "speedy.py")
        for package in ("speedy_cli", "speedy_control"):
            shutil.copytree(ROOT / package, base / package, ignore=shutil.ignore_patterns("__pycache__"))
        return base

    def run_version(self, tree, **env):
        base = {k: v for k, v in os.environ.items() if not k.startswith("SPEEDY_")}
        return subprocess.run([sys.executable, str(tree / "speedy.py"), "--version"], capture_output=True, text=True, cwd=str(tree),
                              env={**base, "PYTHONNOUSERSITE": "1", **env})

    def test_an_old_updaters_test_start_is_refused_with_one_plain_sentence(self):
        done = self.run_version(self.staged_tree(), SPEEDY_NO_ACQUIRE="1")
        self.assertEqual(done.returncode, handover.OLD_LAUNCHER_EXIT)
        self.assertEqual(done.stdout.strip(), handover.OLD_LAUNCHER_TEXT)
        self.assertLessEqual(len(handover.OLD_LAUNCHER_TEXT), 120, "the old updater shows only the first 120 characters")
        self.assertNotIn("'", handover.OLD_LAUNCHER_TEXT)

    def test_the_current_updaters_test_start_and_a_normal_start_are_not_touched(self):
        tree = self.staged_tree()
        for env in ({"SPEEDY_NO_ACQUIRE": "1", "SPEEDY_HANDOVER": "1"}, {}):
            done = self.run_version(tree, **env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(done.stdout.startswith("speedy 0.2.7 (build "), done.stdout)
        elsewhere = self.staged_tree(parent="terminal")                       # not the updater's staging folder
        self.assertEqual(self.run_version(elsewhere, SPEEDY_NO_ACQUIRE="1").returncode, 0)

    def test_only_a_bare_version_start_is_refused(self):
        tree = self.staged_tree()
        self.assertIsNone(handover.refuse_old_updater(["status"], {"SPEEDY_NO_ACQUIRE": "1"}, tree))
        self.assertEqual(handover.refuse_old_updater(["--version"], {"SPEEDY_NO_ACQUIRE": "1"}, tree), handover.OLD_LAUNCHER_EXIT)


if __name__ == "__main__":
    unittest.main()
