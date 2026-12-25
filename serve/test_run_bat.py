"""The .bat files setup writes on Windows: one line end a line, and UTF-8 said before the first folder name, so a folder with é or ż is found."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import setup

plain_write_text = Path.write_text


def windows_write_text(self, text, *a, **kw):
    """Text mode on Windows turns every \\n into \\r\\n."""
    return plain_write_text(self, text.replace("\n", "\r\n"), *a, **{**kw, "newline": ""})


class Bat(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "Zażółć é 100%"
        self.dir.mkdir()
        for p in (mock.patch.object(setup, "WIN", True), mock.patch.object(setup, "ROOT", self.dir), mock.patch.object(setup, "home", lambda: self.dir),
                  mock.patch.object(Path, "write_text", windows_write_text)):
            p.start()
            self.addCleanup(p.stop)

    def check(self, raw):
        self.assertNotIn(b"\r\r", raw)
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))
        lines = raw.decode("utf-8").split("\r\n")
        self.assertEqual(lines[:2], ["@echo off", "chcp 65001 >nul"])
        self.assertTrue(raw.split(b"\r\n")[0].isascii())
        return lines

    def test_run_script(self):
        script = setup.write_run_script("Q2_0", self.dir / "speedy-q2_0.json", 8080)
        lines = self.check(script.read_bytes())
        self.assertIn(f'cd /d "{self.dir}"'.replace("%", "%%"), lines)              # (a single % would begin a variable)
        self.assertIn(f'"{self.dir / "speedy-q2_0.json"}"'.replace("%", "%%"), lines[4])

    def test_build_script(self):
        with mock.patch.object(setup, "ensure_build_tools", lambda: ("cmake", "ninja")), mock.patch.object(setup, "run"), \
                mock.patch.object(setup, "fresh_if_other_generator"), mock.patch.object(setup.acquisition, "require"):
            setup.cmake_build(self.dir, self.dir / "build", "speedy", [], self.dir / "vcvars64.bat", "build-speedy.bat")
        self.check((self.dir / "build-speedy.bat").read_bytes())


if __name__ == "__main__":
    unittest.main()
