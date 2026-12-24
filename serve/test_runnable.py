"""The server marks an engine program that an older updater unpacked without the "may be run" bit."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server  # noqa: E402


@unittest.skipIf(os.name == "nt", "Windows has no such bit")
class Runnable(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.f = Path(t.name) / "engine"

    def make(self, data: bytes, mode: int) -> str:
        self.f.write_bytes(data)
        self.f.chmod(mode)
        return str(self.f)

    def test_program_gets_the_bit_and_keeps_the_rest(self):
        self.assertEqual(server.runnable(self.make(b"\x7fELF rest", 0o640)), str(self.f))
        self.assertEqual(self.f.stat().st_mode & 0o777, 0o751)
        self.assertEqual(self.f.read_bytes(), b"\x7fELF rest")

    def test_anything_else_stays_as_it_is(self):
        server.runnable(self.make(b"a text", 0o644))
        self.assertEqual(self.f.stat().st_mode & 0o777, 0o644)
        self.assertEqual(server.runnable(str(self.f) + "-none"), str(self.f) + "-none")

    def test_reader_too(self):
        exe = self.make(b"\x7fELF", 0o644)
        self.assertEqual(server.Vision.reader_args({"exe": exe, "mmproj": "m", "model": "n"})[0], exe)
        self.assertTrue(os.access(exe, os.X_OK))


if __name__ == "__main__":
    unittest.main()
