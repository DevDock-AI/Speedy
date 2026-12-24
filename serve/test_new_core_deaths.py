"""The new core stops twice within ten minutes: the window says how to go back, once a process, and nothing is switched.
python -m unittest serve.test_new_core_deaths"""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import server  # noqa: E402


class NewCoreDeaths(unittest.TestCase):
    def said(self, times, args=("--engine", "fastcore"), same=False):
        svc = object.__new__(server.Service)
        svc.engine = SimpleNamespace(spawn=("speedy", list(args)), proc=object())
        out = io.StringIO()
        with redirect_stdout(out):
            for t in times:
                if not same:
                    svc.engine.proc = object()
                with mock.patch.object(server.time, "monotonic", lambda t=t: t):
                    svc._count_death()
        return out.getvalue()

    def test_when_it_is_said(self):
        self.assertIn("./setup.sh --core old", self.said([1000, 1500]))
        self.assertEqual(self.said([1000]), "")
        self.assertEqual(self.said([1000, 1700]), "")                                  # more than ten minutes apart
        self.assertEqual(self.said([1000, 1001], same=True), "")                       # one death, seen twice
        self.assertEqual(self.said([1000, 1001], args=("--native", "x")), "")          # another engine


if __name__ == "__main__":
    unittest.main()
