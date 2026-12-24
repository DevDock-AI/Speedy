"""No tracked file names a developer's own folders (tools/ci/private_scan.py); names come from a list outside the repository."""
import importlib.util
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("private_scan", ROOT / "tools/ci/private_scan.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


class PrivateScan(unittest.TestCase):
    @unittest.skipUnless((ROOT / ".git").exists(), "not a git checkout")
    def test_tracked_files(self):
        self.assertEqual(S.tracked(S.pattern(S.names())), [])

    def test_finds_folders_and_names_in_a_zip(self):
        with tempfile.TemporaryDirectory() as d:
            lst, z = Path(d, "names"), Path(d, "a.zip")
            lst.write_text("some-?body\n", encoding="utf-8")
            with zipfile.ZipFile(z, "w") as f:
                f.writestr("prog", b"\0x/srv/" + b"projects/x\0by SomeBody\0/srv/gguf/ok\0/root/" + b".cache/ok\0")
            with mock.patch.dict(os.environ, {"SPEEDY_NAME_LIST": str(lst)}):
                self.assertEqual(len(S.built(z, S.pattern(S.names()))), 2)
            with mock.patch.dict(os.environ, {"SPEEDY_NAME_LIST": ""}):
                self.assertEqual(len(S.built(z, S.pattern(S.names()))), 1)


if __name__ == "__main__":
    unittest.main()
