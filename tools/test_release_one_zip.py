"""0.7.2: the Linux release ships the one-engine strata as strata-linux-x64-<family>.zip (no -qwen4 zip).  Both installers
take their engine from it; setup_qwen4 still reads the 0.6.5-0.7.1 -qwen4 zip.  Mocked network, nothing is downloaded.
python -m unittest tools.test_release_one_zip"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "ci")]
import package_release as pr  # noqa: E402
import setup  # noqa: E402
import setup_qwen4 as sq  # noqa: E402


def make_zip(path: Path, members: dict) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)


@unittest.skipIf(sq.WIN, "the one-engine zip is Linux only")
class Qwen4FromTheOneZip(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for p in (mock.patch.object(sq, "ROOT", self.root), mock.patch.object(sq, "release_digest", return_value=None)):
            p.start()
            self.addCleanup(p.stop)

    def run_prebuilt(self, served: dict):
        """served: {asset name: zip members}; any other URL is a 404."""
        seen = []

        def fake_download(url, dst, size, digest, dry):
            name = url.rsplit("/", 1)[1]
            seen.append(name)
            if name not in served:
                raise OSError("404")
            dst.parent.mkdir(parents=True, exist_ok=True)
            make_zip(dst, served[name])

        def fake_urlopen(req, timeout=None):
            if req.full_url.rsplit("/", 1)[1] not in served:
                raise OSError("404")
            return mock.MagicMock()

        with mock.patch.object(sq, "download", fake_download), mock.patch.object(sq.urllib.request, "urlopen", fake_urlopen), \
                contextlib.redirect_stdout(io.StringIO()):
            ok = sq.prebuilt("86", False)
        return ok, seen

    def test_one_zip_gives_the_engine_and_the_picture_reader(self):
        ok, seen = self.run_prebuilt({"strata-linux-x64-rtx30.zip": {"strata": b"one", "strata-vision-qwen4": b"vis",
                                                                    "BUILD.json": "{}"}})
        self.assertTrue(ok)
        self.assertEqual(seen, ["strata-linux-x64-rtx30.zip"])
        self.assertEqual((self.root / "build-qwen4" / "strata").read_bytes(), b"one")
        self.assertEqual((self.root / "build-vision-qwen4" / "bin" / "strata-vision").read_bytes(), b"vis")

    def test_legacy_qwen4_zip_when_the_release_has_no_one_zip(self):
        ok, seen = self.run_prebuilt({"strata-linux-x64-rtx30-qwen4.zip": {"strata-qwen4": b"q4", "strata-vision-qwen4": b"v",
                                                                          "BUILD.json": "{}"}})
        self.assertTrue(ok)
        self.assertEqual(seen, ["strata-linux-x64-rtx30-qwen4.zip"])
        self.assertEqual((self.root / "build-qwen4" / "strata").read_bytes(), b"q4")

    def test_neither_zip_compiles_instead(self):
        ok, _ = self.run_prebuilt({})
        self.assertFalse(ok)

    def test_same_asset_as_setup_and_the_release(self):
        for fam, arch in pr.ARCH_OF_FAMILY.items():
            want = pr.asset_name("one", "linux", fam)
            self.assertEqual(sq.RELEASE_URL.format(version="0.7.2", fam=fam).rsplit("/", 1)[1], want)
            self.assertEqual(setup.prebuilt_asset({"archs": [arch]}), want)


@unittest.skipIf(setup.WIN, "the one-engine zip is Linux only")
class SetupLinksInkling(unittest.TestCase):
    def test_one_zip_gets_the_strata_inkling_link(self):
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "engine"
            eng.mkdir()
            meta = {"version": setup.source_version(), "archs": [86], "one": True, "engines": pr.ONE_ENGINES, "vision": False}

            def fake_download(url, dst, what=None):
                make_zip(dst, {"strata": b"one", "strata-vision-qwen4": b"v", "BUILD.json": json.dumps(meta)})

            with mock.patch.object(setup, "engine_dir", lambda toolkit=13: eng), \
                    mock.patch.object(setup, "_urlopen", lambda req, timeout=None: mock.MagicMock()), \
                    mock.patch.object(setup, "download", fake_download), \
                    mock.patch.object(setup, "verify_engine_archive", lambda *a, **k: None), \
                    mock.patch.object(setup.acquisition, "require", lambda *a, **k: None), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                got = setup.get_prebuilt(setup.PREBUILT_URL, {"arch": 86}, "none")
            self.assertEqual(got, eng)
            self.assertTrue((eng / "strata-inkling").is_symlink())
            self.assertEqual((eng / "strata-inkling").readlink(), Path("strata"))
            self.assertEqual((eng / "strata-inkling").read_bytes(), b"one")


if __name__ == "__main__":
    unittest.main()
