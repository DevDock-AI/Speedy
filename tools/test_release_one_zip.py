"""0.7.2: the Linux release ships the one-engine speedy as speedy-linux-x64-<family>.zip (no -qwen4 zip).  Both installers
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
        ok, seen = self.run_prebuilt({"speedy-linux-x64-rtx30.zip": {"speedy": b"one", "speedy-vision-qwen4": b"vis",
                                                                    "BUILD.json": "{}"}})
        self.assertTrue(ok)
        self.assertEqual(seen, ["speedy-linux-x64-rtx30.zip"])
        self.assertEqual((self.root / "build-qwen4" / "speedy").read_bytes(), b"one")
        self.assertEqual((self.root / "build-vision-qwen4" / "bin" / "speedy-vision").read_bytes(), b"vis")

    def test_legacy_qwen4_zip_when_the_release_has_no_one_zip(self):
        ok, seen = self.run_prebuilt({"speedy-linux-x64-rtx30-qwen4.zip": {"speedy-qwen4": b"q4", "speedy-vision-qwen4": b"v",
                                                                          "BUILD.json": "{}"}})
        self.assertTrue(ok)
        self.assertEqual(seen, ["speedy-linux-x64-rtx30-qwen4.zip"])
        self.assertEqual((self.root / "build-qwen4" / "speedy").read_bytes(), b"q4")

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
    def test_one_zip_gets_the_speedy_inkling_link(self):
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "engine"
            eng.mkdir()
            meta = {"version": setup.source_version(), "archs": [86], "one": True, "engines": pr.ONE_ENGINES, "vision": False}

            def fake_download(url, dst, what=None):
                make_zip(dst, {"speedy": b"one", "speedy-vision-qwen4": b"v", "BUILD.json": json.dumps(meta)})

            with mock.patch.object(setup, "engine_dir", lambda toolkit=13: eng), \
                    mock.patch.object(setup, "_urlopen", lambda req, timeout=None: mock.MagicMock()), \
                    mock.patch.object(setup, "download", fake_download), \
                    mock.patch.object(setup, "verify_engine_archive", lambda *a, **k: None), \
                    mock.patch.object(setup.acquisition, "require", lambda *a, **k: None), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                got = setup.get_prebuilt(setup.PREBUILT_URL, {"arch": 86}, "none")
            self.assertEqual(got, eng)
            self.assertTrue((eng / "speedy-inkling").is_symlink())
            self.assertEqual((eng / "speedy-inkling").readlink(), Path("speedy"))
            self.assertEqual((eng / "speedy-inkling").read_bytes(), b"one")
            self.assertEqual((eng / "speedy-vision").read_bytes(), b"v")          # its picture reader serves Qwen3.8 too: nothing is compiled
            self.assertEqual(setup.prebuilt_vision(meta, {"arch": 86}, "gpu"), "cpu")


class ReleaseMatchesTheBuild(unittest.TestCase):
    def test_the_zip_carries_the_licence_texts(self):
        t = pr.licences()
        for part in ("LICENSE", "NOTICE", "licenses/Strata-MIT.txt", "licenses/Gulfo-MIT.txt", "licenses/Sneo-MIT.txt", "licenses/Maya-MIT.txt", "third_party/ggml/LICENSE"):
            self.assertIn(f"===== {part} =====", t)
        self.assertIn("Copyright (c) 2026 Jes\u00fas Gulfo\n\nPermission is hereby granted", t)

    def test_the_windows_zips_do_not_offer_the_new_core_or_muse(self):
        for kind in pr.KINDS_OF_OS["windows"]:
            self.assertFalse({"fastcore", "muse"} & set(pr.build_json(kind, "v1.0.0", "rtx30", "x").get("engines", [])))
            self.assertFalse([n for n in pr.layout(kind, "windows") if "fastcore" in n or "muse" in n])

    def test_the_zip_names_every_part(self):
        import re
        cm = (ROOT / "engines" / "one" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(pr.ONE_ENGINES, re.search(r"^set\(_parts ([^)]+)\)", cm, re.M).group(1).split())

    def test_the_windows_new_core_is_built_as_in_its_own_workflow_and_not_released(self):
        wf = ROOT / ".github" / "workflows"
        steps = lambda t: [line.strip() for line in t.splitlines() if "build-fastcore" in line and "run:" in line]
        rel = (wf / "release.yml").read_text(encoding="utf-8")
        self.assertEqual(steps(rel), steps((wf / "fastcore-windows.yml").read_text(encoding="utf-8")))
        self.assertEqual(len(steps(rel)), 2)
        self.assertNotIn("--new-core\n", rel)
        self.assertEqual(set(pr.layout("qwen4", "windows")), {"speedy-qwen4.exe", "speedy-vision-qwen4.exe"})
        self.assertIn("speedy-fastcore.exe", pr.layout("qwen4", "windows", True))


if __name__ == "__main__":
    unittest.main()
