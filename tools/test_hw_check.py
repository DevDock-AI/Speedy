"""tools/hw_check.py: its steps, what it keeps, and that a run goes on where it stopped. Mocked: no GPU, no network, no model.
python -m unittest tools.test_hw_check"""
import base64
import io
import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
import zlib
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import hw_check as H  # noqa: E402

if os.name == "nt":
    raise unittest.SkipTest("the check is for Linux")

ANSWERS = {"17 * 23": "391", "planet": "Jupiter", "stone": "enots", "len(": "3", "Australia": "Canberra", "train": "155", "Sort": "1, 4, 9, 11",
           "SQL": "DISTINCT", "spare key": "In the green teapot."}


def post(port, body, seconds=0):
    text = body["messages"][0]["content"]
    m = {"content": "red, blue"} if isinstance(text, list) else {"content": next((v for k, v in ANSWERS.items() if k in text), "code")}
    if body.get("tools"):
        m = {"tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city": "Oslo", "unit": "celsius"}'}}]}
    return {"choices": [{"message": m}], "timings": {"predicted_n": 500, "predicted_ms": 2000.0, "prompt_n": 8000, "prompt_per_second": 4000.0}}


class HwCheck(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def test_exercise(self):
        @contextmanager
        def serving(cfg):
            yield 1, 12.34, lambda: "last words"
        with mock.patch.object(H.C, "post", post), mock.patch.object(H.C, "serving", serving), mock.patch.object(H, "smi", lambda w: ["100"]):
            r = H.exercise(Path("x.json"))
            self.assertEqual((r["questions"]["right"], r["tool_call"], r["picture"], r["writing_tokens_per_s"]), (8, "ok", "ok", [250.0, 250.0]))
            self.assertEqual(r["read_32k"], {"tokens": 8000, "tokens_per_s": 4000.0, "found": True})
            self.assertEqual(len(r["greedy_texts"]), 3)
            with mock.patch.dict(ANSWERS, {"planet": "Mars", "spare key": "no idea"}):
                r = H.exercise(Path("x.json"))
            self.assertEqual((r["questions"]["right"], r["read_8k"]["found"]), (7, False))

    def test_picture_and_text(self):
        png = base64.b64decode(H.picture().split(",")[1])
        self.assertTrue(png.startswith(b"\x89PNG"))
        at = png.index(b"IDAT") + 4
        raw = zlib.decompress(png[at:at + int.from_bytes(png[at - 8:at - 4], "big")])
        self.assertEqual((len(raw), raw[1:4], raw[1 + 200 * 3:4 + 200 * 3]), (256 * 769, b"\xe0\x10\x10", b"\x10\x20\xe0"))
        self.assertEqual(H.long_text(350).count("teapot"), 1)

    def test_nothing_that_names_the_pc(self):
        self.assertEqual(H.clean(f"GPU-0a1b2c3d-1111-2222-3333-444455556666 in {H.ROOT}/logs and {Path.home()}/x"), "GPU in ./logs and ~/x")

    def test_it_goes_on_where_it_stopped(self):
        ran, broken = [], [True]
        def verdict(gpus, *more):
            ran.append((gpus, *more))
            if more and broken[0]:
                raise RuntimeError("no room")
            return {"new_core": True}
        def go(table, *argv):
            ran.clear()
            with mock.patch.object(H, "OUT", self.d), mock.patch.object(H, "pc", lambda: {}), mock.patch.object(H, "verdict", verdict), \
                    mock.patch.object(H, "qwen4", lambda *a: ("new", "old")), mock.patch.object(H, "exercise", lambda c: {"config": c}), \
                    mock.patch.object(H, "two_cards_model", lambda s, *a: ran.append(s) or {}), mock.patch.object(H.Q, "gpu_table", lambda: table), \
                    redirect_stdout(io.StringIO()):
                H.main(list(argv))
            return list(ran)
        one = {0: ("a", 24.0)}
        self.assertEqual(go(one), [("0",), ("0", "--fast-4bit")])
        broken[0] = False
        self.assertEqual(go(one), [("0", "--fast-4bit")])                 # only the step that failed
        self.assertEqual(go(one), [])
        self.assertEqual(go(one, "--again", "qwen4-verdict"), [("0",)])
        self.assertEqual(go({0: ("a", 24.0), 1: ("b", 24.0)}), [("0,1",), "setup_muse.py"])       # Mistral: only when the person accepts its licence
        self.assertEqual(go({0: ("a", 24.0), 1: ("b", 24.0)}, "--accept-mistral-license"), ["setup_mistral5.py"])
        self.assertEqual(set(json.loads((self.d / "results.json").read_text())),
                         {"pc", "qwen4-verdict", "qwen4-new", "qwen4-old", "qwen4-4bit", "qwen4-two-cards", "muse", "mistral"})

    def test_it_stops_by_itself(self):
        def hang():
            try:
                time.sleep(30)
            except Exception:                            # noqa: BLE001 - as a step that hides every failed request
                self.fail("the limit was taken for a failed request")
        t0, out = time.monotonic(), io.StringIO()
        with mock.patch.object(H, "OUT", self.d), mock.patch.object(H, "pc", hang), mock.patch.dict(H.MINUTES, {"pc": 0.005}), \
                mock.patch.object(H.Q, "gpu_table", lambda: {0: ("a", 32.0)}), redirect_stdout(out):
            H.main(["--only", "pc"])
            H.main(["--only", "pc", "--hours", "0"])
        self.assertLess(time.monotonic() - t0, 10)
        self.assertIn("stopped after 0.005 minutes", (self.d / "results.txt").read_text())
        self.assertTrue(out.getvalue().rstrip().endswith("then delete the pod"))
        self.assertIn("not started", out.getvalue())

    @staticmethod
    def command(path) -> bytes:
        try:
            return path.read_bytes()
        except OSError:                                  # it ended meanwhile
            return b""

    def test_an_installer_is_stopped_with_what_it_started(self):
        (self.d / "tools").mkdir()
        (self.d / "tools" / "x.py").write_text("import subprocess\nsubprocess.run(['sleep', '31.4159'])\n")
        with mock.patch.object(H, "ROOT", self.d), self.assertRaises(H.OutOfTime):
            H.limited(0.02, lambda: H.installer("x.py"))
        for _ in range(50):
            if not any(b"sleep\0" + b"31.4159" in self.command(p) for p in Path("/proc").glob("[0-9]*/cmdline")):
                return
            time.sleep(0.1)
        self.fail("its child still runs")

    def test_quick(self):
        @contextmanager
        def serving(cfg):
            yield 1, 12.34, lambda: "last words"
        installed, seen = [], []
        def qwen4(gpus, *more):
            installed.append((gpus, *more))
            new = self.d / f"new{len(gpus)}.json"
            new.write_text(json.dumps({"args": ["--engine", "fastcore"]}))
            return new, self.d / f"old{len(gpus)}.json"
        def slow_post(*a):
            time.sleep(0.01)
            return post(*a)
        real = H.quick
        def go(table, *argv):
            installed.clear()
            seen.clear()
            with mock.patch.object(H, "OUT", self.d), mock.patch.object(H, "pc", lambda: {}), mock.patch.object(H, "qwen4", qwen4), \
                    mock.patch.object(H, "installer", lambda *a: installed.append(a)), mock.patch.object(H.C, "post", slow_post), \
                    mock.patch.object(H.C, "serving", serving), mock.patch.object(H, "smi", lambda w: ["100"]), \
                    mock.patch.object(H.Q, "gpu_table", lambda: table), mock.patch.dict(H.os.environ), \
                    mock.patch.object(H, "quick", lambda c, *a, **k: seen.append(c.name) or real(c, *a, **k)), redirect_stdout(io.StringIO()):
                H.main(["--quick", "--reuse-from", str(self.d), *argv])
            return json.loads((self.d / "results-quick.json").read_text())
        got = go({0: ("a", 32.0)})
        self.assertEqual(list(got), ["pc", "qwen4-new", "qwen4-old", "qwen4-four-chats"])
        self.assertEqual((got["qwen4-new"]["questions_wrong"], got["qwen4-new"]["tool_call"], got["qwen4-new"]["picture"]), ([], "ok", "ok"))
        self.assertEqual(got["qwen4-new"]["writing_edit_tokens_per_s"], 250.0)
        self.assertEqual(got["qwen4-new"]["read_32k"]["tokens_per_s"], 4000.0)
        self.assertNotIn("picture", got["qwen4-old"])
        self.assertEqual(got["qwen4-four-chats"]["4_chats_at_once"]["tokens"], [500] * 4)
        self.assertEqual(json.loads((self.d / "four-chats.json").read_text())["args"][-4:], ["--batch", "4", "--chat-context", "65536"])
        self.assertFalse(any("FAILED" in str(r) for r in got.values()), got)
        got = go({0: ("a", 24.0), 1: ("b", 24.0)}, "--accept-mistral-license")
        self.assertEqual(seen[-4:], ["old3.json", "new3.json", "strata-muse.json", "strata-mistral5-nano.json"])
        self.assertIn(("0,1", "--context", "4x256k"), installed)
        self.assertIn("8_chats_at_once", got["muse"])

    def test_the_files_at_hand_go_to_every_installer(self):
        (self.d / "tools").mkdir()
        (self.d / "tools" / "x.py").write_text(f"import sys; open({str(self.d / 'got')!r}, 'w').write(' '.join(sys.argv[1:]))")
        with mock.patch.object(H, "ROOT", self.d), mock.patch.object(H, "REUSE", [Path("/w/models")]):
            H.installer("x.py", "--gpus", "0")
        self.assertEqual((self.d / "got").read_text(), "--gpus 0 --reuse-from /w/models")
        big = self.d / "models" / "deep" / "f.bin"
        big.parent.mkdir(parents=True)
        big.write_bytes(b"12345")
        def find():
            with redirect_stdout(io.StringIO()):
                return H.Q.find_existing("f.bin", 5, "0" * 64, self.d / "x", dirs=[self.d / "models"])
        self.assertIsNone(find())                        # the hash does not match
        with mock.patch.dict(H.os.environ, {"SPEEDY_REUSE_BY_SIZE": "1"}):
            self.assertEqual(find(), big)

    def test_our_zip(self):
        z = self.d / "e.zip"
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("speedy", "engine")
            f.writestr("speedy-vision-qwen4", "reader")
        self.addCleanup(H.ENGINE.clear)
        ran = []
        with mock.patch.object(H.Q, "ROOT", self.d), mock.patch.object(H.Q, "pip_cuda_libs", ran.append):
            H.use_zip(z)
            self.assertTrue(H.Q.part_current("engine") and H.Q.part_current("vision"))
            self.assertEqual(H.Q.part_exe("engine").read_text(), "engine")
            with mock.patch.object(H, "installer", lambda *a: ran.append(a)):       # Muse and Mistral: this engine, not the published zip's
                H.two_cards_model("setup_muse.py", "c.json", "--gpus", "0,1", check=lambda c: {})
            self.assertEqual(ran, [False, ("setup_muse.py", "--engine", str(H.Q.part_exe("engine")), "--gpus", "0,1")])


if __name__ == "__main__":
    unittest.main()
