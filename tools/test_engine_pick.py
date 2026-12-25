"""Which engine runs Qwen4 where, and setup's part in it: both configs, the start check, the way back. Mocked: no GPU, no network, no model.
python -m unittest tools.test_engine_pick"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import core_check as C  # noqa: E402
import engine_pick as E  # noqa: E402
import setup  # noqa: E402
import setup_qwen4 as sq  # noqa: E402

BOTH = [(19.6, 8.6), (9.7, 8.6)]
PCS = ([8], [10], [12], [16], [20], [24], [32], [8, 8], [12, 12], [16, 16], [24, 24], [32, 32], [24, 8], [32, 16], [12, 12, 12], [24, 24, 24, 24])


FAKE_SERVER = '''
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port, how = int(sys.argv[1]), sys.argv[2]
if how == "dies":
    sys.exit("[fastcore] not enough graphics memory")
if how == "hangs":
    time.sleep(60)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def answer(self, d):
        b = json.dumps(d).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.answer({"loaded": True})
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]
        a = next((v for k, v in {"17 * 23": "391", "planet": "Jupiter", "stone": "enots", "len(": "3"}.items() if k in q), "code")
        n = 500
        self.answer({"choices": [{"message": {"content": "no" if how == "wrong" else a}}],
                     "timings": {"predicted_n": n, "predicted_ms": n * 1000 / (float(how) if how.isdigit() else 100)}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def rows():
    """Every PC of the comparison between the program's rule and the one here: 1 to 4 cards, RAM, systems, bits."""
    sizes = (6, 7.3, 7.4, 8, 9.5, 9.7, 11.6, 12, 13.9, 14, 15.6, 16, 19.4, 19.6, 20, 23.6, 24, 31.5, 47.5, 95)
    sets = [[], *([a] for a in sizes), *([a, b] for a in sizes for b in sizes), *([a, a, b] for a in sizes for b in sizes), *([a, b, 8] for a in sizes for b in sizes),
            *([a, a, b, b] for a in sizes for b in sizes)]
    for s in sets:
        for caps in ((8.6,), (8.9, 8.6), (7.5,), (8.6, 7.5), (0.0,), (12.0,)):
            yield [(v, caps[i % len(caps)]) for i, v in enumerate(s)]


@unittest.skipUnless(os.environ.get("SPEEDY_PLANS_TEST"), "SPEEDY_PLANS_TEST: the folder of fastcore_plans_test")
class TheProgramsRule(unittest.TestCase):
    """The rule in the program (setup_rule.h) and the numbers here give the same picks."""
    def answers(self, exe, pcs):
        text = "\n".join(json.dumps(p) for p in pcs) + "\n"
        r = subprocess.run([str(Path(os.environ["SPEEDY_PLANS_TEST"]) / exe), "--answers"], input=text, capture_output=True, text=True)
        return [json.loads(x)["setup"] for x in r.stdout.splitlines()]

    @staticmethod
    def pc(cards, system, ram, **wishes):
        return {"system": system, "cards": [{"total": v * 2 ** 30, "generation": c} for v, c in cards], "ram": {"total": ram * 2 ** 30}, "wishes": wishes}

    def test_qwen4(self):
        E._PROGRAM = None
        asked = [(c, s, r, b) for c in rows() for s, rams in (("linux", (0.0, 15.4, 21.0, 25.5, 31.0, 62.6, 125.0)), ("windows", (62.6,)), ("darwin", (62.6,))) for r in rams for b in (4, 6)]
        got = self.answers("fastcore_plans_test", [self.pc(c, s, r, bits=b) for c, s, r, b in asked])
        self.assertEqual(len(got), len(asked))
        for (c, s, r, b), a in zip(asked, got):
            pick, plan = E.pick_engine("qwen4", "Q4_K_XL", c, s, r, b), E.new_core_plan(c, b)
            want = (*pick, E.can_run("qwen4", "Q4_K_XL", s, c, r, b), *(plan or ([], 0, "", 0.0, False)))
            self.assertEqual((a["engine"], a["why"], a["cannot"], a["cards"], a["context"], ",".join(f"{x:.2f}" for x in a["split"]), a["measured"]), want[:6] + want[7:], (c, s, r, b))
            self.assertAlmostEqual(a["in_ram"], want[6], delta=1)      # bytes (Python adds floats more exactly)
        print(f"{len(asked)} PCs, the same picks", file=sys.stderr)

    def test_qwen38(self):
        E._PROGRAM = None
        asked = [(q, n, c, s, r) for c in rows() for q in ("UD-Q4_K_XL", "UD-Q5_K_XL") for n in (0, 131072, 229376, 262144) for s in ("linux", "windows") for r in (0.0, 62.6, 88.0, 125.0)]
        got = self.answers("fastcore_plans_qwen38_test", [self.pc(c, s, r, quant=q, **({"max-context": n} if n else {})) for q, n, c, s, r in asked])
        self.assertEqual(len(got), len(asked))
        for (q, n, c, s, r), a in zip(asked, got):
            self.assertEqual(a["cannot"], E.flash_next_no(q, n, c, s, r), (q, n, c, s, r))
        print(f"{len(asked)} PCs, the same answers", file=sys.stderr)


class AskingTheProgram(unittest.TestCase):
    def tearDown(self):
        E.use_program("/nonexistent")

    def program(self, d, plan: str, answer: str):
        p = Path(d) / "speedy"
        p.write_text(f"#!/bin/sh\nif [ \"$1\" = --engines ]; then echo 'parts: fastcore'; echo '{plan}'; exit 0; fi\necho '{answer}'\n")
        p.chmod(0o755)
        return p

    @unittest.skipIf(os.name == "nt", "a shell script")
    def test_new_old_and_broken(self):
        setup_says = {"engine": "new", "why": "says the program", "cannot": "", "cards": [1, 0], "context": 4096, "split": [0.625, 0.375], "in_ram": 1.0, "measured": False}
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(E.use_program(self.program(d, "plan: qwen4 qwen38", json.dumps({"setup": setup_says}))))
            self.assertEqual(E.new_core_plan(BOTH), E.Plan([1, 0], 4096, "0.62,0.38", 1.0, False))
            self.assertEqual(E.pick_engine("qwen4", "Q4_K_XL", BOTH), E.Pick("new", "says the program"))
            self.assertFalse(E.use_program(self.program(d, "", "{}")))                      # an older program: today's rule
            self.assertEqual(E.new_core_plan(BOTH).context, 1048576)
            self.assertTrue(E.use_program(self.program(d, "plan: qwen4 qwen38", "nonsense")))
            self.assertEqual(E.new_core_plan(BOTH).context, 1048576)
        self.assertFalse(E.use_program("/nonexistent"))


class Table(unittest.TestCase):
    def test_every_row(self):
        for model, quant, cards, system, ram, want in (
                ("qwen4", "Q4_K_XL", BOTH, "linux", 125.0, "new"),
                ("qwen4", "Q4_K_XL", BOTH[::-1], "linux", 62.6, "new"),                  # 64 GB, the cards in any order
                ("qwen4", "Q4_K_XL", [(23.6, 8.6), (23.6, 8.6)], "linux", 125.0, "new"),
                ("qwen4", "Q4_K_XL", BOTH, "linux", 0.0, "new"),                         # RAM not known
                ("qwen4", "Q4_K_XL", BOTH, "linux", 31.0, "new"),
                ("qwen4", "Q4_K_XL", BOTH, "linux", 15.4, "new"),                        # 16 GB: the rest of the experts stays on the SSD
                ("qwen4", "Q4_K_XL", BOTH, "linux", 12.0, "old"),
                ("qwen4", "Q4_K_XL", BOTH, "windows", 125.0, "old"),
                ("qwen4", "Q4_K_XL", BOTH, "darwin", 125.0, "old"),
                *(("qwen4", "Q4_K_XL", [(v * 0.98, c) for v in pc], "linux", 62.6, "new")
                  for c in (8.6, 8.9, 12.0) for pc in PCS),
                *(("qwen4", "Q4_K_XL", [(v * 0.98, 7.5) for v in pc], "linux", 62.6, "old") for pc in PCS),     # RTX 20
                ("qwen4", "Q4_K_XL", [(23.6, 8.6), (10.8, 7.5)], "linux", 62.6, "old"),
                ("qwen4", "Q4_K_XL", [(8.0, 8.9)], "linux", 31.2, "new"),
                ("qwen4", "Q4_K_XL", [(11.99, 8.9)], "linux", 31.2, "new"),
                ("qwen4", "Q4_K_XL", [(5.9, 8.6)], "linux", 125.0, "old"),
                ("qwen4", "Q4_K_XL", [(23.6, 6.1)], "linux", 125.0, "old"),              # GTX 10
                ("qwen4", "Q4_K_XL", [], "linux", 125.0, "old"),
                *(("qwen4", q, BOTH, "linux", 125.0, "old") for q in ("Q3_K_XL", "Q2_K_XL", "Q6_K", "Q8_0", "orca", "gguf")),
                *((m, "Q4_K_XL", BOTH, "linux", 125.0, "old") for m in ("qwen", "swift", "inkling", "deepseek41", "glm53", "mistral5"))):
            pick = E.pick_engine(model, quant, cards, system, ram)
            self.assertEqual(pick.engine, want, (model, quant, cards, system, ram))
            self.assertTrue(pick.why)

    def test_check_uses_the_same_table(self):
        cards = [{"vram_gb": 9.7, "arch": "86"}, {"vram_gb": 19.6, "arch": "86"}]
        with mock.patch.object(setup, "WIN", False), mock.patch.object(setup.sys, "platform", "linux"), \
                mock.patch.object(setup, "qwen4_installed", return_value=[]):
            self.assertIn("the new core", setup.qwen4_engine_line(cards, 125.0))
            self.assertIn("the new core", setup.qwen4_engine_line(cards[1:], 125.0))
            self.assertIn("the new core", setup.qwen4_engine_line([{"vram_gb": 23.6, "arch": "89"}], 125.0))
            self.assertIn("the one of the earlier releases", setup.qwen4_engine_line(cards[:1], 11.4))

    def test_the_plan(self):
        for pc, cards, context, split in (
                ([24], [0], 262144, ""), ([32], [0], 262144, ""), ([8], [0], 131072, ""), ([10, 20], [1, 0], 1048576, ""),
                ([24, 24], [0, 1], 1048576, ""), ([32, 32], [0, 1], 1048576, ""), ([16, 16], [0, 1], 262144, ""),
                ([24, 16], [0, 1], 524288, "0.70,0.30"), ([20, 10, 10], [0, 1], 1048576, ""), ([24, 24, 24], [0, 1], 1048576, ""),
                ([16, 16, 16], [0, 1, 2], 524288, ""), ([12] * 6, [0, 1, 2], 262144, "")):
            plan = E.new_core_plan([(v * 0.98, 8.9) for v in pc])
            self.assertEqual((plan.cards, plan.context, plan.split), (cards, context, split), pc)
        self.assertEqual(E.new_core_plan([(2.0, 6.1), (23.6, 8.9)]).cards, [1])

    def test_small_single_cards(self):
        for v, small in ((8, True), (10, True), (16, True), (20, True), (24, True), (32, False)):
            cards = [(v * 0.98, 8.9)]
            plan = E.new_core_plan(cards)
            self.assertEqual((E.pick_engine("qwen4", "Q4_K_XL", cards, "linux", 62.6).engine, bool(E.open_share(plan)), bool(E.fast_4bit_hint(cards))), ("new", small, small), v)
            self.assertEqual(E.open_share(plan, 4), "")
        self.assertEqual(E.open_share(E.new_core_plan(BOTH)), "")
        for gib, on in ((8, True), (12, True), (16, True), (20, False), (24, False), (32, False)):
            one = E.new_core_plan([(gib, 86)])
            self.assertEqual((bool(E.draft_rule(one)), E.draft_rule(one, 4)), (on, {}), gib)
            self.assertEqual((bool(E.processor_helps(one)), E.processor_helps(one, 4)), (on, {}), gib)
            self.assertEqual("SPEEDY_FC_MTP_CONF_FIRST" in E.draft_rule(one), gib == 12, gib)
        self.assertEqual(E.draft_rule(E.new_core_plan(BOTH)), {})
        self.assertEqual(E.processor_helps(E.new_core_plan(BOTH)), {})
        self.assertEqual(E.fast_4bit_hint(BOTH), "")
        self.assertEqual([bool(E.fast_4bit_hint([(v * 0.98, 8.9)], ram)) for v, ram in ((8, 62.6), (12, 62.6), (12, 31.2), (16, 62.6), (20, 62.6))],
                         [False, False, True, True, True])

    def test_expert_bits(self):
        allowed = tuple((upto, bits, True) for upto, bits, _ in E.BITS_BY_SIZE)
        one_row = tuple((upto, bits, ok or upto == 21) for upto, bits, ok in E.BITS_BY_SIZE)
        for pc in PCS:
            cards = [(v * 0.98, 8.9) for v in pc]
            self.assertEqual(E.expert_bits(cards), 6, pc)                                  # the tests have allowed nothing yet
            small = len(pc) == 1 and pc[0] < 24
            self.assertEqual(E.expert_bits(cards, table=allowed), 4 if small else 6, pc)
            self.assertEqual(E.expert_bits(cards, table=one_row), 4 if pc == [20] else 6, pc)
            for asked in (4, 6):
                self.assertEqual(E.expert_bits(cards, asked), asked, pc)
                self.assertEqual(E.expert_bits(cards, asked, allowed), asked, pc)
        self.assertEqual(E.expert_bits([(20.0, 8.6)], table=allowed), 4)                   # its full size too
        self.assertEqual(E.expert_bits([(2.0, 6.1), (19.6, 8.6)], table=allowed), 4)       # the old display card does not count
        self.assertEqual(E.expert_bits([], table=allowed), 6)

    @unittest.skipUnless(shutil.which("g++"), "no C++ compiler")
    def test_the_same_sizes_as_the_program(self):
        """The bytes a card needs beside the experts, against src/fastcore/include/speedy/fastcore/pp_plan.h."""
        with tempfile.TemporaryDirectory() as t:
            src = Path(t, "p.cpp")
            src.write_text('#define FC_MODEL Qwen4_35B\n#include "speedy/fastcore/pp_plan.h"\n#include <cstdio>\nint main() { for (int n : {1, 2, 3}) '
                           'for (long long c : {1048576LL, 262144LL, 131072LL}) printf("%.0f\\n", fc_stages::tp_fixed_real(n, 1, c)); }\n')
            subprocess.run(["g++", "-std=c++20", f"-I{ROOT / 'src' / 'fastcore' / 'include'}", f"-I{ROOT / 'src' / 'fastcore'}", str(src), "-o", t + "/p"], check=True)
            real = [float(x) for x in subprocess.run([t + "/p"], capture_output=True, text=True, check=True).stdout.split()]
        ours = [E._fixed(n, c) for n in (1, 2, 3) for c in (1048576, 262144, 131072)]
        for a, b in zip(ours, real, strict=True):
            self.assertLess(abs(a - b) / b, 0.02)


GOOD = C.Run("", 20.0, (True,) * 4, 114.0)


class Check(unittest.TestCase):
    def test_judge(self):
        old = GOOD._replace(speed=166.0)
        v = C.judge(GOOD, old)                              # slower than the other one: the new core stays all the same
        self.assertTrue(v.new)
        self.assertIn("114 tokens/s", v.why)
        self.assertTrue(C.judge(GOOD._replace(speed=300.0), old).new)
        wrong = (True, False, True, True)
        self.assertFalse(C.judge(GOOD._replace(right=wrong, speed=300.0), old).new)
        self.assertTrue(C.judge(GOOD._replace(right=wrong, speed=300.0), old._replace(right=wrong)).new)   # both wrong: not the core
        self.assertFalse(C.judge(C.Run("no memory", 3.0, (False,) * 4, 0.0), old).new)
        self.assertTrue(C.judge(GOOD, C.Run("no memory", 3.0, (False,) * 4, 0.0)).new)
        self.assertFalse(C.judge(GOOD._replace(right=(True, False, False, True)), None).new)

    def test_against_a_server(self):
        """The real run() against a small server that answers as the engine would."""
        with tempfile.TemporaryDirectory() as t:
            fake = Path(t, "fake.py")
            fake.write_text(FAKE_SERVER)
            def command(cfg, port):
                return [sys.executable, str(fake), str(port), json.loads(cfg.read_text())["how"]]
            def cfg(how):
                p = Path(t, how + ".json")
                p.write_text(json.dumps({"how": how, "log": str(Path(t, how + ".log"))}))
                return p
            fast, slow = C.run(cfg("300"), 30, command=command), C.run(cfg("100"), 30, command=command)
            self.assertEqual((fast.failed, fast.right, round(fast.speed), round(slow.speed)), ("", (True,) * 4, 300, 100))
            self.assertEqual(C.run(cfg("wrong"), 30, command=command).right, (False,) * 4)
            self.assertIn("not enough graphics memory", C.run(cfg("dies"), 30, command=command).failed)
            self.assertIn("not ready after", C.run(cfg("hangs"), 1, command=command).failed)
            self.assertIn("used: the engine of the earlier releases", C.report(*C.compare(
                cfg("wrong"), cfg("300"), runner=lambda c, s: C.run(c, s, command=command))))


    def test_the_earlier_engine_has_less_time_to_start(self):
        """It hung while loading on a rented 96 GB card: that must not hold setup for 15 minutes, and the new core stays."""
        for up, want in ((20.0, 180), (100.0, 300.0), (400.0, 900)):
            got = []
            def runner(c, s):
                got.append(s)
                return GOOD._replace(start_s=up, right=(True, False, True, True)) if c == "new" else C.Run("it was not ready", s, (False,) * 4, 0.0)
            v, _, old = C.compare("new", "old", runner=runner)
            self.assertEqual((got, v.new, bool(old.failed)), ([900, want], True, True))


class Presets(unittest.TestCase):
    def test_public_and_complete(self):
        for path in (sq.PRESET_NEW, sq.PRESET_NEW_4X):
            text = path.read_text(encoding="utf-8")
            for bad in ("/srv/", "/root/", "/mnt/", "GPU-", "CHAT_LOG", "STATS_LOG", "FAIL_LOG", "private"):
                self.assertNotIn(bad, text, path.name)
            c, old = json.loads(text), json.loads(sq.PRESET.read_text(encoding="utf-8"))
            self.assertEqual(c["args"][:2], ["--engine", "fastcore"])
            self.assertEqual(c["env"]["SPEEDY_FC_EXPERT_BITS"], "6")
            self.assertNotIn("--split", c["args"])
            for same in ("exe", "tokenizer", "sampling", "vision", "reasoning_budget_tokens"):
                self.assertEqual(c[same], old[same], same)
            self.assertTrue(Path(c["env"]["SPEEDY_FC_AUX"].replace("<SPEEDY_DIR>", str(ROOT)), "token_rank.bin").is_file())
            self.assertIn("<MODELS_DIR>/qwen4-35b-a3b/" + sq.DFLASH_FILE[0], c["args"])


@unittest.skipUnless(sys.platform.startswith("linux"), "the new core is on Linux only")
class Installer(unittest.TestCase):
    """main() with every download, build and tool mocked, and an engine that is a shell script."""

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name).resolve()
        self.engine = self.d / "speedy"
        self.behave("exit 9")
        self.runs = {True: GOOD._replace(speed=300.0), False: GOOD._replace(speed=227.0)}      # what the test on the PC finds: new, old
        self.got, self.ran = [], []

    def behave(self, serve: str, engines: str = "qwen4_35b, fastcore"):
        self.engine.write_text(f'#!/bin/sh\nif [ "$1" = --engines ]; then echo "{engines}"; exit 0; fi\n{serve}\n')
        self.engine.chmod(0o755)

    def main(self, *argv, cards=(("a", 19.6), ("b", 9.7)), cap=8.6, used=0):
        said = io.StringIO()
        caps = lambda cs: [(v, cap) for _, v in cs]
        with mock.patch.object(sq, "ROOT", self.d), mock.patch.object(sq, "gpu_list", lambda: list(cards)), \
                mock.patch.object(sq, "card_caps", caps), mock.patch.object(sq, "ram_gib", lambda: 125.0), \
                mock.patch.object(sq, "driver_version", lambda: 610), mock.patch.object(sq, "compute_caps", lambda: [cap]), \
                mock.patch.object(sq, "need_disk_gb", lambda *a: 0), mock.patch.object(sq, "refresh", lambda *a, **k: True), \
                mock.patch.object(sq, "download", lambda url, dst, *a: self.got.append((url, a[:2]))), \
                mock.patch.object(sq, "get_llama_cpp", lambda dry: self.d), mock.patch.object(sq, "run", lambda cmd, *a: self.ran.append(cmd)), \
                mock.patch.object(sq, "used_mib", lambda u: dict.fromkeys(u, used)), \
                mock.patch.object(C, "run", lambda cfg, *a, **k: self.runs["fastcore" in cfg.read_text()]), \
                mock.patch.object(sq, "PRESET", ROOT / sq.PRESET.relative_to(ROOT)), redirect_stdout(said), redirect_stderr(said):
            # the message names the preset relative to ROOT
            with mock.patch.object(Path, "relative_to", lambda p, *a: Path(p.name)):
                sq.main(["--engine", str(self.engine), "--models-dir", str(self.d / "m"), *argv])
        return said.getvalue()

    def installed(self):
        with mock.patch.object(setup, "ROOT", self.d):
            return [p.name for p in setup.qwen4_installed()]

    def test_the_new_core_with_the_old_config_beside_it(self):
        said = self.main()
        self.assertEqual(self.installed(), [sq.PRESET_NEW.name, sq.PRESET.name])       # the first is the one ./setup.sh starts
        self.assertIn("tested on this PC: 4 of 4 test questions right, 300 tokens/s", said)
        self.assertIn("used: the new core", (self.d / "configs" / "mine" / sq.CHECK_FILE).read_text())
        self.assertIn((f"https://huggingface.co/{sq.DFLASH_REPO}/resolve/{sq.DFLASH_REV}/model.safetensors", sq.DFLASH_FILE[1:]), self.got)
        self.assertNotIn("<", (self.d / "configs" / "mine" / sq.PRESET_NEW.name).read_text())
        # both cards, the bigger one first: with one of them it still starts, at a third of the speed
        self.assertEqual(json.loads((self.d / "configs" / "mine" / sq.PRESET_NEW.name).read_text())["env"]["CUDA_VISIBLE_DEVICES"], "a,b")
        # ... and one word goes back, without a download
        with mock.patch.object(setup, "ROOT", self.d):
            self.assertEqual(setup.switch_qwen4_core("old").name, sq.PRESET.name)
            self.assertEqual(self.installed()[0], sq.PRESET.name)
            self.assertEqual(setup.qwen4_running_core(), "; installed now: the engine of the earlier releases")
            self.assertEqual(setup.switch_qwen4_core("new").name, sq.PRESET_NEW.name)
            self.assertEqual(self.installed()[0], sq.PRESET_NEW.name)
            self.assertEqual(setup.qwen4_running_core(), "; installed now: the new core")

    def test_adding_it_keeps_the_config_you_have(self):
        self.main("--core", "old")
        old = self.d / "configs" / "mine" / sq.PRESET.name
        old.write_text(old.read_text().replace('"port": 8080', '"port": 9000'))
        mine = old.read_bytes()
        self.main("--core", "new")
        self.assertEqual(old.read_bytes(), mine)
        self.assertEqual(self.installed(), [sq.PRESET_NEW.name, sq.PRESET.name])

    def test_every_family_and_card_count(self):
        for cap in (8.6, 8.9, 12.0):
            for cards, name in (((("a", 23.6),), "256k-1gpu"), ((("a", 31.5),), "256k-1gpu"), ((("a", 23.6), ("b", 23.6)), "1m-20g10"),
                                ((("a", 15.6), ("b", 15.6)), "256k-2gpu"), ((("a", 15.6), ("b", 15.6), ("c", 15.6)), "512k-3gpu")):
                self.main(cards=cards, cap=cap)
                self.assertEqual(self.installed()[0], f"strata-qwen4-35b-a3b-{name}-vision-fastcore.json", (cap, cards))

    def test_slower_or_wrong_here(self):
        self.runs[True], self.runs[False] = GOOD, GOOD._replace(speed=166.0)
        self.main()
        self.assertEqual(self.installed()[0], sq.PRESET_NEW.name)     # slower is no reason for the other engine
        self.main(cards=(("a", 19.6),))                               # one small card too, with the room that follows the chat
        cfg = json.loads((self.d / "configs" / "mine" / self.installed()[0]).read_text())
        self.assertEqual((cfg["args"][:2], cfg["env"]["SPEEDY_FC_EXPERT_BITS"], cfg["env"]["SPEEDY_FC_EC_OPEN"]), (["--engine", "fastcore"], "6", "0.75"))
        self.runs[True] = GOOD._replace(speed=300.0, right=(False,) * 4)
        self.assertIn("answered a test question wrong", self.main())
        self.assertEqual(self.installed()[0], sq.PRESET.name)

    def test_fast_4bit(self):
        self.runs[True] = GOOD._replace(speed=275.0)
        self.main("--fast-4bit", cards=(("a", 19.6),))
        cfg = self.d / "configs" / "mine" / self.installed()[0]
        self.assertTrue(cfg.name.endswith("-fastcore-4bit.json"))
        self.assertEqual(json.loads(cfg.read_text())["env"]["SPEEDY_FC_EXPERT_BITS"], "4")

    def test_not_tested(self):
        self.assertIn("was not tested here", self.main("--no-start-check"))
        self.assertEqual(self.installed()[0], sq.PRESET_NEW.name)
        self.main("--no-start-check", cards=(("a", 11.8),))
        self.assertIn("fastcore", self.installed()[0])

    def test_it_does_not_start(self):
        self.runs[True] = C.Run("[fastcore] not enough graphics memory", 3.0, (False,) * 4, 0.0)
        said = self.main()
        self.assertIn("did not work on this PC: [fastcore] not enough graphics memory", said)
        self.assertEqual(self.installed()[0], sq.PRESET.name)
        self.assertIn(f"--config {self.d / 'configs' / 'mine' / sq.PRESET.name}", said)

    def test_cards_in_use(self):
        self.assertIn("a card is in use by another program", self.main(used=9000))
        self.assertEqual(self.installed()[0], sq.PRESET_NEW.name)

    def test_an_engine_without_it(self):
        self.behave("exit 9", "qwen4_35b")
        self.assertIn("has no new core", self.main())
        self.assertEqual(self.installed(), [sq.PRESET.name])

    def test_core_old_and_other_cards_are_as_before(self):
        for argv, kw in ((("--core", "old"), {}), ((), {"cap": 6.1}), (("--generate",), {})):
            self.got.clear()
            self.assertIn("the one of the earlier releases", self.main(*argv, **kw))
            self.assertFalse(any("fastcore" in n for n in self.installed()))
            self.assertFalse(any(sq.DFLASH_REPO in u for u, _ in self.got))

    def test_four_chats(self):
        self.main("--context", "4x256k")
        cfg = json.loads((self.d / "configs" / "mine" / sq.PRESET_NEW_4X.name).read_text())
        self.assertEqual(cfg["args"][-4:], ["--batch", "4", "--chat-context", "262144"])
        with self.assertRaises(SystemExit):
            self.main("--context", "4x256k", "--core", "old")

    def test_core_new_on_one_card_and_where_it_cannot_run(self):
        self.main("--core", "new", cards=(("a", 19.6),))
        cfg = json.loads((self.d / "configs" / "mine" / self.installed()[0]).read_text())
        self.assertEqual((cfg["args"][cfg["args"].index("--max-context") + 1], cfg["env"]["CUDA_VISIBLE_DEVICES"]), ("262144", "a"))
        with self.assertRaises(SystemExit) as e:
            self.main("--core", "new", "--quant", "Q3_K_XL")
        self.assertIn("UD-Q4_K_XL only", str(e.exception))

    def test_an_update_changes_no_config(self):
        self.main("--core", "old")
        before = {p: p.read_bytes() for p in (self.d / "configs" / "mine").iterdir()}
        said = io.StringIO()
        with mock.patch.object(sq, "ROOT", self.d), mock.patch.object(sq, "gpu_list", lambda: [("a", 19.6), ("b", 9.7)]), \
                mock.patch.object(sq, "card_caps", lambda cs: [(v, 8.6) for _, v in cs]), mock.patch.object(sq, "ram_gib", lambda: 125.0), \
                mock.patch.object(sq, "used_parts", lambda: ({"engine"}, [])), mock.patch.object(sq, "part_current", lambda p: True), \
                redirect_stdout(said):
            sq.update_engine()
        self.assertEqual({p: p.read_bytes() for p in (self.d / "configs" / "mine").iterdir()}, before)
        self.assertIn("./setup.sh --core new", said.getvalue())


class Cards(unittest.TestCase):
    """nvidia-smi's answers for a PC with an old display card."""

    def smi(self, *rows):
        cols = {"index": 0, "uuid": 1, "memory.total": 2, "compute_cap": 3, "driver_version": 4}
        def run(cmd, **k):
            want = cmd[1].split("=")[1].split(",")
            return subprocess.CompletedProcess(cmd, 0, "\n".join(", ".join(str(r[cols[w]]) for w in want) for r in rows) + "\n", "")
        return mock.patch.object(sq.subprocess, "run", run)

    def test_an_old_display_card_does_not_count(self):
        with self.smi((0, "old", 2048, "6.1", "580.10"), (1, "new", 24564, "8.9", "580.10")):
            self.assertEqual(sq.cuda_arch(), "89")
            self.assertEqual([u for u, _ in sq.gpu_list()], ["new"])
            self.assertEqual(list(sq.gpu_table()), [1])
            sq.need_driver()
        with self.smi((0, "old", 8192, "6.1", "570.10")):
            self.assertEqual([u for u, _ in sq.gpu_list()], ["old"])     # only old ones: setup can still name them
            self.assertRaises(SystemExit, sq.need_driver)

    def test_two_families_take_the_older_program(self):
        with self.smi((0, "a", 24564, "8.9", "580"), (1, "b", 10240, "8.6", "580")):
            self.assertEqual(sq.cuda_arch(), "86")

    def test_container_limit(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(sq.container_gib(t), float("inf"))
            Path(t, "memory.max").write_text("max\n")
            self.assertEqual(sq.container_gib(t), float("inf"))
            Path(t, "memory.max").write_text(str(35 * 2 ** 30))
            self.assertEqual(sq.container_gib(t), 35)


if __name__ == "__main__":
    unittest.main()
