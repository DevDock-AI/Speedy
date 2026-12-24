"""SPEEDY_DRAFT_STATS_LOG: one line per reply, on every route, and never in a reply's way (no GPU or model pack).

    python -m unittest serve.test_draft_stats -v
"""
import errno
import json
import os
import socket
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import draft_stats
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, Service, SpeedyEngine, request_stats, request_timings, serve
from serve.test_request_accounting import ClockedThinkingEngine


# 0.7.0: SPEEDY_ENGINE_DIED_RETRY is on by default; these tests check the path without the retry (it has its own tests
# in test_engine_died_retry.py), so they pin it off.
_DIED_RETRY_OFF = __import__("unittest.mock").mock.patch.dict(__import__("os").environ, {"SPEEDY_ENGINE_DIED_RETRY": "0"})


def setUpModule():
    _DIED_RETRY_OFF.start()


def tearDownModule():
    _DIED_RETRY_OFF.stop()


SECRET = "PROMPT-SECRET-7731"
KEY = "sk-test-key-5512"


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x]


class SlowEngine(ClockedThinkingEngine):
    """One pass; a token every `delay` s, so a client can leave in the middle."""
    delay = 0.0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        inner = super().generate(ids, max_new, sampling, cancel, embeddings)
        try:
            for t in inner:
                if self.delay:
                    time.sleep(self.delay)
                yield t
        finally:
            inner.close()   # closing this closes the clocked pass now (its `last`), as the server's own wrappers do:
            #                 Python 3.12.3 (Ubuntu 24.04) does not finalize the dropped inner generator before the reply


class Base(unittest.TestCase):
    CFG = {"args": ["--spec", "4", "--spec-min-p", "0.5", "--pipeline-windows", "2", "--mtp", "/some/dir/rt-x", "--native",
                    "/some/dir/model.gguf"], "draft_vocab": "en", "env": {"SPEEDY_PIPELINE_PENALTIES": "1", "OTHER_KEY": KEY}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "d", "stats.jsonl")

    def start(self, engine=SlowEngine, log=True):
        tok = ByteTokenizer()
        self.engine = engine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        if log:
            self.svc.draft_stats = draft_stats.DraftStatsLog(self.path, draft_stats.describe(self.CFG))
        httpd = serve(self.svc, port=0)
        self.port = httpd.server_address[1]
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                                      "Authorization": "Bearer " + KEY})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode()

    def body(self, path, **kw):
        if path == "/v1/responses":
            return {"model": "m", "input": SECRET, "max_output_tokens": 400, **kw}
        return {"model": "m", "messages": [{"role": "user", "content": SECRET}], "max_tokens": 400, **kw}

    def flushed(self):
        self.assertTrue(self.svc.draft_stats.flush(5))
        return rows(self.path)


class Routes(Base):
    def test_every_route_streamed_or_not_gives_the_timings_it_answered(self):
        self.start()
        want = []
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            for stream in (False, True):
                raw = self.post(path, self.body(path, stream=stream))
                objs = [json.loads(x[6:]) for x in raw.splitlines() if x.startswith("data: {")] if stream else [json.loads(raw)]
                t = [o.get("timings") or (o.get("response") or {}).get("timings") for o in objs]
                t = [x for x in t if x]
                self.assertTrue(t, (path, stream))
                want.append((path, t[-1]))
                self.engine.attempts = 0
        got = self.flushed()
        self.assertEqual(len(got), 6)
        for (path, t), r in zip(want, got):
            self.assertEqual(r["route"], path)
            self.assertEqual((r["draft_n"], r["draft_n_accepted"]), (t["draft_n"], t["draft_n_accepted"]))
            self.assertEqual((r["draft_n"], r["draft_n_accepted"]), (18, 8))
            for k, v in r["timings"].items():
                self.assertEqual(v, t[k], k)
            self.assertEqual(r["output_tokens"], t["predicted_n"])
            self.assertEqual(r["cached_tokens"], 5)
            self.assertEqual(r["finish"], "stop")
            self.assertEqual(r["draft_scope"], "reply")
            self.assertEqual(r["dropped_before"], 0)
        self.assertEqual(len({r["id"] for r in got}), 6)

    def test_a_budget_continuation_is_one_line_with_both_passes_drafts(self):
        self.start()
        path = "/v1/chat/completions"
        t = json.loads(self.post(path, self.body(path, reasoning_budget_tokens=20)))["timings"]
        r, = self.flushed()
        self.assertEqual((r["passes"], r["draft_n"], r["draft_n_accepted"]), (2, 29, 15))
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (29, 15))

    def test_the_hash_joins_the_raw_ids_log_line(self):
        self.start()
        with mock.patch.dict(os.environ, {"SPEEDY_DEBUG": "1"}), mock.patch("builtins.print") as p:
            path = "/v1/chat/completions"
            self.post(path, self.body(path))
            r, = self.flushed()
        line = next(c.args[0] for c in p.call_args_list if c.args and str(c.args[0]).startswith("[speedy] raw ids: "))
        text = line.split("raw ids: ", 1)[1]
        self.assertEqual(r["ids_sha256"], __import__("hashlib").sha256(text.encode()).hexdigest())
        self.assertEqual(r["ids_n"], len(json.loads(text)))

    def test_no_text_no_keys_no_paths(self):
        self.start()
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            self.post(path, self.body(path, temperature=0.5, stop=["STOP-" + SECRET], seed=7))
            self.engine.attempts = 0
        got = self.flushed()
        raw = Path(self.path).read_text()
        for bad in (SECRET, KEY, "/some/dir", "step by step", "answer is", "PROMPT", "stop\": [", "logit_bias"):
            self.assertNotIn(bad, raw)
        self.assertEqual(got[0]["sampling"]["temperature"], 0.5)
        self.assertEqual(got[0]["drafter"], {"spec": "4", "spec_min_p": "0.5", "pipeline_windows": "2", "mtp": "rt-x",
                                             "draft_vocab": "en", "SPEEDY_PIPELINE_PENALTIES": "1"})

    def test_a_client_that_leaves_still_gets_its_line(self):
        self.start()
        self.engine.delay = 0.02
        for stream in (True, False):
            self.engine.attempts = 0
            s = socket.create_connection(("127.0.0.1", self.port))
            b = json.dumps(self.body("/v1/chat/completions", stream=stream)).encode()
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: "
                      + str(len(b)).encode() + b"\r\n\r\n" + b)
            time.sleep(0.8)
            s.close()
            end = time.time() + 15
            while time.time() < end and len(self.engine.done) < (1 if stream else 2):
                time.sleep(0.05)
            time.sleep(0.3)
        got = self.flushed()
        self.assertEqual(len(got), 2)
        for r in got:
            self.assertIn(r["finish"], ("cancel", "disconnect"))
            self.assertEqual((r["draft_n"], r["draft_n_accepted"]), (18, 8))
            self.assertGreater(r["output_tokens"], 0)
            self.assertLess(r["output_tokens"], 100)

    def test_an_engine_that_dies_without_figures_logs_no_invented_drafts(self):
        class Dies(ClockedThinkingEngine):
            def generate(self, *a, **k):
                yield 65
                raise EngineDied("gone")
        self.start(Dies)
        with self.assertRaises(Exception):
            self.post("/v1/chat/completions", self.body("/v1/chat/completions"))
        r, = self.flushed()
        self.assertEqual((r["finish"], r["draft_n"], r["draft_scope"], r["timings"]), ("error", None, None, None))

    def test_first_token_seats_and_no_tool_calls(self):
        self.start()
        self.post("/v1/chat/completions", self.body("/v1/chat/completions"))
        r, = self.flushed()
        self.assertGreaterEqual(r["first_token_s"], 0)
        self.assertEqual((r["schema"], r["seats"], r["seats_max"], r["tool_calls"], r["tool_calls_bad"], r["error"]),
                         (2, 1, 1, 0, 0, None))

    def test_tool_calls_read_and_not_read(self):
        call = "<tool_call>\n<function={}>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"

        class Calls(ClockedThinkingEngine):
            text = ""

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                yield from ("</think>\n\n" + self.text).encode()
                yield 257
        self.start(Calls)
        self.svc.undeclared_tool_calls = "text"
        path = "/v1/chat/completions"
        tools = [{"type": "function", "function": {"name": "find", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        for name in ("find", "nothing_of_that_name"):
            self.engine.text = call.format(name)
            self.post(path, self.body(path, tools=tools))
        good, bad = self.flushed()
        self.assertEqual((good["tool_calls"], good["tool_calls_bad"]), (1, 0))
        self.assertEqual((bad["tool_calls"], bad["tool_calls_bad"]), (0, 1))
        self.assertNotIn("nothing_of_that_name", Path(self.path).read_text())

    def test_a_broken_call_of_an_image_tool_leaves_no_text(self):
        self.start()
        fails = os.path.join(self.tmp.name, "fails.jsonl")
        parser, cancel = mock.Mock(schemas={}, unread_names=[]), threading.Event()
        with mock.patch.dict(os.environ, {"SPEEDY_TOOLCALL_FAIL_LOG": fails}), mock.patch("builtins.print") as p:
            for name in ("generate_image", "find"):
                text = f"<tool_call>\n<function={name}>\n<parameter=prompt>\n{SECRET}"
                self.svc._toolcall_failed("unrepaired", 1, text, parser, [1], 5, cancel)
                self.svc._repaired({"text": text}, name)
        self.assertEqual(len(rows(fails)), 1)
        self.assertNotIn("generate_image", Path(fails).read_text())
        self.assertNotIn(SECRET, str(p.call_args_list[0]))

    def test_a_request_that_fails_before_its_first_figures_has_a_line(self):
        self.start()
        with mock.patch.object(type(self.svc), "_run", side_effect=RuntimeError("PROMPT")):
            with self.assertRaises(Exception):
                self.post("/v1/chat/completions", self.body("/v1/chat/completions"))
        r, = self.flushed()
        self.assertEqual((r["finish"], r["error"], r["output_tokens"], r["timings"]), ("error", "RuntimeError", 0, None))
        self.assertNotIn("PROMPT", Path(self.path).read_text())

    def test_off_by_default(self):
        self.assertIsNone(draft_stats.from_env({}))
        self.start(log=False)
        path = "/v1/chat/completions"
        self.post(path, self.body(path))
        self.assertFalse(os.path.exists(self.path))


class NeverInTheWay(Base):
    def reply_ok(self):
        path = "/v1/chat/completions"
        self.engine.attempts = 0
        self.assertIn("timings", json.loads(self.post(path, self.body(path))))

    def test_disk_full(self):
        self.start()
        with mock.patch.object(draft_stats.os, "write", side_effect=OSError(errno.ENOSPC, "no space")):
            self.reply_ok()
            self.svc.draft_stats.flush(5)
        self.reply_ok()
        r, = self.flushed()
        self.assertEqual(r["dropped_before"], 1)

    def test_a_half_written_line_is_taken_back(self):
        self.start()
        real = os.write
        with mock.patch.object(draft_stats.os, "write", side_effect=lambda fd, b: real(fd, b[:10])):
            self.reply_ok()
            self.svc.draft_stats.flush(5)
        self.reply_ok()
        self.assertEqual(len(self.flushed()), 1)

    @unittest.skipUnless(os.path.exists("/dev/full"), "no /dev/full")
    def test_a_device_or_a_fifo_is_refused(self):
        os.makedirs(os.path.dirname(self.path))
        os.mkfifo(self.path)
        for p in (self.path, "/dev/full"):
            with mock.patch.object(draft_stats.DraftStatsLog, "_lock_file", return_value=None):
                log = draft_stats.DraftStatsLog(p)
                log.put({"id": "a"})
                self.assertTrue(log.flush(5))
                self.assertEqual(log.dropped, 1)

    def test_unwritable_paths(self):
        blocker = os.path.join(self.tmp.name, "file")
        Path(blocker).write_text("x")
        for bad in (os.path.join(blocker, "x.jsonl"), self.tmp.name, "/proc/nope/x.jsonl"):
            self.path = bad
            self.start()
            self.reply_ok()
            self.assertTrue(self.svc.draft_stats.flush(5))
            self.assertEqual(self.svc.draft_stats.dropped, 1, bad)

    def test_a_stalled_disk_does_not_hold_replies_and_the_queue_is_bounded(self):
        self.start()
        go = threading.Event()
        self.addCleanup(go.set)
        with mock.patch.object(draft_stats.DraftStatsLog, "_write", lambda *a: go.wait(20)):
            t0 = time.monotonic()
            self.reply_ok()
            self.reply_ok()
            for i in range(draft_stats.QUEUE_MAX + 50):
                self.svc.draft_stats.put({"id": i})
            self.assertLess(time.monotonic() - t0, 5)
            self.assertGreater(self.svc.draft_stats.dropped, 40)
            self.assertLessEqual(self.svc.draft_stats.q.qsize(), draft_stats.QUEUE_MAX)
            go.set()
            self.svc.draft_stats.flush(5)

    def test_put_that_fails_never_fails_the_reply(self):
        self.start()
        self.svc.draft_stats.put = mock.Mock(side_effect=RuntimeError("x"))
        self.reply_ok()
        self.svc.draft_stats.put.assert_called_once()

    def test_no_thread_can_be_started(self):
        log = draft_stats.DraftStatsLog(self.path)
        with mock.patch.object(draft_stats.threading, "Thread", side_effect=RuntimeError("can't start new thread")):
            log.put({"id": 1})
        self.assertEqual(log.dropped, 1)

    def test_a_record_that_cannot_be_built_is_dropped_and_the_next_one_written(self):
        log = draft_stats.DraftStatsLog(self.path)
        log.put({"id": object()})
        log.put({"id": "ok", "stats": {"drafts_offered": 3, "drafts_accepted": 2}})
        self.assertTrue(log.flush(5))
        self.assertEqual([r["id"] for r in rows(self.path)], ["ok"])


class File(Base):
    def test_two_logs_many_threads_whole_lines_only(self):
        logs = [draft_stats.DraftStatsLog(self.path), draft_stats.DraftStatsLog(self.path)]

        def work(k):
            for i in range(50):
                logs[k % 2].put({"id": f"{k}-{i}", "ids": list(range(500))})
                time.sleep(0.005)
        ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertTrue(all(x.flush(20) for x in logs))
        self.assertEqual(sum(x.dropped for x in logs), 0)
        self.assertEqual(len({r["id"] for r in rows(self.path)}), 400)

    def test_rotation_loses_nothing_up_to_keep(self):
        log = draft_stats.DraftStatsLog(self.path, max_bytes=2500, keep=3)
        for i in range(12):
            log.put({"id": i})
        self.assertTrue(log.flush(5))
        files = sorted(Path(self.path).parent.glob("stats.jsonl*"))
        data = [f for f in files if not f.name.endswith(".lock")]
        self.assertLessEqual(len(data), 4)
        self.assertTrue(all(f.stat().st_size <= 2500 for f in data))
        self.assertEqual(max(r["id"] for r in rows(self.path)), 11)
        ids = [r["id"] for f in data for r in rows(f)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(os.path.exists(self.path + ".1"))

    def test_a_line_cut_by_a_crash_does_not_spoil_the_next(self):
        os.makedirs(os.path.dirname(self.path))
        Path(self.path).write_text('{"id": "cut')
        log = draft_stats.DraftStatsLog(self.path)
        log.put({"id": "next"})
        self.assertTrue(log.flush(5))
        self.assertEqual(json.loads(Path(self.path).read_text().splitlines()[1])["id"], "next")

    @unittest.skipIf(os.name == "nt", "file modes")
    def test_the_file_is_private(self):
        log = draft_stats.DraftStatsLog(self.path)
        log.put({"id": 1})
        log.flush(5)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)

    def test_config_env_turns_it_on(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(draft_stats.ENV, None)
            log = draft_stats.from_env({"env": {draft_stats.ENV: self.path}})
        self.assertEqual(log.path, self.path)

    def test_the_engine_file_is_named_and_hashed(self):
        exe = os.path.join(self.tmp.name, "ed", "speedy")
        os.makedirs(os.path.dirname(exe))
        Path(exe).write_bytes(b"engine")
        log = draft_stats.DraftStatsLog(self.path, draft_stats.describe({"exe": exe}))
        log.put({"id": 1})
        log.flush(5)
        e = rows(self.path)[0]["engine"]
        self.assertEqual((e["name"], e["sha256"][:8]), ("ed/speedy", __import__("hashlib").sha256(b"engine").hexdigest()[:8]))

    def test_batch_slots_are_marked(self):
        log = draft_stats.DraftStatsLog(self.path)
        log.put({"id": 1, "batch": True, "stats": {"drafts_offered": 0, "drafts_accepted": 0}})
        log.flush(5)
        self.assertEqual(rows(self.path)[0]["draft_scope"], "admission_only")

    def test_a_batch_slot_whose_engine_names_its_drafts(self):
        log = draft_stats.DraftStatsLog(self.path)
        log.put({"id": 1, "batch": True, "stats": {"drafts_offered": 9, "drafts_accepted": 4, "drafts_whole": True, "steps": 5,
                                                   "offered_at": [5, 4], "taken_at": [3, 1]}})
        log.flush(5)
        r, = rows(self.path)
        self.assertEqual((r["draft_scope"], r["draft_n"], r["engine_done"]["steps"], r["engine_done"]["taken_at"]), ("reply", 9, 5, [3, 1]))


class SlotDoneLine(unittest.TestCase):
    def slot(self, line):
        e = SpeedyEngine.__new__(SpeedyEngine)
        e.last = {"generated": 1, "finish": "length", "decode_ms": 0.0, "drafts_offered": 0, "drafts_accepted": 0}
        e._apply_bdone(line.split())
        return e.last

    def test_an_engine_that_names_nothing(self):
        d = self.slot("BDONE 2 30 stop 500.0")
        self.assertEqual((d["generated"], d["finish"], d["drafts_offered"]), (30, "stop", 0))
        self.assertNotIn("drafts_whole", d)

    def test_named_counts(self):
        d = self.slot("BDONE 2 30 stop 500.0 read=12.5 steps=11 rows=44 tree_steps=6 drafts=33:19 lookup=8:5 hits=90 lookups=100 "
                      "offered_at=11,11,11 taken_at=9,6,4 new=1 rows=x drafts=7")
        self.assertEqual([d[k] for k in ("steps", "rows", "tree_steps", "drafts_offered", "drafts_accepted", "lookup_offered",
                                         "lookup_accepted", "hits", "lookups")], [11, 44, 6, 33, 19, 8, 5, 90, 100])
        self.assertEqual((d["offered_at"], d["taken_at"], d["drafts_whole"]), ([11, 11, 11], [9, 6, 4], True))
        self.assertNotIn("new", d)

    def test_a_solo_reply_of_a_server_with_seats(self):
        """Its counts stand on the DONE line: the whole reply's, not an admission's."""
        c = draft_stats.named_counts("steps=11 drafts=33:19 lookup=8:5 rows=44".split())
        self.assertEqual((c["drafts_offered"], c["drafts_whole"]), (33, True))
        self.assertEqual(draft_stats.named_counts([]), {})

    def test_two_passes_are_added(self):
        a = self.slot("BDONE 2 30 stop 500.0 steps=11 drafts=33:19 taken_at=9,6,4")
        b = self.slot("BDONE 2 10 stop 100.0 steps=4 drafts=8:5 taken_at=3,2,0,1")
        r = request_stats([a, b])
        self.assertEqual((r["steps"], r["drafts_offered"], r["taken_at"], r["generated"]), (15, 41, [12, 8, 4, 1], 40))


class DoneLine(unittest.TestCase):
    BASE = "DONE 30 100 10.0 500.0 stop 12 20 60 5 9 1 2 0.5 40 3"

    def parse(self, line):
        e = SpeedyEngine.__new__(SpeedyEngine)
        e._parse_done(line)
        return e.last

    def test_without_lookup_chain(self):
        d = self.parse(self.BASE + " chunk=16 experts_streamed=4")
        self.assertEqual((d["drafts_accepted"], d["drafts_offered"], d["chunk"]), (12, 20, 16))
        self.assertNotIn("windows", d)

    def test_with_lookup_chain_the_counts_by_source(self):
        d = self.parse(self.BASE + " 2 3 4 6 18 chunk=16 experts_streamed=4")
        self.assertEqual([d[k] for k in ("lookup_accepted", "lookup_offered", "suffix_accepted", "suffix_offered", "windows")],
                         [2, 3, 4, 6, 18])
        self.assertEqual(request_stats([d, d])["windows"], 36)
        self.assertEqual(request_timings(100, 30, d)["draft_n"], 20)


if __name__ == "__main__":
    unittest.main()
