"""STRATA_CHAT_LOG_DIR: full local chat records (no GPU or model pack).

    python -m unittest serve.test_chat_log -v
"""
import errno
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import chat_log, draft_stats
from serve.server import ByteTokenizer
from serve.test_draft_stats import Base, rows

GH = "ghp_" + "a1B2" * 9


def segs(d):
    return sorted(str(p) for p in Path(d).glob("seg-*"))


def everything(d):
    return "".join(p.read_text() for s in segs(d) for p in Path(s).iterdir())


class OverHttp(Base):
    def begin(self, **kw):
        self.start()
        self.dir = os.path.join(self.tmp.name, "chats")
        self.svc.draft_stats.chat = chat_log.ChatLog(self.dir, self.svc.tok, ["server-own-key"], free_bytes=0, **kw)

    def records(self):
        self.assertTrue(self.svc.draft_stats.flush(10))
        return [r for s in segs(self.dir) for r in chat_log.load(s)]

    def test_every_route_rebuilds_and_joins_the_stats_line(self):
        self.begin()
        sent = []
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            for stream in (False, True):
                b = self.body(path, stream=stream, temperature=0.25)
                sent.append((path, b))
                self.post(path, b)
                self.engine.attempts = 0
        got, stats = self.records(), rows(self.path)
        self.assertEqual(len(got), 6)
        for (path, b), r, s, prompt in zip(sent, got, stats, self.engine.prompts):
            self.assertEqual((r["route"], r["request"], r["id"]), (path, b, s["id"]))
            self.assertEqual(r["prompt_ids"], prompt)
            self.assertEqual(draft_stats.ids_sha256(r["output_ids"]), s["ids_sha256"])
            self.assertIn("step by step", r["output"])          # the thinking is there
            self.assertIn("The answer is 4.", r["output"])
        self.assertNotIn("step by step", Path(self.path).read_text())   # the stats stay text-free
        self.assertNotIn("sk-test-key-5512", everything(self.dir))      # the transport's key was never seen

    def test_chat_failures_leave_the_reply_and_the_stats_line(self):
        self.begin()
        for what, err in ((chat_log.ChatLog, OSError(errno.ENOSPC, "no space")), (chat_log.ChatLog, MemoryError())):
            with mock.patch.object(what, "_append", side_effect=err):
                self.engine.attempts = 0
                self.post("/v1/chat/completions", self.body("/v1/chat/completions"))
                self.svc.draft_stats.flush(5)
        self.engine.attempts = 0
        self.post("/v1/chat/completions", self.body("/v1/chat/completions"))
        self.assertEqual(len(self.records()), 1)
        self.assertEqual(len(rows(self.path)), 3)
        self.assertEqual(self.svc.draft_stats.chat_dropped, 2)

    def test_a_backlog_over_the_byte_cap_drops_the_chat_not_the_stats(self):
        self.begin()
        with mock.patch.object(chat_log, "PENDING_BYTES", 10):
            self.post("/v1/chat/completions", self.body("/v1/chat/completions"))
            self.assertEqual(self.records(), [])
        self.assertEqual(len(rows(self.path)), 1)
        self.assertEqual((self.svc.draft_stats.chat_dropped, self.svc.draft_stats.pending), (1, 0))

    def test_only_the_stats_env_keeps_no_body(self):
        self.start()
        self.post("/v1/chat/completions", self.body("/v1/chat/completions"))
        self.svc.draft_stats.flush(5)
        self.assertEqual(len(rows(self.path)), 1)
        self.assertIsNone(self.svc.draft_stats.chat)


class Records(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = os.path.join(t.name, "chats")
        self.tok = ByteTokenizer()

    def log(self, **kw):
        return chat_log.ChatLog(self.dir, self.tok, ["server-own-key"], **{"free_bytes": 0, **kw})

    def rec(self, req, output="ok", prompt=None, i="r"):
        p = self.tok.encode(prompt if prompt is not None else json.dumps(req))
        return {"id": i, "time": 1.0, "chat": {"body": json.dumps(req).encode(), "prompt": p, "ids": self.tok.encode(output)}}

    def msgs(self, *texts):
        return {"messages": [{"role": "user", "content": t} for t in texts]}

    def test_secrets_are_redacted_and_their_ids_dropped(self):
        forms = [GH, "hf_" + "Ab1" * 11, "sk-proj-" + "x9" * 12, "AKIA" + "ABCDEFGH12345678", "server-own-key",
                 "Authorization: Bearer abcdef0123456789ABCDEF", "PASSWORD=hunter2hunter2x", '"api_key": "q1w2e3r4t5y6u7i8"',
                 "postgres://bob:s3cretpw@host/db", "eyJhbGciOiJI.eyJzdWIiOiIx.abcdefgh12345",
                 "-----BEGIN RSA PRIVATE KEY-----\nMIIEabc\n-----END RSA PRIVATE KEY-----"]
        for i, f in enumerate(forms):
            with self.subTest(f[:12]):
                log = self.log()
                log.write(self.rec(self.msgs("look: " + f + " end"), "it is " + f))
                r, = chat_log.load(log.seg)
                raw = everything(log.seg + "/..")
                core = f.split("Bearer ")[-1].split("PASSWORD=")[-1].split('": "')[-1].strip('"')
                if "postgres" in f:
                    core = "s3cretpw"
                self.assertNotIn(core, raw)
                self.assertIn(chat_log.RED, r["request"]["messages"][0]["content"])
                self.assertIsNone(r["output_ids"])
                self.assertTrue(all(x is None for x in r["prompt_ids"]))
                self.assertGreater(r["redactions"], 0)

    def test_a_key_across_two_id_chunks_drops_both(self):
        log = self.log()
        text = "a " * 1014 + GH + " b" * 3000
        log.write(self.rec(self.msgs("hi"), prompt=text))
        r, = chat_log.load(log.seg)
        n = len(self.tok.encode(text))
        self.assertEqual(len(r["prompt_ids"]), n)
        self.assertTrue(all(x is None for x in r["prompt_ids"][:4096]))
        self.assertEqual(r["prompt_ids"][4096:], self.tok.encode(text)[4096:])

    def test_key_fields_and_ordinary_text(self):
        log = self.log()
        log.write(self.rec({**self.msgs("token count: 12, max_tokens = 4096; the secret garden"),
                            "mcp_servers": [{"authorization_token": "plain-words", "url": "https://x"}],
                            "tools": [{"name": "t", "parameters": {"properties": {"password": {"type": "string"}}}}]}))
        r, = chat_log.load(log.seg)
        self.assertEqual(r["request"]["mcp_servers"][0], {"authorization_token": chat_log.RED, "url": "https://x"})
        self.assertEqual(r["request"]["tools"][0]["parameters"]["properties"]["password"], {"type": "string"})
        self.assertEqual(r["request"]["messages"][0]["content"], "token count: 12, max_tokens = 4096; the secret garden")

    def test_media_is_a_placeholder(self):
        b64 = "iVBORw0KGgo" + "Qk" * 3000
        log = self.log()
        log.write(self.rec({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
            {"type": "image", "source": {"type": "base64", "data": b64}}, {"type": "text", "text": "see ![x](data:image/png;base64," + b64 + ")"},
            {"type": "input_audio", "input_audio": {"data": b64}}]},
            {"role": "tool", "content": b64}]}, prompt="p"))
        r, = chat_log.load(log.seg)
        self.assertNotIn("QkQkQkQk", everything(self.dir))
        c = r["request"]["messages"][0]["content"]
        self.assertTrue(c[0]["omitted"] and c[0]["chars"] > 6000)
        self.assertIn("image/png omitted", c[2]["text"])

    def test_image_generation_is_not_recorded(self):
        for req, out in (({"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "generate_image"}}]}]}, "x"),
                         ({"input": [{"type": "function_call", "name": "comfyui_run"}]}, "x"),
                         ({"input": "x", "tools": [{"type": "image_generation"}]}, "x"),
                         ({"messages": [{"role": "assistant", "content": [{"type": "tool_use", "name": "img2img"}]}]}, "x"),
                         (self.msgs("draw"), "<tool_call>\n<function=mcp__x__create_image>\n")):
            log = self.log()
            self.assertEqual(log.write(self.rec(req, out)), 0)
            self.assertEqual(log.skipped, 1)
        self.assertEqual(segs(self.dir), [])
        self.assertGreater(self.log().write(self.rec({"messages": [
            {"role": "assistant", "tool_calls": [{"function": {"name": "read_image"}}]}]})), 0)

    def test_a_growing_chat_stores_its_prefix_once(self):
        log = self.log()
        texts, sizes, body = [], [], 0
        for i in range(120):
            texts.append(f"turn {i} " + "word " * 400)
            f = self.rec(self.msgs(*texts), i=str(i), prompt=" ".join(texts))
            body = len(f["chat"]["body"]) + 4 * len(f["chat"]["prompt"])
            sizes.append(log.write(f))
        self.assertGreater(body, 1_000_000)
        self.assertLess(max(sizes[60:]), 60_000)
        got = chat_log.load(log.seg)
        self.assertEqual(got[-1]["request"], self.msgs(*texts))
        self.assertEqual(got[-1]["prompt_ids"], self.tok.encode(" ".join(texts)))

    def test_modes_owner_and_links(self):
        log = self.log()
        log.write(self.rec(self.msgs("x")))
        self.assertEqual(os.stat(self.dir).st_mode & 0o777, 0o700)
        self.assertEqual(os.stat(log.seg).st_mode & 0o777, 0o700)
        for n in os.listdir(log.seg):
            self.assertEqual(os.stat(os.path.join(log.seg, n)).st_mode & 0o777, 0o600)
        os.chmod(self.dir, 0o755)
        with self.assertRaises(OSError):
            log.write(self.rec(self.msgs("y")))
        with self.assertRaises(OSError):
            self.log()
        link = self.dir + "-link"
        os.chmod(self.dir, 0o700)
        os.symlink(self.dir, link)
        with self.assertRaises(OSError):
            chat_log.ChatLog(link, self.tok)

    def test_rotation_cap_and_floor(self):
        log = self.log(max_bytes=400_000, seg_bytes=60_000)
        keep = Path(self.dir) / "not-ours"
        keep.mkdir()
        for i in range(40):
            log.write(self.rec(self.msgs(f"{i} " + os.urandom(6000).hex()[:3900] * 5), i=str(i), prompt="p"))
        total = sum(p.stat().st_size for s in segs(self.dir) for p in Path(s).iterdir())
        self.assertLess(total, 420_000)
        self.assertTrue(keep.exists())
        for s in segs(self.dir):
            self.assertTrue(chat_log.load(s))       # each stands alone
        self.assertEqual(chat_log.load(log.seg)[-1]["id"], "39")
        with self.assertRaises(OSError):
            self.log(free_bytes=1 << 62).write(self.rec(self.msgs("x")))

    def test_a_failed_write_is_stored_again_next_time(self):
        log = self.log()
        with mock.patch.object(chat_log.os, "write", side_effect=OSError(errno.ENOSPC, "x")):
            with self.assertRaises(OSError):
                log.write(self.rec(self.msgs("one")))
        log.write(self.rec(self.msgs("one", "two")))
        r, = chat_log.load(log.seg)
        self.assertEqual(r["request"], self.msgs("one", "two"))

    def test_env(self):
        with mock.patch.dict(os.environ):
            for k in (chat_log.ENV, draft_stats.ENV):
                os.environ.pop(k, None)
            self.assertIsNone(draft_stats.from_env({}, tok=self.tok))
            log = draft_stats.from_env({"env": {chat_log.ENV: self.dir}}, tok=self.tok)
            self.assertIsNone(log.path)
            self.assertIsNotNone(log.chat)
            os.chmod(self.dir, 0o755)
            self.assertIsNone(draft_stats.from_env({"env": {chat_log.ENV: self.dir}}, tok=self.tok))


if __name__ == "__main__":
    unittest.main()
