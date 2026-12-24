"""#9812: with more than 64 tool pictures a request encodes each picture once, not twice.

The tool pictures are encoded before the prompt is prepared (the check for unreadable ones); the prompt's own picture
pass then reads them again.  The 64-entry cache bound evicted the first ones in between, so every picture was encoded
again.  The real Vision cache and Service run against an in-memory ENC pipe; no GPU, model or network is used.
    python -m unittest serve.test_vision_tool_cache
"""
import contextlib
import hashlib
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate

ROOT = Path(__file__).resolve().parents[1]


def picture(i):
    return b"\x89PNG\r\n\x1a\n" + i.to_bytes(4, "big")      # the PNG signature: normalize() passes it through


def record(data):
    return hashlib.sha256(data).digest()


class EncoderPipe:
    def __init__(self, root):
        self.root, self.calls, self.answer = root, 0, ""

    def write(self, line):
        _, image, out = line.split()
        self.calls += 1
        (self.root / out).write_bytes(record((self.root / image).read_bytes()))
        self.answer = "OK 1 1 1 0\n"

    def flush(self):
        pass

    def readline(self):
        return self.answer


class ToolPictureCache(unittest.TestCase):
    @contextlib.contextmanager
    def service(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir, v.lock, v.cache, v.stopped = root, threading.Lock(), {}, False
            pipe = EncoderPipe(root)
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            tok = server.ByteTokenizer()
            svc = server.Service(server.MockEngine(tok, "ok", max_context=131072), tok,
                                 ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=v)
            number = 0

            def combined(*args):
                nonlocal number
                number += 1
                return root / f"req-{number}.sve"

            with mock.patch.object(server, "combined_embeddings_path", side_effect=combined), \
                    mock.patch.object(server.Vision, "load", side_effect=lambda src: picture(int(src))):
                try:
                    yield svc, v, pipe
                finally:
                    svc.drop_embeddings()

    def test_each_tool_picture_is_encoded_once(self):
        with self.service() as (svc, v, pipe):
            for size, expected in ((80, 80), (81, 17), (81, 17)):
                with self.subTest(size=size):
                    parts = [{"type": "image", "source": str(i)} for i in range(size)]
                    messages = [{"role": "tool", "tool_call_id": "pages", "content": parts}]
                    before = pipe.calls
                    svc.prepare(messages, None, {"enable_thinking": False})
                    self.assertEqual(svc.embeddings.path.read_bytes(), b"".join(record(picture(i)) for i in range(size)))
                    svc.drop_embeddings()
                    self.assertEqual(pipe.calls - before, expected)
                    self.assertLessEqual(len(v.cache), 64)
                    self.assertEqual(len(list(v.dir.glob("*.sve"))), len(v.cache))

    def test_a_cancelled_request_trims_the_cache_back(self):
        with self.service() as (svc, v, pipe):
            cancel = threading.Event()
            write = pipe.write

            def send(line):
                write(line)
                if pipe.calls == 65:
                    cancel.set()

            parts = [{"type": "image", "source": str(i)} for i in range(80)]
            messages = [{"role": "tool", "tool_call_id": "pages", "content": parts}]
            with mock.patch.object(pipe, "write", side_effect=send), self.assertRaises(server.ClientGone):
                svc.prepare(messages, None, {"enable_thinking": False}, cancel=cancel)
            self.assertEqual(pipe.calls, 65)
            self.assertEqual(len(v.cache), 64)
            self.assertEqual(v.retain_n, 0)


if __name__ == "__main__":
    unittest.main()
