"""tools/test_setup_qwen4_dl_retry.py - SPEEDY_DL_RETRIES: a dropped download resumes with Range (local server, no net).

    python -m unittest tools.test_setup_qwen4_dl_retry -v
"""
import hashlib
import http.server
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_qwen4 as sq  # noqa: E402

DATA = os.urandom(300_000)


class Dropper(http.server.BaseHTTPRequestHandler):
    drops = 0            # how many more requests to cut short

    def log_message(self, *a):
        pass

    def do_GET(self):
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
        body = DATA[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Dropper.drops > 0:
            Dropper.drops -= 1
            self.wfile.write(body[: len(body) // 3])
            self.wfile.flush()
            self.connection.shutdown(2)      # the connection drops mid-file
            return
        self.wfile.write(body)


class DlRetry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Dropper)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}/f.bin"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def run_dl(self, retries, drops):
        Dropper.drops = drops
        d = Path(tempfile.mkdtemp()) / "f.bin"
        env = {"SPEEDY_DL_RETRIES": str(retries), "SPEEDY_DL_PAUSE_SCALE": "0"}
        with mock.patch.dict(os.environ, env), mock.patch.object(sq, "say", lambda *a: None):
            sq.download(self.url, d, len(DATA), hashlib.sha256(DATA).hexdigest(), False)
        return d

    def test_resumes_after_drops(self):
        d = self.run_dl(3, 2)
        self.assertEqual(d.read_bytes(), DATA)
        self.assertTrue(d.with_name("f.bin.done").exists())

    def test_off_keeps_the_old_stop(self):
        with self.assertRaises((SystemExit, OSError, Exception)):
            self.run_dl(0, 1)

    def test_too_many_drops_still_stop(self):
        with self.assertRaises((SystemExit, OSError, Exception)):
            self.run_dl(1, 3)


if __name__ == "__main__":
    unittest.main()
