"""serve/test_engine_died_retry.py - STRATA_ENGINE_DIED_RETRY=1: an engine death before the answer runs the request again.

    python -m unittest serve.test_engine_died_retry -v
"""
import json
import os
import unittest
import unittest.mock
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, Service, serve
from serve.test_server import ThinkingEngine


class DyingEngine(ThinkingEngine):
    def __init__(self, tok, deaths):
        super().__init__(tok)
        self.deaths, self.calls = deaths, 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls += 1
        if self.deaths > 0:
            self.deaths -= 1
            raise EngineDied("the engine ended")
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Retry(unittest.TestCase):
    def start(self, deaths):
        tok = ByteTokenizer()
        self.engine = DyingEngine(tok, deaths)
        svc = Service(self.engine, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        self.httpd = serve(svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, base, path="/v1/chat/completions"):
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 40}
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            r = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as e:
            r = e
        with r:
            return r.status, r.read().decode()

    def test_on_one_death_is_retried(self):
        with unittest.mock.patch.dict(os.environ, {"STRATA_ENGINE_DIED_RETRY": "1"}):
            for path in ("/v1/chat/completions", "/v1/messages"):
                with self.subTest(path=path):
                    base = self.start(1)
                    code, raw = self.post(base, path)
                    self.assertEqual(code, 200, raw)
                    self.assertEqual(self.engine.calls, 2)

    def test_on_two_deaths_still_503(self):
        with unittest.mock.patch.dict(os.environ, {"STRATA_ENGINE_DIED_RETRY": "1"}):
            code, _ = self.post(self.start(2))
            self.assertEqual(code, 503)

    def test_off_is_503(self):
        with unittest.mock.patch.dict(os.environ, {"STRATA_ENGINE_DIED_RETRY": "0"}):
            code, _ = self.post(self.start(1))
            self.assertEqual(code, 503)
            self.assertEqual(self.engine.calls, 1)


if __name__ == "__main__":
    unittest.main()
