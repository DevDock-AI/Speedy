"""Answers say that they are UTF-8: Windows PowerShell 5.1 reads text without a charset as Latin-1."""
import json
import unittest
import urllib.error
import urllib.request

from serve import test_families as F


class Charset(unittest.TestCase):
    def test_json_and_streams(self):
        with F.Server("qwen4") as s:
            s.engine.says(s.kind.reply("plan", "Zażółć é"))
            for api in ("chat", "messages", "responses"):
                for stream in (False, True):
                    path, body = F.request(api, "é", stream=stream)
                    req = urllib.request.Request(s.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        self.assertEqual(r.headers["Content-Type"], ("text/event-stream" if stream else "application/json") + "; charset=utf-8")
                        self.assertIn("Za", r.read().decode("utf-8"))
            with urllib.request.urlopen(s.base + "/v1/models", timeout=30) as r:
                self.assertEqual(r.headers.get_content_charset(), "utf-8")
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(s.base + "/v1/messages", b"{", {"Content-Type": "application/json"}), timeout=30)
            self.assertEqual(e.exception.headers["Content-Type"], "application/json; charset=utf-8")
            e.exception.close()


if __name__ == "__main__":
    unittest.main()
