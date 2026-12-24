"""The close-retry's own closing think tag is never read as a quoted tag.

For Qwen4 the retry writes a bare </think> with no line break before or after it.  When the thinking ended on a
backtick or a quote, the quote rule took that tag for a mention and the whole answer went out as reasoning (empty
content).  No GPU or model is used.
"""
import json
import unittest
import urllib.request

from serve.test_server import ROOT, ByteTokenizer, ChatTemplate, EndsInsideThinkingEngine, Service, serve


class Qwen4EndsInsideThinking(EndsInsideThinkingEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        done = self.tok.decode(ids).endswith("</think>")
        text = self.ANSWER if done else self.THOUGHT
        for t in (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class CloseRetryAfterQuote(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = Qwen4EndsInsideThinking(self.tok)
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        tpl._is_qwen4 = True
        self.svc = Service(self.engine, self.tok, tpl)
        self.svc.reasoning_close_retry = True
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 300}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())["choices"][0]

    def check(self, thought, answer):
        self.engine.THOUGHT, self.engine.ANSWER = thought, answer
        c = self.chat()
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(c["message"]["content"], answer)
        self.assertNotIn("</think>", c["message"]["reasoning_content"])
        self.assertEqual(c["finish_reason"], "stop")

    def test_thinking_ended_on_a_backtick(self):
        self.check("the helper is `foo`", "The answer is 4.")

    def test_thinking_ended_on_a_quote(self):
        self.check('it prints "four"', "The answer is 4.")

    def test_answer_opens_with_a_backtick(self):
        self.check("if model emits `", "`foo()` returns 4.")


if __name__ == "__main__":
    unittest.main()
