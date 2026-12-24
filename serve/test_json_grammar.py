"""The answer's JSON schema on the engine's request line, the token file, and the one hidden retry.
  SPEEDY_TEST_TOKENIZER=<a model's tokenizer folder>  also checks that model's token file."""
import base64
import json
import os
import struct
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import json_grammar
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, SpeedyEngine, serve

SCHEMA = {"type": "object", "properties": {"kind": {"enum": ["a", "ü"]}}, "required": ["kind"], "additionalProperties": False}
FORMAT = {"type": "json_schema", "json_schema": {"name": "k", "schema": SCHEMA}}
GOOD = '{"kind":"a"}'
WRONG = 'not json'


def keys(sampling):
    """key -> value of the request line's words"""
    return dict(w.split("=", 1) for w in SpeedyEngine.sampling_keys(sampling).split())


class Engine(MockEngine):
    def __init__(self, *a, grammar=1, **kw):
        super().__init__(*a, **kw)
        self.info = {"grammar": grammar}
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append((self.tok.decode(ids), max_new, keys(sampling)))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class OverHttp(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(Engine(self.tok, GOOD, max_context=16384), self.tok,
                           ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, scripts, path="/v1/chat/completions", grammar=1, **body):
        self.engine = self.svc.engine = Engine(self.tok, scripts, max_context=16384, grammar=grammar)
        if path == "/v1/chat/completions":
            body = {"messages": [{"role": "user", "content": "Which?"}], "response_format": FORMAT, "reasoning_effort": "none", **body}
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                data = r.read().decode()
                return r.status, data if body.get("stream") else json.loads(data)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def schema_sent(self, call):
        text = call[2]["grammar"]
        return json.loads(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))

    def test_the_schema_goes_to_the_engine(self):
        code, reply = self.post(GOOD)
        self.assertEqual((code, reply["choices"][0]["message"]["content"]), (200, GOOD))
        self.assertEqual(self.schema_sent(self.engine.calls[0]), SCHEMA)
        self.assertNotIn("grammar_think", self.engine.calls[0][2])                  # no thinking: from the first token
        self.post(GOOD, response_format={"type": "json_object"})
        self.assertEqual(self.schema_sent(self.engine.calls[0]), {"type": "object"})

    def test_thinking_is_free_until_its_closing_tag(self):
        close = self.tok.encode("</think>", parse_special=True)
        with mock.patch.object(self.tok, "encode", side_effect=lambda t, **k: [7] if t == "</think>" else ByteTokenizer.encode(self.tok, t, **k)):
            self.assertEqual(self.post("Hm.</think>\n" + GOOD, reasoning_effort="low")[0], 200)
        self.assertEqual(self.engine.calls[0][2]["grammar_think"], "7")
        if len(close) != 1:         # no such token: the thinking cannot be told apart, so no grammar
            self.post("Hm.</think>\n" + GOOD, reasoning_effort="low")
            self.assertNotIn("grammar", self.engine.calls[0][2])

    def test_a_second_pass_after_the_thinking_starts_in_the_answer(self):
        with mock.patch.object(self.tok, "encode", side_effect=lambda t, **k: [7] if t == "</think>" else ByteTokenizer.encode(self.tok, t, **k)):
            self.post(["Let me think about this for long. " * 9, GOOD], reasoning_effort="low", reasoning_budget_tokens=40)
        self.assertGreaterEqual(len(self.engine.calls), 2)
        self.assertIn("grammar_think", self.engine.calls[0][2])
        self.assertIn("grammar", self.engine.calls[1][2])
        self.assertNotIn("grammar_think", self.engine.calls[1][2])

    def test_other_requests_and_engines_get_nothing(self):
        self.post("Text.", response_format=None)
        self.assertNotIn("grammar", self.engine.calls[0][2])
        self.post(GOOD, grammar=0)
        self.assertNotIn("grammar", self.engine.calls[0][2])
        # a client's own fields of these names are no engine keys
        self.post("Text.", response_format=None, _grammar="x stop=1", _grammar_now=" grammar=x")
        self.assertNotIn("grammar", self.engine.calls[0][2])

    def test_a_failed_answer_is_asked_for_once_more_with_what_was_wrong(self):
        code, reply = self.post([WRONG, GOOD], max_tokens=100)
        self.assertEqual((code, reply["choices"][0]["message"]["content"]), (200, GOOD))
        self.assertEqual(len(self.engine.calls), 2)
        self.assertIn(WRONG, self.engine.calls[1][0])
        self.assertIn("That answer was not accepted", self.engine.calls[1][0])
        self.assertEqual([c[1] for c in self.engine.calls], [100, 100])
        code, reply = self.post([WRONG, WRONG, GOOD])
        self.assertEqual((code, reply["error"]["code"], len(self.engine.calls)), (502, "structured_output_failed", 2))

    def test_a_cut_answer_gets_a_larger_limit(self):
        code, reply = self.post(GOOD, max_tokens=5)
        self.assertEqual((code, reply["choices"][0]["message"]["content"]), (200, GOOD))
        self.assertEqual([c[1] for c in self.engine.calls], [5, 8192])
        self.assertEqual(self.engine.calls[0][0], self.engine.calls[1][0])          # the same question
        self.assertEqual(self.post("[" * 20000)[0], 502)                            # the whole context: no second run
        self.assertEqual(len(self.engine.calls), 1)

    def test_a_stream_holds_the_answer_and_shows_one_thinking(self):
        code, raw = self.post(["First.</think>\n" + WRONG, "Second.</think>\n" + GOOD], reasoning_effort="low", stream=True)
        self.assertEqual(code, 200)
        self.assertIn("First.", raw)
        self.assertNotIn("Second.", raw)
        self.assertNotIn(WRONG, raw)

    def test_the_responses_route(self):
        fmt = {"format": {"type": "json_schema", "name": "k", "schema": SCHEMA}}
        for scripts, calls in ((GOOD, 1), ([WRONG, GOOD], 2)):
            code, reply = self.post(scripts, "/v1/responses", input="Which?", text=fmt, reasoning={"effort": "none"})
            self.assertEqual(code, 200)
            text = [c["text"] for o in reply["output"] if o["type"] == "message" for c in o["content"]]
            self.assertEqual((text, len(self.engine.calls)), ([GOOD], calls))
            self.assertEqual(self.schema_sent(self.engine.calls[-1]), SCHEMA)


class TokenFile(unittest.TestCase):
    class Tok:
        tokens = ["{", "<|end|>", "é", "bad", None]
        token_types = [1, 3, 1, 1, 1]

        def token_bytes(self, i):
            if i == 3:
                raise KeyError("not text")
            return self.tokens[i].encode()

    def test_format_and_name(self):
        want = b"SVB1" + struct.pack("<I", 5) + b"\1\0{" + b"\0\0" + b"\2\0\xc3\xa9" + b"\0\0" * 2
        with tempfile.TemporaryDirectory() as d:
            path = json_grammar.write_token_file(self.Tok(), d)
            self.assertEqual(Path(path).read_bytes(), want)
            Path(path).write_bytes(b"damaged")
            self.assertEqual(json_grammar.write_token_file(self.Tok(), d), path)
            self.assertEqual((Path(path).read_bytes(), len(os.listdir(d))), (want, 1))
            (Path(d) / "file").write_text("")
            self.assertIsNone(json_grammar.write_token_file(self.Tok(), Path(d) / "file" / "x"))      # no folder: no grammars
        self.assertIsNone(json_grammar.write_token_file(ByteTokenizer()))

    def test_the_config_switch(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"XDG_STATE_HOME": d, "LOCALAPPDATA": d}):
            json_grammar.prepare_start({}, self.Tok())
            self.assertTrue(os.path.isfile(os.environ[json_grammar.ENV]))
            json_grammar.prepare_start({"grammar": False}, self.Tok())
            self.assertNotIn(json_grammar.ENV, os.environ)
            with self.assertRaises(SystemExit):
                json_grammar.prepare_start({"grammar": "yes"}, self.Tok())

    def test_a_long_schema_is_not_sent(self):
        self.assertIsNone(json_grammar.record({"enum": ["x" * json_grammar.MAX_SCHEMA]}))
        self.assertFalse(json_grammar.asked({"_grammar": None}) or json_grammar.asked({"_grammar": "text"}) or json_grammar.asked(None))

    @unittest.skipUnless(os.environ.get("SPEEDY_TEST_TOKENIZER"), "SPEEDY_TEST_TOKENIZER is not set")
    def test_a_real_tokenizer(self):
        import speedy_tokenizer as ST
        folder = Path(os.environ["SPEEDY_TEST_TOKENIZER"])
        vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        tok = ST.Tokenizer(tokens, (folder / "merges.txt").read_text(encoding="utf-8").split("\n"),
                           json.loads((folder / "token_type.json").read_text()), "qwen35", None)
        data, at, special = json_grammar.token_bytes(tok), 8, 0
        for i in range(len(tokens)):
            n = struct.unpack_from("<H", data, at)[0]
            if n:
                self.assertEqual(data[at + 2:at + 2 + n], tok.token_bytes(i))
            else:
                special += 1
                self.assertIn(tok.token_types[i], (3, 4), tokens[i])
            at += 2 + n
        self.assertEqual(at, len(data))
        self.assertGreater(special, 0)


if __name__ == "__main__":
    unittest.main()
