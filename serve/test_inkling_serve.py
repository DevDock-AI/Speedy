"""Inkling 2 Mini in Speedy's serve (ported from Strata 0.2.23 for the text path): engine detection and arguments, the
engine's sampling keys, the o200k tokenizer rule, the thinking levels, the output parser, and (with the model's tokenizer
on this machine) the prompt and the reply loop end to end.  The Qwen paths are covered by the rest of the suite."""
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import strata_tokenizer as ST  # noqa: E402
from serve import frontend as F  # noqa: E402
from serve import inkling_dialect, inkling_kind  # noqa: E402
from serve import server as S  # noqa: E402

TOKDIR = Path(os.environ.get("STRATA_INKLING_TOKENIZER") or "/nonexistent")
PRESET = {"arch": "inkling2_loop", "exe": "/x/build-inkling/strata-inkling",
          "args": ["--serve", "--native", "/m/Inkling-2-Mini-SQ-10.strata", "--max-context", "32768", "--kv", "fp16",
                   "--gpus", "0,1", "--layer-split", "ep2", "--chunk", "4096", "--draft", "on", "--draft-plain", "1.0"],
          "gpu": [0, 1], "drafting": "on", "reasoning_effort": "none"}
TOOLS = [{"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
END = "<|content_model_end_sampling|>"


class Detection(unittest.TestCase):
    def test_config_and_exe(self):
        self.assertTrue(inkling_kind.is_inkling(PRESET))
        self.assertTrue(inkling_kind.is_inkling({"exe": "C:\\s\\strata-inkling.exe"}))
        self.assertTrue(inkling_kind.is_inkling_exe("/a/b/strata-inkling"))
        for cfg in ({"arch": "qwen4exp", "exe": "/e/strata"}, {"arch": "deepseek41"}, None, {}):
            self.assertFalse(inkling_kind.is_inkling(cfg))
        self.assertFalse(inkling_kind.is_inkling_exe("/opt/speedy/editions/example/strata"))

    def test_family_model_name_and_card(self):
        self.assertEqual(S.default_model_name({"arch": "inkling2_loop"}), "inkling-2-mini")
        self.assertEqual(S.model_card_sampling("inkling2_loop", False), {"temperature": 1.0})
        self.assertEqual(S.default_model_name({"arch": "qwen4exp"}), "qwen3.8-flash-next")


class EngineArgs(unittest.TestCase):
    def test_preset_args_pass_through(self):
        self.assertEqual(S.engine_args(PRESET), PRESET["args"])

    def test_draft_from_config(self):
        base = {**PRESET, "args": ["--serve", "--native", "/nowhere/m.strata"], "gpu": 0}
        self.assertEqual(S.engine_args({**base, "drafting": "off"})[-2:], ["--draft", "off"])
        self.assertEqual(S.engine_args({**base, "drafting": "auto"})[-2:], ["--draft", "off"])
        self.assertEqual(S.engine_args({**base, "drafting": "on"})[-2:], ["--draft", "off"])   # no dflash2.safetensors
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "dflash2.safetensors").write_bytes(b"x")
            on = {**base, "args": ["--serve", "--native", str(Path(d) / "m.strata")]}
            self.assertEqual(S.engine_args(on)[-2:], ["--draft", "dflash2"])

    def test_cards_parallel_and_vision(self):
        cfg = {"arch": "inkling2_loop", "exe": "strata-inkling", "gpu": [0, 1], "parallel": 8,
               "args": ["--native", "m.strata", "--vision", "v.strata", "--vision-reader", "cpu", "--vram-experts-gb", "6",
                        "--draft", "off"]}
        args = S.engine_args(cfg)
        self.assertNotIn("--vision", args)
        self.assertNotIn("--vision-reader", args)
        self.assertNotIn("--vram-experts-gb", args)
        self.assertEqual(args[args.index("--parallel") + 1], "8")
        self.assertEqual(args[args.index("--gpus") + 1], "1,0")
        self.assertEqual(args[args.index("--layer-split") + 1], "auto")

    def test_pool_workers_to_threads(self):
        args = S.engine_args({**PRESET, "args": PRESET["args"] + ["--pool-workers", "6"]})
        self.assertNotIn("--pool-workers", args)
        self.assertEqual(args[-2:], ["--threads", "6"])


class SamplingKeys(unittest.TestCase):
    SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 7, "strata_checkpoint": False,
                "strata_tune": {"pcie_frac": 0.5}, "strata_prefix": {"tokens": 4096}, "logprobs": True, "top_logprobs": 3}

    def test_inkling_keys(self):
        keys = S.StrataEngine.sampling_keys(self.SAMPLING, inkling=True)
        self.assertEqual(keys, " temperature=0.6 top_p=0.95 top_k=20 seed=7 pin=4096")

    def test_qwen_keys_unchanged(self):
        self.assertEqual(S.StrataEngine.sampling_keys(self.SAMPLING), S.StrataEngine.sampling_keys(self.SAMPLING, inkling=False))
        self.assertIn(" ckpt=0", S.StrataEngine.sampling_keys(self.SAMPLING))


class Tokenizer(unittest.TestCase):
    def test_o200k_ignore_merges(self):
        tokens, merges = ["a", "b", "ab", "x"], []
        self.assertEqual(ST.Tokenizer(tokens, merges, pre="o200k").encode("ab"), [2])
        qwen = ST.Tokenizer(tokens, merges)
        self.assertFalse(qwen.ignore_merges)
        self.assertEqual(qwen.encode("ab"), [0, 1])


class Levels(unittest.TestCase):
    def tearDown(self):
        F.use_family(None)

    def test_inkling_words(self):
        F.use_family("inkling2")
        self.assertEqual(F.effort_kwargs("high"), {"reasoning_effort": "high"})
        self.assertEqual(F.effort_kwargs(False), {"reasoning_effort": "none"})
        self.assertEqual(F.effort_kwargs("off"), {"reasoning_effort": "none"})
        self.assertEqual(F.effort_kwargs(0.5), {"reasoning_effort": 0.5})
        with self.assertRaises(ValueError):
            F.effort_kwargs("lots")

    def test_qwen_words_back(self):
        before = (dict(F.EFFORT), F.effort_kwargs("high"), F.effort_kwargs(False))
        F.use_family("inkling2")
        F.use_family(None)
        self.assertEqual((dict(F.EFFORT), F.effort_kwargs("high"), F.effort_kwargs(False)), before)


class Parser(unittest.TestCase):
    def feed(self, text, tools=TOOLS):
        p = F.InklingOutputParser(tools=tools)
        evs = []
        for ch in text:
            evs += p.feed(ch)
        return p, evs + p.finish("stop")

    def test_thinking_then_call(self):
        _, evs = self.feed("<|message_model|><|content_thinking|>plan<|end_message|><|message_model|>get_weather"
                           "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>" + END)
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "plan")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"})])

    def test_text_with_markup(self):
        _, evs = self.feed("<|message_model|><|content_text|>a <b>c</b> & </tool_call><|end_message|>" + END)
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "a <b>c</b> & </tool_call>")

    def test_reasoning_now(self):
        p = F.InklingOutputParser()
        p.feed("<|message_model|><|content_thinking|>hm")
        self.assertTrue(p.reasoning_now)
        self.assertEqual(p.wrap_up, inkling_dialect.REASONING_WRAP_UP)

    def test_force_text(self):
        self.assertEqual(inkling_dialect.force_text("<tool_call>\n<function=get_weather>\n"),
                         '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":')

    def test_generation_tag(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.jinja"
            p.write_text("{% for m in messages %}{% generation %}{{ m.content }}{% endgeneration %}{% endfor %}")
            self.assertEqual(F.ChatTemplate(p).render([{"role": "user", "content": "hi"}]), "hi")


def _tokenizer():
    vocab = json.loads((TOKDIR / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    tcfg = json.loads((TOKDIR / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, (TOKDIR / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((TOKDIR / "token_type.json").read_text()), tcfg["pre"], tcfg["special_ids"])


@unittest.skipUnless((TOKDIR / "vocab.json").is_file() and (TOKDIR / "chat_template.jinja").is_file(),
                     "Inkling 2 Mini's serve-tokenizer is not on this machine (STRATA_INKLING_TOKENIZER)")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = _tokenizer()

    def tearDown(self):
        F.use_family(None)

    def service(self, scripts):
        eng = S.MockEngine(self.tok, scripts)
        svc = S.Service(eng, self.tok, F.ChatTemplate(TOKDIR / "chat_template.jinja"), model_name="inkling-2-mini")
        svc.model_arch = "inkling2_loop"
        svc.set_family("inkling2")
        return svc

    def run_reply(self, svc, effort="none", tools=None):
        req = {"reasoning_effort": effort, "temperature": 0}
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "q"}], tools, F.effort_kwargs(effort), 4096, req=req)
        evs = [x for kind, x in svc.run(ids, thinking, tools, max_new, req, threading.Event()) if kind == "event"]
        return req, evs

    def text(self, svc, ids):
        return "".join(self.tok.tokens[i] if self.tok.tokens[i].startswith("<|") else self.tok.decode([i]) for i in ids)

    def test_stop_ids_are_whole_tokens(self):
        svc = self.service("x")
        want = {self.tok.encode(t, parse_special=True)[0] for t in inkling_kind.END_TEXTS}
        self.assertEqual(svc.stop_ids, want)
        self.assertIs(svc.parser_cls, F.InklingOutputParser)

    def test_prompt_ends_in_text_turn_at_level_none(self):
        svc = self.service("x")
        req = {}
        ids, thinking, _ = svc.prepare([{"role": "user", "content": "hi"}], None, F.effort_kwargs("none"), 64, req=req)
        self.assertFalse(thinking)
        self.assertEqual(req["strata_effort"], "none")
        self.assertTrue(self.text(svc, ids).endswith("<|message_model|><|content_text|>"))
        self.assertIn("Thinking effort level: 0", self.text(svc, ids))

    def test_tools_and_named_results(self):
        svc = self.service("x")
        req = {"messages": [{"role": "user", "content": "Weather?"},
                            {"role": "assistant", "content": "", "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                            {"role": "tool", "tool_call_id": "c1", "content": "sunny"}, {"role": "user", "content": "Rome?"}]}
        conv = F.openai_to_messages(req)
        messages = conv[0] if isinstance(conv, tuple) else conv
        ids, thinking, _ = svc.prepare(messages, TOOLS, F.effort_kwargs("none"), 64, req={})
        text = self.text(svc, ids)
        self.assertIn("<|message_tool|>get_weather<|content_text|>", text)
        self.assertIn("tool_declare<|content_xml|>", text)
        self.assertTrue(text.endswith("<|message_model|><|content_thinking|><|end_message|>"))

    def test_default_budget_by_level(self):
        svc = self.service("x")
        self.assertEqual(svc.reasoning_budget({"strata_effort": "none"}), 1024)
        self.assertEqual(svc.reasoning_budget({"strata_effort": "high"}), 8192)
        self.assertEqual(svc.reasoning_budget({"strata_effort": "high", "reasoning_budget_tokens": 300}), 300)
        svc.inkling_thinking_budget = 0
        self.assertIsNone(svc.reasoning_budget({"strata_effort": "high"}))

    def test_reply_with_call(self):
        svc = self.service(["<|message_model|><|content_thinking|>call it<|end_message|><|message_model|>get_weather"
                            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Rome\"}}<|end_message|>" + END])
        _, evs = self.run_reply(svc, "low", TOOLS)
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "call it")
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], [("get_weather", {"city": "Rome"})])

    def test_text_with_pipes_is_not_cut(self):
        svc = self.service(["<|message_model|><|content_text|>| a | b |\nNerazim im_end<|end_message|>" + END])
        _, evs = self.run_reply(svc)
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "| a | b |\nNerazim im_end")

    def test_empty_reply_is_retried_once(self):
        svc = self.service([END, "Bonjour.<|end_message|>" + END])
        _, evs = self.run_reply(svc)
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Bonjour.")

    def test_budget_wraps_hidden_thinking(self):
        long = " ".join(f"s{i}" for i in range(1400))
        svc = self.service(["<|message_model|><|content_thinking|>" + long, "<|message_model|><|content_text|>Done.<|end_message|>" + END])
        _, evs = self.run_reply(svc)
        reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
        self.assertTrue(reasoning.endswith("time to give my answer."))
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Done.")

    def test_no_answer_says_so(self):
        svc = self.service([END])
        _, evs = self.run_reply(svc)
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), S.NO_ANSWER_STOP)

    def test_qwen_family_untouched(self):
        svc = S.Service(S.MockEngine(self.tok, "x"), self.tok, F.ChatTemplate(TOKDIR / "chat_template.jinja"))
        before = (set(svc.stop_ids), svc.parser_cls, dict(svc.literals) if isinstance(svc.literals, dict) else svc.literals)
        svc.set_family(None)
        self.assertEqual((set(svc.stop_ids), svc.parser_cls, dict(svc.literals) if isinstance(svc.literals, dict) else svc.literals), before)
        self.assertFalse(svc.inkling)


if __name__ == "__main__":
    unittest.main()
