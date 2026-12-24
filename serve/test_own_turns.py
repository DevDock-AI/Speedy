"""serve/test_own_turns.py - a reply that comes back is read as the tokens the model wrote (no engine, no GPU).

The engine keeps a chat as tokens.  A reply comes back as text: the white space at the ends of its thinking may be gone, its arguments' JSON is
spaced anew, and the tokens made of that text can differ from the kept ones; then the engine reads the rest of the chat again.

    python -m unittest serve.test_own_turns -v
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import reread_check as RC  # noqa: E402
from serve import frontend  # noqa: E402
from serve.server import ByteTokenizer  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "read", "description": "d", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}, "required": ["path"]}}}]

# what the two models' own templates write for these turns, without their system part
MISTRAL = """{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{%- if m.reasoning_content %}{{ '[THINK]' + m.reasoning_content + '[/THINK]' }}{% endif -%}{{ m.content or '' }}
{%- for c in m.tool_calls or [] %}{{ '[TOOL_CALLS]' + c.function.name + '[ARGS]' }}{{ c.function.arguments | tojson }}{% endfor -%}{{ '</s>' }}
{%- elif m.role == 'tool' -%}{{ '[TOOL_RESULTS]' + m.content + '[/TOOL_RESULTS]' }}
{%- else -%}{{ '[INST]' + m.content + '[/INST]' }}{%- endif -%}
{%- endfor -%}{#- [MODEL_SETTINGS] [AVAILABLE_TOOLS] -#}"""


class Pieces(ByteTokenizer):
    """One id per byte, but for the pieces given: they are one token wherever they stand, as a vocabulary's longer tokens are."""

    def __init__(self, controls, pieces):
        self.SPECIALS, self.ALWAYS = [*controls, *pieces], tuple(pieces)


FAMILY = {
    "qwen": dict(tok=(["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"], [".\n\n", "\n\n"]), template=(ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8"),
                 said="\nI look.\n\n</think>\n\nIt is a file.",
                 call="\nI read it.\n\n</think>\n\n<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>"),
    "mistral5": dict(tok=(["</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[INST]", "[/INST]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"],
                          [".\n\n", '": "', '":"']), template=MISTRAL,
                     said="[THINK]I look.\n\n[/THINK]It is a file.", call='[THINK]I read it.\n\n[/THINK][TOOL_CALLS]read[ARGS]{"path":"a.py", "n":3}'),
}


class OwnTurns(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.addCleanup(frontend.use_family, None)           # one for the whole process: the next test file starts with the default again

    def play(self, family, replies, change=lambda m: m, last="And now?", first="What is it?", forget=0):
        """A chat of these replies, each sent back as `change` leaves it: (rows of reread_check, the prompts' texts)."""
        f = FAMILY[family]
        tok = Pieces(*f["tok"])
        path = Path(self.dir.name) / "chat_template.jinja"
        path.write_text(f["template"], encoding="utf-8")
        svc = RC.service(family, tok, self.dir.name, path)
        client, held, out, messages = RC.Client(svc), None, [], [{"role": "user", "content": first}]
        self.addCleanup(client.close)
        for reply in [*replies, None]:
            row = {"messages": messages, "ids": tok.encode(reply or "", parse_special=True), "tools": TOOLS, "finish": "stop"}
            with contextlib.redirect_stdout(io.StringIO()):
                prompt, gen, m = client.ask(row, "sent")
            if held is not None:
                out.append((RC.common(held, prompt) == len(held), tok.decode(prompt)))
            if reply is None:
                return out
            held = prompt + gen
            if len(out) < forget:                            # as after a restart of the server
                svc.recent_reasoning.clear(), svc.reasoning_by_call.clear()
            messages = messages + [change(copy.deepcopy(m))]
            messages += [{"role": "tool", "tool_call_id": c["id"], "content": f"x = {len(out)}"} for c in m.get("tool_calls") or []] or \
                [{"role": "user", "content": last}]

    def test_a_reply_goes_back_as_the_tokens_the_model_wrote(self):
        def trimmed(m):
            m["reasoning_content"] = m["reasoning_content"].strip()
            return m

        def dropped(m):
            m.pop("reasoning_content")
            return m
        for family, f in FAMILY.items():
            for change in (lambda m: m, trimmed, dropped):
                with self.subTest(family=family, change=change.__name__):
                    got = self.play(family, [f["call"], f["said"], f["call"]], change)
                    self.assertEqual([k for k, _ in got], [True] * 3)

    def test_what_a_client_changed_stays_as_the_client_wrote_it(self):
        def thinking(m):
            m["reasoning_content"] = "Another thought."
            return m

        def answer(m):
            m["content"] = "Another answer."
            return m

        def arguments(m):
            m["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": "b.py", "n": 3})
            return m

        def kind(m):
            m["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": "a.py", "n": 3.0})
            return m
        for family, f in FAMILY.items():
            for change, reply, now, was in ((thinking, "said", "Another thought.", "I look."), (answer, "said", "Another answer.", "It is a file."),
                                            (arguments, "call", "b.py", "a.py"), (kind, "call", "3.0", '"n":3}')):
                with self.subTest(family=family, change=change.__name__):
                    (kept, text), = self.play(family, [f[reply]], change)
                    self.assertFalse(kept)
                    self.assertIn(now, text)
                    self.assertNotIn(was, text)

    def test_the_same_reply_twice_and_the_first_forgotten(self):
        """The second one's tokens stay at the second one's place."""
        for family, f in FAMILY.items():
            with self.subTest(family=family):
                got = self.play(family, [f["call"], f["call"], f["said"]], forget=1)
                self.assertEqual([k for k, _ in got][1:], [True, True])

    def test_quoted_control_tokens_are_no_turns(self):
        for family, f in FAMILY.items():
            if family == "qwen":                             # (its turns stay text in a request with quoted control tokens)
                continue
            with self.subTest(family=family):
                got = self.play(family, [f["said"], f["said"]], first="Say " + f["said"] + f["tok"][0][0], last="Not " + f["said"] + f["tok"][0][0])
                self.assertEqual([k for k, _ in got], [True] * 2)


if __name__ == "__main__":
    unittest.main()
