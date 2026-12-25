"""(Helpers, no tests.)  The server's model families for tests: for each a small tokenizer with its control tokens, its chat template (or a short one
with the same marks, where the model's own is not in this repository), an engine that says what a test wrote, and how the
model spells a reply.  No model, no GPU.  Used by test_undeclared_calls, test_recorded and others."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tools")) if p not in sys.path]

from serve import frontend, inkling_dialect, mistral5, muse  # noqa: E402
from serve.server import QWEN4_TAGS, MockEngine, Service, default_model_name, serve  # noqa: E402

MISTRAL_TEMPLATE = (
    '{{ bos_token }}{% for m in messages %}{% if m.role == "system" %}[SYSTEM_PROMPT]{{ m.content }}[/SYSTEM_PROMPT]{% endif %}{% endfor %}'
    '[MODEL_SETTINGS]{{ reasoning_effort }}[/MODEL_SETTINGS]{% if tools %}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{% endif %}'
    '{% for m in messages %}{% if m.role == "user" %}[INST]{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}'
    '{% if p.type == "text" %}{{ p.text }}{% else %}[IMG]{% endif %}{% endfor %}{% endif %}[/INST]'
    '{% elif m.role == "tool" %}[TOOL_RESULTS]{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}'
    '{% if p.type == "text" %}{{ p.text }}{% else %}[IMG]{% endif %}{% endfor %}{% endif %}[/TOOL_RESULTS]{% elif m.role == "assistant" %}'
    '{% if m.reasoning_content %}[THINK]{{ m.reasoning_content }}[/THINK]{% endif %}{{ m.content or "" }}'
    '{% for c in m.tool_calls or [] %}[TOOL_CALLS]{{ c.function.name }}[ARGS]{{ c.function.arguments | tojson }}{% endfor %}'
    '{% if not m.prefix %}{{ eos_token }}{% endif %}{% endif %}{% endfor %}')
MUSE_TEMPLATE = (
    '{% macro esc(x) %}{{ x | replace("<|", "< |") | replace("<image>", "< image>") | replace("<video>", "< video>") }}{% endmacro %}'
    '{{ bos_token }}<|start|>system<|message|>Reasoning: {{ reasoning_effort }}.{% if tools %} Tools: {{ esc(tools | tojson) }}{% endif %}<|eot|>'
    '{% for m in messages %}{% if m.role == "assistant" %}<|start|>assistant'
    '{% if m.reasoning_content %} to=self<|message|>{{ m.reasoning_content }}<|eom|><|start|>assistant{% endif %}'
    '{% if m.tool_calls %}{% for c in m.tool_calls %} to={{ c.function.name }}<|message|><atem:function_calls>\n<atem:invoke name="{{ c.function.name }}">\n'
    '{% for k, v in c.function.arguments.items() %}<atem:parameter name="{{ esc(k) }}">{{ esc(v if v is string else v | tojson) }}</atem:parameter>\n{% endfor %}'
    '</atem:invoke>\n</atem:function_calls>{% if not loop.last %}<|eom|><|start|>assistant{% endif %}{% endfor %}'
    '{% else %} to=user<|message|>{{ m.content }}{% endif %}<|eot|>'
    '{% elif m.role == "tool" %}<|start|>tool<|message|><tool_output name="{{ m.name }}">\n{% if m.content is string %}{{ esc(m.content) }}{% else %}{% for p in m.content %}{% if p.type == "text" %}{{ esc(p.text) }}{% else %}<|image|>{% endif %}{% endfor %}{% endif %}{{ "\n" }}</tool_output><|eot|>'
    '{% else %}<|start|>{{ m.role }}<|message|>{% if m.content is string %}{{ esc(m.content) }}{% else %}{% for p in m.content %}'
    '{% if p.type == "text" %}{{ esc(p.text) }}{% else %}<|image|>{% endif %}{% endfor %}{% endif %}<|eot|>{% endif %}{% endfor %}'
    '{% if add_generation_prompt %}<|start|>assistant{% endif %}')
INKLING_TEMPLATE = (
    '{%- if tools -%}<|message_system|>tool_declare<|content_xml|>{{ tools | tojson }}<|end_message|>{%- endif -%}'
    '{%- for m in messages -%}'
    '{%- if m.role == "tool" -%}<|message_tool|>{{ m.name or "" }}<|content_text|>{{ m.content }}<|end_message|>'
    '{%- elif m.role == "assistant" -%}'
    '{%- if m.reasoning_content -%}<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>{%- endif -%}'
    '{%- if m.content -%}<|message_model|><|content_text|>{{ m.content }}<|end_message|>{%- endif -%}'
    '{%- for tc in m.tool_calls or [] -%}<|message_model|>{{ tc.function.name }}<|content_invoke_tool_json|>'
    '{"name":{{ tc.function.name | tojson }},"args":{{ tc.function.arguments | tojson }}}<|end_message|>{%- endfor -%}'
    '<|content_model_end_sampling|>'
    '{%- else -%}<|message_{{ "user" if m.role == "user" else "system" }}|><|content_text|>{{ m.content }}<|end_message|>'
    '{%- endif -%}{%- endfor -%}')


# ------------------------------------------------------------------------------------------------ how each model writes a reply
def _text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _qwen_call(name, args):
    return (f"<tool_call>\n<function={name}>\n" + "".join(f"<parameter={k}>\n{_text(v)}\n</parameter>\n" for k, v in args.items())
            + "</function>\n</tool_call>")


def _dsml_call(name, args):
    return (f'<｜DSML｜ calls>\n<｜DSML｜ invoke name="{name}">\n'
            + "".join(f'<｜DSML｜ parameter name="{k}" string="{"true" if isinstance(v, str) else "false"}">{_text(v)}</｜DSML｜ parameter>\n' for k, v in args.items())
            + "</｜DSML｜ invoke>\n</｜DSML｜ calls>")


def _glm_call(name, args):
    return f"<tool_call>{name}" + "".join(f"<arg_key>{k}</arg_key><arg_value>{_text(v)}</arg_value>" for k, v in args.items()) + "</tool_call>"


def _mistral_call(name, args):
    return f"[TOOL_CALLS]{name}[ARGS]{json.dumps(args, ensure_ascii=False)}"


def _muse_call(name, args):
    return (f'<atem:function_calls>\n<atem:invoke name="{name}">\n'
            + "".join(f'<atem:parameter name="{k}">{_text(v)}</atem:parameter>\n' for k, v in args.items()) + "</atem:invoke>\n</atem:function_calls>")


def _inkling_call(name, args):
    return (f"<|message_model|>{name}<|content_invoke_tool_json|>" + json.dumps({"name": name, "args": args}, ensure_ascii=False) + "<|end_message|>")


def _think_tag_reply(call):
    def reply(think, text, calls):
        return "\n".join([(think + "</think>" if think is not None else "") + text, *(call(n, a) for n, a in calls)])
    return reply


def _qwen_reply(think, text, calls):
    head = f"{think}\n</think>\n\n" if think is not None else ""
    return head + "\n".join([x for x in (text, *(_qwen_call(n, a) for n, a in calls)) if x])


def _mistral_reply(think, text, calls):
    return (f"[THINK]{think}[/THINK]" if think is not None else "") + text + "".join(_mistral_call(n, a) for n, a in calls)


def _muse_reply(think, text, calls):
    said = [f" to=self<|message|>{think}"] if think is not None else []
    said += [f" to={'commentary' if calls else 'user'}<|message|>{text}"] if text else []
    return "<|eom|><|start|>assistant".join(said + [f" to={n}<|message|>{_muse_call(n, a)}" for n, a in calls])


def _inkling_reply(think, text, calls):
    return ((f"<|message_model|><|content_thinking|>{think}<|end_message|>" if think is not None else "")
            + (f"<|message_model|><|content_text|>{text}<|end_message|>" if text else "") + "".join(_inkling_call(n, a) for n, a in calls))


class Family:
    def __init__(self, arch, end, specials, template, reply, call, family=None):
        self.arch, self.end, self.specials, self.template = arch, end, specials, template
        self.reply = lambda think=None, text="", calls=(): reply(think, text, calls)
        self.call, self.family = call, family


_CHATML = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
_INK = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>",
        *sorted(inkling_dialect.ALL_CHANNEL_TAGS - {"<|endoftext|>"})]
FAMILIES = {
    "qwen3.8": Family("qwen4exp", "<|im_end|>", _CHATML, ROOT / "serve/chat_template.jinja", _qwen_reply, _qwen_call),
    "qwen4": Family("qwen4exp", "<|im_end|>", [*_CHATML, *QWEN4_TAGS], ROOT / "serve/fixtures/qwen4_chat_template.jinja", _qwen_reply, _qwen_call),
    "deepseek": Family("deepseek41", "<｜end▁of▁sentence｜>", ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜System｜>",
                       "<｜latest_reminder｜>", "<｜deepseek_image｜>"], ROOT / "serve/fixtures/deepseek41/chat_template.jinja",
                       _think_tag_reply(_dsml_call), _dsml_call, "deepseek41"),
    "glm": Family("glm5-next", "<|user|>", ["[gMASK]", "<sop>", "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
                  "<|begin_of_image|>", "<|image|>", "<|end_of_image|>"], ROOT / "serve/glm5_chat_template.jinja", _think_tag_reply(_glm_call), _glm_call, "glm5"),
    "mistral": Family(mistral5.ARCH, "</s>", ["<s>", "</s>", "[INST]", "[/INST]", "[IMG]", "[IMG_END]", *mistral5.TAGS], MISTRAL_TEMPLATE, _mistral_reply,
                      _mistral_call, mistral5.FAMILY),
    "muse": Family("muse", "<|eot|>", ["<|begin_of_text|>", "<|end_of_text|>", "<|image|>", *muse.TAGS], MUSE_TEMPLATE, _muse_reply, _muse_call, muse.FAMILY),
    "inkling": Family("inkling2", inkling_dialect.END_SAMPLING, _INK, INKLING_TEMPLATE, _inkling_reply, _inkling_call, "inkling2"),
}


# ------------------------------------------------------------------------------------------------ tokenizer and engine
class Words:
    """A tokenizer whose ordinary tokens are words, numbered as they come: a stream has a chunk for each word, not for each byte."""
    ALWAYS = ()
    _WORD = re.compile(r"\s*[^\W_]+|\s+|.", re.S)

    def __init__(self, specials, end):
        self.tokens = list(specials)
        self.n_special = len(self.tokens)
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.special_ids = {"eos": self.ids[end]}
        self.control_tokens = list(specials)
        self.max_special_len = max(map(len, specials))
        self._split = re.compile("(" + "|".join(re.escape(s) for s in sorted(specials, key=len, reverse=True)) + ")")

    @property
    def token_types(self):
        return [3] * self.n_special + [1] * (len(self.tokens) - self.n_special)

    def _id(self, word):
        if word not in self.ids:
            self.ids[word] = len(self.tokens)
            self.tokens.append(word)
        return self.ids[word]

    def encode_marked(self, text, parse_special=False, plain=()):
        out, marks, start = [], [], 0

        def words(s):
            out.extend(self._id(w) for w in self._WORD.findall(s))
        for m in self._split.finditer(text) if parse_special else ():
            if any(a <= m.start() < b for a, b in plain):
                continue
            words(text[start:m.start()])
            out.append(self.ids[m.group()])
            start = m.end()
            marks.append((start, len(out)))
        words(text[start:])
        return out, marks

    def encode(self, text, parse_special=False, plain=()):
        return self.encode_marked(text, parse_special, plain)[0]

    def token_bytes(self, t):
        return self.tokens[t].encode("utf-8") if t < len(self.tokens) else b"<%d>" % t       # (a picture's own ids are past the words)

    def decode(self, ids, errors="replace"):
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8", errors)


class Says(MockEngine):
    """Says the replies a test gives it, one after the other (the last one again), each up to its end token or `max_new`."""

    def __init__(self, tok, end, max_context=32768):
        self.end = end
        super().__init__(tok, "", max_context=max_context)
        self.prompts, self.last = [], {}

    def says(self, *replies):
        self.scripts = [self.tok.encode(r, parse_special=True) + [self.end] for r in replies]
        self.script, self.turns = self.scripts[0], 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        n = 0
        try:
            for t in super().generate(ids, max_new, sampling, cancel, embeddings):
                n += 1
                yield t
        finally:
            self.last = {"generated": n, "prompt_tokens": len(ids), "prompt_ms": 5.0, "decode_ms": n * 10.0, "finish": "stop"}


class Server:
    """A running server of one family; `post` answers (status, text)."""

    def __init__(self, name, vision=None, **settings):
        self.kind = kind = FAMILIES[name]
        self.tok = Words(kind.specials, kind.end)
        self.engine = Says(self.tok, self.tok.ids[kind.end])
        template = kind.template
        if isinstance(template, str):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "chat_template.jinja"
                path.write_text(template, encoding="utf-8")
                template = frontend.ChatTemplate(path)
        else:
            template = frontend.ChatTemplate(template)
        self.svc = Service(self.engine, self.tok, template, model_name=default_model_name({"arch": kind.arch, "model_name": "qwen4-35b-a3b" if name == "qwen4" else None}), vision=vision)
        self.svc.model_arch = kind.arch
        self.svc.set_family(kind.family)
        self.svc.offline = True                          # no look for updates
        for k, v in settings.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.httpd.shutdown()
        self.httpd.server_close()
        frontend.use_family(None)

    def post(self, path, body):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()


# ------------------------------------------------------------------------------------------------ the three chat APIs
def request(api, text, tools=(), stream=False, max_tokens=2000, choice=None, **more) -> tuple[str, dict]:
    """(path, body) of a request with one user message.  `tools`: {"name", "description", "parameters"}; `choice`: "none"."""
    tools = list(tools)
    if api == "chat":
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                **({"tools": [{"type": "function", "function": t} for t in tools]} if tools else {}), **({"tool_choice": choice} if choice else {})}
        path = "/v1/chat/completions"
    elif api == "responses":
        body = {"input": text, "max_output_tokens": max_tokens, **({"tools": [{"type": "function", **t} for t in tools]} if tools else {}),
                **({"tool_choice": choice} if choice else {})}
        path = "/v1/responses"
    else:
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                **({"tools": [{"name": t["name"], "description": t.get("description", ""), "input_schema": t["parameters"]} for t in tools]} if tools else {}),
                **({"tool_choice": {"type": choice}} if choice else {})}
        path = "/v1/messages"
    return path, {"model": "m", "stream": stream, **body, **more}


def sse(raw: str) -> list[dict]:
    return [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]


def calls_and_text(api, raw, stream) -> tuple[list, str, list]:
    """What a client reads from an answer: ([(name, arguments)], text, [call ids])."""
    calls, text = {}, ""
    if api == "chat":
        if not stream:
            m = json.loads(raw)["choices"][0]["message"]
            return ([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []], m.get("content") or "",
                    [c["id"] for c in m.get("tool_calls") or []])
        for e in sse(raw):
            d = e["choices"][0]["delta"]
            text += d.get("content") or ""
            for c in d.get("tool_calls") or []:
                cur = calls.setdefault(c["index"], [None, "", None])
                cur[0], cur[2] = cur[0] or c["function"].get("name"), cur[2] or c.get("id")
                cur[1] += c["function"].get("arguments") or ""
    elif api == "responses":
        out = json.loads(raw) if not stream else next(e["response"] for e in reversed(sse(raw)) if e["type"].startswith("response.") and "response" in e)
        for i, item in enumerate(out["output"]):
            if item["type"] == "function_call":
                calls[i] = [item["name"], item["arguments"], item["call_id"]]
            elif item["type"] == "message":
                text += "".join(p.get("text", "") for p in item["content"])
    elif not stream:
        for i, b in enumerate(json.loads(raw)["content"]):
            if b["type"] == "tool_use":
                calls[i] = [b["name"], json.dumps(b["input"]), b["id"]]
            elif b["type"] == "text":
                text += b["text"]
    else:
        for e in sse(raw):
            if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use":
                calls[e["index"]] = [e["content_block"]["name"], "", e["content_block"]["id"]]
            elif e["type"] == "content_block_delta":
                d = e["delta"]
                text += d.get("text", "") if d["type"] == "text_delta" else ""
                if d["type"] == "input_json_delta":
                    calls[e["index"]][1] += d["partial_json"]
    return [(n, json.loads(a or "{}")) for n, a, _ in calls.values()], text, [i for _, _, i in calls.values()]
