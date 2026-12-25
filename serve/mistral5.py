"""serve/mistral5.py - Mistral 5 Nano (NemoChonk-Nano-95B-A7B) for the server: its prompt, its replies, its engine.

The model writes (Mistral's tekken v15; every tag is one control token of its vocabulary)

    [THINK]reasoning[/THINK]answer</s>
    [THINK]reasoning[/THINK][TOOL_CALLS]NAME[ARGS]{"k": "v"}[TOOL_CALLS]NAME2[ARGS]{...}</s>

It opens its thinking itself and always thinks; its template knows three levels (low, high, max).  The arguments are JSON as they
are, so MistralOutputParser reads the reply directly (no detour over the Qwen call form).  A client hears of a call at its name and
gets the arguments in one piece once they are read: in rare replies they are no JSON (mend_args), and what was sent cannot be taken back.

The model has two engines in the one Speedy binary.  On two cards that fit it the fast one runs (src/fastcore/mistral5_serve; its INFO
line says model=mistral5): the fast core's protocol, with seats, logprobs, token biases, presence and frequency penalties, JSON grammars
and session files.  Elsewhere the `mistral5_nc` part (engines/mistral5, from Strata, MIT): one request at a time and none of these.
Pictures go to the engine's own vision tower in both.
Everything here is reached only when the config or the model file is this family's (is_mistral5 / Service.set_family).
"""
from __future__ import annotations

import functools
import json
import os
import re
import secrets
import struct

from serve.ds_pictures import DsPictures, args_after
from serve.frontend import FINITE, Event, OutputParser, ToolCall

FAMILY = "mistral5"
ARCH = "nemochonk"                              # general.architecture of its GGUF files
ARCHS = (ARCH, "mistral5")                      # the config's "arch" values that mean this family
EXE_PREFIX = "speedy-mistral5"
MODEL_NAME = "mistral-5-nano"

THINK, THINK_END, CALLS, ARGS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
TAGS = (THINK, THINK_END, CALLS, ARGS)
EOS, IMAGE = "</s>", "[IMG]"
WRAP_UP = "\n\nI have thought about this long enough; time to give my answer." + THINK_END

# Clients' words -> this server's level.  The template has low, high and max; "medium" is its high with a smaller budget.  The model
# cannot answer without thinking (there is no such prompt form), so "none" is the shortest: low.
EFFORT = {"none": "low", "off": "low", "minimal": "low", "disabled": "low", "false": "low", "low": "low", "medium": "medium",
          "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}
TEMPLATE_LEVEL = {"low": "low", "medium": "high", "high": "high", "max": "max"}
DEFAULT_LEVEL = "high"
BUDGET = {"low": 2048, "medium": 4096, "high": 8192, "max": 32768}       # thinking tokens, when nothing else names a budget

REFUSED = {"logprobs": "logprobs: not supported by the Mistral 5 engine",
           "logit_bias": "logit_bias: not supported by the Mistral 5 engine"}
PENALTIES = {"repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0}


# ------------------------------------------------------------------------------------------------ which model
@functools.lru_cache(maxsize=16)
def _gguf_arch(path: str, mtime: float) -> str:
    """general.architecture of a GGUF file when it is the first key (every converter writes it there); "" otherwise."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            f.read(20)                                               # version, tensor count, key count
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 64 or f.read(n) != b"general.architecture" or struct.unpack("<I", f.read(4))[0] != 8:
                return ""
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace") if n <= 64 else ""
    except (OSError, struct.error):
        return ""


def model_of(args) -> str | None:
    return args_after([str(a) for a in args or []], "--native") or args_after([str(a) for a in args or []], "--model")


def _file_arch(args, cwd=None) -> str:
    path = model_of(args)
    if not path:
        return ""
    path = os.path.join(cwd or ".", path)
    try:
        return _gguf_arch(path, os.path.getmtime(path))
    except OSError:
        return ""


def is_engine(exe, args, cwd=None) -> bool:
    """These start arguments run this family's engine: its own program, or the one binary with a model file of this architecture."""
    base = str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return base.startswith(EXE_PREFIX) or _file_arch(args, cwd) == ARCH


def is_mistral5(cfg) -> bool:
    """The run config is this family's: its "arch"; without one, its engine program or its model file."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch"):
        return cfg["arch"] in ARCHS
    return is_engine(cfg.get("exe"), cfg.get("args"), cfg.get("cwd"))


def engine_args(cfg: dict, n_gpus: int = 1, main_last: bool = False) -> list[str]:
    """The start arguments: the config's own, "user_args" over them.  With a second card in the config and no word about it in the
    args, that card keeps experts for the first one.  "mtp": false leaves the draft model out."""
    from speedy_control import user_args
    args = [str(a) for a in cfg.get("args") or []]
    if cfg.get("user_args"):
        args = user_args.merge(args, cfg["user_args"])
    if n_gpus >= 2 and not {"--gpu-ids", "--gpus", "--peer-device"} & set(args):
        main, helper = (n_gpus - 1, 0) if main_last else (0, 1)          # (cards given by role are listed with the main one last)
        args += ["--gpu-ids", str(main), "--peer-device", str(helper), "--peer-direct", "1"]
    if cfg.get("mtp") is False:
        out, skip = [], False
        for a in args:
            if skip:
                skip = False
            elif a in ("--mtp-gguf", "--mtp-dir", "--mtp", "--mtp-depth"):
                skip = True
            else:
                out.append(a)
        args = out + ["--mtp", "0"]
    return args


def sampling_keys(sampling: dict) -> str:
    """The keys this engine reads, and no other.  It draws greedily without a temperature; its own min_p default is not used."""
    def num(key):
        v = sampling.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    t = num("temperature")
    if t is None or t <= 0:
        return ""
    keys = f" temperature={t!r}"
    p = num("top_p")
    if p is not None and p < 1.0:
        keys += f" top_p={p!r}"
    m = num("min_p")
    keys += f" min_p={m if m is not None and 0.0 < m <= 1.0 else 0.0!r}"
    k, seed = sampling.get("top_k"), sampling.get("seed")
    if isinstance(k, int) and not isinstance(k, bool) and k > 0:
        keys += f" top_k={k}"
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        seed = secrets.randbelow(2 ** 63 - 2) + 1            # (told none, this engine takes the same one for every request)
    return keys + f" seed={seed or 2 ** 63 - 1}"             # (0 is a seed too, and this engine's keys want a positive one)


def is_fast(engine) -> bool:
    """The engine that runs is the fast one for two cards (src/fastcore/mistral5_serve): its INFO line says so."""
    info = getattr(engine, "info", None)
    return isinstance(info, dict) and info.get("model") == FAMILY


def fast_keys(sampling: dict) -> str:
    """After the common keys, for the fast engine: it takes any top_k, and none when the request names none."""
    k = sampling.get("top_k")
    return f" top_k={k if isinstance(k, int) and not isinstance(k, bool) and k > 0 else 0}"


def check_request(req, engine=None) -> None:
    """ValueError (a 400) for what the engine that runs cannot do, instead of an answer that quietly ignores it."""
    if not isinstance(req, dict):
        return
    if is_fast(engine):
        for name in ("repetition_penalty", "repeat_penalty"):
            v = req.get(name)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 1.0:
                raise ValueError(f"{name}: not supported by the Mistral 5 engine (presence_penalty and frequency_penalty are)")
        return
    if req.get("logprobs") or req.get("top_logprobs"):
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])
    for key, off in PENALTIES.items():
        for name in (key, "repeat_penalty") if key == "repetition_penalty" else (key,):
            v = req.get(name)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != off:
                raise ValueError(f"{name}: not supported by the Mistral 5 engine")


# ------------------------------------------------------------------------------------------------ the prompt
def is_mistral_template(source: str) -> bool:
    return "[MODEL_SETTINGS]" in source and "[AVAILABLE_TOOLS]" in source and THINK in source


def level_of(kwargs: dict | None) -> str:
    kwargs = kwargs or {}
    if kwargs.get("enable_thinking") is False:
        return "low"
    return EFFORT.get(str(kwargs.get("reasoning_effort") or "").strip().lower(), DEFAULT_LEVEL)


def _wrapped(tool):
    if not isinstance(tool, dict) or isinstance(tool.get("function"), dict):
        return tool
    return {"type": "function", "function": {"name": tool.get("name", ""), "description": tool.get("description") or "",
                                             "parameters": tool.get("parameters") or {"type": "object", "properties": {}}}}


def _arguments(value):
    """A call's arguments for the template, which writes objects as JSON with the model's own spacing."""
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else {}
        except ValueError:
            return json.dumps(value, ensure_ascii=False)
        if not isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False)
    return value or {}


def _message(m, last: bool):
    if not isinstance(m, dict):
        return m
    out = dict(m)
    if out.get("role") == "developer":
        out["role"] = "system"
    if isinstance(out.get("content"), list):          # the template's words for the part types
        parts = []
        for p in out["content"]:
            if isinstance(p, dict) and p.get("type") in ("input_text", None) and "text" in p:
                p = {"type": "text", "text": p.get("text")}
            elif isinstance(p, dict) and p.get("type") == "input_image":
                p = {**p, "type": "image"}
            parts.append(p)
        out["content"] = parts
    if out.get("tool_calls"):
        calls = []
        for c in out["tool_calls"]:
            fn = c.get("function") if isinstance(c, dict) and isinstance(c.get("function"), dict) else c
            if isinstance(fn, dict):
                c = {**c, "function": {**fn, "arguments": _arguments(fn.get("arguments"))}}
            calls.append(c)
        out["tool_calls"] = calls
    elif last and out.get("role") == "assistant":
        out["prefix"] = True                            # the reply goes on from this text: no end token after it
    return out


def render(template, messages, tools, add_generation_prompt: bool = True, **kwargs) -> str:
    """The model's own template, with the variables it wants."""
    level = TEMPLATE_LEVEL[level_of(kwargs)]
    kw = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking", "thinking_mode")}
    msgs = [_message(m, add_generation_prompt and i == len(messages) - 1) for i, m in enumerate(messages)]
    return template.render(messages=msgs, tools=[_wrapped(t) for t in tools] if tools else None, reasoning_effort=level,
                           bos_token="<s>", eos_token=EOS, add_generation_prompt=add_generation_prompt, **kw)


def own_turn(reasoning: str) -> tuple[str, str, str]:
    """Where the template writes a reply with this thinking: (what stands before it, its beginning, its end): server.py OWN_TURNS."""
    return "", THINK + reasoning + THINK_END, EOS


def template_caps(render_, user, tools, tool_prompt, history) -> dict[str, bool]:
    def calls(count):
        made = [{"id": f"call{i}", "function": {"name": f"speedy_caps_call_{i}", "arguments": {"arg": f"speedy_caps_arg_{i}"}}}
                for i in range(count)]
        prompt = render_([user, {"role": "assistant", "content": "", "tool_calls": made}]
                         + [{"role": "tool", "tool_call_id": f"call{i}", "content": f"speedy_caps_result_{i}"} for i in range(count)]
                         + [user], tools)
        return all(f'{CALLS}speedy_caps_call_{i}{ARGS}{{"arg": "speedy_caps_arg_{i}"}}' in prompt
                   and f"[TOOL_RESULTS]speedy_caps_result_{i}[/TOOL_RESULTS]" in prompt for i in range(count))
    return {"supports_tools": all(s in tool_prompt for s in ("speedy_caps_call_0", "speedy_caps_description", "[AVAILABLE_TOOLS]")),
            "supports_tool_calls": calls(1),
            "supports_system_role": "speedy_caps_system" in render_([{"role": "system", "content": "speedy_caps_system"}, user]),
            "supports_parallel_tool_calls": calls(2),
            "supports_preserve_reasoning": "speedy_caps_reasoning" in render_(history)}


def force_text(force):
    """forced_call's opening of a call (in the Qwen form) -> the same opening in this model's spelling."""
    if not force:
        return force
    m = re.search(r"<function=([^>\n]+)>", force)
    return CALLS + (m.group(1) + ARGS if m else "")


def _single(tok, text) -> int | None:
    ids = tok.encode(text, parse_special=True)
    return int(ids[0]) if len(ids) == 1 else None


def stop_ids(tok) -> set[int]:
    i = _single(tok, EOS)
    return {2 if i is None else i}


def tag_ids(tok) -> set[int]:
    return {i for i in (_single(tok, t) for t in TAGS) if i is not None}


# ------------------------------------------------------------------------------------------------ the reply
_TAG_RE = re.compile("|".join(re.escape(t) for t in TAGS))
_NAME_MAX = 256
_CTRL = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}

# a quote behind a number, true, false or null ({"id": 5", "x": 1})
_BARE = re.compile(r"[:\[,]\s*(?:-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)\Z")


def mend_args(s: str, props: dict | None = None) -> dict | None:
    """The arguments object of s without such quotes, and with a list closed that is still open where its object ends ({"a": ["b"}), None when
    it is none then.  Only where the JSON reader stops, so text inside a string is never touched; every other slip has more than one
    reading and is not guessed.  `props`: the tool's parameters; a name beside them after a list was closed shows that it was read wrongly."""
    closed = False
    for _ in range(64):
        try:
            args = json.loads(s, strict=False, **FINITE)
            return args if isinstance(args, dict) and not (closed and props and any(k not in props for k in args)) else None
        except json.JSONDecodeError as e:
            if s[e.pos:e.pos + 1] == "}" and (e.msg == "Expecting ',' delimiter" or s[:e.pos].rstrip().endswith("[")):
                s, closed = s[:e.pos] + "]" + s[e.pos:], True             # (behind a value the reader wants a comma here only inside a list)
                continue
            if s[e.pos:e.pos + 1] != '"' or not _BARE.search(s, 0, e.pos):
                return None
            s = s[:e.pos] + s[e.pos + 1:]
        except (ValueError, RecursionError):
            return None
    return None


class MistralOutputParser(OutputParser):
    """Reads the model's reply as typed events.  feed_token() is told which pieces are control tokens: only those are tags, the same
    characters in ordinary text (a reply about this very format) stay text.  feed() takes text whose tags are tags (what the server
    writes itself, and tests).  `state` is "reasoning", "content" or "call" as in OutputParser, which the server's budgets read."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=True, tools=tools, stream_tools=stream_tools, recover=recover, declared_only=declared_only,
                         deferred=deferred)
        self.wrap_up, self.wrap_up_short = WRAP_UP, THINK_END
        self.opening = False
        self.begun = False                      # something was written: a reply that does not open with [THINK] is the answer
        self._clear_call()

    def _clear_call(self) -> None:
        self.call: ToolCall | None = None       # the call whose arguments are being read
        self.name, self.raw = "", ""            # its name so far; everything of it as written (when it turns out to be text)
        self.json: list[str] = []               # its arguments so far
        self.depth, self.in_str, self.esc = 0, False, False
        self.unsure = False                     # what was read is no JSON object: the call's whole text decides (_mended)

    @property
    def clean(self) -> bool:
        return self.state != "call"

    # ---- input
    def feed(self, delta: str) -> list[Event]:
        out, at = [], 0
        for m in _TAG_RE.finditer(delta):
            out += self._text(delta[at:m.start()]) + self._tag(m.group())
            at = m.end()
        return self._stamp(out + self._text(delta[at:]))

    def feed_token(self, piece: str, *, is_special: bool) -> list[Event]:
        if not is_special:
            return self._stamp(self._text(piece))
        tag = next((t for t in TAGS if piece.endswith(t)), None)
        if tag is None:
            return self._stamp(self._text(piece))
        return self._stamp(self._text(piece[:-len(tag)]) + self._tag(tag))     # (before it: the end of a broken character)

    def finish(self, reason: str | None = None) -> list[Event]:
        if self.state != "call":
            return []
        natural = reason in (None, "stop")
        if self.call is not None and not self.json and not self.unsure and natural:
            return self._stamp(self._done("{}"))                      # [ARGS] and nothing after it: a call without arguments
        if self.call is None:
            return self._stamp(self._as_text())
        if natural and (mended := self._mended()) is not None:
            return self._stamp(mended)
        if self.unsure and (natural or not self.stream_tools) or not self._declares_tool(self.call.name):
            return self._stamp(self._as_text())
        # the reply ended inside the arguments: never run, and said unless the finish reason says it ("length", a cancel)
        name, announced = self.call.name, self.stream_tools
        self.lost.append({"name": name, "outcome": "reported" if natural else "cut", "raw": self.raw})
        text = (f"[The call of the tool \"{name}\" was malformed (the model's output ended inside it) and was NOT run. "
                "Write the call again.]") if natural else "" if announced else self.raw
        self._clear_call()
        self.state = "content"
        return [Event("content", text)] if text else []

    # ---- tags and text
    def _tag(self, tag: str) -> list[Event]:
        first, self.begun = not self.begun, True
        if self.state == "call":
            if tag == ARGS and self.call is None:
                return self._open()
            # the next tag before the arguments' end: an empty [ARGS] is a call without arguments, anything else is no call
            out = self._done("{}") if self.call is not None and not self.json and not self.unsure else self._mended()
            return (self._as_text() if out is None else out) + self._tag(tag)
        if tag == THINK_END:
            if self.state == "reasoning":
                self.state = "content"
            return []                                                # (a stray one in the answer is dropped)
        if tag == THINK:
            if self.state == "reasoning" and not first:
                return []
            self.state = "reasoning"
            return []
        if self.state == "reasoning" and not first:
            return [Event("reasoning", tag)]                         # a call inside the thinking is a thought, not an act
        self.state = "content"
        if tag == ARGS:
            return [Event("content", tag)]
        self._clear_call()
        self.state, self.raw = "call", CALLS
        return []

    def _text(self, text: str) -> list[Event]:
        if not text:
            return []
        if not self.begun:
            self.begun, self.state = True, "content"
        if self.state != "call":
            return [Event(self.state, text)]
        if self.call is None:                                        # the name
            self.name += text
            self.raw += text
            if len(self.name) > _NAME_MAX or "\n" in self.name.strip():
                return self._as_text()
            return []
        return self._arguments(text)

    def _as_text(self) -> list[Event]:
        """What was read of a call was none: it is the text it is."""
        raw, name, announced = self.raw, self.call.name if self.call else "", self._announced()
        self._clear_call()
        self.state = "content"
        self.unread += 1
        if announced:                                                # the client saw it start: say how it ended, not its text again
            self.lost.append({"name": name, "outcome": "reported", "raw": raw})
            return [Event("content", f"[The call of the tool \"{name}\" was malformed and was NOT run. Write the call again.]")]
        return [Event("content", raw)]

    def _open(self) -> list[Event]:
        name = self.name.strip()
        name = name if name in self.schemas else self.aliases.get(name, name)
        self.raw += ARGS
        if not name or not self._callable(name):                    # a tool nobody declared is not run
            if name and len(self.unread_names) < 5:
                self.unread_names.append(name[:80])
            return self._as_text()
        self.call = ToolCall(name=name, arguments={})
        return [Event("tool_start", call=self.call)] if self._announced() else []

    def _announced(self) -> bool:
        """The call was sent to the client when it began.  One of a tool nobody declared waits for its end: it may be none."""
        return self.call is not None and self.stream_tools and self._declares_tool(self.call.name)

    def _arguments(self, text: str) -> list[Event]:
        """The JSON object, character by character: strings and nesting are followed to find its end.  A raw line break inside a string
        (not JSON) is written as the escape it stands for."""
        if self.unsure:
            self.raw += text
            return []
        at, piece = 0, []
        for at, c in enumerate(text):
            if not self.depth:
                if c.isspace():
                    continue
                if c != "{":
                    self.raw += text
                    self.unsure = True
                    return []
                self.depth = 1
            elif self.in_str:
                if self.esc:
                    self.esc = False
                elif c == "\\":
                    self.esc = True
                elif c == '"':
                    self.in_str = False
                elif c < " ":
                    c = _CTRL.get(c, f"\\u{ord(c):04x}")
            elif c == '"':
                self.in_str = True
            elif c in "{[":
                self.depth += 1
            elif c in "}]":
                self.depth -= 1
            piece.append(c)
            if not self.depth:
                break
        if not piece:
            self.raw += text
            return []
        self.json.append("".join(piece))
        if self.depth:
            self.raw += text
            return []
        whole = "".join(self.json)
        try:
            json.loads(whole)
        except (ValueError, RecursionError):
            self.raw += text
            self.unsure = True                                       # its end may be another one: read on to the next tag
            return []
        rest = text[at + 1:]
        return self._done(whole) + (self._text(rest) if rest.strip() else [])

    def _mended(self) -> list[Event] | None:
        """The model ended a call whose arguments are no JSON.  mend_args, or, for a tool with required arguments, a call without any:
        the client refuses it, the model reads the error and writes it again.  As text it would end an agent's session, and a guess
        could write a wrong file.  None: neither."""
        if self.call is None or self.schemas and not self._declares_tool(self.call.name):
            return None
        name, params = self.call.name, (self.schemas.get(self.call.name) or {}).get("parameters") or {}
        args = mend_args(self.raw.split(ARGS, 1)[1].strip(), params.get("properties"))
        if args is not None:
            self.notes.append(f"{name}: a quote behind a bare value left out, or a list closed at its object's end")
        elif params.get("required"):
            args = {}
            self.notes.append(f"{name}: arguments that are no JSON, sent without any")
        else:
            return None
        return self._done(json.dumps(args, ensure_ascii=False))

    def _done(self, whole: str) -> list[Event]:
        call, start = self.call, [] if self._announced() else [Event("tool_start", call=self.call)]
        call.arguments = json.loads(whole, **FINITE)
        try:
            json.dumps(json.loads(whole), allow_nan=False)
        except ValueError:                                           # (NaN or 1e999: no JSON for a client)
            whole = json.dumps(call.arguments, ensure_ascii=False)
        self._clear_call()
        self.state, self.lead = "content", True
        out = [*start, Event("tool_args", whole, call)] if self.stream_tools else []
        return out + [Event("tool_call", call=call)]


# ------------------------------------------------------------------------------------------------ pictures
class MistralPictures(DsPictures):
    """The engine's own Pixtral tower (--mmproj).  A picture fills one [IMG] position per 28 x 28 pixels, one more at the end of every
    row but the last, and [IMG_END].  The engine scales a picture itself (bicubic, sides rounded up to 28, at most 1540); only a
    picture over `max_tokens` is made smaller here."""

    CELL, MAX_SIDE = 28, 1540

    def __init__(self, image_token: int, end_token: int, max_tokens: int = 1024, tmp_dir=None):
        super().__init__(image_token, max_tokens, 0, tmp_dir)
        self.end_token = int(end_token)

    @classmethod
    def from_config(cls, cfg: dict, tok=None, tmp_dir=None):
        """None without --mmproj in the engine's arguments.  The config's "image_max_tokens" is the limit for one picture."""
        args = engine_args(cfg)
        pad, end = (_single(tok, IMAGE), _single(tok, "[IMG_END]")) if tok is not None else (None, None)
        if not args_after(args, "--mmproj") or pad is None or end is None:
            return None
        most = cfg.get("image_max_tokens")
        most = most if isinstance(most, int) and not isinstance(most, bool) and 16 <= most <= 3080 else 1024
        return cls(pad, end, most, tmp_dir)

    @classmethod
    def cells(cls, width: int, height: int) -> tuple[int, int]:
        """(columns, rows) of a picture: the engine's rule (nc_mmproj.hpp target_side)."""
        ratio = max(1.0, max(width, height) / cls.MAX_SIDE)
        return tuple(-(-max(1, round(n / ratio)) // cls.CELL) for n in (width, height))

    @classmethod
    def span(cls, width: int, height: int) -> int:
        w, h = cls.cells(width, height)
        return w * h + h - 1

    def fit(self, width: int, height: int) -> tuple[int, int]:
        w, h, scale = width, height, 1.0
        while self.span(w, h) > self.max_tokens and max(w, h) > self.CELL:
            scale *= 0.97
            w, h = max(1, round(width * scale)), max(1, round(height * scale))
        return w, h

    def prepare(self, data: bytes) -> tuple[int, int, bytes]:
        im = self.decode(data)
        size = self.fit(im.width, im.height)
        if max(size) > 16384:                                       # (a thread-thin picture: the engine's limit for a side)
            size = tuple(max(1, round(n * 16384 / max(size))) for n in size)
        if size != im.size:
            from PIL import Image
            im = im.resize(size, Image.BICUBIC)
        return im.width, im.height, im.tobytes()

    def run(self, width: int, height: int) -> list[int]:
        return [self.image_token] * self.span(width, height) + [self.end_token]
