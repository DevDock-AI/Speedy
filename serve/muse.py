"""serve/muse.py - Muse Glimmer 1.5 for the server: its prompt, its replies, its engine.

A reply is a chain of messages; the prompt ends inside the first one's head (`<|start|>assistant`):

     to=self<|message|>reasoning<|eom|><|start|>assistant to=commentary<|message|>said while it works<|eom|>
    <|start|>assistant to=NAME<|message|><atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="k">value</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eot|>              or   <|start|>assistant to=user<|message|>answer<|eot|>

<|eom|> ends a message, <|eot|> the turn; they, <|start|> and <|message|> are control tokens.  Strings stand in a parameter as they are,
everything else as JSON.  The model knows four levels (low, medium, high, xhigh) and thinks at each of them.
The template writes a date only when it is given one; none is given here, for a new date at midnight would make every chat be read again.
"""
from __future__ import annotations

import array
import html
import json
import math
import re

from serve import frontend
from serve.ds_pictures import DsPictures
from serve.frontend import Event, OutputParser, ToolCall

FAMILY = "muse"
ARCHS = ("muse", "muse_glimmer")                 # the config's "arch" values that mean this family
MODEL_NAME = "muse-glimmer-1.5"
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}               # the model's generation_config.json

START, MESSAGE, EOM, EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
TAGS = (START, MESSAGE, EOM, EOT)
ENDS = (EOT, "<|end_of_text|>")
NEXT = EOM + START + "assistant"                 # the end of a message and the head of the next one, up to its recipient
WRAP_UP = "\n\nI have thought about this long enough; time to act on it or give my answer." + NEXT

EFFORT = {"none": "low", "off": "low", "minimal": "low", "disabled": "low", "false": "low", "low": "low", "medium": "medium", "high": "high",
          "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}
DEFAULT_LEVEL = "high"
BUDGET = {"low": 2048, "medium": 4096, "high": 8192, "xhigh": 32768}       # thinking tokens, when nothing else names a budget


# What the template changes in every text ("<|" becomes "< |"), so that no control token can come out of it.  The server marks these before it
# renders (Service.literals): the text keeps its form and is encoded as text.
BROKEN_UP = ("<|", "<image>", "<video>")


def is_muse(cfg) -> bool:
    return isinstance(cfg, dict) and cfg.get("arch") in ARCHS


# ------------------------------------------------------------------------------------------------ the prompt
def is_muse_template(source: str) -> bool:
    return MESSAGE in source and "atem:function_calls" in source and "to=self" in source


def level_of(kwargs: dict | None) -> str:
    kwargs = kwargs or {}
    if kwargs.get("enable_thinking") is False:
        return "low"
    return EFFORT.get(str(kwargs.get("reasoning_effort") or "").strip().lower(), DEFAULT_LEVEL)


def _arguments(value) -> dict:
    """A call's arguments as the template wants them: an object.  Text that is none (a client's broken history) stays readable."""
    if isinstance(value, str):
        try:
            parsed = json.loads(value, strict=False) if value.strip() else {}
        except (ValueError, RecursionError):
            parsed = None
        return parsed if isinstance(parsed, dict) else {"arguments": value}
    return value if isinstance(value, dict) else {}


def _messages(messages) -> list:
    out, names = [], {}
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function") if isinstance(c, dict) and isinstance(c.get("function"), dict) else c
                if isinstance(fn, dict):
                    c = {**c, "function": {**fn, "arguments": _arguments(fn.get("arguments"))}}
                    names[c.get("id")] = fn.get("name")
                calls.append(c)
            m["tool_calls"] = calls
        if m.get("role") == "tool" and not m.get("name"):
            m["name"] = names.get(m.get("tool_call_id")) or m.get("tool_call_id") or "tool"
        out.append(m)
    return out


def render(template, messages, tools, add_generation_prompt: bool = True, **kwargs) -> str:
    """The model's own template.  A last message by the assistant is gone on with: its end token is left out."""
    kw = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking", "thinking_mode")}
    msgs = _messages(messages)
    last = msgs[-1] if msgs and isinstance(msgs[-1], dict) else {}
    goes_on = add_generation_prompt and last.get("role") == "assistant" and not last.get("tool_calls") and bool(last.get("content"))
    text = template.render(messages=msgs, tools=tools or None, reasoning_effort=level_of(kwargs), bos_token="<|begin_of_text|>",
                           add_generation_prompt=add_generation_prompt and not goes_on, **kw)
    return text[:-len(EOT)] if goes_on and text.endswith(EOT) else text


_AROUND = re.compile(r"\s*(<\|(?:eom|eot|message)\|>)\s*")


def _settled(text: str) -> str:
    return _AROUND.sub(r"\1", text).strip()


def stored_turns(path, tok) -> dict[str, list[int]]:
    """The model's turns in a chat's file (src/fastcore/muse/seats.h: a head of 40 bytes, then the tokens), by their text: what own_tokens() needs to
    go on from a chat that another process saved. {}: not such a file."""
    try:
        with open(path, "rb") as f:
            head = f.read(40)
            n = int.from_bytes(head[24:28], "little") if len(head) == 40 and head[:8] == b"MUSECV2\0" else 0
            ids = array.array("i", f.read(4 * n)) if 0 < n <= 1 << 20 else []
    except (OSError, ValueError):
        return {}
    opens, eom, eot = [tok.encode(t, parse_special=True) for t in (START + "assistant", "<|eom|>", EOT)]
    out, k = {}, 0
    while k + len(opens) <= len(ids):
        if list(ids[k:k + len(opens)]) != opens or (k and ids[k - 1] == eom[0]):      # (behind <|eom|> the same turn goes on)
            k += 1
            continue
        k += len(opens)
        end = k
        while end < len(ids) and ids[end] != eot[0]:
            end += 1
        turn = list(ids[k:end])
        if turn and max(turn) < 1 << 30:
            out[_settled(tok.decode(turn))] = turn
        k = end
    return out


def own_tokens(messages, prompt, tok, written, plain=(), stored=None) -> list | None:
    """The turns of the prompt that this server's model wrote, as the tokens it wrote. The thinking comes back trimmed: ".\\n\\n" before <|eom|> is
    another token than ".", and from there on the chat would be read again. A turn whose text is that of its tokens, but for white space at the
    ends of its messages, takes them; any other is encoded as it stands. `plain`: the spans of quoted control tokens, no turn begins or ends at one.
    `stored`: turns of restored chats (stored_turns). [(text, where it starts), (ids, 0), (text, ..), ...], None: no such turn."""
    parts, at, start, quoted = [], 0, START + "assistant", {a for a, _ in plain}
    for m in messages:
        r = m.get("reasoning_content") if m.get("role") == "assistant" else None
        own = list(r.gen_ids or ()) if isinstance(r, written) else []
        if not own and not (stored and isinstance(r, str) and r.strip()):
            continue
        head = f"{start} to=self{MESSAGE}{r.strip()}"
        found = prompt.find(head, at)
        while found in quoted:
            found = prompt.find(head, found + 1)
        end = prompt.find(EOT, found)
        while end in quoted:
            end = prompt.find(EOT, end + 1)
        if found < 0 or end < 0:
            continue
        found += len(start)
        text = _settled(prompt[found:end])
        if own and own[-1] in stop_ids(tok):
            own.pop()                            # (the template writes it)
        ids = own if own and _settled(tok.decode(own)) == text else (stored or {}).get(text)
        if ids:
            parts += [(prompt[at:found], at), (ids, 0)]
            at = end
    return parts + [(prompt[at:], at)] if parts else None


def template_caps(render_, user, tools, tool_prompt, history) -> dict[str, bool]:
    def calls(count):
        made = [{"id": f"call{i}", "function": {"name": f"speedy_caps_call_{i}", "arguments": {"arg": f"speedy_caps_arg_{i}"}}} for i in range(count)]
        prompt = render_([user, {"role": "assistant", "content": "", "tool_calls": made}]
                         + [{"role": "tool", "tool_call_id": f"call{i}", "content": f"speedy_caps_result_{i}"} for i in range(count)] + [user], tools)
        return all(f'<atem:invoke name="speedy_caps_call_{i}">\n<atem:parameter name="arg">speedy_caps_arg_{i}</atem:parameter>' in prompt
                   and f'<tool_output name="speedy_caps_call_{i}">\nspeedy_caps_result_{i}\n' in prompt for i in range(count))
    return {"supports_tools": "speedy_caps_call_0" in tool_prompt and "speedy_caps_description" in tool_prompt, "supports_tool_calls": calls(1),
            "supports_system_role": "speedy_caps_system" in render_([{"role": "system", "content": "speedy_caps_system"}, user]),
            "supports_parallel_tool_calls": calls(2), "supports_preserve_reasoning": "speedy_caps_reasoning" in render_(history)}


def force_text(force):
    """forced_call's opening of a call (in the Qwen form) -> what follows `<|start|>assistant` here."""
    m = re.search(r"<function=([^>\n]+)>", force or "")
    return f' to={m.group(1)}{MESSAGE}<atem:function_calls>\n<atem:invoke name="{html.escape(m.group(1))}">\n' if m else force


def _single(tok, text) -> int | None:
    ids = tok.encode(text, parse_special=True)
    return int(ids[0]) if len(ids) == 1 else None


def answer_head(tok) -> str | None:
    """The tokens that open the answer, for the engine's grammar (serve/json_grammar.py): the end of a message's head, to the user."""
    ids = tok.encode(" to=user" + MESSAGE, parse_special=True)
    return ",".join(map(str, ids)) if _single(tok, MESSAGE) is not None and len(ids) <= 8 else None


def stop_ids(tok) -> set[int]:
    return {i for i in (_single(tok, t) for t in ENDS) if i is not None} or {200001, 200008}


def tag_ids(tok) -> set[int]:
    return {i for i in (_single(tok, t) for t in TAGS) if i is not None}


# ------------------------------------------------------------------------------------------------ the reply
_TAG_RE = re.compile("|".join(re.escape(t) for t in TAGS))
_TO = re.compile(r"\bto=(\S+)")
_INVOKE = re.compile(r'<atem:invoke name="([^"\n]*)">')
_PARAM = re.compile(r'\s*<atem:parameter name="([^"\n]*)">')
# the end of a value: a closing tag that the next parameter or the call's end follows, so that a value may speak of these tags itself
_VALUE_END = re.compile(r'</atem:parameter>(?=\s*(?:<atem:parameter name="|</atem:invoke>|</atem:function_calls>|\Z))')
_CLOSE = re.compile(r"\s*</atem:invoke>")
_OPEN = "<atem:function_calls>"
_BLOCKS = re.compile(r"(?:\s*<atem:function_calls>.*?</atem:function_calls>)+\s*", re.S)


def read_calls(body: str) -> tuple[list[tuple[str, dict[str, str]]], bool]:
    """The calls of a message as [(name, {parameter: text})]; False: something in it is broken (what is returned came before it)."""
    out, at = [], 0
    while m := _INVOKE.search(body, at):
        at, params = m.end(), {}
        while p := _PARAM.match(body, at):
            end = _VALUE_END.search(body, p.end())
            if end is None:
                return out, False
            params[html.unescape(p.group(1))] = body[p.end():end.start()]
            at = end.end()
        close = _CLOSE.match(body, at)
        if close is None and body[at:].strip() not in ("", "</atem:function_calls>"):
            return out, False
        out.append((html.unescape(m.group(1)), params))
        at = close.end() if close else len(body)
    return out, bool(out)


def unclosed_call(body: str) -> tuple[str, dict[str, str], str] | None:
    """A message with one call whose last parameter has no closing tag: (name, {parameter: text}, that parameter).  None: it is not that."""
    m = _INVOKE.search(body)
    if m is None or _INVOKE.search(body, m.end()):
        return None
    at, params = m.end(), {}
    while p := _PARAM.match(body, at):
        end, key = _VALUE_END.search(body, p.end()), html.unescape(p.group(1))
        if end is None:
            rest = body[p.end():].rstrip()
            while cut := next((t for t in ("</atem:invoke>", "</atem:function_calls>") if rest.endswith(t)), None):
                rest = rest[:-len(cut)].rstrip()
            params[key] = rest
            return html.unescape(m.group(1)), params, key
        params[key], at = body[p.end():end.start()], end.end()
    return None


class MuseOutputParser(OutputParser):
    """Reads the model's reply as typed events.  feed_token() is told which pieces are control tokens: only those are tags, the same
    characters in ordinary text stay text.  feed() takes text whose tags are tags (what the server writes itself, and tests).  `state` is
    "reasoning", "content" or "call"; while a head is read it is the last message's."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=True, tools=tools, stream_tools=stream_tools, recover=recover, declared_only=declared_only, deferred=deferred)
        self.wrap_up, self.wrap_up_short = WRAP_UP, NEXT + " to=user" + MESSAGE
        self.opening = False
        self.head: str | None = ""              # the head being read (the prompt opened the first one); None: inside a message
        self.to, self.body = "", ""             # a call's recipient and text
        self.said = False                       # something was said to the user: the next message starts a new paragraph
        self.gap = False
        self.held = ""                          # text to the user from a call's opening tag on (or what may become one), until the message ends
        self.shown = ""                         # what this message said so far: a call shown inside a code block is text

    @property
    def clean(self) -> bool:
        return self.head is None and self.state != "call" and not self.held

    # ---- input
    def feed(self, delta: str) -> list[Event]:
        out, at = [], 0
        for m in _TAG_RE.finditer(delta):
            out += self._text(delta[at:m.start()]) + self._tag(m.group())
            at = m.end()
        return self._stamp(out + self._text(delta[at:]))

    def feed_token(self, piece: str, *, is_special: bool) -> list[Event]:
        tag = next((t for t in TAGS if piece.endswith(t)), None) if is_special else None
        if tag is None:
            return self._stamp(self._text(piece))
        return self._stamp(self._text(piece[:-len(tag)]) + self._tag(tag))

    def finish(self, reason: str | None = None) -> list[Event]:
        if self.head is not None:
            text, self.head = self.head, None    # a reply that never opened a message: what it wrote is the answer
            return self._stamp([Event("content", text)]) if text.strip() and not self.said and not _TO.search(text) and self.state != "call" else []
        if self.state != "call":
            return self._stamp(self._settle(natural=reason in (None, "stop")))
        return self._stamp(self._call(natural=reason in (None, "stop")))

    # ---- tags and text
    def _tag(self, tag: str) -> list[Event]:
        if tag == MESSAGE:
            if self.head is None:
                return []
            m = _TO.search(self.head)
            self.to, self.head = m.group(1) if m else "user", None
            self.state = "reasoning" if self.to == "self" else "content" if self.to in ("user", "commentary") else "call"
            self.body = ""
            self.gap = self.state == "content" and self.said
            self.shown = ""
            return []
        out = [] if self.head is not None else self._call(natural=True) if self.state == "call" else self._settle(natural=True)
        if self.head is None or tag == START:
            self.head = ""
        return out

    def _text(self, text: str) -> list[Event]:
        if not text:
            return []
        if self.head is not None:
            self.head += text
            return []
        if self.state == "call":
            self.body += text
            return []
        if self.state == "content":
            return self._hold(text) if self.schemas else self._say(text)
        return [Event(self.state, text)]

    def _say(self, text: str) -> list[Event]:
        if not text:
            return []
        self.shown += text
        if self.gap:
            text, self.gap = "\n\n" + text, False
        self.said = True
        return [Event("content", text)]

    # ---- a call written straight behind what is said, inside the message to the user
    def _hold(self, text: str) -> list[Event]:
        text, self.held = self.held + text, ""
        at = text.find(_OPEN)
        if at < 0:
            at = next((len(text) - n for n in range(min(len(_OPEN) - 1, len(text)), 0, -1) if _OPEN.startswith(text[-n:])), len(text))
        self.held = text[at:]
        return self._say(text[:at])

    def _settle(self, natural: bool) -> list[Event]:
        """The message ends: held text is a call when nothing follows it, it is whole, every name may be called and no code is open."""
        body, self.held = self.held, ""
        if not body:
            return []
        self._reset_track()
        self._track(self.shown)
        if natural and not self._in_code() and _BLOCKS.fullmatch(body):
            calls, whole = read_calls(body)
            if whole and all(self._named(name) for name, _ in calls):
                self.notes.append("a call inside the message to the user, taken as a call")
                self.body = body
                return self._call(natural=True)
        return self._say(body)

    # ---- calls
    def _named(self, name: str) -> str | None:
        """The tool a call means: the declared one that its name or the message's recipient names, else (undeclared names are calls too)
        the name as written; None: no call."""
        names = []
        for n in (name, "" if self.to in ("user", "commentary", "self") else self.to):
            n = n if n in self.schemas else self.aliases.get(n, n)
            space, _, last = n.partition(".")
            if n not in self.schemas and space == last:      # "read.read": the model's way to write a tool that is alone in its namespace
                n = last
            names.append(n)
        return next((n for n in names if n and self._declares_tool(n)), None) or next((n for n in names if n and self._callable(n)), None)

    def _call(self, natural: bool) -> list[Event]:
        """The message to a tool is complete (natural) or the reply ended inside it."""
        body, to = self.body, self.to
        self.body, self.state = "", "content"
        calls, whole = read_calls(body)
        if not natural:                          # never run: what is missing could be the half of a file
            self.lost.append({"name": to, "outcome": "cut", "raw": body})
            return [Event("content", body)] if body and not self.stream_tools else []
        if not whole and not calls:
            calls, whole = self._other_form(body)
        out = []
        for name, params in calls:
            known = self._named(name)
            if known is None:                    # a tool nobody declared is not run ("undeclared_tool_calls": "text")
                if len(self.unread_names) < 5:
                    self.unread_names.append((name or to)[:80])
                self.unread += 1
                return out + self._plain(body)
            out += self._made(known, self._values(known, params))
        if whole:
            return out
        if not calls and (made := self._unclosed(body)):
            return made
        known = self._named(to)
        if known and ((self.schemas.get(known) or {}).get("parameters") or {}).get("required"):
            self.notes.append(f"{known}: a call that cannot be read, sent without arguments")
            return out + self._made(known, {})   # the client refuses it, the model reads the error and writes it again
        self.unread += 1
        return out + self._plain(body)

    def _values(self, known: str, params: dict) -> dict:
        """The parameters' texts as the values the tool declares."""
        props = ((self.schemas.get(known) or {}).get("parameters") or {}).get("properties") or {}
        args = {k: frontend.coerce_value(v, frontend._declared_type(props.get(k)) or ("string" if props else None), self.notes) if isinstance(v, str) else v
                for k, v in params.items()}
        return {k: v for k, v in args.items() if v is not frontend._SKIP}

    def _unclosed(self, body: str) -> list[Event]:
        """The model ended its turn right behind a value and left the closing tags out.  Only a declared array or object that is complete JSON
        shows that nothing is missing; a text could be half a file."""
        name, params, last = unclosed_call(body) or ("", {}, "")
        known = self._named(name) if name else None
        if known is None:
            return []
        declared = frontend._declared_type((((self.schemas.get(known) or {}).get("parameters") or {}).get("properties") or {}).get(last))
        try:
            value = json.loads(params[last])
        except (ValueError, RecursionError):
            return []
        if frontend._declares(declared, "string") or not any(frontend._declares(declared, k) and frontend._json_kind(value, k) for k in ("array", "object")):
            return []
        self.notes.append(f"{known}: the closing tags left out behind a whole value")
        return self._made(known, self._values(known, params))

    def _other_form(self, body: str) -> tuple[list, bool]:
        """A message to a declared tool without the tags: nothing in it is a call without arguments, a JSON object is its arguments."""
        inner = body.replace("<atem:function_calls>", "").replace("</atem:function_calls>", "").strip()
        if "<atem:" in inner or self._named(self.to) is None:
            return [], False
        try:
            args = json.loads(inner, strict=False, **frontend.FINITE) if inner else {}
        except (ValueError, RecursionError):
            return [], False
        return ([(self.to, args)], True) if isinstance(args, dict) else ([], False)

    def _plain(self, body: str) -> list[Event]:
        self.said = True
        return [Event("content", body)] if body else []

    def _made(self, name: str, args: dict) -> list[Event]:
        call = ToolCall(name=name, arguments=args)
        self.lead = True
        out = [Event("tool_start", call=call), Event("tool_args", json.dumps(args, ensure_ascii=False), call)] if self.stream_tools else []
        return out + [Event("tool_call", call=call)]


# ------------------------------------------------------------------------------------------------ pictures
IMAGE_START, IMAGE_END, PATCH_ID = 200080, 200081, 200092


class MusePictures(DsPictures):
    """The engine's own picture encoder (its weights are in the model's files). One picture row per 28 x 28 pixels, at most 4,096, between
    <|image_start|> and <|image_end|>; the template writes one <|patch|> where the picture stands."""

    CELL, MOST = 28, 4096

    def __init__(self, max_tokens: int = MOST, tmp_dir=None):
        super().__init__(PATCH_ID, max_tokens, 0, tmp_dir, 14, 2)

    @classmethod
    def from_config(cls, cfg: dict, tmp_dir=None):
        """The config's "image_max_tokens" (16 to 4,096) limits the rows of one picture. None: "vision": false in the config."""
        if cfg.get("vision") is False:
            return None
        most = cfg.get("image_max_tokens")
        return cls(most if isinstance(most, int) and not isinstance(most, bool) and 16 <= most <= cls.MOST else cls.MOST, tmp_dir)

    @classmethod
    def cells(cls, width: int, height: int, most: int = MOST) -> tuple[int, int]:
        """(columns, rows) of a picture: of the whole numbers around its size in cells, within the limit, those nearest to its shape."""
        if width <= 0 or height <= 0:
            raise ValueError("the picture has no size")
        h, w = height / cls.CELL, width / cls.CELL
        if h * w > most:
            ratio = w / h
            h = (most / ratio) ** 0.5
            w = h * ratio
        grids = {(a, b) for a in (math.floor(h), math.ceil(h)) for b in (math.floor(w), math.ceil(w))}      # (a set: two equally near grids are told apart by its order, as the reference does)
        near = [(a, b) for a, b in grids if a >= 1 and b >= 1 and a * b <= most]
        if not near:                                                # (thinner than a cell: the long side takes what the limit leaves)
            near = [(min(most, max(1, round(h))), 1)] if h > w else [(1, min(most, max(1, round(w))))]
        a, b = min(near, key=lambda g: abs(g[0] / g[1] - height / width))
        return b, a

    def prepare(self, data: bytes) -> tuple[int, int, bytes]:
        im = self.decode(data)
        size = tuple(n * self.CELL for n in self.cells(im.width, im.height, self.max_tokens))
        if size != im.size:
            from PIL import Image
            im = im.resize(size, Image.LANCZOS)
        return *size, im.tobytes()

    def run(self, width: int, height: int) -> list[int]:
        return [IMAGE_START] + [PATCH_ID] * (width // self.CELL * (height // self.CELL)) + [IMAGE_END]
