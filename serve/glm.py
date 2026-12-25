"""serve/glm.py - GLM-5.3 (glm5-next) text for the server: its chat template, end tokens, effort words and tool calls.

GLM-5.3 writes a tool call as (its chat template, serve/glm5_chat_template.jinja, from Project Maya, MIT)

    <tool_call>get_weather<arg_key>city</arg_key><arg_value>Zagreb</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>

String values are written as they are, every other type as JSON.  A turn ends with the next role's token
(<|user|> when the answer is done, <|observation|> when a call waits for its result); there is no <|im_end|>.

As serve/dsml.py does for DeepSeek, GlmTranslator rewrites GLM's call text into the Qwen form the server's
OutputParser reads (`<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`) as it streams,
holding back only a tag that is still arriving, and GlmOutputParser is the OutputParser behind it.  So streaming
arguments, tool_choice, the schema coercion of values and the thinking/answer split behave as for the other families.
Everything here is reached only when the server runs the GLM family (Service.set_family("glm5")).
"""
from __future__ import annotations

import re
from pathlib import Path

from serve.frontend import Event, OutputParser

FAMILY = "glm5"
IMAGE_START, IMAGE_PAD = "<|begin_of_image|>", "<|image|>"    # a picture in the template; the pad is repeated per image token
ARCHS = ("glm5-next", "glm5", "glm-5.3")        # the config's "arch" values that mean this family
MODEL_NAME = "glm-5.3-flash"

CALL_START, CALL_END = "<tool_call>", "</tool_call>"
KEY_START, KEY_END = "<arg_key>", "</arg_key>"
VAL_START, VAL_END = "<arg_value>", "</arg_value>"
_NAME_MAX = 600                 # a tool name longer than this is not one: the call is shown as text

# the tags each state reads (anything else is text, or, in a value, part of the value)
_TAGS = {
    "text": (CALL_START,),
    "name": (KEY_START, CALL_END),
    "args": (KEY_START, CALL_END, CALL_START),
    "key": (KEY_END,),
    "keyed": (VAL_START, CALL_END),
    "value": (VAL_END, CALL_END),
}

# reasoning effort: GLM's template knows Low, High and Max (its default); OpenAI's "medium" is High, "xhigh" Max.
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}

# the role tokens that end a turn (the engine stops on them as well); <|endoftext|> is the eos
END_TOKENS = ("<|endoftext|>", "<|user|>", "<|observation|>")

TEMPLATE = Path(__file__).resolve().parent / "glm5_chat_template.jinja"


def is_glm_arch(arch) -> bool:
    return isinstance(arch, str) and arch.strip().lower() in ARCHS


def is_glm_template(source: str) -> bool:
    """GLM's template: role tokens <|assistant|> / <|observation|> and the <arg_key> call form."""
    return "<arg_key>" in source and "<|observation|>" in source and "<|assistant|>" in source


def stop_ids(tok) -> set[int]:
    """The ids that end a GLM answer: each marker only where it is ONE (special) token - a marker that is not special
    in this vocabulary encodes to ordinary text pieces, which occur inside answers."""
    out = set()
    for m in END_TOKENS:
        ids = tok.encode(m, parse_special=True)
        if len(ids) == 1:
            out.add(int(ids[0]))
    return out


def template_kwargs(kwargs: dict) -> tuple[dict, bool]:
    """-> (the template's kwargs, thinking off).  The template takes reasoning_effort low / high, anything else is Max;
    thinking off renders as Low with an empty thinking block (finish_prompt)."""
    kw = dict(kwargs)
    off = kw.pop("enable_thinking", True) is False
    level = kw.pop("reasoning_effort", None)
    kw.pop("thinking_mode", None)
    if level is None and not off:
        kw["reasoning_effort"] = "max"
    else:
        kw["reasoning_effort"] = "low" if off else level if level in ("low", "high") else "max"
    return kw, off


def finish_prompt(prompt: str, off: bool, add_generation_prompt: bool) -> str:
    """Thinking off: the generation prompt's open <think> is closed, so the reply is the answer."""
    if off and add_generation_prompt and prompt.endswith("<think>"):
        return prompt + "</think>"
    return prompt


def _partial_tag(s: str, tags) -> bool:
    """`s` (starting with '<', no '>' yet) may still become one of `tags`."""
    return any(t.startswith(s) and len(s) < len(t) for t in tags)


def _is_name(name: str) -> bool:
    return re.fullmatch(r"[^<\s]+", name) is not None


class GlmTranslator:
    """GLM call text -> the Qwen call text, a delta at a time.  Text outside a call passes through unchanged."""

    def __init__(self):
        self.buf = ""
        self.state = "text"         # text | name | args | key | keyed | value
        self.name = ""
        self.key = ""

    @property
    def held(self) -> str:
        """Text held back: a tag that is still arriving, or a call's name before it is complete."""
        return self.buf + (self.name if self.state == "name" else "")

    def feed(self, delta: str) -> str:
        self.buf += delta
        return self._run(final=False)

    def flush(self, whole: bool = True) -> str:
        """The end of the output: a held tag is text.  A call that lacks only its closing tag is closed when the model ended the
        reply itself (`whole`).  One that ends inside its name or an argument stays open, as does any after max_tokens or a cancel:
        what is there may be half a file, and OutputParser reports it as unfinished, as for the other families."""
        out = [self._run(final=True)]
        if self.state == "name":
            raw, name, self.name = self.name, self.name.strip(), ""
            if not _is_name(name):
                out.append(CALL_START + raw)
            else:
                out.append(f"<tool_call>\n<function={name}" + (">\n</function>\n</tool_call>\n" if whole else ""))
        elif self.state == "args" and whole:
            out.append("</function>\n</tool_call>\n")
        self.state = "text"
        return "".join(out)

    def _run(self, final: bool) -> str:
        out: list[str] = []
        while self.buf:
            tags = _TAGS[self.state]
            lt = self.buf.find("<")
            if lt < 0:
                self._text(self.buf, out)
                self.buf = ""
                break
            if lt:
                self._text(self.buf[:lt], out)
                self.buf = self.buf[lt:]
            tag = next((t for t in tags if self.buf.startswith(t)), None)
            if tag is None:
                if not final and _partial_tag(self.buf, tags):
                    break                               # wait for the rest of it
                self._text("<", out)
                self.buf = self.buf[1:]
                continue
            self.buf = self.buf[len(tag):]
            self._tag(tag, out)
        return "".join(out)

    def _text(self, text: str, out: list[str]) -> None:
        st = self.state
        if st == "name":
            self.name += text
            if len(self.name) > _NAME_MAX:               # not a call: what was read is text
                out.append(CALL_START + self.name)
                self.name, self.state = "", "text"
        elif st == "key":
            self.key += text
        elif st in ("args", "keyed"):
            return                                       # the layout between tags
        else:
            out.append(text)

    def _open_call(self, out: list[str]) -> bool:
        raw, name, self.name = self.name, self.name.strip(), ""
        if not _is_name(name):
            # no name, prose that names the tag, or the Qwen form (`<tool_call><function=...`): passed on as written, for the parser's own reading
            out.append(CALL_START + raw)
            self.state = "text"
            return False
        out.append(f"<tool_call>\n<function={name}>\n")
        return True

    def _tag(self, tag: str, out: list[str]) -> None:
        st = self.state
        if st == "text":                                 # CALL_START
            self.state, self.name = "name", ""
        elif st == "name":
            if not self._open_call(out):
                out.append(tag)
                return
            if tag == KEY_START:
                self.state, self.key = "key", ""
            else:
                out.append("</function>\n</tool_call>\n")
                self.state = "text"
        elif st == "args":
            if tag == KEY_START:
                self.state, self.key = "key", ""
            else:
                out.append("</function>\n</tool_call>\n")  # CALL_END, or a new call without the previous one's end
                self.state = "text"
                if tag == CALL_START:
                    self.state, self.name = "name", ""
        elif st == "key":                                # KEY_END
            self.key = self.key.strip()
            self.state = "keyed"
        elif st == "keyed":
            if tag == VAL_START:
                out.append(f"<parameter={self.key}>\n")
                self.state = "value"
            else:                                        # a key with no value: dropped
                out.append("</function>\n</tool_call>\n")
                self.state = "text"
        elif st == "value":
            out.append("\n</parameter>\n")
            if tag == VAL_END:
                self.state = "args"
            else:                                        # CALL_END with the value's end left out
                out.append("</function>\n</tool_call>\n")
                self.state = "text"


class GlmOutputParser(OutputParser):
    """OutputParser for GLM-5.3: its <arg_key>/<arg_value> calls are read as the template-form calls they are."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.glm = GlmTranslator()

    def feed(self, delta: str):
        return super().feed(self.glm.feed(delta))

    def finish(self, reason: str | None = None):
        rest = self.glm.flush(reason in (None, "stop"))
        out = super().feed(rest) if rest else []
        return out + super().finish(reason)

    def _quoted_think_end(self, i: int) -> bool | None:
        """GLM-5.3 writes its answer straight after `</think>`, with no line break, so the base rule (a quote before the
        tag and no line break after it is a mention) took thinking that ends in a quote for a mention and the whole
        answer went out as reasoning: a blank reply.  Here only a pair around the tag, as in "</think>", and the escaped
        form `\\n</think>\\n` are mentions."""
        quoted = super()._quoted_think_end(i)
        if not quoted:
            return quoted
        before, after = self.buf[:i][-1:] or self.line[-1:], self.buf[i + len("</think>"):]
        return after[:1] == (before if before in ("\"", "'", "`") else "\\")

    @property
    def clean(self) -> bool:
        """No tag is held back anywhere: a clean point to stop the thinking at."""
        return not self.buf and not self.glm.held


def to_glm_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in GLM's spelling."""
    if not force:
        return force
    marker = "<function="
    at = force.find(marker)
    if at < 0:
        return CALL_START
    name = force[at + len(marker):]
    return CALL_START + (name[:-2] if name.endswith(">\n") else name)


def pick_template(pack_template: Path | None) -> Path:
    """The pack's own template when it is GLM's, else the one shipped here."""
    if pack_template is not None and pack_template.exists():
        try:
            if is_glm_template(pack_template.read_text(encoding="utf-8")):
                return pack_template
        except OSError:
            pass
    return TEMPLATE


__all__ = ["Event", "GlmOutputParser", "GlmTranslator"]
