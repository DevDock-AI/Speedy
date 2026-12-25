"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    the template's XML form (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`),
    never emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import bisect
import itertools
import json
import logging
import math
import os
import re
import threading
import unicodedata
import urllib.parse
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the request's messages (e.g. "No user query found in messages."): a ValueError, so the
    client gets a 400 with the template's message instead of a dropped connection (#365)."""


_BROKEN_PRESERVE_THINKING = "preserve_thinking is defined and preserve_thinking is true"
_FIXED_PRESERVE_THINKING = "preserve_thinking is undefined or preserve_thinking is true"


def normalize_baked_chat_template(source: str) -> str:
    """#6481: an older or third-party pack bakes the Qwen template whose think-block predicate reads `preserve_thinking
    is defined and ...`, so with the flag unset the earlier assistant turns lose their (empty) think block and the
    rendered history no longer matches what the model wrote: the conversation cache cannot reuse it.  Our template
    (serve/chat_template.jinja) and our packs already have the fixed predicate; any other text is left as it is."""
    if _BROKEN_PRESERVE_THINKING not in source:
        return source
    return source.replace(_BROKEN_PRESERVE_THINKING, _FIXED_PRESERVE_THINKING)


class _GenerationExtension(jinja2.ext.Extension):
    """No-op Jinja2 `{% generation %}...{% endgeneration %}` tag of HuggingFace chat templates (Inkling 2 Mini's).
    A template without the tag renders exactly as before."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", _GenerationExtension])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = normalize_baked_chat_template(Path(path).read_text(encoding="utf-8"))
        self._is_inkling2 = "<|content_invoke_tool_json|>" in self.source or "tool_declare<|content_xml|>" in self.source
        from serve import glm as _glm
        self._is_glm = not self._is_inkling2 and _glm.is_glm_template(self.source)   # GLM-5.3 (serve/glm.py)
        self._is_mistral5 = False
        if not self._is_inkling2 and not self._is_glm:
            from serve import mistral5 as _mistral5
            self._is_mistral5 = _mistral5.is_mistral_template(self.source)           # Mistral 5 Nano (serve/mistral5.py)
        from serve import muse as _muse
        self._is_muse = not (self._is_inkling2 or self._is_glm or self._is_mistral5) and _muse.is_muse_template(self.source)   # Muse Glimmer 1.5 (serve/muse.py)
        self.template = env.from_string(self.source)
        # opt-in (the server sets it from SPEEDY_SKIP_EMPTY_THINK): a history turn without thinking renders no
        # thinking block instead of an empty one (a template that does not know the variable ignores it)
        self.skip_empty_think = False
        self._is_qwen4, self._qwen4_strict_effort = self._detect_qwen4()
        self.caps = self._detect_caps()

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        # Do not use completed empty assistant turns as examples for the next reply. Keep the final message.
        # (#843.  SPEEDY_KEEP_EMPTY_TURNS=1 renders them as before.)
        messages = [m for i, m in enumerate(messages)
                    if i == len(messages) - 1 or os.environ.get("SPEEDY_KEEP_EMPTY_TURNS") == "1" or not (isinstance(m, dict) and m.get("role") == "assistant"
                                                      and not _text_of(m.get("content")).strip()
                                                      and not _has_image(m.get("content")) and not m.get("tool_calls"))]
        if self.skip_empty_think:
            kwargs.setdefault("speedy_skip_empty_think", True)
        if self._is_mistral5:                   # Mistral 5 Nano (serve/mistral5.py): wrapped tools, its level words
            from serve import mistral5
            return mistral5.render(self.template, messages, tools, add_generation_prompt, **kwargs)
        if self._is_muse:                       # Muse Glimmer 1.5 (serve/muse.py)
            from serve import muse
            return muse.render(self.template, messages, tools, add_generation_prompt, **kwargs)
        if self._is_inkling2:                   # Inkling 2 Mini (serve/inkling_dialect.py): parsed call arguments, its level words
            from serve import inkling_dialect
            messages = inkling_dialect.prepare_messages(messages)
            kwargs = inkling_dialect.template_kwargs(kwargs)
        elif self._is_glm:                      # GLM-5.3 (serve/glm.py): its effort words, thinking off = an empty block
            from serve import glm
            kwargs, off = glm.template_kwargs(kwargs)
            return glm.finish_prompt(self.template.render(messages=messages, tools=tools,
                                                          add_generation_prompt=add_generation_prompt, **kwargs),
                                     off, add_generation_prompt)
        elif self._is_qwen4:
            messages = _qwen4_prepare_messages(messages)
            kwargs = _qwen4_template_kwargs(kwargs, strict_effort=self._qwen4_strict_effort)
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)

    def _detect_qwen4(self) -> tuple[bool, bool]:
        """Detect Qwen4's compact `<think></think>` template and whether it rejects `reasoning_effort='medium'`."""
        if getattr(self, "_is_hy4", False) or self._is_inkling2 or getattr(self, "_is_glm", False) or \
                getattr(self, "_is_mistral5", False) or getattr(self, "_is_muse", False):
            return False, False
        probe_msgs = [{"role": "user", "content": "x"}]
        try:
            probe = self.template.render(messages=probe_msgs, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            return False, False
        if "<|im_start|>assistant\n<think></think>" not in probe:
            return False, False
        strict = False
        try:
            self.template.render(messages=probe_msgs, add_generation_prompt=True, reasoning_effort="medium")
        except TemplateRequestError:
            strict = True
        except Exception:
            pass
        return True, strict

    def _detect_caps(self) -> dict[str, bool]:
        """llama.cpp's capability names, checked at load time against this template and Speedy's tool-call format.
        These are rendering hints, not a guarantee that the model will follow a request."""
        def render(messages, tools=None):
            try:
                return self.render(messages, tools=tools)
            except Exception as exc:                # noqa: BLE001 - a hint only: never stop the server for a probe
                # A template may reject a role or feature (a custom one may fail in any way): the feature is off,
                # discovery still answers for the others, and the start-up goes on.
                LOGGER.debug("chat template capability probe failed: %s", exc, exc_info=True)
                return ""

        user = {"role": "user", "content": "speedy_caps_user"}
        tools = [{"name": f"speedy_caps_call_{i}", "description": "speedy_caps_description",
                  "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}
                 for i in range(2)]
        tool_prompt = render([user], tools)

        def calls_supported(count):
            calls = [{"name": f"speedy_caps_call_{i}", "arguments": {"arg": f"speedy_caps_arg_{i}"}}
                     for i in range(count)]
            messages = [user, {"role": "assistant", "content": "",
                               "tool_calls": [{"function": call} for call in calls]}]
            replies = [f"speedy_caps_result_{i}" for i in range(count)]
            messages += [{"role": "tool", "content": reply} for reply in replies] + [user]
            prompt = render(messages, tools)
            # Instructions include example XML and literal tag names, which are not model output. Parse only
            # complete calls to our probe functions, using the same body parser as OutputParser.
            bodies = re.findall(r"<tool_call>\s*(<function=speedy_caps_call_\d+>.*?</function>)\s*</tool_call>",
                                prompt, re.S)
            try:
                parsed = [parse_tool_call(body) for body in bodies]
            except ValueError:
                return False
            return [{"name": call.name, "arguments": call.arguments} for call in parsed] == calls \
                and all(reply in prompt for reply in replies)

        history = [user, {"role": "assistant", "content": "speedy_caps_answer",
                          "reasoning_content": "speedy_caps_reasoning"}, user]
        if self._is_mistral5:
            from serve import mistral5
            return mistral5.template_caps(render, user, tools, tool_prompt, history)
        if self._is_muse:
            from serve import muse
            return muse.template_caps(render, user, tools, tool_prompt, history)
        if self._is_glm:                        # GLM-5.3: its own call spelling (serve/glm.py)
            def glm_calls(count):
                calls = [{"name": f"speedy_caps_call_{i}", "arguments": {"arg": f"speedy_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "content": f"speedy_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f"<tool_call>speedy_caps_call_{i}<arg_key>arg</arg_key><arg_value>speedy_caps_arg_{i}</arg_value>"
                           f"</tool_call>" in prompt and f"speedy_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in ("speedy_caps_call_0", "speedy_caps_description", "<arg_key>")),
                    "supports_tool_calls": glm_calls(1),
                    "supports_system_role": "speedy_caps_system" in render([{"role": "system", "content": "speedy_caps_system"}, user]),
                    "supports_parallel_tool_calls": glm_calls(2),
                    "supports_preserve_reasoning": "speedy_caps_reasoning" in render(history)}
        if self._is_inkling2:                   # Inkling 2 Mini: its own spelling of the same capabilities (Strata 0.2.23)
            def inkling_calls(count):
                calls = [{"name": f"speedy_caps_call_{i}", "arguments": {"arg": f"speedy_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "name": f"speedy_caps_call_{i}", "content": f"speedy_caps_result_{i}"}
                             for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f"<|message_model|>speedy_caps_call_{i}<|content_invoke_tool_json|>" in prompt
                           and f"speedy_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in ("speedy_caps_call_0", "speedy_caps_description",
                                                                     "tool_declare<|content_xml|>")),
                    "supports_tool_calls": inkling_calls(1),
                    "supports_system_role": "speedy_caps_system" in render([{"role": "system", "content": "speedy_caps_system"}, user]),
                    "supports_parallel_tool_calls": inkling_calls(2),
                    "supports_preserve_reasoning": False}
        return {"supports_tools": all(s in tool_prompt for s in
                                      ("speedy_caps_call_0", "speedy_caps_description", "<tool_call>", "<function=")),
                "supports_tool_calls": calls_supported(1),
                "supports_system_role": "speedy_caps_system" in render(
                    [{"role": "system", "content": "speedy_caps_system"}, user]),
                "supports_parallel_tool_calls": calls_supported(2),
                "supports_preserve_reasoning": "speedy_caps_reasoning" in render(history)}


# ------------------------------------------------------------------------------------------------ requests
# The content-part types the readers take as text (a part with no type that has a "text" field reads as text too)
TEXT_PARTS = ("text", "input_text", None)


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    elif not isinstance(content, list):
        raise ValueError("content must be a string or a list of content parts")
    return "".join(_part_text(part) for part in content if isinstance(part, dict) and part.get("type") in TEXT_PARTS)


def _part_text(part: dict) -> str:
    """A text part's text; a text that is not a string is a 400, not a crash while the prompt is joined."""
    text = part.get("text")
    if text is not None and not isinstance(text, str):
        raise ValueError("a content part's text must be a string")
    return text or ""


IMAGE_PARTS = ("image_url", "input_image", "image")

# Thinking levels.  The model's template knows low, medium and xhigh (its default; "high" means xhigh), and
# enable_thinking=false for none.  Clients spell these many ways; everything maps onto those four.
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


# DeepSeek-V4.1's template takes low, medium, high (its default) and max, or a whole number 1..100 (the "Reasoning
# Effort: N" line of its prompt).  use_family("deepseek41") switches the table; the other families keep the one above.
EFFORT_DEEPSEEK = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
                   "low": "low", "medium": "medium", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}
_EFFORT_QWEN = dict(EFFORT)
_NUMERIC_EFFORT = False
_FAMILY: str | None = None


def use_family(family: str | None) -> None:
    """The reasoning-effort words of the model family this server runs (module state, like ENV_TO_USER)."""
    global _NUMERIC_EFFORT, _FAMILY
    _FAMILY = family
    EFFORT.clear()
    if family == "inkling2":                     # Inkling 2 Mini: its template's level words (serve/inkling_dialect.py)
        from serve import inkling_dialect
        EFFORT.update(inkling_dialect.EFFORT)
        _NUMERIC_EFFORT = False
        return
    if family == "glm5":                         # GLM-5.3: Low, High, Max (serve/glm.py)
        from serve import glm
        EFFORT.update(glm.EFFORT)
        _NUMERIC_EFFORT = False
        return
    if family == "mistral5":                     # Mistral 5 Nano: it always thinks; low, medium, high, max (serve/mistral5.py)
        from serve import mistral5
        EFFORT.update(mistral5.EFFORT)
        _NUMERIC_EFFORT = False
        return
    if family == "muse":                         # Muse Glimmer 1.5: it always thinks; low, medium, high, xhigh (serve/muse.py)
        from serve import muse
        EFFORT.update(muse.EFFORT)
        _NUMERIC_EFFORT = False
        return
    EFFORT.update(EFFORT_DEEPSEEK if family == "deepseek41" else _EFFORT_QWEN)
    _NUMERIC_EFFORT = family == "deepseek41"


def current_family() -> str | None:
    return _FAMILY


def effort_kwargs(value) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Unknown values are a 400, not a crash."""
    if value is None or value == "":
        return {}
    if _FAMILY == "inkling2":                    # Inkling 2 Mini: none .. max (or a number 0..0.99) reach its template as the level word
        from serve import inkling_dialect
        return {"reasoning_effort": "none" if value is False else inkling_dialect.normalize_effort(value)}
    if value is False:
        return {"enable_thinking": False}
    if _NUMERIC_EFFORT and isinstance(value, int) and not isinstance(value, bool):
        if not 1 <= value <= 100:
            raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high, max or 1..100")
        return {"reasoning_effort": value}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium or high"
                         + (", max or 1..100" if _NUMERIC_EFFORT else ""))
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K low, under 8K medium, else high."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "medium" if n < 8192 else EFFORT["high"]}


_QWEN4_EFFORT_MAP = {
    "none": "off", "off": "off", "minimal": "off", "disabled": "off", "false": "off", "no_think": "off",
    "low": "low", "min": "low",
    "high": "high",
    "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh",
}


def _qwen4_prepare_messages(messages: list[dict]) -> list[dict]:
    """Coerce non-dict `tool_calls[].function.arguments` into dicts without mutating the caller's list."""
    out = []
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("tool_calls"), list):
            out.append(m)
            continue
        new_calls = []
        changed = False
        for tc in m["tool_calls"]:
            if not isinstance(tc, dict):
                new_calls.append(tc)
                continue
            fn = tc.get("function")
            if isinstance(fn, dict) and "arguments" in fn and not isinstance(fn["arguments"], dict):
                changed = True
                new_calls.append({**tc, "function": {**fn, "arguments": tool_arguments(fn["arguments"])}})
            elif not isinstance(fn, dict) and "arguments" in tc and not isinstance(tc["arguments"], dict):
                changed = True
                new_calls.append({**tc, "arguments": tool_arguments(tc["arguments"])})
            else:
                new_calls.append(tc)
        out.append({**m, "tool_calls": new_calls} if changed else m)
    return out


def _qwen4_template_kwargs(kwargs: dict, *, strict_effort: bool = True) -> dict:
    """Normalize `enable_thinking` and `reasoning_effort` for Qwen4's strict template checks."""
    out = dict(kwargs)
    if "thinking_mode" in out:
        tm = out.pop("thinking_mode")
        if out.get("reasoning_effort") in (None, ""):
            out["reasoning_effort"] = tm
    if out.get("enable_thinking") is False:
        out["reasoning_effort"] = "off"
        return out
    if "reasoning_effort" not in out:
        return out
    effort = out["reasoning_effort"]
    if effort is None or effort == "":
        out.pop("reasoning_effort", None)
        return out
    if effort is False:
        out["enable_thinking"] = False
        out["reasoning_effort"] = "off"
        return out
    key = str(effort).strip().lower()
    if key in _QWEN4_EFFORT_MAP:
        mapped = _QWEN4_EFFORT_MAP[key]
        out["reasoning_effort"] = mapped
        if mapped == "off" and out.get("enable_thinking") is not True:
            out["enable_thinking"] = False
    elif strict_effort and key in ("medium", "med", "auto", "default"):
        out["reasoning_effort"] = "high"
    return out


def _qwen4_thinking_enabled(kwargs: dict, *, strict_effort: bool = True) -> bool:
    """Match Qwen4's rendered generation prefix (`<think></think>` vs `<think>`) using the normalized kwargs."""
    qkw = _qwen4_template_kwargs(kwargs, strict_effort=strict_effort)
    if qkw.get("enable_thinking") is False:
        return False
    eff = qkw.get("reasoning_effort")
    return not (isinstance(eff, str) and eff.strip().lower() == "off")



def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no image (unchanged behaviour), otherwise the
    template's list form - text items and image items, in order - whose image items carry their source."""
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in TEXT_PARTS and "text" in part:
            items.append({"type": "text", "text": _part_text(part)})
    return items


# The blocks a messages request may carry: text, the image parts, thinking, tool_use and tool_result.
# redacted_thinking is allowed only to be dropped without an error: another server's encrypted reasoning, which
# carries nothing this server can read - the same reason responses.py's _reasoning_text gives for another server's
# encrypted_content.
ANTHROPIC_BLOCKS = ("text",) + IMAGE_PARTS + ("thinking", "tool_use", "tool_result", "redacted_thinking",
                                               "tool_addition")


def _check_parts(content, path: str, kinds):
    """A request's content parts (on chat) or content blocks (on messages), looked at while the request is converted.
    A part whose type this server does not read (a file, audio, a document, Anthropic's tool_reference,
    search_result, server_tool_use / web_search_tool_result blocks, ...) is left out of the prompt exactly as it always
    was, with a debug line: real clients (Claude Code, Codex, opencode, Cline, Continue, Open WebUI) send such parts
    next to text the model can answer from, so refusing them would break requests that work.  A "refusal" part is read
    as its text, as /v1/responses does.  Content that is not a list, and a part that is not an object, passes through
    unchanged."""
    if not isinstance(content, list):
        return content
    out = content
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "refusal":
            if out is content:
                out = list(content)
            out[j] = {"type": "text", "text": part.get("refusal") or ""}
        elif kind not in kinds:
            LOGGER.debug("%s[%d].type: content part of type %r is not read by this server; left out of the prompt",
                         path, j, kind)
    return out


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


# #537: a literal <think> / </think> inside a message's text is plain text, not the model's reasoning markers.  The
# tokenizer matches those two strings as their special tokens everywhere (GGUF token type 4, as llama.cpp does), so
# a user quoting "</think>" used to hand the model a real end-of-reasoning token.  Before the template is rendered
# they are swapped for these private-use characters, and the server encodes the spans they mark as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# #554: the vision markers the same way.  They are special tokens only where the template writes them for an image
# item; the same strings in a message's text (an agent reading chat_template.jinja, a tool result quoting it) became
# the same special ids, so text with <|vision_start|><|image_pad|> before a picture took that picture's embeddings
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# #2026: `</tool_call>` the same way.  A user asking for the string verbatim handed the model the real end-of-call token
# (type 4, matched everywhere); it copied that token into its answer and the reply came back empty.  An assistant
# message keeps its own: a client replaying the model's raw call text sends the tokens the model wrote.
# 0.1.44: `<tool_call>`, `<tool_response>` and `</tool_response>` are type 4 too (ids 248058, 248066, 248070), so a quoted
# one handed the model the real call / tool-result marker in the same way (found by 47Hunter47 in #2026).  The template
# writes the tool-result markers around a tool message itself; only the text inside a message is marked.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CUT_MARK = "\U000F0E0F"      # the character behind it begins a tag that is cut into two text parts (_joined_marks)
CONTROL_MARK0 = 0xF0E10      # the control tokens' marks start here, clear of the two sets above


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text (`controls`: the tokenizer's CONTROL literals,
    <|im_start|>, <|im_end|>, <|endoftext|>, ...).  The rendered prompt is encoded with those literals parsed, so one
    written inside a message - a file an agent reads, a pasted chat template - opened or ended a turn there.  Longest
    first, as the tokenizer matches them: a literal inside a longer one is not marked before it."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


_TAG_INDEX: dict[int, tuple] = {}


def _present(text: str, tags: dict[str, str]) -> set[str]:
    """The tags that stand in the text.  A vocabulary can have thousands of control tokens: looking for each of them in a
    chat of 300,000 characters took half a second, so the text is looked at only where two characters open a tag."""
    kept = _TAG_INDEX.get(id(tags))
    if kept is None or kept[0] is not tags or kept[1] != len(tags):
        heads: dict[str, set[int]] = {}
        for tag in tags:
            heads.setdefault(tag[:2], set()).add(len(tag))
        if len(_TAG_INDEX) > 16:
            _TAG_INDEX.clear()
        kept = _TAG_INDEX[id(tags)] = (tags, len(tags), [(h, sorted(n)) for h, n in heads.items()])
    found = set()
    for head, sizes in kept[2]:
        at = text.find(head)
        while at >= 0:
            for n in sizes:
                piece = text[at:at + n]
                if piece in tags:
                    found.add(piece)
            at = text.find(head, at + 1)
    return found


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    here = _present(text, tags)                 # (a mark is no part of any tag: a tag that is not here cannot come up)
    if here:
        for tag, mark in tags.items():          # in the order of `tags`: the longest first
            if tag in here:
                text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {_mark(k, tags) if isinstance(k, str) else k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in _joined_marks(v, tags)]
    return v


def _joined_marks(parts: list, tags: dict[str, str]) -> list:
    """A message's parts with CUT_MARK in front of every tag that two or more text parts next to each other make together ("a<", "|im_end|>b"):
    a template may write them without anything between.  The same list when there is none."""
    out, i = parts, 0
    while i < len(parts):
        j = i
        while j < len(parts) and isinstance(parts[j], dict) and parts[j].get("type") in TEXT_PARTS and isinstance(parts[j].get("text"), str):
            j += 1
        texts = [p["text"] for p in parts[i:j]]
        whole = "".join(texts) if len(texts) > 1 else ""
        starts = list(itertools.accumulate(map(len, texts), initial=0))      # of each part in the whole
        cut = set()
        for tag in _present(whole, tags):
            at = whole.find(tag)
            while at >= 0:
                if bisect.bisect_right(starts, at) != bisect.bisect_left(starts, at + len(tag)):
                    cut.add(at)
                at = whole.find(tag, at + 1)
        if cut:
            out = list(out)
            for at in sorted(cut, reverse=True):
                k = bisect.bisect_right(starts, at) - 1
                at, text = at - starts[k], out[i + k]["text"]
                out[i + k] = {**out[i + k], "text": text[:at] + CUT_MARK + text[at:]}
        i = max(j, i + 1)
    return out


def has_literal(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    if isinstance(v, str):
        return bool(_present(v, tags))
    if isinstance(v, dict):
        return any(has_literal(k, tags) or has_literal(x, tags) for k, x in v.items())
    if isinstance(v, list):
        return any(has_literal(x, tags) for x in v) or _joined_marks(v, tags) is not v
    return False


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str]):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does for a tool message) keeps that outer pair as the markers - the template tells such a turn from a
    real question by exactly that pair - and only the text inside is marked.  None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark(text[:i - len(o)], tags) + o if first else ""
        tail = c + _mark(text[j + len(c):], tags) if last else ""
        return head + _mark(text[i:j], tags) + tail

    if isinstance(content, str):
        body = content.strip()
        if len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c):
            return wrap(content, True, True)
        return None
    if not (isinstance(content, list) and content and all(isinstance(x, dict) and "text" in x for x in content)):
        return None
    texts = [x["text"] for x in content]
    if not all(isinstance(t, str) for t in texts):
        return None
    body = "".join(texts).strip()
    if not (len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)):
        return None
    if not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split across parts: mark it all, as before
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep(x, tags) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """#537: (messages, tools) with every literal <think> / </think> (#554: and vision marker) in their text swapped for
    LITERAL_TAGS' marks (or `tags`': literal_tags() adds the control tokens' texts), and
    whether there was one (None: no change, the same objects back - a prompt without them renders as it always did).
    An assistant message whose content opens with a whole <think>...</think> block (clients that send the reasoning
    inline) keeps that one block as the model's markers, as before."""
    if not has_literal(messages, tags) and not has_literal(tools, tags):
        return messages, tools, False
    out = []
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
    for m in messages:
        m = dict(m)
        content = m.get("content")
        mine = own if m.get("role") == "assistant" else tags
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, mine)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags)
            if kept is not None:
                m["content"] = kept
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark(content[i:j], own) + "</think>" +
                            _mark(content[j + len("</think>"):], own))
        out.append(m)
    return out, _mark_deep(tools, tags), True


_THINK_MARK_RE = re.compile("|".join([*THINK_MARKS, CUT_MARK]))


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with THINK_TAGS' marks turned back into the tags' text, and the (start, end) spans of those
    tags in it: the server encodes them as ordinary text (the tokenizer's encode_plain_spans)."""
    marks = THINK_MARKS if tags is LITERAL_TAGS else {v: k for k, v in tags.items()}
    # (one range over all the marks: looking for 2,000 of them one by one took a second in a chat of 300,000 characters)
    mark_re = _THINK_MARK_RE if tags is LITERAL_TAGS or not marks else re.compile(f"[{min(marks)}-{max(marks)}{CUT_MARK}]")
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        if m.group(0) == CUT_MARK:               # goes, and what begins behind it is text (another mark says so itself)
            out.append(prompt[pos:m.start()])
            n += m.start() - pos
            pos = m.end()
            if prompt[pos:pos + 1] not in marks:
                spans.append((n, n + 1))
            continue
        if m.group(0) not in marks:
            continue
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


# Config "env_to_user" (opt-in): opencode writes its <env> block (working directory, today's date) near the START of
# the system message, before ~40K characters of instructions and tool definitions that are the same in every session.
# The prefix cache only reuses a prompt's start, so a new folder or a new day read all of it again (~14K tokens, 8-11 s).
# Moved to the front of the first user message, the system turn (and the tools the template writes into it) is the same
# for every session and the disk prefix cache restores it.  The model still sees the same lines, one turn later.
ENV_TO_USER = False
_ENV_BLOCK = re.compile(r"(?:[^\n]*environment you are running in:\n)?<env>\n.*?\n</env>\n?", re.S)


def _env_to_user(messages: list[dict]) -> list[dict]:
    if not ENV_TO_USER or not messages or messages[0].get("role") != "system":
        return messages
    sys_text = messages[0].get("content")
    if not isinstance(sys_text, str):
        return messages
    m = _ENV_BLOCK.search(sys_text)
    if m is None:
        return messages
    for i in range(1, len(messages)):
        if messages[i].get("role") != "user":
            continue
        block = m.group(0).rstrip("\n")
        c = messages[i].get("content")
        if isinstance(c, str):
            nc = block + "\n\n" + c
        elif isinstance(c, list):
            nc = [{"type": "text", "text": block + "\n\n"}] + c
        else:
            return messages
        out = list(messages)
        out[0] = dict(messages[0], content=sys_text[:m.start()] + sys_text[m.end():])
        out[i] = dict(messages[i], content=nc)
        return out
    return messages


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """#460: a request's "messages" (or a message's "tool_calls") as a list of objects.  Some clients send the array
    double-encoded, as a JSON string, which used to be iterated character by character and crashed on m.get: such a
    string is decoded.  Anything that is still not a list of objects is a ValueError, which the server answers with
    a 400 naming the field.  None (or no field) is an empty list, as a missing field always was."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def _stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list before the system prompt: one swap moves the shared prefix back thousands of
    tokens and the whole conversation is read again (opencode issue 23571).  A request's first sight of a tool set
    is untouched (so its prompt is byte for byte what the client sent); later requests with the same names in
    another order are put back in that first order.  Duplicate names, or a single tool: left as sent."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    if len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """#592: a request's "tools" as a list of tool objects, each with a name - in the OpenAI shape
    {"type": "function", "function": {"name": ...}} (`wrapper` "function"; a bare {"name": ...} is still taken), or
    in the Anthropic shape {"name": ...} (`wrapper` None).  A value that is not (a string such as "auto", a list of
    names, an object without a name) is a ValueError - a 400 naming the field - where it used to take the request
    thread down with no reply at all.  No value (or an empty one) is no tools, as always.  A tool's schema -
    "parameters" in the OpenAI shape, "input_schema" in the Anthropic one - is an object when it is there, for the
    same reason: a string or a list passed and raised later instead, on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            # it reached parse_tool_call and the stream parser as the tool's schema, whose .get("properties") raised
            # AttributeError in the request thread - after the 200 and whatever the model had said before the call
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
    return _stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])


def tool_arguments(raw) -> dict:
    """A call's arguments from a client's history -> the mapping the template renders (both APIs).  A JSON object
    (as text or already parsed) is used as it is; empty is {}; anything else (cut-off or malformed JSON, a list, a
    number) is kept as text under "arguments" instead of refusing the whole conversation (#510)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {"arguments": raw}
        return value if isinstance(value, dict) else {"arguments": raw}
    return {"arguments": json.dumps(raw, ensure_ascii=False)}


class CallList(list):
    """An assistant turn's tool calls, with the ids the client sent for them (`ids`, one per call).  The ids stay off
    the message and its calls (the template renders those, and a history with ids converts to the same messages as one
    without); the reasoning restore reads them (Service._turn_call_ids).  A copy that is a plain list has none."""

    def __init__(self, calls=(), ids=()):
        super().__init__(calls)
        self.ids = list(ids)


def require_messages(messages: list) -> None:
    """A chat request with no message at all is a 400 (OpenAI: "empty array. Expected an array with minimum length 1"); the
    template would otherwise render just the assistant turn and the model would answer nothing."""
    if not messages:
        raise ValueError("messages must be a non-empty list: send at least one message")


def _name_tool_results(messages: list[dict]) -> None:
    """Give each tool result the name of the function whose call it answers (Speedy #7051), while the call ids are here.

    Inkling's template writes the header `<|message_tool|>NAME<|content_text|>` from `message.name`.  The calls are those
    of the assistant message before the whole run of results; a result whose id matches no call, or more than one, stays
    unnamed.  The other families' templates do not read a tool message's name: only Inkling gets it."""
    if _FAMILY != "inkling2":
        return
    for i, m in enumerate(messages):
        if m["role"] != "tool" or m.get("name"):
            continue
        j = i
        while j and messages[j - 1]["role"] == "tool":
            j -= 1
        prev = messages[j - 1] if j else {}
        if prev.get("role") != "assistant" or not m.get("_call_id"):
            continue
        named = [(c.get("function") or {}).get("name") for c in prev.get("tool_calls") or [] if c.get("_call_id") == m["_call_id"]]
        if len(named) == 1 and isinstance(named[0], str) and named[0]:
            m["name"] = named[0]


def _order_chat_tool_results(messages: list[dict]) -> None:
    """The template pairs results by position, so restore call order while IDs are still available.

    Only a complete, unambiguous run of results is reordered. Legacy or incomplete histories keep their
    received order. IDs are private to this conversion and never reach the template.
    """
    _name_tool_results(messages)
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = [c.get("_call_id") for c in prev.get("tool_calls") or []] if prev.get("role") == "assistant" else []
        results = [m.get("_call_id") for m in messages[i:j]]
        if len(calls) == len(results) and all(isinstance(cid, str) and cid for cid in calls + results):
            if len(set(calls)) == len(calls) and len(set(results)) == len(results) and set(calls) == set(results):
                rank = {cid: n for n, cid in enumerate(calls)}
                messages[i:j] = sorted(messages[i:j], key=lambda m: rank[m["_call_id"]])
        i = j
    for message in messages:
        message.pop("_call_id", None)
        ids = [call.pop("_call_id", None) for call in message.get("tool_calls") or []]
        if any(isinstance(cid, str) and cid for cid in ids):
            message["tool_calls"] = CallList(message["tool_calls"], ids)


# A tool call id names the response that issued it (OutputParser.new_id): "call_<16 hex>_<n>".
_STEP_ID = re.compile(r"call_([0-9a-f]{16})_\d+\Z")


def _split_tool_steps(messages: list[dict]) -> list[dict]:
    """Some clients keep one assistant message per user turn and send every tool call of the turn in it, followed
    by all the results.  The model wrote them step by step (calls, results, calls, results); the merged form moves
    each new call in front of the earlier results, so every request of the turn differs from the last one right
    after the user's message and the conversation is read again from there.  The ids say which response issued
    which calls, so the steps are put back: one assistant message per response, each followed by its results.
    Text sent with the calls stays with the first step while the turn is running and becomes the closing
    assistant message once it went on; reasoning goes with the last step.  Anything unexpected (an id not in this
    server's form, a response's calls not adjacent, a repeated id, a result of an unknown call or a repeated
    result) leaves the message as it was sent.  SPEEDY_TOOL_STEP_SPLIT=0 turns it off."""
    if os.environ.get("SPEEDY_TOOL_STEP_SPLIT", "1") == "0":
        return messages
    out, i = [], 0
    while i < len(messages):
        m = messages[i]
        i += 1
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
            out.append(m)
            continue
        steps = []                                      # [marker, calls]: the calls of one response, in order
        for c in calls:
            found = _STEP_ID.match(c["id"]) if isinstance(c.get("id"), str) else None
            mark = found.group(1) if found else None
            if steps and steps[-1][0] == mark:
                steps[-1][1].append(c)
            else:
                steps.append([mark, [c]])
        if len(steps) < 2 or any(mark is None for mark, _ in steps):    # one response, or an id of another form
            out.append(m)
            continue
        j = i
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        owner = {c["id"]: n for n, (_, cs) in enumerate(steps) for c in cs}
        answered = [r.get("tool_call_id") for r in messages[i:j]]
        if len({mark for mark, _ in steps}) != len(steps) or len(owner) != len(calls) \
                or not all(isinstance(cid, str) and cid in owner for cid in answered) \
                or len(set(answered)) != len(answered):
            out.append(m)
            continue
        went_on = j < len(messages)
        for n, (_, cs) in enumerate(steps):
            step = {"role": "assistant", "content": m.get("content") if n == 0 and not went_on else None,
                    "tool_calls": cs}
            if n == len(steps) - 1 and m.get("reasoning_content"):
                step["reasoning_content"] = m["reasoning_content"]
            out.append(step)
            out.extend(r for r in messages[i:j] if owner[r.get("tool_call_id")] == n)
        if went_on and m.get("content"):
            out.append({"role": "assistant", "content": m["content"]})
        i = j
    return out


def _call_name(name, where: str) -> str:
    """A tool call's name in the conversation: a non-empty string, else a 400 (the template would render a broken
    call, or fail on it)."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"{where} must have a string name")
    return name


def openai_to_messages(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
    messages = []
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        if not isinstance(m.get("role"), str) or not m["role"]:
            raise ValueError(f"messages[{i}].role must be a string")
        if m.get("content") is not None and not isinstance(m["content"], (str, list)):
            raise ValueError(f"messages[{i}].content must be a string or a list of content parts")
    for i, m in enumerate(_split_tool_steps(_object_list(req.get("messages"), "messages"))):
        role = m.get("role")
        if role == "developer":
            role = "system"
        # an image is read in a user, tool or assistant message; the system prompt takes text only, as _text_of reads
        images = role in ("user", "tool", "assistant")
        content = _check_parts(m.get("content"), f"messages[{i}].content",
                               TEXT_PARTS + IMAGE_PARTS if images else TEXT_PARTS)
        out = {"role": role, "content": _parts_of(content) if images else _text_of(content)}
        if role == "tool":
            out["_call_id"] = m.get("tool_call_id")
        rc = m.get("reasoning_content")
        if rc is not None and not isinstance(rc, str):
            raise ValueError(f"messages[{i}].reasoning_content must be a string")
        if rc:
            out["reasoning_content"] = rc
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                calls.append({"function": {"name": _call_name(fn.get("name"), "each tool call"),
                                           "arguments": tool_arguments(fn.get("arguments"))},
                              "_call_id": c.get("id")})
            out["tool_calls"] = calls
        messages.append(out)
    _order_chat_tool_results(messages)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    given = req.get("reasoning_effort")
    # `false` is a level (thinking off, effort_kwargs): an `or` between the two fields dropped it
    effort = given if given is not None and given != "" else reasoning.get("effort")
    # OpenRouter style {"reasoning": {"enabled": false}} with no level given is thinking off (#30 already skips the
    # effort floor for it); an explicit level beside it wins
    if (effort is None or effort == "") and reasoning.get("enabled") is False:
        effort = False
    kwargs.update(effort_kwargs(effort))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    if not isinstance(req.get("chat_template_kwargs") or {}, dict):
        raise ValueError("chat_template_kwargs must be an object")
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v))
    # the template's own switch: false leaves out the thinking of the turns before the last user message
    keep = (req.get("chat_template_kwargs") or {}).get("preserve_thinking")
    if isinstance(keep, bool):
        kwargs["preserve_thinking"] = keep
    return _env_to_user(_late_system_to_user(messages)), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Claude Code starts its system prompt with `x-anthropic-billing-header: cc_version=2.1.170.bf4;
    cc_entrypoint=sdk-cli; cch=b145e;`.  cch changes on EVERY request and the version's 4th part on every session, so
    the prompt changed ~22K tokens in (after the tool list) on every turn and the conversation cache could only reuse
    up to its last 16K checkpoint: half of every agent prompt was read again.  Both stamps are pinned to f's, as
    llama.cpp does (ggml-org/llama.cpp#21793); only a header at the very start of the system text is touched, and
    only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


def _anthropic_tool(t: dict) -> dict:
    """An Anthropic tool -> the template's form of it (also what the output parser reads its schema from)."""
    return {"name": t["name"], "description": t.get("description") or "", "parameters": t.get("input_schema") or {}}


def anthropic_tools(req: dict) -> tuple[list[dict] | None, bool]:
    """#4663, Anthropic's tool search: (every tool the request declared, the `defer_loading` ones included, whether any
    tool is deferred).  A deferred tool is callable although the prompt does not list it.  A client that defers tools
    (Claude Code) holds back more than it declares - it names the rest in the conversation and runs a call for any of
    them - so with one deferred tool a call for an undeclared name is a call too (OutputParser's `deferred`)."""
    tools = list(_tool_list(req.get("tools"), None))      # a copy: the request's own list is not changed
    names = {t["name"] for t in tools}
    for d in _tool_additions(req):           # #5952: a tool added in the conversation is callable as well
        if d["name"] not in names:
            names.add(d["name"])
            tools.append(d)
    return [_anthropic_tool(t) for t in tools] or None, any(t.get("defer_loading") for t in tools)


def _tool_addition(block) -> dict | None:
    """#5952: a `tool_addition` block's tool definition ({"name", "description", "input_schema"}), or None when the
    block does not carry one.  Claude Code sends some tools (MCP servers that connect after the session started) this
    way, in a system message inside `messages`, instead of in the top-level `tools`:
    {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"name": ..., "input_schema": ...}}}."""
    tool = block.get("tool") if isinstance(block, dict) else None
    d = tool.get("definition") if isinstance(tool, dict) else None
    if (isinstance(d, dict) and isinstance(d.get("name"), str) and d["name"]
            and isinstance(d.get("input_schema", {}), dict)):
        return d
    return None


def _tool_additions(req: dict) -> list[dict]:
    """#5952: every tool definition the conversation adds with a `tool_addition` block, in order."""
    out = []
    messages = req.get("messages")
    for m in messages if isinstance(messages, list) else []:
        content = m.get("content") if isinstance(m, dict) else None
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_addition":
                d = _tool_addition(block)
                if d is not None:
                    out.append(d)
    return out


def _tool_references(content, deferred: dict):
    """A tool_result's tool_reference blocks (a tool search's results) -> the referenced deferred tools' definitions,
    in the form the prompt lists tools: the model sees a tool where it was loaded, and the prompt's start (its tool
    list) stays the same, so the prompt cache does too.  Any other reference is left out as before (_check_parts): a
    listed tool is in the prompt already, and an old one (its MCP server gone) must not fail the rest of the session."""
    if not isinstance(content, list):
        return content
    return [{"type": "text", "text": "<tools>\n" + json.dumps(deferred[p.get("tool_name")], ensure_ascii=False) + "\n</tools>"}
            if isinstance(p, dict) and p.get("type") == "tool_reference" and isinstance(p.get("tool_name"), str)
            and p["tool_name"] in deferred else p
            for p in content]


def anthropic_to_messages(req: dict, think_unasked: bool = True) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  `think_unasked`: a request
    without "thinking", an effort or a budget gets the template's default (it thinks), as through 0.1.31; False
    renders it without thinking (#278, the config's "anthropic_thinking": "on_request")."""
    declared = _tool_list(req.get("tools"), None)
    # #4663: a `defer_loading` tool stays out of the prompt's tool list until a tool_reference loads it
    deferred = {t["name"]: _anthropic_tool(t) for t in declared if t.get("defer_loading")}
    # #5952: the names the prompt already shows the model (its tool list); a tool_addition of one of them adds nothing
    shown = {t["name"] for t in declared if t["name"] not in deferred}
    messages = []
    system = req.get("system")
    if system is not None and not isinstance(system, (str, list)):
        raise ValueError("system must be a string or a list of text blocks")
    if system:
        messages.append({"role": "system",
                         "content": pin_billing_stamp(_text_of(_check_parts(system, "system", TEXT_PARTS)))})
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        if not isinstance(m.get("role"), str) or not m["role"]:
            raise ValueError(f'messages[{i}].role must be a string ("user" or "assistant")')
        raw = m.get("content")
        if raw is not None and not isinstance(raw, (str, list)):
            raise ValueError(f"messages[{i}].content must be a string or a list of content blocks")
        if isinstance(raw, list) and not all(isinstance(b, dict) for b in raw):
            raise ValueError(f"messages[{i}].content must be a list of content block objects")
        content = _check_parts(raw, f"messages[{i}].content", ANTHROPIC_BLOCKS)
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_image(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls, parts = [], [], [], []
        for j, block in enumerate(content or []):
            kind = block.get("type")
            if kind == "text":
                text.append(_part_text(block))
                parts.append(block)
            elif kind in IMAGE_PARTS:
                parts.append(block)
            elif kind == "thinking":
                thought = block.get("thinking")
                if thought is not None and not isinstance(thought, str):
                    raise ValueError(f"messages[{i}].content[{j}].thinking must be a string")
                reasoning.append(thought or "")
            elif kind == "tool_addition":
                # #5952: the added tool's definition where the client added it, in the form a tool_reference loads
                # one (_tool_references): the prompt's start (its tool list) stays the same, and so does its cache
                d = _tool_addition(block)
                if d is None:
                    LOGGER.debug("messages[%d].content[%d]: tool_addition without a tool definition; left out of "
                                 "the prompt", i, j)
                elif d["name"] not in shown:
                    shown.add(d["name"])
                    added = "<tools>\n" + json.dumps(_anthropic_tool(d), ensure_ascii=False) + "\n</tools>"
                    text.append(added)
                    parts.append({"type": "text", "text": added})
            elif kind == "tool_use":
                calls.append({"function": {"name": _call_name(block.get("name"), f"messages[{i}].content[{j}] (tool_use)"),
                                           "arguments": tool_arguments(block.get("input"))},
                              "_call_id": block.get("id")})
            elif kind == "tool_result":
                # A tool's image (Claude Code's Read of a picture) reaches the encoder like a user's, as the OpenAI
                # path's tool messages already do; a text-only result is one string, as before.
                messages.append({"role": "tool", "content": _parts_of(_check_parts(
                    _tool_references(block.get("content"), deferred),
                    f"messages[{i}].content[{j}].content", TEXT_PARTS + IMAGE_PARTS)),
                                 "_call_id": block.get("tool_use_id")})
        if text or calls or reasoning or parts:
            # an image sent beside tool results stays in this turn instead of being dropped
            out = {"role": m["role"], "content": _parts_of(parts) if _has_image(parts) else "".join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    # A client may send results in the order its tools finished (Claude Code does for parallel calls)
    _order_chat_tool_results(messages)
    tools = [_anthropic_tool(t) for t in declared if t["name"] not in deferred] or None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    # 0.1.45: Anthropic's budget_tokens is a real budget, not only a level: the thinking is closed (wrap-up, </think>,
    # the answer) after that many tokens.  A reasoning_budget_tokens of the request's own wins.
    bt = thinking.get("budget_tokens") if isinstance(thinking, dict) and thinking.get("type") != "disabled" else None
    if isinstance(bt, int) and not isinstance(bt, bool) and bt > 0 and req.get("reasoning_budget_tokens") is None:
        req["reasoning_budget_tokens"] = bt
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not req.get("reasoning_budget_tokens") and not think_unasked:
        # Opt-in (the config's "anthropic_thinking": "on_request"; the default thinks as 0.1.31 did, since a
        # client that never asks would otherwise lose the thinking on every turn).  Anthropic's thinking is
        # opt-in there. Claude Code's helper calls (a session title, a topic check) ask for none
        # and allow a few dozen tokens, which the model otherwise spent thinking and answered with no text at all.
        # A config's reasoning_effort still applies: Service.with_shared sets output_config before this runs.  A
        # request that gives its own reasoning_budget_tokens (#123) asks for thinking, so it thinks as before.
        kwargs["enable_thinking"] = False
    return _env_to_user(_late_system_to_user(messages)), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
FUNC_START = "<function="
FUNC_END = "</function>"
_ORPHAN_CLOSERS = (PARAM_END, FUNC_END, CALL_END)   # a call format's closing tags; see OutputParser._orphan_tail
_CALL_TEXT = re.compile(r"<\s*(?:tool|function|parameter)", re.I)   # an opener of a call format, also misspelt
# #3441: the opener a model writes when it drifts by a token inside the envelope the template documents:
# `<=NAME>` (the word `function` dropped), `<function:NAME>`, `<function =NAME>`, or the bare `<NAME>`
_LOOSE_OPEN = re.compile(r"<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>")
# A live Pi turn omitted only the opening angle bracket: `function=write>`.
# Recovery accepts it only immediately inside an explicit wrapper and only for
# a declared tool; the ordinary content path never scans for this spelling.
_MISSING_FUNC_OPEN = re.compile(r"function\s*=\s*([A-Za-z0-9_.\-]+)\s*>")
_PREFIX_LOOKBACK = 256     # how far before a new delta a prefixed name or a misspelt opener can start (see OutputParser._prefixed)
# #5409: `<function=tools actio>` / `<function=tools>`; the prefixes are the ones of #4751
_PREFIX_SPACED = re.compile(r"(<function=\s*(?:tools|functions|default_api)[ \t]+)([^<>\s]+)\s*>")
_PREFIX_PART = re.compile(r"<function=\s*(?:tools|functions|default_api)[ \t]+[^<>\s]{0,80}\s*$")
_PREFIX_BARE = re.compile(r"(<tool_call>\s*)<function=\s*(tools|functions|default_api)\s*>(.*?)</function>", re.S)
_PREFIX_BARE_OPEN = re.compile(r"<tool_call>\s*<function=\s*(tools|functions|default_api)\s*>(?!.*</function>)", re.S)
# #5276: `<toolcall>` / `<tool-call>` as the opener (then whitespace, `<function=NAME>`), and such an opener still arriving
_MISSPELT_OPEN = re.compile(r"<tool-?call>(\s*)<function=(\s*[^<>\s]+\s*)>")
_MISSPELT_PART = re.compile(r"<tool-?call>\s*<function=[^<>]{0,80}$|<tool-?call>\s*(?:<(?:f(?:u(?:n(?:c(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?)?$")
_LOOSE_PART = re.compile(r"<\s*(?:function[ \t]*[=:]?\s*|=\s*)?[A-Za-z0-9_.\-]*\s*$")


# a quoted call's opener in a value: `<function=NAME>` and its first parameter or close; a bare FUNC_START is text
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")


#: #4701: how much text after a closing sequence is looked at before the value is taken as ended there (a call followed by a long sentence)
CLOSE_LOOKAHEAD_CHARS = 1500


def _close_verdict(after: str, final: bool) -> str:
    """`after` starts with `</function>` and/or `</tool_call>` right after a `</parameter>`.  A file that documents the call format has those
    three tags on lines of its own inside a value (#4701), so the sequence only ends the value when what follows is the end of the turn, another
    call, or prose with no closing tag after it.  "end": the value ends here; "continue": it goes on to the next `</parameter>`; "hold": not
    decidable yet (streaming): wait for more text.  Bounded: the end of the turn (`final`), a new `<tool_call>`, or CLOSE_LOOKAHEAD_CHARS of
    text decide, so a call is never held longer than that."""
    twice = re.match(r"</function>\s*(?:</function>\s*)+", after)
    if twice:                                              # the model wrote its `</function>` twice: once counts
        tail = after[twice.end():]
        if not final and (FUNC_END.startswith(tail) or CALL_END.startswith(tail)):
            return "hold"
        if tail.startswith(CALL_END) or final and not tail:
            after = FUNC_END + tail
    m = re.match(r"(?:</function>)?\s*</tool_call>", after)
    if not m:
        tail = after[len(FUNC_END):].lstrip() if after.startswith(FUNC_END) else after
        if not final and CALL_END.startswith(tail):
            return "hold"                                  # #5040: `</tool_call>` is still arriving: a streamed view must not end the value yet
        if not after.startswith(FUNC_END) or tail.startswith((CALL_START, FUNC_START)):
            return "end"                                   # the call is cut, or the next call follows without this one's `</tool_call>`
        if not final and (CALL_START.startswith(tail) or FUNC_START.startswith(tail)):
            return "hold"                                  # that next opener is still arriving
        # A file in a value (an XML file, a test of a parser) can have `</parameter>` and then `</function>` on the next line, and then
        # its own next element: the wrapped call goes on, so the sequence is part of the value when closing tags follow later (#4701's rule)
        if PARAM_END in tail or FUNC_END in tail or CALL_END in tail:
            return "continue"
        if final or len(tail) > CLOSE_LOOKAHEAD_CHARS:
            return "end"                                   # the call is cut, or its `</tool_call>` was left out before prose: as before
        return "hold"
    rest = after[m.end():].lstrip()
    if not rest:
        return "end" if final else "hold"                  # the usual call: the turn ends right after it
    if rest.startswith(CALL_START):
        return "end"
    if not final and CALL_START.startswith(rest):
        return "hold"                                      # `<tool_c` of a second call is arriving
    if CALL_START in rest:
        return "end"                                       # prose, then another call: this one is complete
    if PARAM_END in rest or CALL_END in rest or FUNC_END in rest:
        return "continue"                                  # prose, then closing tags again: the text was part of the value
    if final or len(rest) > CLOSE_LOOKAHEAD_CHARS:
        return "end"
    return "hold"



# what a broken call ends with, and the opener of the next call (_swallowed_call)
_TORN_END = re.compile(r"</parameter>\s*(?:<<parameter[^\n]*\n\s*)?(?:</invoke>\s*)?</function>\s*</tool_call>\s*(?=<tool_call>\s*<function=)")
# parameters that act (what a client runs or where it writes), and ones a call works without
_RUNS = re.compile(r"(?i)command|cmd|script|code|sql|query|path|file|url|dir|^input$|^name$")
_OPTIONAL_TEXT = re.compile(r"(?i)descr|explan|reason|justif|summary|title|thought|comment|note|message")


def _swallowed_call(body: str) -> int:
    """Where the next call's `<tool_call>` is in `body` when the call before it ended broken (`</parameter>` and then
    `<<parameter name>path>` or `</invoke>` before its closers), so that its value took the next call in; else -1.
    A call quoted whole in a value (its opener is in the value too) is text, and so is every other close."""
    for m in _TORN_END.finditer(body):
        if "<<parameter" not in m.group() and "</invoke>" not in m.group():
            continue
        head = body[:m.end()]
        if len(_QUOTED_OPEN.findall(head)) < head.count(FUNC_END) + 1:    # the call's own opener is one of them
            return m.end()
    return -1


# 1204 (HW1 step 12): lines a model sometimes writes after its last `</parameter>` and before `</function>`: a bare `</`,
# `</>`, `</invoke>` or a doubled `</parameter>`, each on a line of its own.  They end the value like `</function>` would.
_STRAY_CLOSERS = re.compile(r"(?:</(?:invoke|parameter)?>?[ \t]*\n\s*)+")


# an XML element of that name in a value (`<parameter name="a">`), not the call's own `<parameter=NAME>`
_ELEMENT_OPEN = re.compile(r"<parameter(?:\s[^<>]*)?(?<!/)>")


def param_end(text: str, final: bool = False, name: str | None = None, hold: bool = True,
              allow_reopen: bool = False, held_ok: bool = True) -> int:
    """Where a parameter value in `text` ends: the first PARAM_END followed (after whitespace) by the next
    PARAM_START or FUNC_END, or by the wrapper's CALL_END when the call's `</function>` was left out (#4427) - the
    same text inside a value (a file that documents the call format, #210) is
    part of the value.  #4078: a close inside a call the value itself quotes (more _QUOTED_OPEN than FUNC_END before
    it), or one followed by the same string parameter `name` again, is part of the value too - unless only the rest
    of the call follows it (_ends_call: a quoted opener that is never closed; not `held_ok` inside that check, which
    keeps it linear).  The close of an XML element `<parameter ...>` that the value opened is the value's when another
    close follows it: that one is the call's.  `text` starts at the value.
    -1: none yet; -2: a candidate whose follower has not arrived (streaming; `final` accepts it)."""
    at, held = text.find(PARAM_END), -1
    # where the quoted openers and FUNC_END are, found once: counting them again before every close was quadratic
    opens = [m.start() for m in _QUOTED_OPEN.finditer(text)] if at >= 0 else []
    closes = [m.start() for m in re.finditer(FUNC_END, text)] if opens else []
    elements = [m.start() for m in _ELEMENT_OPEN.finditer(text)] if at >= 0 else []
    depth = seen = 0
    while at >= 0:
        here = bisect.bisect_left(elements, at)
        depth, seen = depth + here - seen, here
        if depth:
            depth -= 1
            if text[at + len(PARAM_END):].lstrip().startswith(PARAM_END):
                at = text.find(PARAM_END, at + 1)
                continue
        if bisect.bisect_left(opens, at) <= bisect.bisect_left(closes, at):
            after = text[at + len(PARAM_END):].lstrip()
            stray = _STRAY_CLOSERS.match(after)
            if stray:      # 1204: stray closing lines (`</`, `</invoke>`) between the last value and `</function>`
                tail = after[stray.end():]
                if tail.startswith((FUNC_END, CALL_END)):
                    after = tail
                elif not final and any(x.startswith(tail) for x in (FUNC_END, CALL_END, PARAM_END, "</invoke>")):
                    return -2
            elif not final and after and ("</invoke>".startswith(after) or PARAM_END.startswith(after)):
                return -2                                         # a stray `</invoke>` or a second close may be arriving: hold
            if after.startswith(PARAM_START):
                gt = after.find(">")
                if gt < 0:
                    return at if final else -2
                if not allow_reopen or name is None or after[len(PARAM_START):gt].strip() != name:
                    return at
            elif after.startswith((FUNC_END, CALL_END)):          # #4427: the model left out its `</function>`
                verdict = _close_verdict(after, final) if hold else "end"      # hold=False: a call inside the reasoning keeps its old rule
                if verdict == "end":
                    return at
                if verdict == "hold":
                    return -2
            elif not after or PARAM_START.startswith(after) or FUNC_END.startswith(after) or CALL_END.startswith(after):
                return at if final else -2
        elif held_ok and held < 0 and _ends_call(text[at + len(PARAM_END):], final):
            held = at        # an unclosed quote would keep the call open for ever; a later close above still wins
        at = text.find(PARAM_END, at + 1)
    return -1 if held < 0 else held if final else -2


def _lost_gt(opener: str) -> bool:
    """A parameter opener that lost its `>` (`<parameter=NAME\nVALUE\n</parameter`), up to the close's `>`."""
    return "\n" in opener and opener.rstrip().endswith(PARAM_END[:-1])


def _ends_call(text: str, final: bool) -> bool:
    """#4078: whether `text`, what follows a value's PARAM_END, is only the rest of the call - parameters, FUNC_END,
    CALL_END and nothing after them but the next call; before `final` (the output may still go on) a start of that
    counts too."""
    pos = 0
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                return not final
            if _lost_gt(text[pos:gt]):
                pos = gt + 1
                continue
            end = param_end(text[gt + 1:], final, text[pos:gt].split("=", 1)[1].strip(), allow_reopen=True, held_ok=False)
            if end < 0:
                return not final
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            s = s[len(FUNC_END):].lstrip()
            if s.startswith(CALL_END):
                s = s[len(CALL_END):].lstrip()
            elif not final and CALL_END.startswith(s):
                return True
            return (not s or s.startswith((CALL_START, FUNC_START))
                    or not final and (CALL_START.startswith(s) or FUNC_START.startswith(s)))
        else:
            return not final and (not s or PARAM_START.startswith(s) or FUNC_END.startswith(s))


def call_end(text: str, final: bool = False, hold: bool = True) -> int:
    """Where a tool call's body ends (#210): the `</tool_call>` after the call's own `</function>`, found by walking
    its parameters with param_end, so a value may contain either tag.  -1: not complete yet.  A body that is not in
    the call format ends at the first `</tool_call>`, as before.  `final`: the output has ended (param_end)."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith("<parameter="):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            if _lost_gt(text[pos:gt]):          # `<parameter=NAME\nVALUE\n</parameter>`, whole already
                pos = gt + 1
                continue
            end = param_end(text[gt + 1:], final, text[pos:gt].split("=", 1)[1].strip(), hold, allow_reopen=True)
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in either API's shape -> ("auto" | "none" | "required" | "named", name).  OpenAI:
    "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat {"type": "function",
    "name": N}; Anthropic: {"type": "auto" | "any" | "none"} and {"type": "tool", "name": N}.  A value it does not
    know is ("unknown", None)."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        return (tool_choice, None) if tool_choice in ("auto", "none", "required") else ("unknown", None)
    if isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                return "named", name
    return "unknown", None


def forced_call(tool_choice, tools: list[dict] | None) -> str | None:
    """`tool_choice` -> the text that opens the call the reply must make, or None (the model decides).
    There is no grammar here: the server writes this opening itself, so the model can only go on with a call.
    "required" / Anthropic "any": any of the tools; a named function: that one.  A value it cannot honour (an
    unknown shape, a name that is not one of the tools, "required" with no tools) is logged and acts as "auto",
    not a 400: a client's odd choice must not stop its request.  "none" is handled by the caller (no tools)."""
    kind, name = tool_choice_of(tool_choice)
    names = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if kind in ("auto", "none"):
        return None
    if kind == "required" and len(names) == 1:     # one tool to call: name it, the model cannot invent another
        kind, name = "named", next(iter(names))
    if kind == "required" and names:               # the model writes "<function=NAME>": from a written "<function=", Qwen3.8 went on with names no tool has
        return CALL_START + "\n"
    if kind == "named" and name in names:
        return CALL_START + f"\n<function={name}>\n"
    print(f"[speedy] tool_choice {json.dumps(tool_choice)[:200]} is not supported here (or names no tool of the "
          "request): the model decides, as with \"auto\"", flush=True)
    return None


PARAM_START = "<parameter="


def function_end(text: str, final: bool = False) -> int:
    """Where a `<function=NAME>...</function>` at the start of `text` ends (just past `</function>`), walking its
    parameters with param_end like call_end does; -1: not complete (or not in the call format)."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith(FUNC_START):
        return -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:], final, name=text[pos:gt].split("=", 1)[1].strip(), hold=False, allow_reopen=True)   # a bare or unwrapped call: the old rule
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            return pos + len(FUNC_END)
        else:
            return -1


_JSON_FENCE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", re.I)


def _finite(text: str):
    v = float(text)
    return v if math.isfinite(v) else text


FINITE = {"parse_float": _finite, "parse_constant": str}      # for json.loads: NaN, Infinity and 1e999, which are no JSON, stay the text they are


def json_tool_call(body: str, schemas: dict) -> ToolCall | None:
    """`{"name": N, "arguments": {...}}` (or "parameters", or the arguments as a JSON string) of a declared tool -> its
    call; anything else -> None.  #2037: the object may sit in a Markdown fence (```json ... ```)."""
    body = body.strip()
    m = _JSON_FENCE.match(body)
    if m:
        body = body[m.end():].rstrip()
        body = body[:-3] if body.endswith("```") else body
    try:
        obj = json.loads(body, **FINITE)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or obj["name"] not in schemas:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args, **FINITE)
        except ValueError:
            return None
    if args is None:
        args = {}
    if isinstance(args, dict):
        args = _fold_args(args, schemas.get(obj["name"]))
    return ToolCall(name=obj["name"], arguments=args) if isinstance(args, dict) else None


LENIENT_MAX = 1 << 20           # the longest value lenient_json will try (it is a python loop)


class _Lenient:
    """A JSON reader for the slips a model makes inside an array or object argument (#4427): a trailing or doubled comma,
    single quotes and Python's True/False/None, a bare string between two members of an object (`"status": "pending",
    "in_progress", "pending": false`), brackets left open at the end, extra closers at the end.  It is only asked about
    text json.loads has refused.  It never guesses at a value: a string cut short, an unknown word, a missing colon
    after a key, anything else raises ValueError."""

    _WORDS = {"true": True, "false": False, "null": None, "True": True, "False": False, "None": None}
    _ESC = {'"': '"', "'": "'", "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    _TOKEN = re.compile(r"[^\s,\]}:]+")

    def __init__(self, text: str):
        self.s, self.i = text, 0

    def peek(self) -> str:
        s, n = self.s, len(self.s)
        while self.i < n and s[self.i] in " \t\r\n":
            self.i += 1
        return s[self.i:self.i + 1]

    def string(self) -> str:
        s, q = self.s, self.s[self.i]
        self.i += 1
        out = []
        while self.i < len(s):
            c = s[self.i]
            if c == q:
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                e = s[self.i:self.i + 1]
                if e == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", s[self.i + 1:self.i + 5]):
                    out.append(chr(int(s[self.i + 1:self.i + 5], 16)))
                    self.i += 5
                    continue
                if e not in self._ESC:
                    raise ValueError("bad escape")
                out.append(self._ESC[e])
            else:
                out.append(c)
            self.i += 1
        raise ValueError("string not closed")

    def value(self, depth: int = 0):
        if depth > 64:
            raise ValueError("too deep")
        c = self.peek()
        if c == "{":
            return self.obj(depth + 1)
        if c == "[":
            return self.arr(depth + 1)
        if c in ('"', "'"):
            return self.string()
        m = self._TOKEN.match(self.s, self.i)
        if not m:
            raise ValueError("no value")
        self.i = m.end()
        if m.group() in self._WORDS:
            return self._WORDS[m.group()]
        return json.loads(m.group(), **FINITE)            # a number, or ValueError

    def obj(self, depth: int):
        self.i += 1
        out: dict = {}
        while True:
            c = self.peek()
            if not c or c == "}":               # (no closer: the brackets were left open at the end)
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            if c not in ('"', "'"):
                raise ValueError("object member")
            key = self.string()
            if self.peek() == ":":
                self.i += 1
                out[key] = self.value(depth)
            elif self.peek() not in (",", "}", ""):     # a bare string where a member belongs is dropped
                raise ValueError("object member")

    def arr(self, depth: int):
        self.i += 1
        out: list = []
        while True:
            c = self.peek()
            if not c or c == "]":
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            out.append(self.value(depth))
            if self.peek() not in (",", "]", ""):
                raise ValueError("array element")


def lenient_json(text: str):
    """The JSON array or object `text` was meant to be, read past the slips of _Lenient; ValueError for anything else
    (and for text that is not an array or object).  Valid JSON is not its business: callers try json.loads first."""
    t = text.strip()
    m = _JSON_FENCE.match(t)
    if m:
        t = t[m.end():].rstrip()
        t = t[:-3].rstrip() if t.endswith("```") else t
    if not t.startswith(("[", "{")) or len(t) > LENIENT_MAX:
        raise ValueError("not an array or object")
    r = _Lenient(t)
    v = r.value()
    if t[r.i:].strip("]}) \t\r\n"):
        raise ValueError("text after the value")
    return v


_SKIP = object()


def _declares(declared, kind: str) -> bool:
    return declared == kind or (isinstance(declared, list) and kind in declared)


def _json_kind(v, kind: str) -> bool:
    """Whether a decoded JSON value is of the schema type `kind`."""
    if isinstance(v, bool):
        return kind == "boolean"
    return {"object": isinstance(v, dict), "array": isinstance(v, list), "integer": isinstance(v, int),
            "number": isinstance(v, (int, float)), "null": v is None, "string": isinstance(v, str)}.get(kind, False)


def coerce_value(value: str, declared, notes: list | None = None):
    """A non-string parameter's text -> its value by the tool's declared type: JSON when it parses; else an array or an
    object read with lenient_json (a note says so in `notes`); else the text itself, as before.  An array or object that
    arrived as a JSON string of itself is decoded once more.  Returns _SKIP when a non-string parameter is empty or a
    bare null/None placeholder."""
    if declared == "string":
        return value
    s = value.strip()
    if _declares(declared, "null") and s.lower() in ("null", "none") and (s == "null" or not _declares(declared, "string")):
        return None                      # the schema allows it (a required one must not be left out)
    if isinstance(declared, list) and set(declared) == {"string", "null"}:
        return value                     # text, or nothing: quotes, digits and brackets are the text's own
    if not _declares(declared, "string") and (not s or s.lower() in ("null", "none")):
        return _SKIP
    try:
        v = json.loads(value, **FINITE)
    except ValueError:
        if _declares(declared, "boolean") and s.lower() in ("true", "false"):
            return s.lower() == "true"
        if not value.lstrip().startswith(("[", "{", "`")) or _declares(declared, "string"):
            return value
        try:
            v = lenient_json(value)
        except (ValueError, RecursionError):
            return value
        if notes is not None:
            notes.append("a damaged JSON " + ("array" if isinstance(v, list) else "object") + " argument was read as written")
        return v
    if (isinstance(declared, list) and _declares(declared, "string") and not isinstance(v, str)
            and os.environ.get("SPEEDY_TOOL_UNION_TYPES", "1") == "1" and not any(_json_kind(v, k) for k in declared)):
        return value                     # a union with text: JSON of a type the union does not allow stays the text
    if isinstance(v, str) and (_declares(declared, "array") or _declares(declared, "object")) and v.lstrip().startswith(("[", "{")):
        try:
            return json.loads(v, **FINITE)
        except ValueError:
            return coerce_value(v, declared, notes)
    if isinstance(v, str) and not _declares(declared, "string"):
        # a number or boolean the model wrote quoted (`"42"`, `"true"`): the declared type decides (ideas from Sneo, MIT)
        t = v.strip()
        if _declares(declared, "integer") and re.fullmatch(r"-?\d+", t):
            return int(t)
        if _declares(declared, "number") and re.fullmatch(r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", t):
            return _finite(t) if any(c in t for c in ".eE") else int(t)
        if _declares(declared, "boolean") and t.lower() in ("true", "false"):
            return t.lower() == "true"
    return v


def _declared_type(prop):
    """The `type` a parameter's schema declares (None when it declares none).  An enum of strings only, with no type,
    is a string: `{"enum": ["true", "false"]}` keeps the word "true", where JSON-decoding it gave a boolean the schema
    does not allow."""
    if not isinstance(prop, dict):
        return None
    t = prop.get("type")
    enum = prop.get("enum")
    if isinstance(t, list) and len(t) == 1:
        t = t[0]
    if prop.get("nullable") is True and isinstance(t, str) and t != "null":      # OpenAPI's way to write [t, "null"]
        t = [t, "null"]
    if t is None and os.environ.get("SPEEDY_TOOL_UNION_TYPES", "1") == "1":
        # anyOf/oneOf of typed branches (e.g. [{"type": "string"}, {"type": "object"}]): the list of their types, so a
        # value is read by every type the union allows (upstream #1194 class: mixed text/JSON parameters)
        for key in ("anyOf", "oneOf"):
            br = prop.get(key)
            if isinstance(br, list) and br:
                kinds = []
                for b in br:
                    bt = _declared_type(b)
                    for k in (bt if isinstance(bt, list) else [bt]):
                        if k is None:
                            return None
                        if k not in kinds:
                            kinds.append(k)
                return kinds[0] if len(kinds) == 1 else kinds
    if t is None and isinstance(enum, list) and any(isinstance(v, str) for v in enum) and all(v is None or isinstance(v, str) for v in enum):
        return ["string", "null"] if None in enum else "string"
    return t


def with_types(tool):
    """The tool for the parsers: a parameter that says its type by `$ref` (into the tool's own schema) or `allOf` gets the type itself.  What leads
    nowhere (a loop, a name that is not there) stays as it is.  The same object when nothing changes."""
    params = tool.get("parameters") if isinstance(tool, dict) else None
    props = params.get("properties") if isinstance(params, dict) else None
    if not isinstance(props, dict):
        return tool
    steps = 1000                                 # (a schema whose references branch again and again)

    def target(ref):
        at = params
        for name in urllib.parse.unquote(ref[1:]).split("/")[1:]:
            at = at.get(name.replace("~1", "/").replace("~0", "~")) if isinstance(at, dict) else None
        return at

    def typed(prop, seen=()):
        nonlocal steps
        steps -= 1
        if not isinstance(prop, dict) or steps < 0 or not prop.keys() & {"$ref", "allOf", "anyOf", "oneOf", "items"}:
            return prop
        out, ref = prop, prop.get("$ref")
        if isinstance(ref, str) and ref.startswith("#") and ref not in seen and isinstance(found := target(ref), dict):
            seen = (*seen, ref)
            out = {**typed(found, seen), **{k: v for k, v in prop.items() if k != "$ref"}}
        for key in ("allOf", "anyOf", "oneOf"):
            if isinstance(out.get(key), list):
                parts = [typed(b, seen) for b in out[key]]
                if any(a is not b for a, b in zip(parts, out[key])):
                    out = {**out, key: parts}
        if isinstance(out.get("allOf"), list) and "type" not in out:
            each = [k if isinstance(k, list) else [k] for k in map(_declared_type, out["allOf"]) if k is not None]
            kinds = [k for k in dict.fromkeys(itertools.chain(*each)) if all(k in x or k == "integer" and "number" in x for x in each)]
            if kinds:
                items = next((b["items"] for b in out["allOf"] if isinstance(b, dict) and "items" in b), None)
                out = {**out, "type": kinds[0] if len(kinds) == 1 else kinds, **({"items": items} if items is not None and "items" not in out else {})}
        if isinstance(out.get("items"), dict) and (items := typed(out["items"], seen)) is not out["items"]:
            out = {**out, "items": items}
        return out
    new = {k: typed(v) for k, v in props.items()}
    if all(new[k] is v for k, v in props.items()):
        return tool
    return {**tool, "parameters": {**params, "properties": new}}


def _tool_params(schema):
    """#6285: the (properties, required) a tool's schema declares; ({}, []) when it declares none."""
    params = schema.get("parameters") if isinstance(schema, dict) else None
    if not isinstance(params, dict):
        return {}, []
    props = params.get("properties")
    required = params.get("required")
    return (props if isinstance(props, dict) else {}), (required if isinstance(required, list) else [])


def without_plural(name):
    """#6285: the parameter name a model writes when it drops the plural of a declared one (`commands` -> `command`,
    `queries` -> `query`); None when `name` carries no plural to drop."""
    if not isinstance(name, str) or len(name) < 2 or name.endswith("ss"):
        return None
    if name.endswith("ies") and len(name) > 3:
        return name[:-3] + "y"
    if name.endswith("s"):
        return name[:-1]
    return None


def is_string_array(prop):
    """#6285: a parameter declared `array` whose items are strings."""
    if not isinstance(prop, dict) or _declared_type(prop) != "array":
        return False
    items = prop.get("items")
    return isinstance(items, dict) and _declares(_declared_type(items), "string")


def borrowed_parameter(written, props, required):
    """#6285: the declared parameter a `<parameter=WRITTEN>` opener means when the model wrote its name without the
    plural `s`: only when the tool declares exactly one required parameter, that parameter is an array of strings, and
    WRITTEN is its name minus the `s` (`command` for `commands`, `file` for `files`).  Any other write is left alone: a
    tool that declares `command` itself has no slip to guess, and neither has one with two required parameters."""
    if not isinstance(written, str) or not written or written in props or len(required) != 1:
        return None
    name = required[0]
    if not isinstance(name, str) or not is_string_array(props.get(name)) or without_plural(name) != written:
        return None
    return name


def string_items(value, name):
    """#6285: an array of strings a model wrote as an array of objects: the object's field named the parameter's
    singular (`{"query": "x", ...}` for `queries`), or the one string field it carries (`{"cmd": "ls",
    "is_background": false}`); a string member stays itself.  None when a member leaves the reading open (no such field,
    or more than one string field)."""
    singular = without_plural(name)
    out = []
    for item in value:
        if isinstance(item, str):
            out.append(item)
            continue
        if not isinstance(item, dict):
            return None
        if singular is not None and isinstance(item.get(singular), str):
            out.append(item[singular])
            continue
        strings = [v for v in item.values() if isinstance(v, str)]
        if len(strings) != 1:
            return None
        out.append(strings[0])
    return out


def _key_fold(k):
    return str(k).casefold().replace("_", "").replace("-", "")


def _fold_key_case(out, props):
    """Rename top-level keys the schema does not declare to the one declared property that matches them ignoring case,
    `_` and `-` (`tabID` -> `tabId`), when that property is not already written.  0 or 2+ matches: untouched."""
    n = 0
    for k in [k for k in out if k not in props]:
        f = _key_fold(k)
        hits = [p for p in props if _key_fold(p) == f]
        if len(hits) == 1 and hits[0] not in out:
            out[hits[0]] = out.pop(k)
            print(f"argkey-case repaired: {k} -> {hits[0]}", flush=True)
            n += 1
    return n


def _fold_args(args, schema):
    if os.environ.get("SPEEDY_TOOLCALL_ARGKEY_REPAIR", "1") == "0":
        return args
    props, _ = _tool_params(schema)
    out = dict(args)
    return out if props and _fold_key_case(out, props) else args


def repair_arguments(args, schema=None, notes=None):
    """#6285: the arguments a call wrote in a shape the tool's schema does not declare, read as the call it meant.
    Three slips, each only when the schema settles the reading:
      * the call's parameters inside one JSON object under an undeclared `arguments` (the OpenAI call shape),
      * a parameter named without its plural `s` (borrowed_parameter), its text read as the array of one string,
      * an array of strings written as an array of objects (string_items).
    Anything the schema does not settle stays as written; each repair is noted in `notes` (the server's repaired-line,
    #4427)."""
    props, required = _tool_params(schema)
    if not props or not isinstance(args, dict) or not args:
        return args
    out = dict(args)
    inner = out.get("arguments")
    if isinstance(inner, dict) and inner and "arguments" not in props and all(k in props for k in inner):
        del out["arguments"]
        for k, v in inner.items():
            if k in out:               # Speedy: a parameter the call also wrote itself keeps its own write (the stream sent it)
                continue
            declared = _declared_type(props.get(k))
            if isinstance(v, str) and declared is not None and not _declares(declared, "string"):
                v = coerce_value(v, declared, notes)
                if v is _SKIP:
                    continue
            out[k] = v
        if notes is not None:
            notes.append("an `arguments` object was read as the call's own parameters")
    if os.environ.get("SPEEDY_TOOLCALL_ARGKEY_REPAIR", "1") != "0":
        cased = _fold_key_case(out, props)
        if cased and notes is not None:
            notes.append("an argument key written in another letter case was read as the declared one")
    borrowed = False
    for k in [k for k in out if k not in props]:
        name = borrowed_parameter(k, props, required)
        if name is None:
            continue
        v = out.pop(k)
        if isinstance(v, str):
            v = [v]                    # the text is the one-string array the parameter was declared to be
        if name not in out:            # a call that also wrote the declared name keeps its own write
            out[name] = v
            borrowed = True
    if borrowed and notes is not None:
        notes.append("a parameter named without its plural `s` was read as the declared one")
    flattened = 0
    for k, v in out.items():
        if isinstance(v, list) and v and any(not isinstance(x, str) for x in v) and is_string_array(props.get(k)):
            flat = string_items(v, k)
            if flat is not None:
                out[k] = flat
                flattened += 1
    if flattened and notes is not None:
        notes.append("an array of objects was read as the strings it carries")
    return out



def _cut_at_next_param(value: str, pname: str, props: dict, given) -> str:
    """A value whose `</parameter>` the model left out runs into the next parameter (`...\n<parameter=content>...`).  Cut it
    there when that is a parameter the tool declares, other than this one and not yet given, the value holds no
    `</parameter>` or `<function=` of its own (so it is not a file that quotes the format), and the tag starts a line (ideas from Sneo, MIT)."""
    if not props or PARAM_END in value or FUNC_START in value:      # a value that quotes a call is not cut
        return value
    for m in re.finditer(r"(?:^|\n)[ \t]*<parameter=\s*([^<>\s]+)\s*>", value):
        k = m.group(1)
        if k != pname and k in props and k not in given:
            return value[:m.start()]
    return value


def parse_tool_call(body: str, schema: dict | None = None, notes: list | None = None) -> ToolCall:
    """`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>` -> ToolCall. Values are JSON-decoded
    when the tool's schema says the parameter is not a string (or, without a schema, when they parse as JSON
    objects/arrays/numbers/booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")].strip()      # `<function= capture>`: the model's stray space
    rest = body[body.index(">") + 1:]
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        if _lost_gt(pname):
            # an opener that lost its `>` (`<parameter=replace_all\nfalse\n</parameter>`): the first word is
            # the name, the rest up to the close its value; a parameter given once already keeps its first value
            head, _, value = pname.rstrip()[:-len(PARAM_END) + 1].partition("\n")
            key = head.strip()
            if key and key not in args and (not props or key in props):
                v = coerce_value(value.strip("\n"), _declared_type(props.get(key)), notes)
                if v is not _SKIP:
                    args[key] = v
            if notes is not None:
                notes.append(f"a parameter opener without its '>' was read ({key})")
            continue
        declared = _declared_type(props.get(pname))
        end = param_end(rest, final=True, name=pname.strip(), allow_reopen=(_declares(declared, "string") or declared is None))
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        cut = _cut_at_next_param(value, pname.strip(), props, args)
        if cut != value:                     # the rest of this value is the next parameter(s): read them on
            rest = value[len(cut):] + (PARAM_END + rest if end >= 0 else "")
            value = cut
            if notes is not None:
                notes.append(f"a missing </parameter> after {pname.strip()} was supplied")
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        v = coerce_value(value, declared, notes)
        if v is not _SKIP:
            args[pname] = v
    # The model sometimes wraps the whole argument object in one `<parameter=arguments>` instead of writing the
    # schema's parameters.  When the tool does not declare such a parameter, its members are the call's arguments.
    if len(args) == 1 and "arguments" not in props and isinstance(args.get("arguments"), dict):
        args = args["arguments"]
    return ToolCall(name=name, arguments=repair_arguments(args, schema, notes))


RCALL_MAX = 32768        # the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)


def visible_name(name: str) -> str:
    """A tool's name without the characters nobody sees (zero-width spaces and joiners, direction marks, control characters)."""
    return name if name.isascii() and name.isprintable() else "".join(c for c in name if unicodedata.category(c) not in ("Cf", "Cc"))


class _Aliases(dict):
    """OutputParser's alias map: an exact alias first, then a case-insensitive match of exactly one declared tool (see `folded`)."""
    folded: dict = {}

    def _fold(self, key):
        return self.folded.get(visible_name(key).casefold()) if isinstance(key, str) else None

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        hit = self._fold(key)
        return default if hit is None or hit == key else hit

    def __contains__(self, key):
        return dict.__contains__(self, key) or self.get(key) is not None


_CLOSE_QUOTES = "\"'`\u201d\u2019"   # quotes that may close a sentence before `</think>`
_SENTENCE_END = ".!?\u2026\u3002\uff01\uff1f"   # sentence punctuation right before such a quote


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        self.state = "reasoning" if thinking else "content"
        # this response's mark in its tool call ids: a client that later sends the calls of several responses in
        # one assistant message can be read back in the order they were written (_split_tool_steps)
        self.step, self.ncalls, self.issued = uuid.uuid4().hex[:16], 0, set()
        self.buf = ""
        self._force_think_end = False   # the server's own </think> (close-retry, budget wrap-up): never a quoted tag
        self._call_text = False         # the answer showed a call format as text (see _orphan_tail)
        self._call_seen = ""
        self.lead = False
        self.schemas = {t.get("name"): with_types(t) for t in tools or []}
        # #4663: the request defers tools (Anthropic's tool search, see anthropic_tools): the client holds back more tools
        # than it declares, so a call for an undeclared name is a call too - Claude Code runs it, where text ended the turn.
        # The server also sets it for every request that declares tools, unless "undeclared_tool_calls" is "text".
        self.deferred = deferred
        # #804/#3075: in the answer too, a call counts only for a tool the request declared.  With tools declared (and not
        # `deferred`) a call for another name stays text (the Responses spelling `namespace__tool` of a `namespace.tool` counts as
        # that tool); `declared_only` extends the rule to a request that declared none (the client has no tool to run);
        # every route sets it.
        self.declared_only = declared_only
        # A declared namespace.member tool is also accepted as namespace__member (PR #3556),
        # namespace=member (Qwen writes the <function= tag's equals sign into the name),
        # namespace_member (one underscore dropped), and the bare member when exactly one
        # declared tool has it. Only an unambiguous alias counts, and an exactly declared
        # name always wins over an alias.
        aliases = {}
        for name in self.schemas:
            if isinstance(name, str) and "." in name:
                namespace, member = name.rsplit(".", 1)
                for alias in (f"{namespace}__{member}", f"{namespace}={member}",
                              f"{namespace}_{member}", member):
                    aliases.setdefault(alias, set()).add(name)
        # #3796: the same tool written with every `__` collapsed to `_` (`mcp__playwright__browser_navigate` as
        # `mcp_playwright_browser_navigate`, the way Qwen often flattens a name) is that tool.  Only a spelling of a declared
        # name: a reordered or renamed tool (`server1_label_values` for `label_values_mcp_server1`) is not guessed.
        for name in self.schemas:
            if isinstance(name, str) and "__" in name:
                aliases.setdefault(name.replace("__", "_"), set()).add(name)
                # #5281: a namespaced MCP tool (`mcp__assets__get_asset_info`) written with its last segment only (`get_asset_info`),
                # as the bare member of a dotted name is accepted above; only when exactly one declared tool ends that way
                last = name.rsplit("__", 1)[1]
                if last:
                    aliases.setdefault(last, set()).add(name)
        # #4751: a programmatic-tool-calling harness (the DeepSeek Harness's PTC mode) shows the model its tools as `tools.write(...)`
        # inside code, and the model then writes the native call with that spelling (`tools.write`, also `functions.write`).  The
        # prefix is not part of the declared name; the same unambiguous-alias rule applies, an exactly declared name always wins.
        for name in self.schemas:
            if isinstance(name, str) and name:
                for prefix in ("tools.", "functions.", "default_api."):
                    aliases.setdefault(prefix + name, set()).add(name)
        # #6486: a client that declares MCP tools as `mcp__server__tool` next to plain tools (`web_fetch`, `memory`): Qwen carries
        # the prefix over to a plain tool (`mcp__web_fetch`), drops it from an MCP tool (`server__tool`), or keeps it and drops the
        # server (`mcp__tool`, the #5281 last segment with its prefix).  Spellings of a declared name, under the same
        # unambiguous-alias rule; a server name that differs (`mcp__serevr__tool`) is not guessed.  SPEEDY_TOOL_ALIAS_MCP=0 turns it off.
        if os.environ.get("SPEEDY_TOOL_ALIAS_MCP", "1") != "0":
            for name in self.schemas:
                if not isinstance(name, str) or not name or "." in name:
                    continue
                if name.startswith("mcp__"):
                    rest = name[len("mcp__"):]
                    if "__" in rest:
                        aliases.setdefault(rest, set()).add(name)
                        aliases.setdefault("mcp__" + rest.rsplit("__", 1)[1], set()).add(name)
                elif "__" not in name:
                    aliases.setdefault("mcp__" + name, set()).add(name)
        self.aliases = _Aliases({alias: next(iter(names)) for alias, names in aliases.items()
                                 if len(names) == 1 and alias not in self.schemas})
        # A declared tool written in another case (`Bash` for OpenCode's `bash`) is that tool, when exactly one declared name (or one
        # alias above) matches case-insensitively; an exact name or alias always wins, two that fit leave the text as it was.
        # So is one that differs in characters nobody sees (visible_name), on either side.
        folded = {}
        for key, target in [*((n, n) for n in self.schemas if isinstance(n, str)), *self.aliases.items()]:
            folded.setdefault(visible_name(key).casefold(), set()).add(target)
        self.aliases.folded = {k: next(iter(v)) for k, v in folded.items() if len(v) == 1}
        self.unread = 0              # #3441: `<tool_call>` blocks that opened like a call and were returned as text
        self.undeclared: list[str] = []     # the names of the calls that went out although the request did not declare them
        self.unread_names: list[str] = []   # the names (first few) of those that named a tool the request did not declare
        self.lost: list[dict] = []   # calls announced while written ("tool_start") that the output ended inside (_lost_call)
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        # #804/#1058: calls found inside the reasoning wait here as [raw text, ToolCall | None] until the turn shows
        # they were acts: only whitespace (or more calls) after them, then the end of the turn or `</think>`.  The
        # reasoning text before them is tracked (code fence, inline code, current line) to tell an act from a quote.
        self.pending: list[list] = []
        self.rescued = 0             # calls delivered from the reasoning
        self.notes: list[str] = []   # #4427: what was repaired in the arguments of the calls (a damaged JSON array or object)
        self.after_think = False     # #4077: the reasoning ended at a bare `</think>` (a second one in the answer is a stray)
        self.stray_think = 0         # ... and the strays of that kind dropped from the answer
        self.opening = not thinking and type(self) is OutputParser   # thinking off, nothing written yet: a `</think>` here is dropped
        self.opening_close = 0       # ... 1 when it was
        self.refused = 0             # declared calls kept as reasoning text (quoted, or the turn was cut)
        self.fence, self.line, self.ticks = "", "", 0
        self._prev_blank = self._indented = False   # #4703: the line before was blank / this is inside an indented (4-space) code block
        # recover (on in the server since 0.2.8, off for a bare OutputParser; the config's "tool_call_recovery": false turns it off): a declared tool's call written next to the template's
        # form is the call - `<parameter=NAME>` as the opener, JSON inside <tool_call>, a bare <function=NAME> at the
        # start of a line outside code, or a second call in the same <tool_call> (which otherwise merges into one).
        self.recover = recover
        self.bare = False            # the call being read opened with <function= alone (no <tool_call> around it)
        self.swallow = False         # a bare call's optional </tool_call> may follow: it is dropped, not text
        self.batch = False           # the call being finished is followed by another in the same wrapper
        self._final = False          # #4701: the turn has ended: a call held for what might follow it is decided now
        self._held = ""              # #5276/#5409: the end of a misspelt opener or a prefixed name still arriving (see _prefixed)
        self._reset_scan()
        # a call of a tool the request did not declare, read on trial (_try_call): nothing of it is sent before it is known to be one
        self._own = [k for k in self.__dict__ if k not in ("schemas", "aliases")]
        self.trial: dict | None = None

    @property
    def clean(self) -> bool:
        """Nothing is held back: a clean point to stop the thinking at (a parser that rewrites the model's text, as
        serve/dsml.py's does, also counts what it holds)."""
        return not self.buf and not self._held

    def _ok_at(self, p: int) -> bool:
        """self.buf[p] would open a call: at the start of a line, outside a code fence and inline code."""
        snap = self._snap()
        self._track(self.buf[:p])
        ok = self._opener_ok()
        self._restore(snap)
        return ok

    def _opens_at(self, p: int) -> bool:
        """self.buf[p] would open a call as `<tool_call>` does: in the reasoning at the start of a line outside code, in the answer
        anywhere outside code (a fence, inline code, an indented block)."""
        if self.state == "reasoning":
            return self._ok_at(p)
        snap = self._snap()
        self._track(self.buf[:p])
        ok = not self._in_code()
        self._restore(snap)
        return ok

    def _callable(self, name: str) -> bool:
        """#3075: may a call for `name` be a call?  A tool the request declared (or its Responses spelling); with
        none declared, only where `declared_only` is off."""
        if not self.schemas:
            return not self.declared_only
        return self._declares_tool(name) or self.deferred and bool(visible_name(name).strip())

    def _declares_tool(self, name: str) -> bool:
        """`name` is a tool the request declared, or a spelling of one."""
        return name in self.schemas or name in self.aliases

    def _json_call(self, body: str) -> ToolCall | None:
        """recover: a `{"name": ..., "arguments": ...}` body inside the wrapper -> its call (json_tool_call)."""
        return json_tool_call(body, self.schemas)

    def _loose_open(self, after: str):
        """#3441: `after` (text after a `<tool_call>`, whitespace dropped) opens a call in a drifted form that names a
        declared tool -> (name, length of the opener); "wait" while it may still become one; None otherwise."""
        m = _LOOSE_OPEN.match(after)
        if m:
            name = m.group(1)
            # a bare `<NAME>` may be any tag of prose or markup: only a declared name makes it a call
            spelled = "=" in m.group(0) or ":" in m.group(0)
            return (name, m.end()) if self._declares_tool(name) or spelled and self._callable(name) else None
        if ">" in after or "\n" in after or not after.startswith("<"):
            return None
        if _LOOSE_PART.match(after):
            bare = after[1:].strip().lstrip("=").strip()
            if after[1:].lstrip().startswith(("=", "function")):
                return "wait"
            if any(k.casefold().startswith(bare.casefold()) for k in list(self.schemas) + list(self.aliases) if isinstance(k, str)):
                return "wait"
        return None

    def _follower(self, after: str) -> str:
        """recover: what a `<tool_call>` followed (after whitespace) by `after` opens: "call" (`<function=`), "param"
        (a declared tool's name written as `<parameter=NAME>`), "json" (`{`), "wait" (not decided yet) or "text"."""
        if after.startswith(FUNC_START):
            return "call"
        missing = _MISSING_FUNC_OPEN.match(after)
        if missing:
            return "missing" if self._callable(missing.group(1)) else "text"
        if "\n" not in after:
            partial = after.strip()
            if partial and "function=".startswith(partial):
                return "wait"
            m = re.fullmatch(r"function\s*=\s*([A-Za-z0-9_.\-]*)", partial)
            if m and any(name.startswith(m.group(1)) for name in self.schemas if isinstance(name, str)):
                return "wait"
        if after.startswith(PARAM_START):
            gt = after.find(">")
            if gt < 0:
                return "wait" if "\n" not in after else "text"
            return "param" if after[len(PARAM_START):gt] in self.schemas else "text"
        if after.startswith("{"):
            return "json" if self.schemas else "text"
        if after.startswith("```") or (after and "```".startswith(after)):
            # #2037: the JSON call inside a Markdown fence (```json ... ```) in the explicit wrapper
            m = _JSON_FENCE.match(after)
            if m:
                rest = after[m.end():]
                if rest.startswith("{"):
                    return "json" if self.schemas else "text"
                return "wait" if not rest else "text"
            return "wait" if "\n" not in after else "text"
        if not after or FUNC_START.startswith(after) or PARAM_START.startswith(after):
            return "wait"
        return "text"

    def _bare_opener(self) -> tuple[int, bool]:
        """recover: the first `<function=` in self.buf that opens a call without the wrapper (start of a line, outside
        code, a declared tool) -> (position, decided); (-1, False) for none.  A name still arriving is undecided.
        Right after a line that names the wrapper (`<tool_call>`, `<toolcall>`) it is that example, not a call."""
        p = self.buf.find(FUNC_START)
        while p >= 0:
            if self._ok_at(p):
                start = self.buf.rfind("\n", 0, p) + 1
                if self._quotes_opener(self.buf[:start]):
                    p = self.buf.find(FUNC_START, p + 1)
                    continue
                gt = self.buf.find(">", p)
                raw_name = self.buf[p + len(FUNC_START):gt if gt >= 0 else len(self.buf)]
                name = raw_name.strip()
                name = self.aliases.get(name, name)
                if gt < 0 and re.fullmatch(r"\s*[^<>\s]*\s*", raw_name):
                    return p, False
                if gt >= 0 and name in self.schemas:
                    return p, True
            p = self.buf.find(FUNC_START, p + 1)
        return -1, False

    @staticmethod
    def _quotes_opener(text: str) -> bool:
        """The last line of `text` names a call wrapper: what follows it is the model's example of the format."""
        lines = [ln for ln in text.split("\n") if ln.strip()]
        last = lines[-1] if lines else ""
        return CALL_START in last or "<toolcall>" in last or "<tool-call>" in last

    @property
    def line(self) -> str:
        """Materialize the current line only for a decision, newline, or state snapshot."""
        if self._line_blocks is not None:
            self._line_blocks.extend(self._line_parts)
            self._line_parts = ["".join(self._line_blocks)]
            self._line_blocks = None
        elif len(self._line_parts) > 1:
            self._line_parts = ["".join(self._line_parts)]
        return self._line_parts[0] if self._line_parts else ""

    @line.setter
    def line(self, text: str):
        self._line_parts = [text] if text else []
        self._line_blocks = None

    def _track(self, text: str) -> str:
        """Follow the reasoning text that has gone out: the open code fence, the current line and the inline-code
        parity of the paragraph.  Returns the text."""
        if self.state == "content" and not self._call_text and text:
            seen = self._call_seen[-12:] + text          # (an opener may go out in pieces)
            self._call_seen = seen[-12:]
            if "<" in seen and _CALL_TEXT.search(seen):
                self._call_text = True   # the answer shows a call format as text (any form): closing tags after it are its own
        # Most token fragments stay on the current line. Fence and line
        # bookkeeping happens only when a newline completes that line.
        if "\n" not in text:
            if text:
                self._line_parts.append(text)
                if len(self._line_parts) == 64:
                    # Release small fragment objects in bounded groups. Completed
                    # blocks are never recopied until the full line is requested.
                    if self._line_blocks is None:
                        self._line_blocks = []
                    self._line_blocks.append("".join(self._line_parts))
                    self._line_parts.clear()
            return text
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line = self.line + part if self._line_parts or self._line_blocks else part
                self._line_parts.clear()
                self._line_blocks = None
                s = line.lstrip()
                was_fenced = bool(self.fence)
                if self.fence:
                    # #4702: a fence is closed only by a line of at least as many of the same character as opened it (CommonMark), so a
                    # ``` example inside a ```` file stays inside it
                    run = len(s) - len(s.lstrip(self.fence[0]))
                    if run >= len(self.fence):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0] * (len(s) - len(s.lstrip(s[0])))
                elif not s:
                    self.ticks = 0
                else:
                    # #4923: an unmatched backtick followed by prose on its line ("Let me use `run_commands to
                    # check.") is a stray marker, not the opening of a code span that goes on into the next line
                    # and hides every later call.  A span does go on from a backtick at the end of its line ("Use `"
                    # and the example on the next line) or one immediately followed by a tag ("Use `<tool_call>`"),
                    # the two shapes #804/#1058 keep as text.
                    self.ticks += line.count("`")
                    if self.ticks % 2 == 1:
                        after = line[line.rfind("`") + 1:].strip()
                        if after and not after.startswith("<"):
                            self.ticks -= 1
                # #4703: an indented (4 spaces or a tab) code block starts after a blank line and goes on until a line that is not indented
                if was_fenced or self.fence:
                    self._prev_blank = self._indented = False
                elif not s:
                    self._prev_blank = True
                elif line.startswith(("    ", "\t")):
                    self._indented = self._prev_blank or self._indented
                    self._prev_blank = False
                else:
                    self._prev_blank = self._indented = False
            else:
                if part:
                    self._line_parts.append(part)
        return text

    def _opener_ok(self) -> bool:
        """The reasoning text so far puts a `<tool_call>` at the start of a line, outside a code fence and outside
        inline code (`_in_code`) - or right after an end-of-thinking marker the model wrote as text, or right after
        the closer of a previous call on the same line: Qwen4 writes a call it means to run there."""
        tail = self.line.rstrip()
        return (not self.fence and self.ticks % 2 == 0 and not self._in_indented_block()
                and (not self.line.strip() or tail.endswith(THINK_END) or tail.endswith(CALL_END)))

    def _inline_open(self, p: int):
        """#10174 (recover): the `<tool_call>` at self.buf[p] stands in the middle of a line of the reasoning and may still be the
        model's call: written right behind its prose or a closed tag (`...in the tests:<tool_call>`), or after whitespace that
        follows a sentence's end (`.`, `:`, `!`, `?`).  Outside code, and the call's own `<function=` must follow.  The other
        gates are the call's (declared tool, closing tags, nothing but calls after it, a natural stop).  A call named in a
        sentence (`I could run <tool_call>`: a word, then a space) stays reasoning text.  -> True; False; None while what
        follows the tag has not arrived."""
        snap = self._snap()
        self._track(self.buf[:p])
        line, in_code = self.line, self._in_code()
        self._restore(snap)
        if in_code or not line.strip():
            return False
        if line[-1:].isspace() and line.rstrip()[-1:] not in (".", ":", "!", "?"):
            return False
        kind = self._follower(self.buf[p + len(CALL_START):].lstrip())
        return None if kind == "wait" else kind == "call"

    def _orphan_tail(self, final: bool = False) -> int:
        """Where self.buf (answer text) ends in an orphan tool-call tail: only closing tags (`</parameter>`, `</function>`,
        `</tool_call>`) and whitespace up to the end, with no call open, at the start of a line or glued to the prose before
        it, outside code.  A closer written after a word and a space (`the tag is </tool_call>`) is a mention and stays.
        Until `final` a partial closer at the end counts (held until the next characters show what it is).  -1 for none."""
        buf = self.buf
        if self._call_text:
            return -1
        k = buf.find("</")
        while k >= 0:
            rest, ok = buf[k:], False
            while True:
                rest = rest.lstrip()
                if not rest:
                    ok = True
                    break
                c = next((c for c in _ORPHAN_CLOSERS if rest.startswith(c)), None)
                if c is None:
                    ok = not final and any(c.startswith(rest) for c in _ORPHAN_CLOSERS)
                    break
                rest = rest[len(c):]
            if ok:
                head = (self.line + buf[:k]).rsplit("\n", 1)[-1]
                if head.strip() and head[-1:].isspace():
                    return -1
                snap = self._snap()
                self._track(buf[:k])
                in_code = self._in_code()
                self._restore(snap)
                return -1 if in_code else k
            k = buf.find("</", k + 1)
        return -1

    def _in_indented_block(self) -> bool:
        """#4703: the current line is part of an indented code block: four spaces or a tab, after a blank line or another such line."""
        return (self._prev_blank or self._indented) and self.line.startswith(("    ", "\t"))

    def _snap(self) -> tuple:
        return (self.fence, self.line, self.ticks, self._prev_blank, self._indented, self._call_text, self._call_seen)

    def _restore(self, snap: tuple) -> None:
        self.fence, self.line, self.ticks, self._prev_blank, self._indented, self._call_text, self._call_seen = snap

    def _reset_track(self) -> None:
        self.fence, self.line, self.ticks = "", "", 0
        self._prev_blank = self._indented = False

    def _in_code(self) -> bool:
        """The text so far leaves the next character inside a code fence, inline code or an indented code block."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1 or self._in_indented_block()

    def _quoted_think_end(self, i: int) -> bool | None:
        """#537: the `</think>` at self.buf[i] is the model quoting the tag while it thinks, not the end of the
        thinking: written right after a quote or backtick and followed by anything but a line break, as in `</think>`
        or "</think>...".  The end of the thinking is followed by a line break.  None while the character after the
        tag has not arrived.
        Also quoted: the escaped form, a typed `\\n` right before the tag with a quote or backtick at most four
        characters back, as in `\\n</think>\\n\\n`: the model writes about its own tag there.
        Not quoted: a quote that closes a sentence, `."</think>The answer` (sentence punctuation right before the
        quote), unless a quote or backtick follows the tag as well (a pair around it).  SPEEDY_THINK_CLOSE_QUOTE=0
        turns that exception off."""
        context = self.buf[:i] if i >= 4 else self.line[-4:] + self.buf[:i]
        before = context[-1:]
        head = self.line + self.buf[:i]
        if before == "`" and len(head) - len(head.rstrip("`")) >= 3:
            # Three backticks or more right before the tag close a code fence (a draft block in the thinking, then the tag
            # glued to its fence, then the answer: "```</think>```python ..."), not an inline quote of the tag.  Quoting the
            # tag in inline code is one backtick; the pair rule made the answer reasoning and the reply empty.
            return False
        if before not in ('"', "'", "`") and not (context[-2:] == "\\n" and any(q in context[-4:] for q in "\"'`")):
            return False
        after = self.buf[i + len(THINK_END):]
        if self.schemas and after and before in ('"', "'", "`"):
            # A call glued to the tag (`...code;` + tag + `<tool_call>` + `<function=`) is the real end of the thinking, not
            # a quote of the tag.  A partial opener is held until the next characters show whether it is one.
            if after.startswith(CALL_START):
                kind = self._follower(after[len(CALL_START):].lstrip())
                if kind == "wait":
                    return None
                if kind == "call":
                    return False
            elif CALL_START.startswith(after):
                return None
        if not after:
            return None
        if after[0] in "\r\n":
            return False
        if before == "`" and after[0] == "`" and os.environ.get("SPEEDY_THINK_FENCE", "1") == "1":
            # SPEEDY_THINK_FENCE=1: three or more backticks right behind the tag open the answer's code fence, as in
            # "`cmd`</think>```" (a blank reply before: the answer went out as reasoning).  Fewer than three with
            # nothing else yet: wait for the rest of the run.  One backtick on each side is still a quoted mention.
            run = len(after) - len(after.lstrip("`"))
            if run >= 3:
                return False
            if run == len(after):
                return None
        if (before in _CLOSE_QUOTES and context[-2:-1] in _SENTENCE_END and after[0] not in _CLOSE_QUOTES
                and os.environ.get("SPEEDY_THINK_CLOSE_QUOTE", "1") != "0"):
            return False                     # the quote closes a sentence: the thinking ends here
        return True

    def _stray_think_at(self) -> int:
        """#4077: where self.buf has a `</think>` at the start of a line, in the answer of a turn whose reasoning
        already ended at one; -1 for none.  A fence or backtick is no reason to keep it: the reasoning may have left
        one open, and the answer's own tracking of code is wrong from there on."""
        k = self.buf.find(THINK_END)
        while k >= 0:
            before = self.buf[:k]
            if not (before.rsplit("\n", 1)[1] if "\n" in before else self.line + before).strip():
                return k
            k = self.buf.find(THINK_END, k + 1)
        return -1

    def _release(self, deliver: bool) -> list[Event]:
        """Settle the calls waiting in self.pending: events for real calls, or all of it back as reasoning text."""
        out = []
        for raw, call in self.pending:
            if call is not None and deliver:
                out.append(Event("tool_call", call=call))
                self.rescued += 1
            elif call is None or not deliver:
                if call is not None:
                    self.refused += 1
                if raw:
                    out.append(Event("reasoning", self._track(raw)))
        self.pending = []
        return out

    def _reset_scan(self):
        self._call_end_checked = 0   # closing-tag search progress for the current wrapped call
        self._func_end_seen = (0, "")  # (length of self.buf known to hold no FUNC_END, its first and last characters)
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> function_done -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.sseen: set[str] = set()
        self.spname = None
        self.sraw_pname = ""
        self.svstart = 0
        self.sunwrapped = False      # the parameter being read is the whole argument object
        self.sunvalue = None         # ... and its parsed value, held until the call's </function>
        self.sjson = []              # #6285: the argument JSON of this call so far (sent, then held), in pieces
        self.sjson_len = 0           # ... and its length (joining the pieces on every feed was quadratic)
        self.shold_at = -1           # where in sjson holding began (a repair may change the rest); -1: not holding
        self.sprops = {}

    def _wrapped_call_end(self) -> int:
        # Without a closing tag the structural walk cannot finish. Search only
        # newly appended text plus enough overlap for a tag split across feeds.
        # A literal closing tag inside a value needs structural disambiguation:
        # once any candidate appears, keep the original full walk for this call.
        # Recovery can rewrite the buffer, so it always uses the full walk.
        if not self.recover and self._call_end_checked >= 0:
            start = max(0, self._call_end_checked - len(CALL_END) + 1)
            if self.buf.find(CALL_END, start) < 0:
                self._call_end_checked = len(self.buf)
                return -1
            self._call_end_checked = -1
        return call_end(self.buf, self._final)

    def _function_end(self) -> int:
        """function_end(self.buf), without walking the call again while no FUNC_END has arrived: the walk can only
        answer -1 then, and repeating it on every streamed piece of a long value was quadratic.  Only the text appended
        since the last check is searched (with overlap for a tag split across feeds); a rewritten buffer starts over."""
        n, mark = self._func_end_seen
        buf = self.buf
        if not (n and len(buf) >= n and buf[:32] + buf[max(0, n - 32):n] == mark):
            n = 0
        if buf.find(FUNC_END, max(0, n - len(FUNC_END) + 1)) < 0:
            self._func_end_seen = (len(buf), buf[:32] + buf[-32:])
            return -1
        self._func_end_seen = (0, "")
        return function_end(buf, self._final)

    def _stray_text(self) -> bool:
        """On trial: text stands in the call where only a tag can."""
        if self.trial is None or self.ss not in ("between", "function_done"):
            return False
        rest = self.buf[self.sp:].lstrip()
        return bool(rest) and not any(rest.startswith(t) or t.startswith(rest)
                                      for t in (PARAM_START, FUNC_END, CALL_END, FUNC_START, CALL_START))

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                self.sjson.append(s)
                self.sjson_len += len(s)
                if self.shold_at < 0:
                    out.append(Event("tool_args", s, call=self.scall))

        def hold():                  # #6285: what follows may be repaired (repair_arguments): sent at the close
            if self.shold_at < 0 and self.sprops:
                self.shold_at = self.sjson_len
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                raw_name = rest[a + 10:b]
                name = raw_name.strip()
                name = self.aliases.get(name, name)
                if raw_name != raw_name.strip() and name not in self.schemas:
                    return out
                self.scall = ToolCall(name=name, arguments={})
                self._stamp([Event("tool_start", call=self.scall)])   # its final event copies this id
                props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
                self.sdeclared = {k: _declared_type(v) for k, v in props.items()}
                self.sprops = props
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    first = self.sfirst
                    self.sp += b + 1
                    self.sraw_pname = pname
                    self.spname = pname.strip()
                    if self.spname not in self.sdeclared or self.sunvalue is not None:
                        hold()                       # an undeclared name (a slip repair_arguments may read)
                    if self.sunvalue is not None:    # a second parameter: the member form after all
                        args('"arguments":' + json.dumps(self.sunvalue, ensure_ascii=False))
                        self.sfirst = False
                        self.sseen.add("arguments")
                        self.sunvalue, self.sunwrapped = None, False
                    if first and self.spname == "arguments" and self.spname not in self.sdeclared:
                        self.sunwrapped = True       # the value may be the argument object itself, not a member
                        self.ss = "raw"
                        continue
                    if self.sdeclared.get(pname) == "string":
                        args(("" if self.sfirst else ",") + json.dumps(pname) + ':"')
                        self.sfirst = False
                        self.sseen.add(pname)
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    if self.sunvalue is not None:    # the object's body; its braces came from the call's own
                        args(json.dumps(self.sunvalue, ensure_ascii=False)[1:-1])
                        self.sunvalue, self.sunwrapped = None, False
                        self.sfirst = False
                    self.sp += len("</function>")
                    self.ss = "function_done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                    self.svstart = self.sp
                # the walk starts at the value (a quoted call's opener counts); only a close in the new text can end it
                end = param_end(self.buf[self.svstart:], self._final, name=self.spname, allow_reopen=True) if PARAM_END in rest else -1
                end = end - (self.sp - self.svstart) if end >= 0 else end
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    continue
                # an undecided </parameter> (-2) is held from its start, like a tag still arriving
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if safe > 0 and rest[safe - 1] == "\n":   # may be the trailing newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                end = param_end(rest, self._final, name=self.spname,
                                allow_reopen=(self.sdeclared.get(self.sraw_pname) is None or _declares(self.sdeclared[self.sraw_pname], "string")))
                if end < 0:
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                raw_after = rest[end + len(PARAM_END):]
                dup_later = bool(re.search(rf"<parameter=\s*{re.escape(self.spname)}\s*>", raw_after))
                v = coerce_value(value, self.sdeclared.get(self.sraw_pname))    # the note comes with the final call (parse_tool_call)
                if self.sunwrapped and isinstance(v, dict) and not dup_later:
                    self.sunvalue = v            # the whole argument object: sent at the call's </function>
                elif v is not _SKIP and not dup_later and self.sraw_pname not in self.sseen:
                    if isinstance(v, list) and any(not isinstance(x, str) for x in v) \
                            and is_string_array(self.sprops.get(self.sraw_pname)):
                        hold()                       # objects for a string array: string_items may flatten them
                    args(("" if self.sfirst else ",") + json.dumps(self.sraw_pname) + ":" + json.dumps(v, ensure_ascii=False))
                    self.sfirst = False
                    self.sseen.add(self.sraw_pname)
                if self.sunvalue is None:
                    self.sunwrapped = False      # not an object after all: the member form
                self.sp += end + len(PARAM_END)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """Close streamed JSON only after its call boundary has been confirmed."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            raw = self.buf[self.sp:].strip("\n")
            v = coerce_value(raw, None) if self.sunwrapped else None
            if self.sunwrapped and isinstance(v, dict):
                tail += json.dumps(v, ensure_ascii=False)[1:-1]
            else:
                tail += ("" if self.sfirst else ",") + json.dumps(self.sraw_pname) + ":" + json.dumps(raw)
            self.sunwrapped = False
            self.sfirst = False
        if self.sunvalue is not None:
            tail += json.dumps(self.sunvalue, ensure_ascii=False)[1:-1]
            self.sunvalue = None
        tail += "}"
        if self.shold_at >= 0:      # #6285: the held rest, read as the final call reads it (parse_tool_call)
            tail = self._repaired_tail(tail)
            self.shold_at = -1
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _repaired_tail(self, tail: str) -> str:
        """The held JSON plus `tail`, with the members repair_arguments changes: the keys already sent stay as sent."""
        sjson = "".join(self.sjson)
        sent, rest = sjson[:self.shold_at], sjson[self.shold_at:] + tail
        try:
            whole = json.loads(sent + rest)
            done = json.loads(sent.rstrip().rstrip(",") + "}")
        except ValueError:
            return rest
        if not isinstance(whole, dict) or not isinstance(done, dict):
            return rest
        fixed = repair_arguments(whole, self.schemas.get(self.scall.name))
        if fixed == whole:
            return rest
        first = not done and sent.rstrip().endswith("{")
        out = ""
        for k, v in fixed.items():
            if k in done:
                continue
            out += ("" if first else ",") + json.dumps(k) + ":" + json.dumps(v, ensure_ascii=False)
            first = False
        return out + "}"

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        size = len(text)
        for tag in tags:
            if len(tag) <= 1:
                continue
            # Only a suffix beginning with the tag's first character can match.
            # Ordinary token deltas contain no '<': one C-level search replaces
            # checking every possible prefix. Earliest candidate is the longest.
            start = text.find(tag[0], max(0, size - len(tag) + 1))
            while start >= 0 and size - start > best:
                if tag.startswith(text[start:]):
                    best = size - start
                    break
                start = text.find(tag[0], start + 1)
        return best

    def _prefixed(self, fresh: int) -> str:
        """#5409: a call written `<function=tools NAME>` (a space for the dot of `tools.NAME`) is the call NAME, and one written
        `<function=tools>` (the bare prefix) is the one declared tool that takes the call's parameters.  Rewrites the complete
        ones in self.buf to `<function=NAME>` and returns the tail of a call still arriving, which feed() holds back until the next
        delta.  Only a declared name is ever the result; with none, or with two that fit, the text is left as it was.
        `fresh`: the length of the text just added; only the end of the buffer (that and a little before it) can hold a new match,
        so a long call is not scanned again with every token."""
        held = self._opener(fresh)
        start = max(0, len(self.buf) - fresh - _PREFIX_LOOKBACK)
        buf = self.buf[start:]
        if "<function=" in buf:
            def spaced(m):
                name = m.group(2).strip()
                name = self.aliases.get(name, name)
                return f"<function={name}>" if name in self.schemas else m.group(0)
            buf = _PREFIX_SPACED.sub(spaced, buf)
            m = _PREFIX_PART.search(buf)
            if m and not held:
                held, buf = buf[m.start():], buf[:m.start()]
            if self.recover:
                def bare(m):
                    body = m.group(3)
                    names = re.findall(r"<parameter=\s*([^<>\s]+?)\s*>", body)
                    tool = None if m.group(2) in self.schemas else self._tool_by_params(names)
                    return f"{m.group(1)}<function={tool}>{body}</function>" if tool else m.group(0)
                buf = _PREFIX_BARE.sub(bare, buf)
                m = _PREFIX_BARE_OPEN.search(buf)
                if m and m.group(1) not in self.schemas and not held and len(buf) - m.start() <= RCALL_MAX:
                    held, buf = buf[m.start():], buf[:m.start()]
            if buf != self.buf[start:]:
                self.buf = self.buf[:start] + buf
        return held

    def _opener(self, fresh: int) -> str:
        """#5276: `<toolcall>` / `<tool-call>` (the opener written as text, misspelled) followed by `<function=NAME>` of a declared
        tool is `<tool_call>`, where a `<tool_call>` would open a call (in the reasoning the start of a line, outside code; in the
        answer outside code).  Prose that names the misspelled tag, or any other follower, is left as it was.  Returns the tail of
        an opener still arriving (held back by feed)."""
        start = max(0, len(self.buf) - fresh - _PREFIX_LOOKBACK)
        if "<tool" not in self.buf[start:]:
            return ""
        buf = self.buf
        pos, out = start, []
        for m in _MISSPELT_OPEN.finditer(buf, start):
            name = m.group(2).strip()
            name = self.aliases.get(name, name)
            if name in self.schemas and self._opens_at(m.start()):
                out.append(buf[pos:m.start()] + CALL_START + m.group(1) + FUNC_START + m.group(2) + ">")
                pos = m.end()
        buf = buf[:start] + "".join(out) + buf[pos:] if out else buf
        held = ""
        m = _MISSPELT_PART.search(buf, start)
        tail = buf[m.start():] if m else ""
        if not tail:                                        # the opener itself still arriving: a prefix of `<toolcall>`
            for k in range(min(len(buf), 11), 5, -1):
                if any(w.startswith(buf[-k:]) for w in ("<toolcall>", "<tool-call>")) and buf[-k:] != "<tool_":
                    tail = buf[-k:]
                    break
        if tail:
            held, buf = tail, buf[:len(buf) - len(tail)]
        self.buf = buf
        return held

    def _tool_by_params(self, names: list[str]) -> str | None:
        """The one declared tool whose properties hold every one of `names` and whose required parameters are all in them."""
        found = []
        for tname, schema in self.schemas.items():
            params = (schema or {}).get("parameters") or {}
            props = params.get("properties") or {}
            if names and all(n in props for n in names) and all(r in names for r in params.get("required") or []):
                found.append(tname)
        return found[0] if len(found) == 1 else None

    def new_id(self) -> str:
        """The next tool call id of this response: "call_<response mark>_<n>" (_split_tool_steps reads the mark)."""
        self.ncalls += 1
        return f"call_{self.step}_{self.ncalls - 1}"

    def _stamp(self, events: list[Event]) -> list[Event]:
        """Give each call this response announces or delivers an id of this response; a streamed call's final
        event already carries the id its tool_start was given."""
        for ev in events:
            if ev.kind in ("tool_start", "tool_call") and ev.call is not None and ev.call.id not in self.issued:
                ev.call.id = self.new_id()
                self.issued.add(ev.call.id)
                if ev.call.name not in self.schemas:            # (a declared name goes back exactly as the client wrote it)
                    ev.call.name = visible_name(ev.call.name)
                    self.undeclared.append(ev.call.name[:80])
        return events

    def feed(self, delta: str) -> list[Event]:
        return self._stamp(self._feed_delta(delta))

    def finish(self, reason: str | None = None) -> list[Event]:
        return self._stamp(self._finish(reason))

    def _feed_delta(self, delta: str) -> list[Event]:
        if self.trial is not None and delta:
            self.trial["fed"].append(delta)
        if self._held:
            delta, self._held = self._held + delta, ""
        self.buf += delta
        if self.schemas and delta:
            self._held = self._prefixed(len(delta))
        return self._feed()

    def _try_call(self, out: list, i: int, end: int, name: str) -> bool:
        """self.buf[i:end] opens a call of `name`.  A name the request did not declare may as well be an example in an answer about the
        call format, so the call is read on trial: its events are kept back until only white space or another call has followed it, and
        when anything else does, or it does not read to its end, all of it is the text it is (_no_call)."""
        if self.trial is not None or self._final or not (self.deferred and self.schemas) or self._declares_tool(name):
            return False
        j = i
        while j > 0 and self.buf[j - 1] == "\n":
            j -= 1
        head = self.buf[:j] if self.buf[:j].strip() else ""
        if head:
            out.append(Event("content", self._track(head)))
        self.buf = self.buf[len(head):]
        own = {k: v.copy() if isinstance(v, (list, set, dict)) else v for k, v in ((k, self.__dict__[k]) for k in self._own)}
        self.trial = {"own": own, "opener": end - len(head), "name": name, "fed": [], "events": [], "no": False, "whole": False}
        return True

    def _no_call(self) -> list[Event]:
        """The call on trial is none: back to where it began, its opener is text, and what came after it is read again."""
        trial, self.trial = self.trial, None
        self.__dict__.update(trial["own"])
        self.unread += 1                         # logged by the server: otherwise "the model ignored my tool" is the only clue
        if len(self.unread_names) < 5:
            self.unread_names.append(trial["name"][:80])
        out = [Event("content", self._track(self.buf[:trial["opener"]]))]
        self.buf = self.buf[trial["opener"]:]
        out += self._feed()
        return out + self._feed_delta("".join(trial["fed"])) if trial["fed"] else out

    def _verdict(self, events: list[Event]) -> bool | None:
        """Is the call on trial one, now that `events` came of what followed?  None: not known yet."""
        self.trial["events"] += events
        if self.trial["no"]:
            return False
        for ev in events:
            if ev.kind == "content" and ev.text.strip():
                return False
            if ev.kind in ("tool_start", "tool_call"):
                if self._declares_tool(ev.call.name):
                    return True                  # another call follows, one that needs no trial
                self.trial["whole"] = ev.kind == "tool_call"
        return None

    def _feed(self) -> list[Event]:
        out: list[Event] = []
        while True:
            on_trial = self.trial is not None
            evs = self._read()
            if not on_trial:
                out += evs
                if self.trial is None:
                    return out
            elif self._final:                    # (_finish decides)
                out += evs
                if not evs:
                    return out
            else:
                verdict = self._verdict(evs)
                if verdict:
                    out += self.trial["events"]
                    self.trial = None
                elif verdict is False:
                    return out + self._no_call()
                elif not evs:
                    return out

    def _read(self) -> list[Event]:
        out: list[Event] = []
        while True:
            if self.trial is not None and out:
                return out                      # on trial: one step at a time, each is judged
            if self.swallow and self.state in ("content", "reasoning"):
                # a bare call's optional </tool_call> follows its </function>: drop it, never show it as text
                s = self.buf.lstrip()
                if s.startswith(CALL_END):
                    self.buf = s[len(CALL_END):]
                    self.swallow = False
                elif CALL_END.startswith(s):
                    return out                  # still arriving, or nothing after the call yet
                else:
                    self.swallow = False
            if self.state == "rcall":
                # #804: a `<tool_call>` inside the reasoning, with tools declared.  It is held whole (never streamed
                # as a call) until it ends: a declared name is then a tool call, anything else stays reasoning text.
                body = self.buf[len(CALL_START):]
                drop = 0
                if self.bare:                        # no wrapper: the call ends at its </function>; a
                    end = function_end(body, self._final)         # </tool_call> the model wrote anyway is dropped too
                    think = body.find(THINK_END)
                    if end >= 0:
                        tail = body[end:].lstrip()
                        if tail.startswith(CALL_END):
                            drop = len(body[end:]) - len(tail) + len(CALL_END)
                else:
                    end, think = call_end(body, self._final, hold=False), body.find(THINK_END)
                    drop = len(CALL_END)
                    f = function_end(body, self._final)           # #4427: as in the answer, a following call opener confirms an omitted closer
                    if f >= 0 and (end < 0 or f < end) and re.match(r"<tool_call>\s*<function=\s*[^<>\s]+\s*>", body[f:].lstrip()):
                        end, drop = f, 0
                if end >= 0 and (think < 0 or think >= end):
                    call = None
                    try:
                        name = body[:end].strip()[len("<function="):].split(">", 1)[0].strip()
                        name = self.aliases.get(name, name)
                        if self._callable(name):
                            call = parse_tool_call(body[:end], self.schemas.get(name), self.notes)
                            call.name = name
                    except ValueError:
                        pass
                    raw = body[:end] if self.bare else self.buf[:len(CALL_START) + end + drop]
                    if call is not None or self.pending:
                        self.pending.append([raw, call])    # settled by what follows it (see __init__)
                        self.swallow = self.bare           # the wrapper's closer may still come
                    else:
                        out.append(Event("reasoning", self._track(raw)))
                    self.buf = body[end + drop:]
                    self.state, self.bare = "reasoning", False
                elif think >= 0:                     # the thinking ended inside it: it never was a call
                    out += self._release(False)
                    prefix = self.buf[:len(CALL_START) + think]
                    if self.bare:                    # the opener was added here: keep the model's text as written
                        prefix = prefix[len(CALL_START):]
                    out.append(Event("reasoning", self._track(prefix)))
                    self.buf = body[think:]
                    self.state, self.bare = "reasoning", False
                elif len(body) > RCALL_MAX:          # a tag in the prose that never closes: stop holding the thinking back
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(body if self.bare else self.buf)))
                    self.buf = ""
                    self.state, self.bare = "reasoning", False
                else:
                    return out
            elif self.state == "reasoning":
                if self.pending:
                    # calls wait for what follows: more calls or whitespace keep them, `</think>` makes them acts,
                    # any other text means they were quoted
                    stripped = self.buf.lstrip()
                    if len(stripped) < len(self.buf):
                        self.pending[-1][0] += self.buf[:len(self.buf) - len(stripped)]
                        self.buf = stripped
                    if not self.buf:
                        return out
                    if self.buf.startswith(CALL_END):      # the closer of the call just stored
                        self.buf = self.buf[len(CALL_END):]
                        continue
                    if CALL_END.startswith(self.buf):      # ... or a closer split across feeds: hold it
                        return out
                    if self.buf.startswith(CALL_START):
                        self.state = "rcall"
                    elif self.buf.startswith(THINK_END):
                        out += self._release(True)
                    elif CALL_START.startswith(self.buf) or THINK_END.startswith(self.buf):
                        return out
                    else:
                        out += self._release(False)
                    continue
                i = self.buf.find(THINK_END)
                tool = self.buf.find(CALL_START) if self.schemas else -1
                b, decided = self._bare_opener() if self.recover and self.schemas else (-1, False)
                if b >= 0 and (tool < 0 or b < tool) and (i < 0 or b < i):
                    # recover: <function=NAME> alone at the start of a line - the call without its <tool_call>
                    if b:
                        out.append(Event("reasoning", self._track(self.buf[:b])))
                    self.buf = self.buf[b:]
                    if not decided:                  # the name is still arriving: hold it
                        return out
                    self.buf = CALL_START + self.buf  # read it as the wrapped call it should have been
                    self.state, self.bare = "rcall", True
                    continue
                if tool >= 0 and (i < 0 or tool < i):
                    inline = False
                    if self.recover and not self._ok_at(tool):
                        inline = self._inline_open(tool)      # #10174: a call written right behind prose, on the same line
                        if inline is None:
                            return out                        # held, prose and tag, until its `<function=` has arrived
                    if tool:
                        out.append(Event("reasoning", self._track(self.buf[:tool])))
                    if inline or self._opener_ok():
                        self.buf = self.buf[tool:]
                        self.state = "rcall"
                    else:                            # mid-sentence, in a fence or in inline code: a quote
                        out.append(Event("reasoning", self._track(CALL_START)))
                        self.buf = self.buf[tool + len(CALL_START):]
                    continue
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END, CALL_START, FUNC_START) if self.schemas else (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self._track(self.buf[:len(self.buf) - keep])))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                quoted = False if self._force_think_end else self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(Event("reasoning", self._track(self.buf[:i])))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # #537: a quoted `</think>` is reasoning text
                    out.append(Event("reasoning", self._track(self.buf[:i + len(THINK_END)])))
                    self.buf = self.buf[i + len(THINK_END):]
                    continue
                if i:
                    out.append(Event("reasoning", self._track(self.buf[:i])))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead, self.after_think = "content", True, True
                self._reset_track()                               # the answer's own text starts here
            elif self.state == "content":
                if self.opening:
                    # thinking is off and the prompt already closed the (empty) block; now and then the model closes it once more
                    # as its very first text.  That one tag is no part of the answer; any later one is text like any other.
                    s = self.buf.lstrip()
                    if len(s) < len(THINK_END) and THINK_END.startswith(s):
                        return out                      # nothing but whitespace yet, or the tag is still arriving
                    self.opening = False
                    if s.startswith(THINK_END):
                        self.buf = s[len(THINK_END):]
                        self.lead = True
                        self.opening_close = 1
                        continue
                if self.lead:                                   # newlines right after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(CALL_START)
                stray = self._stray_think_at() if self.after_think else -1
                if stray >= 0 and (i < 0 or stray < i):
                    # #4077: the reasoning ended at a `</think>` the model wrote while thinking (quoting the format on a
                    # line of its own), and this is the one that ends it.  What came between was reasoning, already sent
                    # as the answer; the tag is dropped and the text after it starts over, so a call that follows is
                    # not taken for a quote by the code fence or backtick the reasoning left open.
                    if stray:
                        out.append(Event("content", self._track(self.buf[:stray])))
                    self.buf = self.buf[stray + len(THINK_END):]
                    self._reset_track()
                    self.lead = True
                    self.stray_think += 1
                    continue
                b, decided = self._bare_opener() if self.recover and self.schemas else (-1, False)
                if b >= 0 and (i < 0 or b < i):
                    # recover: <function=NAME> alone at the start of a line - the call without its <tool_call>.
                    # Until the name has arrived it is held.
                    j = b
                    while j > 0 and self.buf[j - 1] in "\n \t":     # the line break and an indent before the opener
                        j -= 1
                    if j > 0 and self.buf[:j].strip():
                        out.append(Event("content", self._track(self.buf[:j])))
                    if not decided:
                        self.buf = self.buf[j:]
                        return out
                    self.buf = self.buf[b:]
                    self.state, self.bare = "call", True
                    continue
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (CALL_START, THINK_END) if self.after_think else (CALL_START,))
                    if self.recover and self.schemas:            # a line that may be becoming a bare <function=
                        k = self.buf.rfind("\n") + 1
                        tail = self.buf[k:]
                        opener = tail.lstrip(" \t")         # indented like _opener_ok allows: whole parsing takes it
                        if tail and FUNC_START.startswith(opener) and self._ok_at(k + len(tail) - len(opener)):
                            j = min(j, k)
                    if self.schemas:                             # an orphan tool-call tail may be arriving: held
                        k = self._orphan_tail()
                        if k >= 0:
                            j = min(j, k)
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # #1058: an opener inside a code fence or inline code is text (a quoted example), never a call.  The
                # text before it decides, so streamed and whole outputs agree.  Mid-sentence openers still count.
                snap = self._snap()
                self._track(self.buf[:i])
                in_code = self._in_code()
                self._restore(snap)
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                # A call is `<tool_call>` and then (after whitespace) `<function=`; the tag with anything else after
                # it is prose that names the format ("I'll use a <tool_call> block") - content, not a malformed call
                # that ends the request.  Until its follower has arrived it is held, like a partial tag.
                after = self.buf[i + len(CALL_START):].lstrip()
                if self.schemas and not after.startswith(FUNC_START):
                    loose = self._loose_open(after)
                    if loose == "wait":                  # may still become one: held like a partial tag
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                    if loose:                            # #3441: `<=NAME>` etc. is `<function=NAME>`
                        at = len(self.buf) - len(after)
                        if self._try_call(out, i, at + loose[1], loose[0]):
                            return out
                        self.buf = self.buf[:at] + FUNC_START + loose[0] + ">" + after[loose[1]:]
                        continue
                kind = self._follower(after) if self.recover else None
                if (after.startswith("<") and kind is None and not FUNC_START.startswith(after)
                        and not after.startswith(FUNC_START)):
                    self.unread += 1
                if kind in ("param", "json", "missing"):
                    named = _MISSING_FUNC_OPEN.match(after) if kind == "missing" else None
                    if named and self._try_call(out, i, len(self.buf) - len(after) + named.end(), named.group(1)):
                        return out
                    if i and self.buf[:i].strip():
                        out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                    rest = self.buf[i + len(CALL_START):]
                    if kind == "param":                  # <parameter=NAME> as the opener: the call's <function=NAME>
                        at = len(rest) - len(after)
                        rest = rest[:at] + FUNC_START + after[len(PARAM_START):]
                    elif kind == "missing":              # `function=NAME>`: the opening angle bracket was dropped
                        match = _MISSING_FUNC_OPEN.match(after)
                        at = len(rest) - len(after)
                        rest = rest[:at] + FUNC_START + match.group(1) + ">" + after[match.end():]
                    self.buf = rest
                    self.state = "json" if kind == "json" else "call"
                    continue
                if kind == "wait":
                    after = ""
                is_call = re.match(r"<function=(\s*[^<>\s]+\s*)>", after)
                if is_call:
                    raw_name = is_call.group(1)
                    name = raw_name.strip()
                    name = self.aliases.get(name, name)
                    if raw_name != raw_name.strip() and name not in self.schemas:
                        is_call = None     # only declared names gain whitespace normalization
                is_partial = FUNC_START.startswith(after) or re.fullmatch(r"<function=\s*[^<>\s]*\s*", after)
                if not is_call and not is_partial:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if not is_call:
                    j = i
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                if self.schemas or self.declared_only:
                    # #3075: a call counts only for a declared tool; the name must be complete to tell
                    gt = after.find(">")
                    nl = after.find("\n")
                    if gt < 0 and nl < 0:
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                    if gt >= 0 and (nl < 0 or gt < nl) and not self._callable(after[len(FUNC_START):gt].strip()):
                        self.unread += 1                 # logged by the server: otherwise "the model ignored my tool" is the only clue
                        if len(self.unread_names) < 5:
                            self.unread_names.append(after[len(FUNC_START):gt].strip()[:80])
                        out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                        self.buf = self.buf[i + len(CALL_START):]
                        continue
                if self._try_call(out, i, len(self.buf) - len(after) + is_call.end(), name):
                    return out
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
            elif self.state == "json":
                # recover: `{"name": ..., "arguments": {...}}` inside the wrapper is the call once its </tool_call> has
                # arrived and it names a declared tool; anything else is the text it is
                i = self.buf.find(CALL_END)
                if i < 0:
                    return out
                call = self._json_call(self.buf[:i].strip())
                if call is None:
                    out.append(Event("content", self._track(CALL_START + self.buf[:i + len(CALL_END)])))
                else:
                    out.append(Event("tool_call", call=call))
                self.buf = self.buf[i + len(CALL_END):]
                self.state, self.lead = "content", call is not None
            else:
                drop = None
                if self.bare:                       # no wrapper: the call ends at its </function>; a stray
                    i = self._function_end()   # </tool_call> after it is the wrapper's closer, dropped
                    if i >= 0:
                        after = self.buf[i:].lstrip()
                        if after.startswith(CALL_END):
                            drop = len(self.buf[i:]) - len(after) + len(CALL_END)
                        elif after and not CALL_END.startswith(after):
                            drop = 0
                else:
                    i = self._wrapped_call_end()
                    if i >= 0:
                        drop = len(CALL_END)
                    # Only a following call opener confirms an omitted wrapper closer.
                    f = self._function_end()
                    nxt = self.buf[f:].lstrip() if f >= 0 else ""
                    if re.match(r"<tool_call>\s*<function=\s*[^<>\s]+\s*>", nxt):
                        i, drop = f, 0
                    if self.recover:                # a batch in one wrapper: the next call follows </function>
                        if nxt.startswith(PARAM_START) and self._follower(nxt) == "param":
                            at = len(self.buf) - len(nxt)
                            self.buf = self.buf[:at] + FUNC_START + nxt[len(PARAM_START):]
                            nxt = self.buf[at:]
                        if nxt.startswith(FUNC_START):
                            i, drop, self.batch = f, 0, True
                if self.stream_tools:
                    if i >= 0:
                        torn = _swallowed_call(self.buf[:i])
                        if torn >= 0:               # a broken end, and the next call read as part of this one's value
                            rest, self.buf = self.buf[torn:], self.buf[:torn]
                            self._scan_name()
                            if self.scall is not None:
                                out += self._lost_call("stop", run=False)
                                self._reset_scan()
                                self.buf, self.state, self.bare, self.lead = rest, "content", False, True
                                continue
                            self.buf += rest
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        final, self._final = self._final, True      # the structural walk confirmed this body's boundary
                        try:
                            out += self._scan()
                            stray = self._stray_text()
                            out += self._close_scan()
                        finally:
                            self.buf, self._final = whole, final
                    else:
                        out += self._scan()
                        stray = self._stray_text()
                    if stray:
                        self.trial["no"] = True
                        return out
                if i < 0 or drop is None:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + drop:]
                batch, self.batch = self.batch, False
                out += self._finish_call(body)
                if batch and out[-1].kind == "tool_call":
                    self.state, self.lead = "call", False

    def _finish(self, reason: str | None = None) -> list[Event]:
        out: list[Event] = []
        while self.trial is not None:
            verdict = self._verdict(self._end(reason))
            if verdict or verdict is None and self.trial["whole"]:
                out += self.trial["events"]
                self.trial = None
                return out
            out += self._no_call()
        return out + self._end(reason)

    def _end(self, reason: str | None = None) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content; one that was
        already announced stays unfinished: its JSON is not closed and no "tool_call" follows it, #211).  `reason` is
        how the turn ended: calls waiting from the reasoning become real calls only on a natural stop (None = stop);
        a turn cut by max tokens (or cancelled, or failed) keeps them as reasoning text (#1058)."""
        out = []
        if self._held:
            self.buf, self._held = self.buf + self._held, ""
        if self.swallow and CALL_END.startswith(self.buf.lstrip()):
            self.buf = ""                       # the turn ended inside the optional </tool_call> of a bare call
        self.swallow = False
        self._final = True                      # Decide boundaries held by #4078 and #4701 at the end of the turn.
        if self.buf and self.state in ("call", "rcall"):
            out += self._feed_delta("")
        if self.state == "rcall" and reason in (None, "stop"):
            # #4427: a call in the reasoning whose `</function>` is the end of the output (the `</tool_call>` left out)
            # is as whole as one in the answer: it waits for the turn's end like the others
            body = self.buf[len(CALL_START):]
            f = function_end(body, True)
            name = body.lstrip()[len(FUNC_START):].split(">", 1)[0].strip() if f >= 0 else ""
            name = self.aliases.get(name, name)
            if f >= 0 and not body[f:].strip() and self._callable(name):
                try:
                    call = parse_tool_call(body[:f], self.schemas.get(name), self.notes)
                    call.name = name
                    self.pending.append([body[:f] if self.bare else self.buf, call])
                    self.swallow = self.bare
                    self.buf, self.state, self.bare = "", "reasoning", False
                except ValueError:
                    pass
        if self.state == "rcall":               # OutputParser.feed: a subclass's feed has had its say before finish
            out += OutputParser.feed(self, "")
        if self.pending:
            out += self._release(reason in (None, "stop") and self.state == "reasoning" and not self.buf)
        if self.state == "call":
            out += OutputParser.feed(self, "")
        if self.state == "call" and self.bare and function_end(self.buf, True) >= 0:
            i = function_end(self.buf, True)    # recover: a bare call is whole at its </function>
            body, rest = self.buf[:i], self.buf[i:].strip()
            self.buf = ""
            out += self._finish_call(body)
            if rest and not CALL_END.startswith(rest):
                out.append(Event("content", self._track(rest)))
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if self.ss == "function_done" and not self.buf[self.sp:].strip() and reason in (None, "stop"):
                # A natural end immediately after </function> retains native streaming recovery.
                out += self._close_scan()
                call = self.scall
                try:            # the final event carries the call's arguments, as the one _finish_call sends does
                    call = parse_tool_call(self.buf, self.schemas.get(call.name), self.notes)
                    call.name, call.id = self.scall.name, self.scall.id
                except ValueError:
                    pass
                out.append(Event("tool_call", call=call))
            elif self.ss == "function_done":
                out.append(Event("content", self._track(CALL_START + self.buf)))
            else:
                out += self._lost_call(reason)
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "reasoning" and self.buf == THINK_END:   # the output ends on a held `</think>`: its end
            self.buf, self.state = "", "content"
        if self.state == "content" and self.schemas and self.buf and reason in (None, "stop"):
            # The answer ends in a lone `<tool_call>` (held: no call followed) or in an orphan tail of closing tags with no
            # call open: leftovers of a call format, never text for the client.
            k = self.buf.find(CALL_START)
            head = (self.line + self.buf[:k]).rsplit("\n", 1)[-1]
            if self.buf.strip() == CALL_START and not self._call_text and not head[-1:].isspace():
                self.buf = ""
            else:
                k = self._orphan_tail(final=True)
                if k >= 0:
                    self.buf = self.buf[:k] if self.buf[:k].strip() else ""
        if self.buf:
            # an unfinished call inside the reasoning (#804) is reasoning text, never a call
            kind = {"reasoning": "reasoning", "rcall": "reasoning", "content": "content"}.get(self.state, "content")
            text = CALL_START + self.buf if self.state in ("call", "json") and not self.bare else self.buf
            if self.state == "rcall" and self.bare:
                text = self.buf[len(CALL_START):]        # the opener was added here, not written by the model
            out.append(Event(kind, text))
            self.buf = ""
        self.bare = False
        return out

    def _scan_name(self) -> None:
        """The call's name, if the output so far arrived at once (nothing scanned yet): no events, it is not announced."""
        if self.scall is None:
            m = re.match(r"\s*<function=\s*([^<>\s]+)\s*>", self.buf)
            if m:
                self.scall = ToolCall(name=self.aliases.get(m.group(1), m.group(1)), arguments={})

    def _deliverable(self, args: dict, need: list, state: str) -> bool:
        """Whether a broken call may go to the client to be refused.  A client that does not check its tools' schemas
        must not run it either: a command or a path with the broken end in it is never sent, and what is missing must
        be a real argument (no default, not a description)."""
        if state != "between" and _RUNS.search(self.spname or ""):
            return False
        for k in need:
            if isinstance(k, str) and k not in args and not _OPTIONAL_TEXT.search(k):
                spec = self.sprops.get(k)
                if isinstance(spec, dict) and "default" not in spec and _declared_type(spec) == "string":
                    return True
        return False

    def _lost_call(self, reason: str | None, run: bool = True) -> list[Event]:
        """The output ended inside an announced call (its arguments cannot be read to their end).  It never vanishes:
        a call the model itself closed, whose arguments lack a required parameter, is delivered as it stands - the
        client refuses it, nothing runs, and the model gets the error and writes it again.  Any other one might run
        with wrong arguments: the answer says it was not run.  A turn that was cut off ("length", a cancel) says so
        by its finish reason; nothing is added to it."""
        call = self.scall
        rest = self.buf[self.sp:].lstrip()
        if self.ss == "between" and self.sfirst and rest and not rest.startswith("<") and reason in (None, "stop"):
            return [Event("content", self._track(CALL_START + self.buf))]   # prose that names the format: the text it is
        entry = {"name": call.name, "outcome": "cut", "raw": CALL_START + self.buf}
        self.lost.append(entry)
        if reason not in (None, "stop"):
            return []
        need = ((self.schemas.get(call.name) or {}).get("parameters") or {}).get("required")
        if run and isinstance(need, list) and self.buf.rstrip().endswith((FUNC_END, CALL_END)):
            sent = "".join(self.sjson)              # what the client has (all of it, or up to what is held)
            sent = sent if self.shold_at < 0 else sent[:self.shold_at]
            state = self.ss                         # _close_scan changes it
            closing = self._close_scan()
            try:
                args = json.loads(sent + "".join(e.text for e in closing))
            except ValueError:
                args = None
            if isinstance(args, dict) and self._deliverable(args, need, state):
                call.arguments = args
                entry["outcome"] = "delivered"
                return closing + [Event("tool_call", call=call)]
        entry["outcome"] = "reported"
        return [Event("content", self._track(f"[The call of the tool \"{call.name}\" was malformed (the model's output "
                                             "ended inside it) and was NOT run. Write the call again.]"))]

    def _finish_call(self, body: str) -> list[Event]:
        """A whole call body in the template's form -> its tool_call event.  With recover, one that still does not
        parse is the text it is instead of an error that ends the request."""
        raw_name = body.strip()[len(FUNC_START):].split(">", 1)[0]
        name = raw_name.strip()
        name = self.aliases.get(name, name)
        bare, self.bare = self.bare, False
        try:
            if raw_name != raw_name.strip() and name not in self.schemas:
                raise ValueError("whitespace tool name is not declared")
            call = parse_tool_call(body, self.schemas.get(name), self.notes)
            call.name = name
        except ValueError:
            if not self.recover:
                raise
            self._reset_scan()
            self.state = "content"
            return [Event("content", self._track(body if bare else CALL_START + body + CALL_END))]
        if self.scall is not None:
            call.id = self.scall.id
        self._reset_scan()
        self.state, self.lead = "content", True
        return [Event("tool_call", call=call)]


class InklingOutputParser(OutputParser):
    """The parser for Inkling 2 Mini (ported from Strata 0.2.23): serve/inkling_dialect.py reads its channel tokens
    (`<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`, ...) and hands the text and the calls
    (as `<tool_call>` JSON, so the call-form recovery is always on) to OutputParser; the thinking goes out as reasoning
    events.  Starts in content mode: the model opens and closes its thinking itself."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred)
        from serve import inkling_dialect
        self._dialect = inkling_dialect.InklingDialect()
        self.wrap_up = inkling_dialect.REASONING_WRAP_UP       # what closes the thinking when its budget is spent
        self.wrap_up_short = inkling_dialect.END_MSG          # ... and when the room left to answer is short
        self.native_rejected: list[dict] = []   # calls refused instead of returned as text (see _native_call)
        self.accepted = 0                       # calls handed to the client
        self.last_accepted = None
        self.visible_text = False               # text the client sees came out
        self._dropped: set[str] = set()         # ids of announced calls that were refused

    @property
    def reasoning_now(self) -> bool:
        """The model is inside a `<|content_thinking|>` block (the base parser's own state stays "content")."""
        return self._dialect.state in ("think", "think_end")

    @property
    def clean(self) -> bool:
        """A clean point to close the thinking at: nothing held here or in the dialect, and no block end waiting to be
        confirmed (`think_end`)."""
        return super().clean and not self._dialect.buf and self._dialect.state != "think_end"

    # A call the model made in its own tool channel (or wrote as a `<tool_call>` block in its text) is never handed back as
    # the internal `<tool_call>` frame: a name the request did not declare, arguments that cannot be read or a call cut
    # off land in `native_rejected` ({"name", "arguments", "raw", "reason", "source"}) and the server decides (the repair
    # retry, then serve/inkling_dialect.rejected_call_text or a call for undeclared_tool_calls "call").  The base
    # parser reads every call whatever its name (_callable); _filter then keeps the declared ones (_declared).

    def _callable(self, name: str) -> bool:
        return True

    def _declared(self, name: str) -> bool:
        return OutputParser._callable(self, name)

    def _resolve(self, name) -> str:
        n = str(name or "").strip()
        return n if n in self.schemas else self.aliases.get(n, n)

    def _json_call(self, body: str) -> ToolCall | None:
        body = body.strip()
        m = _JSON_FENCE.match(body)
        if m:
            body = body[m.end():].rstrip()
            body = body[:-3] if body.endswith("```") else body
        try:
            obj = json.loads(body.replace("<\\/", "</") if "<\\/" in body else body, **FINITE)
        except ValueError:
            return None
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
            return None
        args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args, **FINITE)
            except ValueError:
                return None
        if args is None:
            args = {}
        name = self._resolve(obj["name"])
        if isinstance(args, dict):
            args = _fold_args(args, self.schemas.get(name))
        return ToolCall(name=name, arguments=args) if isinstance(args, dict) else None

    def _reject(self, name, arguments, raw, reason, source) -> None:
        self.native_rejected.append({"name": str(name or "")[:200], "arguments": arguments, "raw": (raw or "")[:2000],
                                     "reason": reason, "source": source})
        self.unread += 1
        if reason == "undeclared" and len(self.unread_names) < 5:
            self.unread_names.append(str(name or "")[:80])

    def _filter(self, evs: list[Event], source: str) -> list[Event]:
        out = []
        for ev in evs:
            if ev.kind in ("tool_start", "tool_args", "tool_call") and ev.call is not None:
                if ev.call.id in self._dropped or not self._declared(ev.call.name):
                    self._dropped.add(ev.call.id)
                    if ev.kind == "tool_call":
                        self._reject(ev.call.name, ev.call.arguments, "", "undeclared", source)
                    continue
                if ev.kind == "tool_call":
                    self.accepted += 1
                    self.last_accepted = ev.call.name
            elif ev.kind == "content" and CALL_START in (ev.text or ""):
                text = ev.text
                at = text.find(CALL_START)
                frame = text[at:]
                if frame.rstrip().endswith(CALL_END):
                    body = frame.strip()[len(CALL_START):-len(CALL_END)].strip()
                    m = re.match(r"<function=\s*([^<>\s]+)", body)
                    name = m.group(1) if m else ""
                    if not m:
                        try:
                            name = str(json.loads(body.replace("<\\/", "</")).get("name") or "")
                        except (ValueError, AttributeError):
                            name = ""
                    self._reject(self._resolve(name), None, body, "malformed", source)
                    if text[:at].strip():
                        out.append(Event("content", text[:at]))
                    continue
            if ev.kind == "content" and (ev.text or "").strip():
                self.visible_text = True
            out.append(ev)
        return out

    def _native_call(self, frame: str) -> list[Event]:
        meta = self._dialect.call_meta.pop(0) if self._dialect.call_meta else {}
        if meta.get("malformed") or (meta.get("truncated") and meta.get("arguments") is None):
            self._reject(self._resolve(meta.get("name")), None, meta.get("raw"),
                         "truncated" if meta.get("truncated") else "malformed", "native")
            return []
        args = meta.get("arguments")
        if args is None:                           # `<function=NAME>` written in the tool channel: the base parser reads it
            before = len(self.native_rejected)
            evs = self._filter(super().feed(frame), "native")
            for r in self.native_rejected[before:]:
                r["source"] = "native"
            return evs
        name = self._resolve(meta.get("name"))
        header = self._resolve(meta.get("header"))
        if header and not self._declares_tool(name) and self._declares_tool(header):
            name = header                          # the JSON "name" drifted, the channel header names a declared tool
        if not self._declared(name):
            self._reject(name, args, meta.get("raw"), "undeclared", "native")
            return []
        from serve import inkling_dialect
        if self.schemas:
            evs = super().feed(inkling_dialect._safe_json_call(name, args))
        else:
            evs = []
        if not any(e.kind == "tool_call" for e in evs):
            # the base parser did not read it (no tools declared and declared_only off, a deferred tool): the call itself
            evs = [e for e in evs if not (e.kind == "content" and CALL_START in (e.text or ""))]
            if self.state == "content" and self.buf and CALL_START not in self.buf:
                evs.append(Event("content", self._track(self.buf)))
                self.buf = ""
            evs = evs + self._stamp([Event("tool_call", call=ToolCall(name=name, arguments=args))])
            self.lead = True
        return self._filter(evs, "native")

    def _dispatch(self, chunks: list[tuple[str, str]]) -> list[Event]:
        out: list[Event] = []
        for kind, chunk in chunks:
            if kind == "reasoning":
                out.append(Event("reasoning", chunk))
            elif kind == "call":
                out.extend(self._native_call(chunk))
            elif chunk:
                out.extend(self._filter(super().feed(chunk), "text"))
        return out

    def feed(self, delta: str) -> list[Event]:
        return self._dispatch(self._dialect.feed_channels(delta))

    def _lost_call(self, reason: str | None, run: bool = True) -> list[Event]:
        if not self._declared(self.scall.name):         # never announced to the client: refused like any undeclared name
            self._reject(self.scall.name, None, self.buf, "undeclared", "text")
            return []
        return super()._lost_call(reason, run)

    def feed_token(self, piece: str, *, is_special: bool) -> list[Event]:
        return self._dispatch(self._dialect.feed_token(piece, is_special=is_special))

    def finish(self, reason: str | None = None) -> list[Event]:
        out = self._dispatch(self._dialect.feed_channels("", final=True, reason=reason))
        return out + self._filter(super().finish(reason), "text")
