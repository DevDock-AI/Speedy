"""The engine writes a json_schema / json_object answer under the schema's grammar: its side of the wire.

An engine that reports `grammar=1` masks, from the end of the thinking on, every token that would leave the schema
(src/fastcore/include/speedy/fastcore/grammar_seat.hpp).  It has no tokenizer, so the server hands it the tokens' bytes in a file at its
start (SPEEDY_FC_VOCAB_BYTES; an engine that does not know the variable ignores it).  A request then carries

    grammar=<the JSON schema, base64url>  grammar_think=<id of </think>, when the pass starts inside the thinking>
    grammar_done=<how many tokens at the prompt's end this pass wrote before it changed its slot>

What a grammar cannot hold (uniqueItems, bounds of a "number", a pattern that is not anchored) is still checked by
serve/structured.py after the reply.  Config: "grammar": false turns all of this off.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

ENV = "SPEEDY_FC_VOCAB_BYTES"
MAGIC = b"SVB1"
MAX_SCHEMA = 256 * 1024          # bytes of a schema that is still turned into a grammar


def token_bytes(tok) -> bytes:
    """The file: magic, u32 count, then per token u16 length + bytes.  Control and marker tokens have length 0: they are
    never part of an answer's text."""
    types = getattr(tok, "token_types", None) or []
    out = [MAGIC, struct.pack("<I", len(tok.tokens))]
    for i, text in enumerate(tok.tokens):
        special = text is None or (i < len(types) and types[i] in (3, 4))
        try:
            b = b"" if special else tok.token_bytes(i)
        except KeyError:                     # not text in the byte alphabet
            b = b""
        out.append(struct.pack("<H", len(b)) + b if len(b) < 65536 else b"\0\0")
    return b"".join(out)


def write_token_file(tok, folder=None):
    """The token file's path (written once per tokenizer), or None when it cannot be made: then there are no grammars."""
    if not getattr(tok, "tokens", None) or not hasattr(tok, "token_bytes"):
        return None
    try:
        data = token_bytes(tok)
        if folder is None:
            from speedy_control.paths import state_base
            folder = state_base() / "tokens"
        path = Path(folder) / (hashlib.sha256(data).hexdigest()[:16] + ".bin")
        if not (path.is_file() and path.read_bytes() == data):
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        return str(path)
    except (OSError, IndexError) as e:
        print(f"[speedy] JSON answers are not written under a grammar: the token file could not be made ({e})", flush=True)
        return None


def prepare_start(cfg: dict, tok) -> None:
    """Before the engine starts: the token file in this process's environment, which every engine inherits, unless the
    config says "grammar": false."""
    on = cfg.get("grammar", True)
    if not isinstance(on, bool):
        raise SystemExit(f"[speedy] config \"grammar\" must be true or false, not {on!r}")
    os.environ.pop(ENV, None)
    path = write_token_file(tok) if on else None
    if path:
        os.environ[ENV] = path


class Record(str):
    """Text this module made for the request line.  A type of its own, so a field of a client's JSON is never taken for it."""


def engine_supports(engine) -> bool:
    return (getattr(engine, "info", None) or {}).get("grammar") == 1


def record(schema: dict) -> Record | None:
    """The request's schema for the engine, or None when it is too long for that."""
    text = json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "surrogatepass")
    return Record(base64.urlsafe_b64encode(text).decode().rstrip("=")) if len(text) <= MAX_SCHEMA else None


def asked(sampling) -> bool:
    return isinstance((sampling or {}).get("_grammar"), Record)


def for_pass(sampling: dict, think_close) -> dict:
    """The sampling of one engine pass.  think_close: the id of </think> when the pass starts inside the thinking."""
    think = f" grammar_think={think_close}" if think_close is not None else ""
    return {**sampling, "_grammar_now": Record(f" grammar={sampling['_grammar']}{think}")}


def continued(keys: str, done: int) -> str:
    """The keys of a pass that goes on in another slot: the last `done` tokens of its prompt are its own, so the grammar goes on behind them."""
    return f"{keys.split(' grammar_done=')[0]} grammar_done={done}" if " grammar=" in keys else keys


def goes_on(sampling, done: int):
    """The same for a pass whose keys are not made yet."""
    keys = (sampling or {}).get("_grammar_now")
    return {**sampling, "_grammar_now": Record(continued(keys, done))} if isinstance(keys, Record) else sampling


def engine_key(sampling: dict) -> str:
    keys = sampling.get("_grammar_now")
    return keys if isinstance(keys, Record) else ""
