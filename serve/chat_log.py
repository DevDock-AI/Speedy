"""Full chat records for drafter tuning (SPEEDY_CHAT_LOG_DIR=<dir>; unset: off).  LOCAL FILES ONLY: they hold the whole
conversation, thinking included.  The directory must be the server user's own, mode 0700; files are 0600.

A record joins its draft stats line by `id`.  Layout: DIR/seg-<time>-<pid>-<n>/chats.jsonl (one line per reply) and
chunks.jsonl ({"h": hash, "d": data}).  A part of a conversation that was stored already (a message, a list of messages,
2048 prompt ids) is stored once per segment and named by its hash.  A segment needs no other segment; `load()` rebuilds it.

Left out: HTTP headers (never seen here), pictures, sound and files (a placeholder with the size), and every reply of a
conversation that calls an image-generation tool.  Known key and token forms are replaced by [REDACTED], BEST EFFORT
ONLY: a secret someone pasted in a form not listed here stays in the log.  Ids whose text holds a listed form are dropped.
Everything here runs on the draft stats writer thread (serve/draft_stats.py), never in a reply's way.
"""
import array
import base64
import hashlib
import itertools
import json
import os
import re
import shutil
import stat
import sys
import time

ENV = "SPEEDY_CHAT_LOG_DIR"
ENV_MAX_GIB = "SPEEDY_CHAT_LOG_MAX_GIB"         # all segments together (default 8): the oldest go first
ENV_FREE_GIB = "SPEEDY_CHAT_LOG_FREE_GIB"       # nothing is written with less disk free than this (default 30)
SEG_BYTES = 256 << 20
GROUP = 32                                      # refs per list chunk
IDS_CHUNK = 2048
IDS_OVERLAP = 64                                # ids decoded around a chunk: a key across its edge is found
PENDING_BYTES = 64 << 20                        # request bodies waiting for the writer
SEG_RE = re.compile(r"seg-\d{8}T\d{6}-\d+-\d+\Z")
RED = "[REDACTED]"
_COUNT = itertools.count(1)

_SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|\b(?:sk|pk|rk)[-_](?:[A-Za-z0-9]+[-_])*[A-Za-z0-9_-]{12,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}|\bglpat-[A-Za-z0-9_-]{16,}"
    r"|\bhf_[A-Za-z0-9]{20,}|\bcf[a-z]{1,3}_[A-Za-z0-9_-]{24,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bAIza[A-Za-z0-9_-]{30,}"
    r"|\bxox[a-z]-[A-Za-z0-9-]{10,}|\bnpm_[A-Za-z0-9]{30,}|\bpypi-[A-Za-z0-9_-]{30,}|\btskey-[A-Za-z0-9-]{12,}"
    r"|\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"|(?i:\b(?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]{16,}"
    r"|(?i:\b[\w-]*(?:api[_-]?key|access[_-]?key|secret|token|passw(?:or)?d)[\w-]*\\?[\"']?\s*[:=]\s*\\?[\"']?)"
    r"(?=[^\s\"'\\]{0,80}[0-9])[^\s\"'\\,;)}\]]{12,}"
    r"|(?i:://[^\s/:@]{1,64}:)[^\s/@]{3,}(?=@)", re.S)
_SECRET_KEY = re.compile(r"(?i)\A(?:authorization(?:_token)?|x-api-key|api[_-]?key|access[_-]?token|auth[_-]?token|"
                         r"password|passwd|secret|client[_-]?secret|cookie)\Z")
_DATA_URL = re.compile(r"data:([\w.+-]+/[\w.+-]+)(?:;[\w=.+-]+)*;base64,[A-Za-z0-9+/=_\s-]*")
_B64 = re.compile(r"[A-Za-z0-9+/_\r\n-]{4000,}={0,2}")
_IMAGE_TOOL = re.compile(r"(?i)(?:generat|creat|edit|draw|render|make)\w*[_\-. ]?images?|images?[_\-. ]?(?:generat|creat|edit|gen\b)"
                         r"|imagegen|txt2img|img2img|text[_-]?to[_-]?image|comfyui|swarmui|stable[_-]?diffusion|dall")
_CALLED = re.compile(r"<function=([^>\n]{1,200})>|<invoke name=\"([^\"\n]{1,200})\"")
_MEDIA = ("image", "image_url", "input_image", "input_audio", "audio", "file", "input_file", "video", "document")


class Redactor:
    def __init__(self, secrets=()):
        self.secrets = sorted({s for s in secrets if isinstance(s, str) and len(s) >= 6}, key=len, reverse=True)
        self.hits = 0

    def text(self, s: str) -> str:
        for k in self.secrets:
            if k in s:
                s = s.replace(k, RED)
                self.hits += 1
        s, n = _SECRET.subn(RED, s)
        self.hits += n
        if len(s) > 64:
            if "base64," in s:
                s = _DATA_URL.sub(lambda m: f"[{m.group(1)} omitted, {len(m.group(0))} chars]", s)
            if len(s) > 4000:
                s = _B64.sub(lambda m: f"[base64 omitted, {len(m.group(0))} chars]", s)
        return s

    def walk(self, x, depth=0):
        if depth > 60:
            return "[too deep]"
        if isinstance(x, str):
            return self.text(x)
        if isinstance(x, list):
            return [self.walk(v, depth + 1) for v in x]
        if isinstance(x, dict):
            kind = x.get("type")
            if isinstance(kind, str) and kind in _MEDIA and not isinstance(x.get("text"), str):
                return {"type": kind, "omitted": True, "chars": len(json.dumps(x, default=str))}
            out = {}
            for k, v in x.items():
                k = str(k)
                if isinstance(v, str) and v and _SECRET_KEY.match(k):
                    out[k] = RED
                    self.hits += 1
                else:
                    out[self.text(k)] = self.walk(v, depth + 1)
            return out
        return x


def image_text(text) -> bool:
    """The text of a tool call, or a tool's name, that belongs to image generation: kept out of every log."""
    return isinstance(text, str) and _IMAGE_TOOL.search(text) is not None


def image_job(req: dict, output: str) -> bool:
    """The conversation calls an image-generation tool (or the request asks for the built-in one): not recorded."""
    for t in req.get("tools") or []:
        if isinstance(t, dict) and str(t.get("type", "")).startswith("image_generation"):
            return True

    def names(x, depth=0):
        if depth > 20:
            return
        if isinstance(x, list):
            for v in x:
                yield from names(v, depth + 1)
        elif isinstance(x, dict):
            if x.get("type") in ("tool_use", "function_call", "custom_tool_call", "mcp_call", "image_generation_call"):
                yield str(x.get("name") or x.get("type"))
            for c in x.get("tool_calls") or []:
                if isinstance(c, dict) and isinstance(c.get("function"), dict):
                    yield str(c["function"].get("name"))
            if x.get("role") == "tool" and x.get("name"):
                yield str(x["name"])
            yield from names(x.get("content"), depth + 1)
    for part in (req.get("messages"), req.get("input")):
        if any(_IMAGE_TOOL.search(n) for n in names(part)):
            return True
    return any(_IMAGE_TOOL.search(a or b) for a, b in _CALLED.findall(output))


def _own_dir(path: str) -> None:
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or (hasattr(os, "geteuid") and (st.st_uid != os.geteuid() or st.st_mode & 0o077)):
        raise OSError("the chat log directory must be a real directory of the server's user with mode 0700")


class ChatLog:
    def __init__(self, path: str, tok, secrets=(), max_bytes: int | None = None, free_bytes: int | None = None,
                 seg_bytes: int = SEG_BYTES):
        self.path, self.tok, self.secrets = os.path.abspath(path), tok, list(secrets)
        self.max_bytes = max_bytes if max_bytes is not None else _gib(ENV_MAX_GIB, 8)
        self.free_bytes = free_bytes if free_bytes is not None else _gib(ENV_FREE_GIB, 30)
        self.seg_bytes = min(seg_bytes, max(1, self.max_bytes // 4))
        os.makedirs(self.path, mode=0o700, exist_ok=True)
        _own_dir(self.path)
        self.seg, self.known, self.bad, self.parts, self.size = None, set(), set(), {}, 0
        self.skipped = 0

    # ---- all below on the writer thread
    def write(self, f: dict) -> int:
        """One reply's record; returns the bytes written (0: skipped)."""
        c = f["chat"]
        if shutil.disk_usage(self.path).free < self.free_bytes:
            raise OSError("chat log: less free disk than the floor; not written")
        req = json.loads(c["body"])
        raw_out = self.tok.decode(c["ids"])
        if not isinstance(req, dict) or image_job(req, raw_out):
            self.skipped += 1
            return 0
        self._segment()
        red = Redactor(self.secrets)
        before = self.size
        lines, seen = [], []
        try:
            request = {}
            for k, v in req.items():
                if isinstance(v, list) and k in ("messages", "input", "tools"):
                    request[k] = {"$list": self._list([self._part(m, red, lines, seen) for m in v], lines, seen)}
                elif isinstance(v, (str, list, dict)) and k in ("system", "instructions"):
                    request[k] = {"$chunk": self._part(v, red, lines, seen)}
                else:
                    request[k] = red.walk({k: v})[k]
            prompt = self._prompt(c["prompt"], lines, seen)
            rout = Redactor(self.secrets)
            output = rout.text(raw_out)
            rec = {"schema": 1, "id": f["id"], "time": round(f["time"], 3), "route": f.get("route"), "finish": f.get("finish"),
                   "request": request, "redactions": red.hits + rout.hits, "prompt_ids": prompt, "output": output,
                   "output_ids": None if rout.hits else list(c["ids"])}
            self._append("chunks.jsonl", "".join(lines))
            self._append("chats.jsonl", json.dumps(rec, ensure_ascii=True) + "\n")
        except BaseException:
            self.known.difference_update(seen)  # not on disk for sure: stored again next time
            raise
        return self.size - before

    def _part(self, data, red, lines, seen) -> str:
        """The chunk of a message, a tool or the system text; one seen before in this segment is not searched again."""
        raw = hashlib.sha256(json.dumps(data, ensure_ascii=True, separators=(",", ":")).encode()).digest()
        ref, hits = self.parts.get(raw, (None, 0))
        if ref not in self.known:
            r = Redactor(self.secrets)
            ref, hits = self._chunk(r.walk(data), lines, seen), r.hits
            self.parts[raw] = (ref, hits)
            time.sleep(0)                       # let the replies' threads run
        red.hits += hits
        return ref

    def _chunk(self, data, lines, seen) -> str:
        d = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
        h = hashlib.sha256(d.encode()).hexdigest()[:32]
        if h not in self.known:
            self.known.add(h)
            seen.append(h)
            lines.append('{"h":"%s","d":%s}\n' % (h, d))
        return h

    def _list(self, refs, lines, seen) -> list:
        return [self._chunk(refs[i:i + GROUP], lines, seen) for i in range(0, len(refs), GROUP)]

    def _prompt(self, ids, lines, seen) -> dict:
        refs, dropped = [], 0
        for i in range(0, len(ids), IDS_CHUNK):
            part = ids[i:i + IDS_CHUNK]
            a = array.array("I", part)
            if sys.byteorder != "little":
                a.byteswap()
            data = {"ids": base64.b64encode(a.tobytes()).decode()}
            h = hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()[:32]
            if h not in self.known and h not in self.bad:
                red = Redactor(self.secrets)
                red.text(self.tok.decode(ids[max(0, i - IDS_OVERLAP):i + IDS_CHUNK + IDS_OVERLAP]))
                if red.hits:
                    self.bad.add(h)
            if h in self.bad:
                refs.append(None)
                dropped += len(part)
            else:
                refs.append(self._chunk(data, lines, seen))
            time.sleep(0)                       # let the replies' threads run between chunks
        return {"n": len(ids), "chunk": IDS_CHUNK, "dropped": dropped, "$list": self._list(refs, lines, seen)}

    def _segment(self) -> None:
        _own_dir(self.path)
        if self.seg is None or self.size >= self.seg_bytes or not os.path.isdir(self.seg):
            self.seg = os.path.join(self.path, f"seg-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}-{next(_COUNT):06d}")
            os.mkdir(self.seg, 0o700)
            self.known, self.bad, self.parts, self.size = set(), set(), {}, 0
            self._trim()

    def _trim(self) -> None:
        segs = sorted(x for x in os.listdir(self.path) if SEG_RE.match(x)
                      and stat.S_ISDIR(os.lstat(os.path.join(self.path, x)).st_mode))
        sizes = {s: sum(e.stat().st_size for e in os.scandir(os.path.join(self.path, s))) for s in segs}
        total = sum(sizes.values()) + self.seg_bytes        # room for the new one
        for s in segs:
            p = os.path.join(self.path, s)
            if total <= self.max_bytes or p == self.seg:
                break
            shutil.rmtree(p)
            total -= sizes[s]

    def _append(self, name: str, text: str) -> None:
        if not text:
            return
        b = text.encode()
        if self.size + len(b) > 2 * self.seg_bytes + (64 << 20):
            raise OSError("chat log: the record does not fit in a segment")
        fd = os.open(os.path.join(self.seg, name), os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0), 0o600)
        try:
            size, left = os.fstat(fd).st_size, memoryview(b)
            try:
                while left:
                    left = left[os.write(fd, left):]
            except OSError:                     # disk full part-way: take the half line back
                os.ftruncate(fd, size)
                raise
        finally:
            os.close(fd)
        self.size += len(b)


def _gib(name: str, default: int) -> int:
    try:
        v = float(os.environ.get(name) or default)
        return int((v if v > 0 else default) * (1 << 30))
    except (ValueError, OverflowError):
        return default << 30


def load(seg: str) -> list[dict]:
    """A segment's records with the request, prompt ids (None where dropped) and output rebuilt."""
    chunks = {}
    with open(os.path.join(seg, "chunks.jsonl"), encoding="utf-8") as f:
        for line in f:
            try:
                c = json.loads(line)
                chunks[c["h"]] = c["d"]
            except ValueError:
                pass                            # a line a crash cut off

    def refs(groups):
        return [r for g in groups for r in chunks[g]]
    out = []
    with open(os.path.join(seg, "chats.jsonl"), encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            for k, v in rec["request"].items():
                if k in ("messages", "input", "tools") and isinstance(v, dict) and "$list" in v:
                    rec["request"][k] = [chunks[r] for r in refs(v["$list"])]
                elif k in ("system", "instructions") and isinstance(v, dict) and "$chunk" in v:
                    rec["request"][k] = chunks[v["$chunk"]]
            p, ids = rec["prompt_ids"], []
            for r in refs(p["$list"]):
                if r is None:
                    ids += [None] * min(p["chunk"], p["n"] - len(ids))
                    continue
                a = array.array("I", base64.b64decode(chunks[r]["ids"]))
                if sys.byteorder != "little":
                    a.byteswap()
                ids += a.tolist()
            rec["prompt_ids"] = ids
            out.append(rec)
    return out
