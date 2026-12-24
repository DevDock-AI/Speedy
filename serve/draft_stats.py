"""One JSON line per finished or cancelled reply with the drafter's numbers (SPEEDY_DRAFT_STATS_LOG=<file>; unset: off).

Numbers and ids only: never prompt text, output text, token ids or keys.  The reply only puts its record on a bounded
queue (a full queue drops it and counts the drop); a daemon thread builds the line and writes it.  A file that cannot be
written (disk full, no permission, not a regular file) never reaches the reply.
"""
import atexit
import hashlib
import json
import math
import os
import queue
import stat
import threading
import time
from pathlib import Path

from serve import chat_log
from serve.version import SPEEDY_VERSION

try:
    import fcntl
except ImportError:                             # Windows: one server per file there
    fcntl = None

ENV = "SPEEDY_DRAFT_STATS_LOG"                  # the file
ENV_MAX_MIB = "SPEEDY_DRAFT_STATS_MAX_MIB"      # rotate at this size (default 64)
ENV_KEEP = "SPEEDY_DRAFT_STATS_KEEP"            # rotated files kept: FILE.1 (newest) .. FILE.<keep> (default 8)
SCHEMA = 2                                      # 2: first token, seats, tool calls, steps, positions, expert lookups
QUEUE_MAX = 256
WARN_EVERY_S = 300.0
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
                 "penalty_last_n", "seed", "reasoning_budget_tokens", "thinking_budget_tokens")
ENGINE_KEYS = ("generated", "finish", "prompt_read", "drafts_offered", "drafts_accepted", "lookup_accepted", "lookup_offered",
               "suffix_accepted", "suffix_offered", "windows", "steps", "rows", "tree_steps", "hits", "lookups", "offloaded",
               "ram_blobs", "file_blobs", "file_mb", "experts_streamed", "chunk", "offered_at", "taken_at")
# the counts an engine may name behind the fixed fields of its DONE and BDONE lines: key=N, key=OFFERED:TAKEN, key=N,N,...
COUNTS = ("chunk", "experts_streamed", "steps", "rows", "tree_steps", "hits", "lookups")
PAIRS = {"drafts": ("drafts_offered", "drafts_accepted"), "lookup": ("lookup_offered", "lookup_accepted"),
         "suffix": ("suffix_offered", "suffix_accepted")}
LISTS = ("offered_at", "taken_at")              # drafts by their place in the step (first = the token right behind the last)
SUMMED = ("steps", "rows", "tree_steps")
POSITIONS_MAX = 64
TIMING_KEYS = ("cache_n", "prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms",
               "predicted_per_second", "draft_n", "draft_n_accepted")
DRAFT_FLAGS = ("--spec", "--spec-min-p", "--suffix-draft", "--lookup-chain", "--pipeline-windows", "--batch", "--batch-mtp",
               "--draft", "--drafting")
DRAFT_ENV = ("SPEEDY_SPEC_PROB", "SPEEDY_SPEC_DEPTH", "SPEEDY_PIPELINE_PENALTIES", "SPEEDY_PIPED_MTP", "SPEEDY_MTP_TOP2",
             "SPEEDY_SERVE_STOP_BOUND", "SPEEDY_BATCH_MTP", "SPEEDY_PIPELINE_LOOKUP_PON")


def named_counts(fields) -> dict:
    """The named counts of an engine line; unknown names and damaged values are left out.  Drafts named on a
    line are the whole reply's (`drafts_whole`): the line that only ends an admission names none."""
    out = {}
    for tok in fields:
        key, eq, value = tok.partition("=")
        if not eq:
            continue
        try:
            if key in COUNTS:
                out[key] = int(value)
            elif key in PAIRS:
                offered, _, taken = value.partition(":")
                out.update(zip(PAIRS[key], (int(offered), int(taken))))
                if key == "drafts":
                    out["drafts_whole"] = True
            elif key in LISTS:
                out[key] = [int(x) for x in value.split(",")[:POSITIONS_MAX]]
        except ValueError:
            pass
    return out


def add_passes(result: dict, passes: list[dict]) -> dict:
    """The named counts of a reply made of several engine passes, added up (server.request_stats adds the others)."""
    for k in SUMMED:
        if any(p.get(k) is not None for p in passes):
            result[k] = sum(p.get(k) or 0 for p in passes)
    for k in LISTS:
        rows = [p[k] for p in passes if p.get(k)]
        if rows:
            result[k] = [sum(r[i] for r in rows if i < len(r)) for i in range(max(map(len, rows)))]
    return result


def ids_sha256(ids) -> str | None:
    """sha256 of exactly the text after "raw ids: " in the serve log (SPEEDY_DEBUG): str(list), as "[1, 2, 3]"."""
    ids = list(ids)
    return hashlib.sha256(str(ids).encode()).hexdigest() if ids else None


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name) or default))
    except ValueError:
        return default


def _numbers(d, keys) -> dict:
    """The keys whose values are finite numbers (a client's own text in a sampling field is never logged)."""
    out = {}
    for k in keys:
        v = d.get(k) if isinstance(d, dict) else None
        if (isinstance(v, int) and abs(v) < 1 << 63) or (isinstance(v, float) and math.isfinite(v)):
            out[k] = v
    return out


def describe(cfg: dict | None, engine_args=None) -> dict:
    """What stays the same for this server: the engine and serve ids and the drafter settings."""
    cfg = cfg or {}
    args = [str(a) for a in (engine_args if engine_args is not None else cfg.get("args") or [])]
    env = {k: str(v) for k, v in (cfg.get("env") or {}).items()}
    drafter = {}
    for i, a in enumerate(args):
        if a in DRAFT_FLAGS:
            v = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else "1"
            drafter[a[2:].replace("-", "_")] = v[:64]
        elif a == "--mtp" and i + 1 < len(args):
            drafter["mtp"] = os.path.basename(args[i + 1].rstrip("/\\"))
    if isinstance(cfg.get("drafting"), str):
        drafter["drafting"] = cfg["drafting"][:64]
    if isinstance(cfg.get("draft_vocab"), (str, int)):
        drafter["draft_vocab"] = cfg["draft_vocab"]
    for k in DRAFT_ENV:
        if env.get(k) is not None:
            drafter[k] = env[k][:32]
    commit = None
    try:
        commit = (Path(__file__).resolve().parent.parent / ".commit").read_text()[:80].strip() or None
    except OSError:
        pass
    exe = str(cfg.get("exe") or "")
    return {"serve": {"version": SPEEDY_VERSION, "commit": commit},
            "engine": {"name": "/".join(Path(exe).parts[-2:]) if exe else None, "sha256": None},
            "drafter": drafter, "_exe": exe}


class DraftStatsLog:
    """The writer.  `path` None: no stats file (only `chat`, a chat_log.ChatLog, is written)."""

    def __init__(self, path: str | None, static: dict | None = None, max_bytes: int | None = None, keep: int | None = None,
                 chat=None):
        self.path = os.path.abspath(path) if path else None
        self.chat = chat
        self.pending = 0                        # bytes of request bodies on the queue
        self.chat_dropped = 0
        self.static = dict(static or describe(None))
        self.exe = self.static.pop("_exe", "")
        self.max_bytes = max_bytes or _int_env(ENV_MAX_MIB, 64) << 20
        self.keep = keep or _int_env(ENV_KEEP, 8)
        self.q: queue.Queue = queue.Queue(QUEUE_MAX)
        self.lock = threading.Lock()            # the drop counter and the thread's start
        self.dropped = 0
        self._warned = -WARN_EVERY_S
        self._thread = None

    # ---- the reply's side: no file work, never waits for the disk
    def put(self, fields: dict) -> None:
        size = 0
        try:
            if fields.get("chat") is not None:
                # what the queued record keeps alive: the body, and the id lists (8 bytes an entry)
                size = len(fields["chat"]["body"]) + 8 * (len(fields["chat"]["prompt"]) + len(fields["chat"]["ids"]))
                with self.lock:
                    full = self.pending + size > chat_log.PENDING_BYTES
                    self.pending += 0 if full else size
                    self.chat_dropped += full
                if full:                        # the stats line still goes out
                    fields, size = {**fields, "chat": None}, 0
            fields["_size"] = size
            with self.lock:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._loop, daemon=True, name="speedy-draft-stats")
                    self._thread.start()
                    atexit.register(self.flush, 2.0)
            self.q.put_nowait(fields)
        except Exception:                       # noqa: BLE001 - a full queue, or no thread: logging only
            self._drop()
            with self.lock:
                self.pending -= size

    def _drop(self) -> None:
        with self.lock:
            self.dropped += 1

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait (at most `timeout`) until every record put so far is written or dropped."""
        end = time.monotonic() + timeout
        while self.q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.01)
        return not self.q.unfinished_tasks

    # ---- the writer thread
    def _loop(self) -> None:
        while True:
            fields = self.q.get()
            try:
                if self.path:
                    self._write(self._line(fields))
            except Exception as e:              # noqa: BLE001 - logging only
                self._drop()
                self._warn(e)
            try:
                if self.chat is not None and fields.get("chat") is not None:
                    self.chat.write(fields)
            except Exception as e:              # noqa: BLE001 - logging only; never the message's own text
                with self.lock:
                    self.chat_dropped += 1
                self._warn(OSError(e.strerror or str(e)) if isinstance(e, OSError) else RuntimeError(type(e).__name__))
            finally:
                with self.lock:
                    self.pending -= fields.get("_size") or 0
                fields = None                   # no reference to a chat while waiting
                self.q.task_done()

    def _warn(self, e) -> None:
        now = time.monotonic()
        if now - self._warned >= WARN_EVERY_S:
            self._warned = now
            try:
                print(f"[speedy] draft stats log not written: {type(e).__name__}: {e}", flush=True)
            except Exception:                   # noqa: BLE001
                pass

    def _line(self, f: dict) -> bytes:
        eng = self.static.get("engine") or {}
        if self.exe:
            exe, self.exe = self.exe, ""        # once
            try:
                h = hashlib.sha256()
                with open(exe, "rb") as fh:
                    while chunk := fh.read(1 << 20):
                        h.update(chunk)
                eng["sha256"] = h.hexdigest()
            except OSError:
                pass
        ids, stats, timings = f.get("ids") or [], f.get("stats") or {}, f.get("timings") or {}
        t = timings
        with self.lock:
            dropped = self.dropped
        rec = {"schema": SCHEMA, "id": f.get("id"), "time": round(float(f.get("time") or time.time()), 3),
               "started": round(float(f.get("started") or 0), 3), "route": f.get("route"), "model": f.get("model"),
               **self.static, "finish": f.get("finish"), "thinking": bool(f.get("thinking")), "max_new": f.get("max_new"),
               "image": bool(f.get("image")),
               "sampling": _numbers(f.get("sampling"), SAMPLING_KEYS),
               "prompt_tokens": f.get("prompt_tokens"), "cached_tokens": t.get("cache_n"),
               "output_tokens": f.get("output_tokens"), "reasoning_tokens": f.get("reasoning_tokens"),
               "first_token_s": f.get("first_token_s"), "seats": f.get("seats"), "seats_max": f.get("seats_max"),
               "tool_calls": f.get("tool_calls"), "tool_calls_bad": f.get("tool_calls_bad"), "error": f.get("error"),
               "passes": f.get("passes"), "timings": {k: t[k] for k in TIMING_KEYS if k in t} or None,
               "engine_done": {k: stats[k] for k in ENGINE_KEYS if k in stats} or None,
               "draft_n": stats.get("drafts_offered"), "draft_n_accepted": stats.get("drafts_accepted"),
               # a BDONE line without draft counts (an engine that does not name them): only the admission's window is in them
               "draft_scope": None if stats.get("drafts_offered") is None else
               "admission_only" if f.get("batch") and not stats.get("drafts_whole") else "reply",
               "ids_n": len(ids), "ids_sha256": ids_sha256(ids), "dropped_before": dropped}
        return (json.dumps(rec, ensure_ascii=True, allow_nan=False) + "\n").encode()

    def _open(self) -> int:
        fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NONBLOCK", 0)
                     | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0), 0o600)
        if not stat.S_ISREG(os.fstat(fd).st_mode):      # a FIFO or a device: not ours to write
            os.close(fd)
            raise OSError("not a regular file")
        return fd

    def _lock_file(self):
        """Two servers on one file (one is being replaced by the other): appends and rotation one at a time, 1 s at most."""
        if fcntl is None:
            return None
        fd = os.open(self.path + ".lock", os.O_RDWR | os.O_CREAT | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
        end = time.monotonic() + 1.0
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except OSError:
                if time.monotonic() >= end:
                    os.close(fd)
                    raise
                time.sleep(0.02)

    def _rotate(self) -> None:
        for i in range(self.keep - 1, 0, -1):
            if os.path.exists(f"{self.path}.{i}"):
                os.replace(f"{self.path}.{i}", f"{self.path}.{i + 1}")
        os.replace(self.path, self.path + ".1")

    def _write(self, line: bytes) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        lk = self._lock_file()
        try:
            fd = self._open()
            try:
                size = os.fstat(fd).st_size
                if size and size + len(line) > self.max_bytes:
                    os.close(fd)
                    fd = -1
                    self._rotate()
                    fd = self._open()
                    size = os.fstat(fd).st_size
                if size:                        # a line cut off by a crash or a full disk: start a new one
                    os.lseek(fd, size - 1, os.SEEK_SET)
                    if os.read(fd, 1) != b"\n":
                        line = b"\n" + line
                if os.write(fd, line) != len(line):     # disk full part-way: take the half line back
                    os.ftruncate(fd, size)
                    raise OSError("short write (disk full?)")
            finally:
                if fd >= 0:
                    os.close(fd)
        finally:
            if lk is not None:
                os.close(lk)


def from_env(cfg: dict | None = None, engine_args=None, tok=None, secrets=()) -> DraftStatsLog | None:
    """The logs SPEEDY_DRAFT_STATS_LOG and SPEEDY_CHAT_LOG_DIR name (the process environment, else the config's `env`):
    one writer for both, None when neither is set."""
    env = (cfg or {}).get("env") or {}
    path = str(os.environ.get(ENV) or env.get(ENV) or "").strip()
    chat_dir = str(os.environ.get(chat_log.ENV) or env.get(chat_log.ENV) or "").strip()
    if not path and not chat_dir:
        return None
    for k in (ENV_MAX_MIB, ENV_KEEP, chat_log.ENV_MAX_GIB, chat_log.ENV_FREE_GIB):
        if env.get(k) is not None and not os.environ.get(k):
            os.environ[k] = str(env[k])
    chat = None
    if chat_dir and tok is not None:
        try:
            chat = chat_log.ChatLog(chat_dir, tok, secrets)
            print(f"[speedy] chat log: FULL CHATS are kept in {chat.path} ({chat_log.ENV}; unset it to turn this off)", flush=True)
        except Exception as e:                  # noqa: BLE001
            print(f"[speedy] chat log off: {type(e).__name__}: {e}", flush=True)
    if not path and chat is None:
        return None
    try:
        log = DraftStatsLog(path or None, describe(cfg, engine_args), chat=chat)
    except Exception as e:                      # noqa: BLE001 - a bad setting never stops the server
        print(f"[speedy] draft stats log off: {type(e).__name__}: {e}", flush=True)
        return None
    if path:
        print(f"[speedy] draft stats: one line per reply to {log.path} ({ENV}; unset it to turn this off)", flush=True)
    return log
