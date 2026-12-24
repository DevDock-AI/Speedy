"""speedy_control/oldnames.py - what people set up under the earlier name keeps working, with nothing to change by hand.

Speedy's programs, settings and folders carried the name of the project it grew from until 0.8.  Since then everything
reads the SPEEDY names; this file is the one Python place that takes over what an existing install still has:

  adopt_env()      every old-prefix environment variable is read as SPEEDY_<same rest>; if both are set, SPEEDY_ wins.
                   Runs when this module is imported (the entry scripts import it first).
  env_keys(d)      the same for the "env" table of a run config or preset written by an earlier version.
  argv(args)       "--engine <old name>" of a start command someone wrote (llama-swap, systemd) means the engine.
  exe(path)        a config that names the engine program by its old file name gets the new program beside it when
                   there is one (so an update never keeps running a left-over old binary), else the file as named.
  config_names()   the two prefixes a run config file may have (<new>-<model>.json, <old>-<model>.json).
  adopt_folders()  the per-user folders (~/.config, ~/.local/share, ~/.local/state, ~/.cache; %APPDATA%, %LOCALAPPDATA%):
                   the old folder is moved to the new name once and a link under the old name points at it, so both
                   names are one folder.  Small settings files are copied to <folder>/.before-rename first.  If a step
                   fails, the move is undone; if the old folder cannot be moved (in use), the new name links to it.

The old name is never spelled in one piece here: tools/dev/rename.py leaves this file alone that way.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

OLD = "str" + "ata"
NEW = "speedy"
_OLD_ENV = OLD.upper() + "_"
_NEW_ENV = NEW.upper() + "_"


def adopt_env(environ=None) -> list:
    """Old-prefix variables become SPEEDY_ ones (a set SPEEDY_ name wins).  Returns the names taken over."""
    environ = os.environ if environ is None else environ
    took = []
    for k in [k for k in list(environ) if k.upper().startswith(_OLD_ENV)]:
        new = _NEW_ENV + k[len(_OLD_ENV):]
        if new not in environ:
            environ[new] = environ[k]
            took.append(k)
    return took


def env_keys(table):
    """A config's "env" table with old-prefix keys renamed (a SPEEDY_ key in the same table wins)."""
    if not isinstance(table, dict) or not any(isinstance(k, str) and k.startswith(_OLD_ENV) for k in table):
        return table
    out = {k: v for k, v in table.items() if not (isinstance(k, str) and k.startswith(_OLD_ENV))}
    for k, v in table.items():
        if isinstance(k, str) and k.startswith(_OLD_ENV):
            out.setdefault(_NEW_ENV + k[len(_OLD_ENV):], v)
    return out


def config(cfg):
    """A run config as an earlier version wrote it: "env" keys (also inside "vision"), read with the new names."""
    if isinstance(cfg, dict):
        for holder in (cfg, cfg.get("vision") if isinstance(cfg.get("vision"), dict) else None):
            if holder and isinstance(holder.get("env"), dict):
                holder["env"] = env_keys(holder["env"])
    return cfg


def argv(args: list) -> list:
    """--engine <old name> / --engine=<old name> in a start command written for an earlier version."""
    out = list(args)
    for i, a in enumerate(out):
        if a == "--engine" and i + 1 < len(out) and out[i + 1] == OLD:
            out[i + 1] = NEW
        elif a == "--engine=" + OLD:
            out[i] = "--engine=" + NEW
    return out


def new_name(name: str) -> str:
    """The file or program name with the old word at its start replaced (same case style)."""
    for a, b in ((OLD, NEW), (OLD.capitalize(), NEW.capitalize()), (OLD.upper(), NEW.upper())):
        if name.startswith(a):
            return b + name[len(a):]
    return name


def old_name(name: str) -> str:
    for a, b in ((OLD, NEW), (OLD.capitalize(), NEW.capitalize()), (OLD.upper(), NEW.upper())):
        if name.startswith(b):
            return a + name[len(b):]
    return name


def exe(path):
    """The program a config means: the new-name file beside an old-name one when it exists, and the other way round
    for a new name whose file is only there under the old one.  Anything else (None, "component:...") as given."""
    if not path or not isinstance(path, (str, os.PathLike)):
        return path
    text = os.fspath(path)
    head, name = os.path.split(text)
    if ":" in name and not head:                       # "component:<package>": not a file name
        return path
    for other in (new_name(name), old_name(name)):
        if other != name:
            cand = os.path.join(head, other)
            newer = other == new_name(name)
            if os.path.isfile(cand) and (newer or not os.path.isfile(text)):
                return type(path)(cand) if not isinstance(path, str) else cand
    return path


def config_names() -> tuple:
    return (NEW, OLD)


def is_config_name(name: str) -> bool:
    low = name.lower()
    return low.endswith(".json") and low.startswith((NEW + "-", OLD + "-"))


def config_files(folder) -> list:
    """The run configs in a folder, under the new or the old prefix."""
    folder = Path(folder)
    return sorted(p for pre in config_names() for p in folder.glob(pre + "-*.json"))


# -- per-user folders ---------------------------------------------------------------------------------------------------
def user_folders(environ=None, *, windows=None, home=None) -> list:
    """(old folder, new folder) for every per-user place an earlier version may have made."""
    environ = os.environ if environ is None else environ
    windows = os.name == "nt" if windows is None else windows
    home = Path.home() if home is None else Path(home)
    if windows:
        bases = [environ.get("APPDATA") or str(home / "AppData" / "Roaming"),
                 environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")]
        return [(Path(b) / OLD.capitalize(), Path(b) / NEW.capitalize()) for b in dict.fromkeys(bases)]
    bases = [environ.get("XDG_CONFIG_HOME") or str(home / ".config"),
             environ.get("XDG_DATA_HOME") or str(home / ".local" / "share"),
             environ.get("XDG_STATE_HOME") or str(home / ".local" / "state"),
             environ.get("XDG_CACHE_HOME") or str(home / ".cache")]
    pairs = [(Path(b) / OLD, Path(b) / NEW) for b in dict.fromkeys(bases)]
    if sys.platform == "darwin":
        sup = home / "Library" / "Application Support"
        pairs.append((sup / OLD.capitalize(), sup / NEW.capitalize()))
    return pairs


def _link(link: Path, target: Path) -> None:
    """`link` becomes another name of the folder `target` (a symlink; on Windows a junction, which needs no rights)."""
    if os.name == "nt":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        if r.returncode != 0 or not link.exists():
            raise OSError(f"mklink /J {link} failed")
    else:
        os.symlink(str(target), str(link), target_is_directory=True)


def _is_link(p: Path) -> bool:
    if p.is_symlink():
        return True
    try:                                               # a Windows junction
        return bool(getattr(p, "is_junction", lambda: False)())
    except OSError:
        return False


def _keep_small_files(old: Path) -> None:
    keep = old / ".before-rename"
    if keep.exists():
        return
    small = [f for f in old.iterdir() if f.is_file() and not f.is_symlink() and f.stat().st_size <= 1 << 20]
    if small:
        keep.mkdir()
        for f in small:
            shutil.copy2(f, keep / f.name)


def _note(folder: Path, old: Path) -> None:
    (folder / ".renamed-from.json").write_text(json.dumps({"from": str(old), "at": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")


LOCK_OLD_S, LOCK_WAIT_S = 60.0, 30.0


@contextmanager
def _alone(new: Path):
    """One program at a time takes over a folder: a lock file beside it. True: it is ours. A lock older than a minute was left by a
    program that died; after half a minute of waiting False (the caller leaves the folders alone)."""
    lock, me = new.with_name("." + new.name + ".take-over.lock"), f"{os.getpid()} {time.time_ns()}"
    end = time.monotonic() + LOCK_WAIT_S
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_OLD_S:
                    aside = lock.with_name(f"{lock.name}.{os.getpid()}.{time.time_ns()}")
                    os.rename(lock, aside)             # only one of the waiting programs gets it
                    if time.time() - aside.stat().st_mtime > LOCK_OLD_S:
                        aside.unlink()
                    else:                              # a fresh one, made in between: put it back
                        try:
                            os.link(aside, lock)
                        except OSError:
                            pass
                        aside.unlink()
                    continue
            except OSError:
                pass                                   # gone by now, or not ours: try again
            if time.monotonic() > end:
                yield False
                return
            time.sleep(0.05)
    with os.fdopen(fd, "w") as f:
        f.write(me)
    try:
        yield True
    finally:
        try:
            if lock.read_text() == me:
                lock.unlink()
        except OSError:
            pass


def adopt_folder(old: Path, new: Path, say=None) -> str:
    """One folder, by one program at a time (see _adopt)."""
    old, new = Path(old), Path(new)
    try:
        if not old.exists() and not _is_link(old):
            return "none"
        if _is_link(old) or _is_link(new):
            return "done"
        if (new / ".renamed-from.json").exists():
            return "both"
        with _alone(new) as ours:
            return _adopt(old, new, say) if ours else "failed"
    except OSError:                                    # no lock can be made here: the folder of the base is not writable
        return "failed"


def _adopt(old: Path, new: Path, say=None) -> str:
    """One folder.  Returns what was done: "none" (no old folder), "done" (already one folder), "moved", "linked"
    (the old one could not be moved: the new name points at it), "copied" (no links possible, a small folder), "both" (two folders, the new one ours from an earlier take-over: left alone), "failed"."""
    try:
        if os.name == "nt" and old.exists() and new.exists() and os.path.samefile(old, new):
            return "done"                              # one folder already (Windows does not tell the two cases apart)
        if not old.exists() and not _is_link(old):
            return "none"
        if _is_link(old) or _is_link(new):
            return "done"
        if new.exists():
            # Two real folders.  One this code made earlier (it carries the note below) stays as it is.  Any other was
            # made by a start that came before the take-over and holds minutes of state, the old one holds the
            # history: the new one steps aside (kept as <name>.before-takeover-<time>) and the old one is taken over.
            if (new / ".renamed-from.json").exists() or not new.is_dir() or not old.is_dir():
                return "both"
            os.rename(new, new.with_name(new.name + ".before-takeover-" + time.strftime("%Y%m%d-%H%M%S")))
        if not old.is_dir():
            return "none"
    except OSError:
        return "failed"
    try:
        _keep_small_files(old)
    except OSError:
        pass                                           # the copies are a convenience; the folder itself is only renamed
    try:
        os.rename(old, new)
    except OSError:
        try:                                           # in use (Windows) or not ours to rename: the new name points at it
            _link(new, old)
            return "linked"
        except OSError as e:
            part = new.with_name(f"{new.name}.copy-{os.getpid()}")      # ours alone: `new` is never removed here
            try:                                       # no links on this disk: a small folder (settings) is copied
                size = sum(f.stat().st_size for f in old.rglob("*") if f.is_file())
                if size <= 64 << 20 and not new.exists():
                    shutil.copytree(old, part, symlinks=True)
                    _note(part, old)                   # (without it the next start would take the copy for someone else's)
                    os.rename(part, new)
                    return "copied"
            except OSError:
                shutil.rmtree(part, ignore_errors=True)
            if say:
                say(f"The earlier settings folder {old} could not be taken over ({e}).")
            return "failed"
    try:
        _link(old, new)
        _note(new, old)
    except OSError:
        try:                                           # undo: everything is where it was
            if _is_link(old):
                old.unlink()
            os.rename(new, old)
            _link(new, old)
            return "linked"
        except OSError as e:
            if say:
                say(f"The settings folder is now {new} (it was {old}); a link under the old name could not be made ({e}).")
            return "moved"
    return "moved"


def adopt_folders(environ=None, say=None, **kw) -> dict:
    """Every per-user folder of an earlier version, taken over once.  Safe to call at every start; never raises."""
    environ = os.environ if environ is None else environ
    if str(environ.get("SPEEDY_KEEP_OLD_FOLDERS", "")).strip() in ("1", "true", "yes"):
        return {}
    out = {}
    for old, new in user_folders(environ, **kw):
        try:
            out[str(old)] = adopt_folder(old, new, say)
        except Exception as e:                         # never in the way of a start
            out[str(old)] = f"failed: {type(e).__name__}"
    return out


adopt_env()
