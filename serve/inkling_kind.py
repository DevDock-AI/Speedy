"""The Inkling 2 Mini engine as Speedy's serve sees it: its own engine program (`strata-inkling`, config "arch":
"inkling2_loop"), with its DFlash 2 drafter, `--gpus` / `--layer-split ep2` two-card split and `--parallel 1..64`.

Ported from Strata 0.2.23 (serve/inkling_kind.py, MIT) for the text path only: Speedy 0.6.0 serves Inkling without
pictures (an `--vision` in the args is dropped, a request with images is refused), without the drafting probe ("auto"
drafting is off unless the config says "on"/"dflash2") and without the multi-slot routing.  Every Qwen path is
untouched: nothing here runs unless the config or the engine program is Inkling's.
"""
from __future__ import annotations

import os
from pathlib import Path

ARCH = "inkling2_loop"
ARCHS = ("inkling2_loop", "inkling2", "inkling2_loop_text")
EXE_PREFIX = "strata-inkling"
END_TEXTS = ("<|content_model_end_sampling|>", "<|endoftext|>")
DEFAULT_DRAFTER = "dflash2"
DFLASH2_FILE = "dflash2.safetensors"
MAX_PARALLEL = 64
REFUSED = {
    "logprobs": "logprobs: not supported by the Inkling 2 Mini engine",
    "images": "this server runs Inkling 2 Mini without pictures (Speedy 0.6.0 serves its text path only)",
}
NO_SIDECAR_NOTE = ("Inkling 2 Mini: no dflash2.safetensors beside the model (or STRATA_INK_DFLASH2), so it starts without "
                   "a drafter")
NO_IMAGES_NOTE = "Inkling 2 Mini: Speedy serves its text path only, so --vision is left out"
DRAFT_ON_WORDS = ("on", "dflash2", "dspark", "true", "1")


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_inkling(cfg: dict | None) -> bool:
    """The run config is Inkling's: its "arch", or its engine program's name."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") in ARCHS:
        return True
    return _base(cfg.get("exe")).startswith(EXE_PREFIX)


def is_inkling_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def model_of(cfg_or_args) -> str | None:
    """The `--native` model path of a run config (or of an args list)."""
    args = [str(a) for a in ((cfg_or_args.get("args") if isinstance(cfg_or_args, dict) else cfg_or_args) or ())]
    return next((args[i + 1] for i, a in enumerate(args) if a in ("--native", "--model") and i + 1 < len(args)), None)


def dflash2_sidecar(model, env=None) -> Path | None:
    """The DFlash 2 weights this run can use, or None: STRATA_INK_DFLASH2 (the engine's own override), else
    dflash2.safetensors beside the model."""
    env = os.environ if env is None else env
    given = str(env.get("STRATA_INK_DFLASH2") or "").strip()
    try:
        if given and Path(given).is_file():
            return Path(given)
        if model:
            p = Path(str(model)).parent / DFLASH2_FILE
            if p.is_file():
                return p
    except OSError:
        pass
    return None


def wants_drafter(cfg: dict) -> bool:
    """The config's "drafting": on / dflash2 (Strata's older word dspark too) turns the drafter on; anything else
    (off, auto, nothing) leaves it off.  Strata measures "auto" with a probe at the first start; Speedy has no probe."""
    raw = cfg.get("drafting")
    if raw is True:
        return True
    return str(raw or "").strip().lower() in DRAFT_ON_WORDS


def _strip_flag(args: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out


def _local_gpu_ordinals(n_gpus: int, max_g: int) -> str:
    """Main-first local ordinals for `strata-inkling --gpus` when the config names its cards but not the flag."""
    use = min(max_g, n_gpus)
    main = n_gpus - 1
    helpers = list(range(n_gpus - use, main))
    return ",".join(str(i) for i in [main, *helpers])


def engine_args(cfg: dict, n_gpus: int = 1, *, announce: bool = True) -> list[str]:
    """The start arguments of `strata-inkling`: the config's own (with "user_args" over them), `--parallel` from the
    config's "parallel", `--gpus` / `--layer-split` for several cards when the args name none, and `--draft` from the
    config's "drafting" when the args name none.  A preset that writes all of these gets exactly its args back."""
    from strata_control import user_args
    args = [str(a) for a in cfg["args"]]
    if cfg.get("user_args"):
        args = user_args.merge(args, cfg["user_args"])
    mine_flags = {str(a) for a in (cfg.get("user_args") or ()) if str(a).startswith("--")}
    if "--pool-workers" in args:                 # Strata #6497: Inkling's CPU thread limit is --threads
        at = args.index("--pool-workers")
        pw = args[at + 1] if at + 1 < len(args) and not str(args[at + 1]).startswith("--") else None
        args = _strip_flag(args, "--pool-workers")
        if pw and pw.isdigit() and int(pw) > 0 and "--threads" not in args:
            args += ["--threads", pw]
    par = cfg.get("parallel")
    if (isinstance(par, int) and not isinstance(par, bool) and 1 < par <= MAX_PARALLEL
            and "--parallel" not in args):
        args += ["--parallel", str(par)]
    is_cuda = cfg.get("backend") not in ("hip", "sycl", "metal", "cpu")
    if n_gpus >= 2:
        if "--gpus" not in args:
            args += ["--gpus", _local_gpu_ordinals(n_gpus, 4 if is_cuda else 2)]
        if is_cuda and "--layer-split" not in args and "--ep-split" not in args:
            args += ["--layer-split", str(cfg["layer_split"]) if cfg.get("layer_split") else "auto"]
        for flag in ("--vram-experts-gb", "--ram-experts-gb"):     # single-card expert caps
            if flag not in mine_flags:
                args = _strip_flag(args, flag)
    if "--vision" in args:
        args = _strip_flag(args, "--vision")
        if announce:
            print(f"[strata] {NO_IMAGES_NOTE}", flush=True)
    args = _strip_flag(args, "--vision-reader")
    if "--draft" not in args:
        if wants_drafter(cfg) and dflash2_sidecar(model_of(args)) is not None:
            args += ["--draft", DEFAULT_DRAFTER]
        else:
            if wants_drafter(cfg) and announce:
                print(f"[strata] {NO_SIDECAR_NOTE}", flush=True)
            args += ["--draft", "off"]
    return args


def drafting_of(args: list) -> str:
    """"dflash2" or "off": what the start arguments ask for (the last --draft wins)."""
    items = [str(a) for a in (args or ())]
    mode = None
    for i in range(len(items) - 1):
        if items[i] == "--draft":
            mode = items[i + 1].strip().lower()
    return "off" if mode in (None, "off", "none") else "dflash2"


def literal_tags(tokenizer) -> list[str]:
    """The user-defined tokens (type 4): texts that stay text inside a message."""
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    return [toks[i] for i, ty in enumerate(types) if ty == 4 and i < len(toks)]


def end_ids(tokenizer) -> set[int]:
    """The ids that end a reply: <|content_model_end_sampling|> and <|endoftext|>."""
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def channel_ids(tokenizer) -> set[int]:
    """The control tokens (type 3) that are Inkling's channel tags: the parser reads them as tags, never as text."""
    from serve import inkling_dialect
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    return {i for i, ty in enumerate(types) if ty == 3 and i < len(toks) and toks[i] in inkling_dialect.ALL_CHANNEL_TAGS}
