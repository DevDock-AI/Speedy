"""Qwen3.8-Flash-Next on the new core, beside the config setup.py wrote for the engine of the earlier releases: which PCs get it
(tools/engine_pick.py), its config from the measured preset, and the same test of both engines as Qwen4 (tools/core_check.py).

The new core's settings are a file of their own in configs/mine. The model's normal config names it under "new_core", and serve/server.py then
runs those engine settings; without that line (`./setup.sh --family unsloth --model UD-Q4_K_XL --core old`) the earlier engine runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tools")) if p not in sys.path]
import core_check  # noqa: E402
import engine_pick  # noqa: E402

PRESET = ROOT / "configs" / "cards" / "rtx3080-20gb" / "2x" / "strata-ud-q4_k_xl-20g10-fastcore.json"
CHECK_FILE = "qwen3.8-core-check.txt"


def config(old: dict, model: Path, drafter: Path, cards: list, context: int, log: Path) -> dict:
    """The measured preset for this PC. `old`: the earlier engine's config; `cards`: [(uuid, GiB)], the biggest first."""
    cfg = json.loads(PRESET.read_text(encoding="utf-8"))
    cfg.update({k: old[k] for k in ("exe", "cwd", "tokenizer", "model_name", "lib_dirs", "port")}, serve_dir=str(ROOT), log=str(log))
    args = cfg["args"]
    args[args.index("--model") + 1] = str(model)
    args[args.index("--max-context") + 1] = str(context or engine_pick.FLASH_NEXT_CONTEXT)
    if cards[0][1] - cards[1][1] < 4:                  # two cards of one size: half of the experts each
        args[args.index("--split") + 1] = "0.5,0.5"
    cfg["env"].update(CUDA_VISIBLE_DEVICES=",".join(u for u, _ in cards), SPEEDY_FC_MTP=str(drafter), SPEEDY_FC_AUX=str(ROOT / "data" / "qwen4"),
                      SPEEDY_FC_EC_PRIOR=str(ROOT / "data" / "qwen3.8" / "expert_prior.bin"))
    if "vision" in old:                                # the pictures are read on the CPU: the cards are full
        cfg["vision"].update({k: old["vision"][k] for k in ("exe", "mmproj", "model")}, threads=old["vision"].get("threads", cfg["vision"]["threads"]))
    else:
        del cfg["vision"]
    left = [x for x in json.dumps(cfg).split('"') if x.startswith("<")]
    if left:
        raise ValueError(f"placeholders left in the config: {left}")
    return cfg


def add(old_path: Path, new_path: Path, new: dict, check: bool, asked: bool, say) -> bool:
    """Write the new core's config, test both engines and, when the new core is kept, name it in the earlier config."""
    old = json.loads(old_path.read_text(encoding="utf-8"))
    new_path.parent.mkdir(parents=True, exist_ok=True)
    new_path.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    if check:
        say("  testing the new core on this PC, then the engine of the earlier releases (about 5 minutes; --no-start-check skips it) ...")
        result = core_check.compare(new_path, old_path)
        new_path.with_name(CHECK_FILE).write_text(core_check.report(*result), encoding="utf-8")
        verdict = result[0]
        if not verdict.new and not (asked and "slower" in verdict.why):
            say(f"  The engine of the earlier releases is used: {verdict.why}. (the new core's log: {new['log']})")
            return False
        say(f"  {verdict.why}")
    else:
        say("  NOTE: the new core was not tested here; if it fails or is slow, run setup with --core old")
    old["new_core"] = str(new_path)
    old_path.write_text(json.dumps(old, indent=1), encoding="utf-8")
    say(f"  the new core runs this model ({new_path}); back to the other: --family unsloth --model UD-Q4_K_XL --core old")
    return True
