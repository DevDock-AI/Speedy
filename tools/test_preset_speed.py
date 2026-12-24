"""Every preset and installer that a measured speed in the docs belongs to switches on what that speed was measured with: a switch
that is off by default and missing in the preset costs a user the speed we name.  python -m unittest tools.test_preset_speed"""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import setup_glm53  # noqa: E402
import setup_mistral5  # noqa: E402
import setup_muse  # noqa: E402

CARDS = "configs/cards/rtx3080-20gb/2x/"
QWEN38 = {"env": {"SPEEDY_EXPDEC": "1", "SPEEDY_ATTN_DAILY": "1", "SPEEDY_PREFILL_HELP": "1", "SPEEDY_PREFILL_ROUTED_STREAM": "1", "SPEEDY_PIN_BY_NEED": "1",
                  "SPEEDY_VERIFY_DEFER_CPU": "1", "SPEEDY_SPLIT_MTP_BATCH": "1"}, "args": {"--spec": "4", "--pipeline-windows": "2"}}
FASTCORE = {"env": {"SPEEDY_FC_EXPERT_BITS": "6", "SPEEDY_FC_IDX_ROWS": "512", "SPEEDY_FC_CKPT_TAIL_SNAP": "1", "SPEEDY_FC_CKPT_TURN": "0"}, "args": {"--engine": "fastcore"}}
QWEN38_CORE = {"env": {"SPEEDY_FC_ROUTE_PRIOR": "1.25", "SPEEDY_FC_EC_DECAY": "0.99", "SPEEDY_FC_EC_COPIES": "128", "SPEEDY_FC_DFLASH": "0"},
               "args": {"--engine": "fastcore", "--split": "0.7,0.3"}}
INKLING = {"env": {"SPEEDY_INK_EP2_LEAN": "1", "SPEEDY_INK_EP2_GRAPH": "1", "SPEEDY_INK_HEAD_CACHE": "1", "SPEEDY_INK_EP2_HEAD_SPLIT": "1"}, "args": {"--draft": "on", "--layer-split": "ep2"}}
MISTRAL = {"args": {"--batch": "1", "--mtp-depth": "2", "--elastic": "1", "--peer-direct": "1"}}
MEASURED = {
    CARDS + "strata-qwen4-35b-a3b-1m-20g10-vision-fastcore.json": FASTCORE,
    CARDS + "strata-qwen4-35b-a3b-4x256k-20g10-vision-fastcore.json": {**FASTCORE, "args": {"--engine": "fastcore", "--batch": "4"}},
    CARDS + "strata-ud-q4_k_xl-1m-20g10.json": QWEN38, CARDS + "strata-ud-q4_k_xl-20g10-pw2.json": QWEN38,
    CARDS + "strata-ud-iq4_xs-20g10-pw2.json": QWEN38, CARDS + "strata-ud-q4_k_xl-20g10-fastcore.json": QWEN38_CORE,
    "configs/inkling/inkling2-sq10-20g10.json": INKLING, "configs/inkling/inkling2-sq15-20g10.json": INKLING, "configs/inkling/inkling2-sq20-20g10.json": INKLING,
    "configs/mistral5/mistral5-nano-20g10.json": MISTRAL, "configs/mistral5/mistral5-nano-20g10-32k.json": MISTRAL,
}


class PresetSpeed(unittest.TestCase):
    def check(self, name: str, cfg: dict, want: dict) -> None:
        args = [str(a) for a in cfg["args"]]
        for flag, value in want.get("args", {}).items():
            self.assertIn(flag, args, name)
            self.assertEqual(args[args.index(flag) + 1], value, f"{name}: {flag}")
        for key, value in want.get("env", {}).items():
            self.assertEqual((cfg.get("env") or {}).get(key), value, f"{name}: {key}")

    def test_presets(self):
        for name, want in MEASURED.items():
            self.check(name, json.loads((ROOT / name).read_text(encoding="utf-8")), want)

    def test_installers(self):
        p = Path("x")
        self.check("setup_mistral5", setup_mistral5.config(p, p, 131072, [1, 0], [], True, True), MISTRAL)
        with mock.patch.object(setup_muse.Q, "ram_gib", return_value=141.0):       # the PC the speed was measured on, not the one testing
            muse = setup_muse.config(p, p, setup_muse.CONFIGS["strata-muse.json"], "strata-muse.json", [1, 0], [])
        self.check("setup_muse muse", muse,
                   {"args": {"--batch": "8", "--draft-trees": "1", "--conversation-ram-gb": "20"}})
        glm = setup_glm53.config(p, p, p, None, p, 32768, [0, 1], [])
        self.check("setup_glm53", glm, {"args": {"--layer-split": "auto"}})
        self.assertIn("--expert-profile", glm["args"])          # without it the experts used most start in host memory


if __name__ == "__main__":
    unittest.main()
