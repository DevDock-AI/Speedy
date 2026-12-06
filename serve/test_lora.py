"""serve/test_lora.py - unit tests for server CLI/config GGUF LoRA argument wiring.

    python -m unittest serve.test_lora -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import apply_lora_args  # noqa: E402


def _fail(msg: str) -> None:
    raise ValueError(msg)


class ApplyLoraArgs(unittest.TestCase):
    def test_noop_when_absent(self):
        cfg = {"args": ["--pack", "pack/full"]}
        active = apply_lora_args(cfg, [], [], _fail)
        self.assertEqual(active, [])
        self.assertEqual(cfg["args"], ["--pack", "pack/full"])

    def test_cli_and_config_stacking(self):
        with tempfile.TemporaryDirectory() as td:
            a1 = Path(td) / "pi_agent.gguf"
            a2 = Path(td) / "style.gguf"
            a3 = Path(td) / "cfg_only.gguf"
            for p in (a1, a2, a3):
                p.write_bytes(b"GGUF")
            cfg = {
                "cwd": td,
                "args": ["--pack", "pack/full"],
                "lora": [str(a3.name), {"path": str(a1), "scale": 0.5}],
            }
            active = apply_lora_args(cfg, [str(a1)], [[str(a2), "0.75"]], _fail)
            self.assertEqual(
                active,
                [
                    {"name": "cfg_only.gguf", "scale": 1.0},
                    {"name": "pi_agent.gguf", "scale": 0.5},
                    {"name": "pi_agent.gguf", "scale": 1.0},
                    {"name": "style.gguf", "scale": 0.75},
                ],
            )
            self.assertEqual(
                cfg["args"],
                [
                    "--pack", "pack/full",
                    "--lora", str(a3.resolve()),
                    "--lora-scaled", str(a1.resolve()), "0.5",
                    "--lora", str(a1.resolve()),
                    "--lora-scaled", str(a2.resolve()), "0.75",
                ],
            )

    def test_preserves_existing_args_entries(self):
        cfg = {"args": ["--lora", "adapters/existing.gguf", "--lora-scaled", "adapters/two.gguf", "0.25"]}
        active = apply_lora_args(cfg, [], [], _fail)
        self.assertEqual(
            active,
            [
                {"name": "existing.gguf", "scale": 1.0},
                {"name": "two.gguf", "scale": 0.25},
            ],
        )

    def test_rejects_missing_file_and_bad_scale(self):
        with tempfile.TemporaryDirectory() as td:
            a1 = Path(td) / "ok.gguf"
            a1.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                apply_lora_args({"args": []}, [str(Path(td) / "missing.gguf")], [], _fail)
            with self.assertRaises(ValueError):
                apply_lora_args({"args": []}, [], [[str(a1), "nan"]], _fail)
            with self.assertRaises(ValueError):
                apply_lora_args({"args": []}, [], [[str(a1), "not-a-float"]], _fail)


if __name__ == "__main__":
    unittest.main()
