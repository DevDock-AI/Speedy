"""Every tools/*.py that setup.py, speedy_cli or speedy_control runs BY PATH is in the packaged Terminal (and so in the Control bundle).

0.2.4 shipped without tools/dsv41/pack_gguf.py: the tests ran from the checkout, where the file exists, and the packaged Terminal failed at
"Preparing your model" with "can't open file .../tools/dsv41/pack_gguf.py".  This test reads the by-path references out of the source (an
AST scan: `ROOT / "tools" / "x" / "y.py"` and the plain string "tools/x/y.py"), stages the bundle the way package_terminal does, and checks that
each referenced file is in it.  It then runs the DeepSeek scripts from the BUNDLE with --help in a folder that holds nothing else, so an import
they need (the sibling smoke.py, speedy_tokenizer.py) must come from the bundle too."""
from __future__ import annotations

import ast
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
import package_terminal as pt  # noqa: E402

#: by-path references that are NOT part of the packaged Terminal on purpose (engine build and install code the bundle never runs).
NOT_BUNDLED: set[str] = set()


def _flatten(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _flatten(node.left) + _flatten(node.right)
    return [node]


def referenced_tools(root: Path = ROOT) -> dict[str, set[str]]:
    """{'tools/dsv41/pack_gguf.py': {files that name it}} for setup.py, speedy_cli/**, speedy_control/**."""
    files = [root / "setup.py"] + sorted((root / "speedy_cli").rglob("*.py")) + sorted((root / "speedy_control").rglob("*.py"))
    found: dict[str, set[str]] = {}
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                vals = [p.value if isinstance(p, ast.Constant) and isinstance(p.value, str) else None for p in _flatten(node)]
                if "tools" in vals:
                    rest = []
                    for v in vals[vals.index("tools") + 1:]:
                        if v is None:
                            break
                        rest.append(v)
                    if rest and rest[-1].endswith(".py"):
                        found.setdefault("tools/" + "/".join(rest), set()).add(f.relative_to(root).as_posix())
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                m = re.fullmatch(r"tools[/\\]((?:\w+[/\\])*\w+\.py)", node.value)
                if m:
                    found.setdefault("tools/" + m.group(1).replace("\\", "/"), set()).add(f.relative_to(root).as_posix())
    return found


class ByPathToolsAreBundled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name) / "bundle"
        cls.root.mkdir()
        (cls.root / "tools").mkdir()
        for item in pt.TOOLS_SUBSET:
            shutil.copy2(ROOT / "tools" / item, cls.root / "tools" / item)
        pt.add_installer(cls.root, ROOT)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_the_scan_finds_the_deepseek_scripts(self):
        # (a scan that finds nothing would make the next test pass for the wrong reason)
        refs = referenced_tools()
        for name in ("tools/dsv41/pack_gguf.py", "tools/dsv41/smoke.py", "tools/dsv41/tune.py", "tools/iq_pack.py", "tools/mtp_fetch.py"):
            self.assertIn(name, refs)
        self.assertGreaterEqual(len(refs), 12)

    def test_every_file_run_by_path_is_in_the_bundle(self):
        missing = {p: sorted(by) for p, by in referenced_tools().items() if p not in NOT_BUNDLED and not (self.root / p).is_file()}
        self.assertEqual(missing, {}, f"run by path, absent from the packaged Terminal: {missing}")

    def dry_run(self, family: str, *extra) -> tuple[int, str, Path]:
        """The model's installer from the BUNDLE in Control's mode, with a fake nvidia-smi (20 GB + 10 GB, RTX 30) and an own folder to write to."""
        if os.name == "nt":
            self.skipTest("the fake nvidia-smi is a shell script")
        user, fake = Path(self.temp.name) / f"user-{family}", Path(self.temp.name) / "bin"
        for d in (user, fake):
            d.mkdir(exist_ok=True)
        smi = fake / "nvidia-smi"
        smi.write_text('''#!/bin/sh
case "$*" in
  *index,uuid,memory.total*) printf "0, GPU-a, 10240\\n1, GPU-b, 20480\\n" ;;
  *uuid,memory.total*) printf "GPU-a, 10240\\nGPU-b, 20480\\n" ;;
  *uuid,compute_cap*) printf "GPU-a, 8.6\\nGPU-b, 8.6\\n" ;;
  *compute_cap*) printf "8.6\\n8.6\\n" ;;
  *driver_version*) printf "610.10\\n610.10\\n" ;;
esac
''')
        smi.chmod(0o755)
        env = dict(os.environ, PATH=f"{fake}{os.pathsep}{os.environ['PATH']}", SPEEDY_CONTROL_INSTALL="1", SPEEDY_INSTALL_DIR=str(user), PYTHONPATH=str(ROOT))
        done = subprocess.run([sys.executable, str(self.root / "tools" / f"setup_{family}.py"), "--dry-run", *extra], capture_output=True, text=True,
                              cwd=self.root, timeout=120, stdin=subprocess.DEVNULL, env=env)
        return done.returncode, done.stdout + done.stderr, user

    def test_every_installer_works_from_the_bundle_and_writes_to_the_users_folder(self):
        code, said, user = self.dry_run("qwen4")
        self.assertEqual(code, 0, said[-800:])
        self.assertIn(str(user / "configs" / "mine"), said)
        code, said, user = self.dry_run("mistral5")
        self.assertEqual(code, 0, said[-800:])
        self.assertIn(str(user / "configs" / "mine" / "strata-mistral5-nano.json"), said)
        self.assertIn("It is not an open-source licence", said)          # the person sees the licence as it is
        self.assertNotIn(str(self.root / "logs"), said)
        code, said, user = self.dry_run("muse")
        self.assertEqual(code, 0, said[-800:])
        self.assertIn(str(user / "configs" / "mine" / "strata-muse.json"), said)
        self.assertIn(str(user / "models" / "muse"), said)
        self.assertNotIn(str(self.root / "logs"), said)

    def test_the_deepseek_scripts_start_from_the_bundle_alone(self):
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
        for rel in ("tools/dsv41/pack_gguf.py", "tools/dsv41/smoke.py", "tools/dsv41/tune.py"):
            with tempfile.TemporaryDirectory() as cwd:
                done = subprocess.run([sys.executable, str(self.root / rel), "--help"], capture_output=True, text=True, cwd=cwd, env=env, timeout=120)
            self.assertEqual(done.returncode, 0, f"{rel} --help from the bundle: {done.stderr[-400:]}")


if __name__ == "__main__":
    unittest.main()
