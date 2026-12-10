"""Qwen4 setup with your own GGUF (--gguf), the printed config path and the RAM plan's order.
python -m unittest tools.test_setup_qwen4_gguf"""
import io
import json
import re
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from gguf_reader import GGUF_MAGIC  # noqa: E402
import setup_qwen4 as sq  # noqa: E402

TYPES = {"Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_XS": 23, "Q8_0": 8, "F16": 1, "MXFP4": 39, "Q4_0_4_4": 31}


def _str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, arch="qwen4exp", expert_type="Q4_K", down_type=None, layers=2, experts=256) -> Path:
    """A tiny GGUF v3 with a true header (tools/gguf_reader.py's format; no tensor data is read)."""
    kv = (_str("general.architecture") + struct.pack("<I", 8) + _str(arch)
          + _str(f"{arch}.expert_count") + struct.pack("<II", 4, experts))
    tensors = [("token_embd.weight", "F16")]
    for b in range(layers):
        for r in ("gate", "up", "down"):
            tensors.append((f"blk.{b}.ffn_{r}_exps.weight", (down_type or expert_type) if r == "down" else expert_type))
    body = struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), 2) + kv
    for name, t in tensors:
        body += _str(name) + struct.pack("<I3QIQ", 3, 256, 8, experts, TYPES[t], 0)
    path.write_bytes(body + b"\0" * ((-len(body)) % 32))
    return path


class EngineTypes(unittest.TestCase):
    def test_python_list_matches_is_iq(self):
        src = (ROOT / "src" / "kernels" / "cuda" / "iq_kernels.cu").read_text(encoding="utf-8")
        body = re.search(r"bool is_iq\(int t\) \{(.*?)\n\}", src, re.S).group(1)
        m = re.match(r"(.*?)#ifdef STRATA_Q6K_EXPERTS(.*?)#else(.*?)#endif", body, re.S)
        ids = lambda s: {int(x) for x in re.findall(r"t == (\d+)", s)}
        common, with_q6k, without = ids(m.group(1)), ids(m.group(2)), ids(m.group(3))
        self.assertEqual(sq.ENGINE_EXPERT_TYPES, common | without)
        self.assertEqual(sq.ENGINE_EXPERT_TYPES_Q6K, with_q6k - without)
        self.assertIn("-DSTRATA_Q6K_EXPERTS=ON", sq.ENGINE_FLAGS)     # the Q6_K extra is only valid with it


class OwnGguf(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()  # long path on Windows (no 8.3 RUNNER~1 form)

    def test_accepts_supported(self):
        for t in ("Q4_K", "IQ4_XS", "Q6_K", "Q8_0"):
            self.assertEqual(sq.check_gguf(write_gguf(self.tmp / f"{t}.gguf", expert_type=t))["experts"], 6)

    def test_refuses_unsupported_type_naming_tensor(self):
        f = write_gguf(self.tmp / "m.gguf", down_type="MXFP4")
        with self.assertRaises(SystemExit) as e:
            sq.check_gguf(f)
        self.assertIn("blk.0.ffn_down_exps.weight", str(e.exception))
        self.assertIn("MXFP4", str(e.exception))

    def test_refuses_other_arch(self):
        with self.assertRaises(SystemExit) as e:
            sq.check_gguf(write_gguf(self.tmp / "m.gguf", arch="qwen3moe"))
        self.assertIn("qwen3moe", str(e.exception))
        with self.assertRaises(SystemExit):
            sq.check_gguf(write_gguf(self.tmp / "e.gguf", experts=128))

    def test_config_points_at_your_files(self):
        model = write_gguf(self.tmp / "My-Q5-00001-of-00002.gguf", expert_type="Q5_K")
        ple = write_gguf(self.tmp / "My-Q5-00002-of-00002.gguf")
        self.assertEqual(sq.find_ple(model, None), ple)
        pack = self.tmp / sq.custom_pack_name(model)
        self.assertEqual(pack.name, "pack-My-Q5-00001-of-00002")
        base = json.loads(sq.PRESET.read_text(encoding="utf-8"))
        cfg = sq.fill_preset(base, Path("/s"), Path("/m"), Path("/l"), ["a", "b"], True, quant=sq.CUSTOM)
        sq.set_model_paths(cfg, model, ple, pack)
        a = cfg["args"]
        self.assertEqual(a[a.index("--native") + 1], str(model))
        self.assertEqual(a[a.index("--ple-gguf") + 1], str(ple))
        self.assertEqual(a[a.index("--pack") + 1], str(pack))
        self.assertEqual(cfg["vision"]["model"], str(model))
        self.assertNotIn("UD-Q4_K_XL", json.dumps(cfg))
        sq.write_source(pack, model)
        src = json.loads((pack / "source.json").read_text(encoding="utf-8"))
        self.assertEqual((src["gguf"], src["size"]), (str(model), model.stat().st_size))
        self.assertIn("mtime", src)

    def test_single_file_is_its_own_ple(self):
        model = write_gguf(self.tmp / "one.gguf")
        self.assertEqual(sq.find_ple(model, None), model)
        with self.assertRaises(SystemExit):
            sq.find_ple(write_gguf(self.tmp / "x-00001-of-00002.gguf"), None)    # shard 2 missing

    def run_main(self, args):
        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch.object(sq, "ram_gib", lambda: 128.0), \
                mock.patch.dict("os.environ", {"SPEEDY_MTP_DRAFTER": "stock"}):
            code = sq.main(["--dry-run", "--build", *args])
        return code, buf.getvalue()

    def test_dry_run_with_gguf_no_download(self):
        model = write_gguf(self.tmp / "Mine-00001-of-00002.gguf")
        write_gguf(self.tmp / "Mine-00002-of-00002.gguf")
        with mock.patch.object(sq, "download") as dl:
            code, out = self.run_main(["--gguf", str(model), "--gpus", "a,b", "--models-dir", str(self.tmp / "m")])
        self.assertEqual(code, 0)
        self.assertNotIn(sq.shard("Q4_K_XL", 1), " ".join(str(c) for c in dl.call_args_list))
        # Windows: the temp dir can come back as an 8.3 short path (RUNNER~1) while setup prints the resolved long one
        self.assertTrue(f"--gguf {model}" in out or f"--gguf {model.resolve()}" in out, out)
        self.assertIn("pack-Mine-00001-of-00002", out)
        self.assertRegex(out, r"Your config: .*strata-qwen4-35b-a3b-mine-00001-of-00002-1m-20g10-vision\.json")

    def test_dry_run_refuses_bad_gguf_before_anything(self):
        model = write_gguf(self.tmp / "bad.gguf", expert_type="Q4_0_4_4")
        with self.assertRaises(SystemExit) as e:
            self.run_main(["--gguf", str(model), "--gpus", "a,b", "--models-dir", str(self.tmp / "m")])
        self.assertIn("blk.0.ffn_gate_exps.weight", str(e.exception))


class ConfigPath(unittest.TestCase):
    def test_absolute_path_printed(self):
        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch.object(sq, "ram_gib", lambda: 128.0):
            sq.main(["--dry-run", "--build", "--gpus", "a", "--models-dir", "/nonexistent-models"])
        m = re.search(r"^Your config: (\S+\.json) ", buf.getvalue(), re.M)
        self.assertTrue(m, buf.getvalue()[-400:])
        p = Path(m.group(1))
        self.assertTrue(p.is_absolute())
        self.assertEqual(p.parent, (ROOT / "configs" / "mine").resolve())


class RamOrder(unittest.TestCase):
    def plan(self, ram):
        return sq.plan_any([("a", 24.0)], "Q4_K_XL", "512k", ram)

    def test_enough_ram_unchanged(self):
        p = self.plan(128.0)
        self.assertEqual((p["ple_io"], p["conv_mib"]), ("ram", sq.CONV_CACHE_MIB))

    def test_mmap_before_cache_cut(self):
        e, ple = sq.experts_gib("Q4_K_XL"), sq.ple_gib("Q4_K_XL")
        kv = sq.KV_RAM_GIB_PER_1M * 524288 / 1048576
        full = e + ple + kv + sq.CONV_CACHE_MIB / 1024 + sq.OS_RAM_GIB
        p = self.plan(full - 1.0)                     # short by 1 GiB: mmap alone covers it, the cache stays whole
        self.assertEqual((p["ple_io"], p["conv_mib"]), ("mmap", sq.CONV_CACHE_MIB))
        p = self.plan(full - ple - 1.0)               # mmap is not enough: then the cache is cut, as before
        self.assertEqual((p["ple_io"], p["conv_mib"]), ("mmap", 2048))

    def test_note_in_generated_config(self):
        p = self.plan(64.0)
        base = json.loads(sq.base_preset("Q4_K_XL", "512k").read_text(encoding="utf-8"))
        self.assertIn("--conversation-cache-mib", sq.generate_preset(base, p)["generated"]["conversation_cache_note"])


if __name__ == "__main__":
    unittest.main()
