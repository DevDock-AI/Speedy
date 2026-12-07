"""tools/ci/windows_smoke.py - Windows fresh-install smoke without a GPU (CI: ci.yml job windows-smoke, input windows_smoke_run_id).

    python tools/ci/windows_smoke.py MODELS_DIR

Writes every Qwen4 config the installer can write (each quant, orca, measured and generated presets, tuned drafter) and
every Inkling preset filled for this folder, then checks each path in them is a valid absolute Windows path under the
right folder and the JSON reads back.  Checks that a folder of fake files is never reused (SHA-256) and fails cleanly.
"""
import json
import re
import sys
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import setup_qwen4 as sq  # noqa: E402

bad = []


def check_paths(cfg: dict, what: str, models: Path) -> None:
    text = json.dumps(cfg)
    cfg2 = json.loads(text)                                    # reads back
    if re.findall(r"<[A-Z0-9_]+>", text):
        bad.append(f"{what}: placeholders left")
    vals = [cfg2.get("exe", ""), cfg2.get("log", ""), *[a for a in cfg2.get("args", []) if isinstance(a, str)]]
    for v in vals:
        if str(models) in v or str(ROOT) in v:
            win = sys.platform == "win32"
            p = PureWindowsPath(v) if win else Path(v)
            drive_ok = (not win) or re.match(r"^[A-Za-z]:\\", v)
            if not p.is_absolute() or not drive_ok or any(c in v[2:] for c in '<>"|?*:') or "\\\\" in v:
                bad.append(f"{what}: bad Windows path {v!r}")


def main() -> int:
    models = Path(sys.argv[1]).resolve()
    assert " " in str(models), "give a models folder with spaces"
    n = 0
    for q in [*sq.QUANTS, sq.ORCA]:
        for preset in {sq.base_preset(q, "1m"), sq.base_preset(q, "512k"), sq.PRESET_1X}:
            if q == sq.ORCA and preset != sq.PRESET_ORCA:
                continue
            base = json.loads(preset.read_text(encoding="utf-8"))
            cfg = sq.fill_preset(base, ROOT, models, ROOT / "logs", ["GPU-a", "GPU-b"], True,
                                 ROOT / "build-qwen4" / "strata.exe", q)
            check_paths(sq.use_mtp_ft(cfg, models), f"qwen4 {q} {preset.name}", models)
            n += 1
        for cards in ([("GPU-a", 12.0)], [("GPU-a", 12.0), ("GPU-b", 8.0)]):
            p = sq.plan_any(cards, q, "1m", 64.0)
            cfg = sq.fill_preset(sq.generate_preset(json.loads(sq.base_preset(q, "1m").read_text(encoding="utf-8")), p),
                                 ROOT, models, ROOT / "logs", [u for u, _ in cards], True,
                                 ROOT / "build-qwen4" / "strata.exe", q)
            check_paths(sq.use_mtp_ft(cfg, models), f"qwen4 {q} generated {len(cards)}", models)
            n += 1
    for f in sorted((ROOT / "configs" / "inkling").glob("*.json")):
        esc = lambda p: json.dumps(str(p))[1:-1]
        t = f.read_text(encoding="utf-8").replace("<SPEEDY_DIR>", esc(ROOT)).replace("<MODELS_DIR>", esc(models)) \
            .replace("<LOG_DIR>", esc(ROOT / "logs")).replace("<GPU1_UUID>", "GPU-a").replace("<GPU2_UUID>", "GPU-b")
        check_paths(json.loads(t), f"inkling {f.name}", models)
        n += 1
    # a folder of fake files: never reused, no traceback
    fake = models.parent / "my old models"
    (fake / "UD-Q8_0").mkdir(parents=True, exist_ok=True)
    name = Path(sq.shard("Q8_0", 1)).name
    (fake / "UD-Q8_0" / name).write_bytes(b"not a model")
    if sq.find_existing(name, 11, "0" * 64, models / name, [fake]) is not None:
        bad.append("a fake file with the wrong SHA-256 was reused")
    print(f"windows smoke: {n} configs checked, {len(bad)} problems")
    for b in bad:
        print("  " + b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
