"""tools/muse_tokenizer.py MODEL_DIR OUT_DIR: Muse Glimmer's tokenizer.json (Hugging Face) as the tokenizer folder the server reads (tools/speedy_tokenizer.py), with its chat template."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import speedy_tokenizer as ST  # noqa: E402


def convert(src: Path, out: Path) -> dict:
    t = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    m, added = t["model"], t["added_tokens"]
    split = next((p["pattern"]["Regex"] for p in t["pre_tokenizer"].get("pretokenizers", []) if p.get("type") == "Split"), None)
    if m["type"] != "BPE" or not m.get("ignore_merges") or split != ST.O200K_PATTERN:
        raise SystemExit("this tokenizer.json is not Muse Glimmer's: another splitting rule")
    ids = {**m["vocab"], **{a["content"]: a["id"] for a in added}}
    size = max(ids.values()) + 1
    for i in sorted(set(range(size)) - set(ids.values())):
        ids[f"<|unused_{i}|>"] = i
    types = [1] * size
    for a in added:
        types[a["id"]] = 3 if a.get("special") else 4
    cfg = {"model": "gpt2", "pre": "o200k", "vocab_size": size, "n_merges": len(m["merges"]), "special_ids": {"bos": ids["<|begin_of_text|>"], "eos": ids["<|end_of_text|>"]},
           "add_bos_token": False, "pre_pattern": split, "pre_pattern_source": "the model's tokenizer.json"}
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (("vocab.json", json.dumps(ids, ensure_ascii=False)), ("token_type.json", json.dumps(types)), ("tokenizer.json", json.dumps(cfg, ensure_ascii=False, indent=1)),
                       ("merges.txt", "\n".join(x if isinstance(x, str) else " ".join(x) for x in m["merges"]))):
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    shutil.copyfile(src / "chat_template.jinja", out / "chat_template.jinja")
    return cfg


if __name__ == "__main__":
    print(convert(Path(sys.argv[1]), Path(sys.argv[2])))
