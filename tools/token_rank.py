"""tools/token_rank.py - the fast core's draft vocabulary (data/qwen4/token_rank.bin): every token id, most useful first.

The drafter proposes only tokens of the first 65,536 ids; the check still uses the whole vocabulary, so the order
changes speed, never the answer. The order comes from openly licensed text: this repository's tracked files and the
documentation, headers and library sources of a Linux system (several languages), and from what the model itself wrote to
public prompts (--answers: JSON lines with "think" and "text"; never a user's chat). Only token ids are written.

    python tools/token_rank.py --tokenizer tokenizer.json --out data/qwen4/token_rank.bin [--answers FILE.jsonl] [--check]

Every source has the same weight, whatever its size. Tokens that no source holds follow in tokenizer order.
--check builds from half of the files and prints how much of the other half the first 65,536 ids cover.
Needs the `tokenizers` package.
"""
import argparse
import array
import collections
import glob
import gzip
import json
import os
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT = {"py", "cpp", "hpp", "md", "mjs", "cu", "h", "ts", "cuh", "tsx", "sh", "js", "html", "css", "yml", "yaml", "toml"}
LANGS = ("de", "fr", "es", "it", "pt", "pt_BR", "nl", "pl", "ru", "uk", "tr", "zh_CN", "zh_TW", "ja", "ko", "sv", "cs")
HEAD = 65536


def sources():
    def g(*patterns):
        return sorted({f for p in patterns for f in glob.glob(p, recursive=True) if os.path.isfile(f)})
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).split("\n")
    out = {"repository": ([str(ROOT / f) for f in tracked if f.rsplit(".", 1)[-1] in EXT], 4.0),
           "python": (g("/usr/lib/python3*/**/*.py"), 2.0),
           "c++": (g("/usr/include/c++/**/*.h", "/usr/include/*.h"), 1.0),
           "javascript": (g("/usr/lib/node_modules/**/*.js", "/usr/share/javascript/**/*.js"), 2.0),
           "manuals": (g("/usr/share/man/man*/*"), 2.0)}
    for lang in LANGS:
        out["manuals " + lang] = (g(f"/usr/share/man/{lang}/man*/*"), 0.25)
    return {k: v for k, v in out.items() if v[0]}


def read(path):
    with (gzip.open(path, "rt", errors="ignore") if path.endswith(".gz") else open(path, errors="ignore")) as f:
        return f.read(200_000)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out")
    ap.add_argument("--files", type=int, default=3000, help="at most this many files of a source")
    ap.add_argument("--answers", help="replies of the model to public prompts; as weighty as all other sources together")
    ap.add_argument("--first", type=int, default=40000, help="this many of the tokenizer's first ids always belong to the drafter's (its common ones)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--compare", nargs="*", default=[], help="--check: other rankings to print beside this one")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    vocab = tok.get_vocab_size()

    def count(files, read=read):
        c = collections.Counter()
        for i in range(0, len(files), 256):
            for e in tok.encode_batch([read(f) for f in files[i:i + 256]], add_special_tokens=False):
                c.update(e.ids)
        return c

    rnd, score, held = random.Random(0), collections.Counter(), {}
    for name, (files, weight) in sources().items():
        files = list(files)
        rnd.shuffle(files)
        files = files[:a.files]
        if a.check:
            held[name] = files[1::2]
            files = files[::2]
        c = count(files)
        total = sum(c.values())
        print(f"{name}: {len(files)} files, {total} tokens, {len(c)} distinct")
        for t, n in c.items():
            score[t] += weight * n / total
    if a.answers:
        texts = [r["think"] + "\n" + r["text"] for r in map(json.loads, open(a.answers, encoding="utf-8"))]
        if a.check:
            held["answers"] = texts[1::2]
            texts = texts[::2]
        c = count(texts, lambda t: t)
        total, weight = sum(c.values()), sum(score.values())
        print(f"answers: {len(texts)} replies, {total} tokens, {len(c)} distinct")
        for t, n in c.items():
            score[t] += weight * n / total
    rank = sorted(score, key=lambda t: (-score[t], t))
    seen = set(rank)
    if a.first:                                 # the best of the others fill what is left of the drafter's part
        best = [t for t in rank if t >= a.first][:HEAD - a.first]
        head = set(best) | set(range(a.first))
        rank = [t for t in rank if t in head] + [t for t in range(a.first) if t not in seen] + [t for t in rank if t not in head]
        seen = set(rank)
    rank += [t for t in range(vocab) if t not in seen]
    print(f"{len(seen)} tokens ranked by use, {vocab} in all")
    if a.check:
        sets = {"this": set(rank[:HEAD]), "tokenizer order": set(range(HEAD))}
        for p in a.compare:
            ids = array.array("i")
            ids.frombytes(Path(p).read_bytes())
            sets[Path(p).parent.name] = set(ids[:HEAD])
        for name, files in held.items():
            c = count(files, (lambda t: t) if name == "answers" else read)
            total = max(1, sum(c.values()))
            print(f"{name:18s}", "  ".join(f"{k} {100 * sum(n for t, n in c.items() if t in s) / total:.2f} %"
                                           for k, s in sets.items()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_bytes(array.array("i", rank).tobytes())


if __name__ == "__main__":
    main()
