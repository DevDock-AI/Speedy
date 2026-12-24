"""tools/expert_prior.py - the fast core's expert prior (data/qwen4/expert_prior.bin): how often a token uses an expert.

40 x 256 float32, the routing probability of every (layer, expert) per token (every layer adds up to 8). The fast core
keeps the experts with the highest values in VRAM at the start; later the conversation itself decides. The file
changes speed, never the answer.

    python tools/expert_prior.py prompts --tokenizer tokenizer.json --out prompts.ids
    SPEEDY_FC_STATS=stats.bin speedy-fastcore --model MODEL.gguf --ctx 16384 --k 0 --ids-file prompts.ids --gen 192
    python tools/expert_prior.py make stats.bin --out data/qwen4/expert_prior.bin

The prompts are bench/profile_corpus.json (code, chat, maths, science, tools, six languages) and questions about
files of this repository, so nothing in the result comes from a user. Needs the `tokenizers` package and numpy.

Qwen3.8-Flash-Next's file (48 x 512) comes from the ranking the other engine starts with, data/expert-profile.bin: the
n-th expert of that list gets exp(-n / 7260), scaled so that a layer adds up to 10 on average.

    python tools/expert_prior.py from-profile data/expert-profile.bin --out data/qwen3.8/expert_prior.bin
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAYERS, EXPERTS, TOPK = 40, 256, 8
ASK = ("Find the bugs in this file and fix them.", "Explain what this file does.", "Write unit tests for this file.",
       "Refactor this file so that it is easier to read.", "Add error handling where it is missing.")


def prompts(a):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    texts = [x["p"] for x in json.loads((ROOT / "bench/profile_corpus.json").read_text(encoding="utf-8"))]
    rnd = random.Random(0)
    for ext, n in (("py", 14), ("cpp", 8), ("hpp", 4), ("cu", 4), ("ts", 6), ("tsx", 6), ("mjs", 4), ("md", 6), ("sh", 2)):
        files = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "*." + ext], text=True).split("\n")
        files = [f for f in files if f and (ROOT / f).stat().st_size > 2000]
        for f in rnd.sample(files, min(n, len(files))):
            body = (ROOT / f).read_text(encoding="utf-8", errors="ignore")[:12000]
            texts.append(f"{rnd.choice(ASK)}\n\n{f}:\n```\n{body}\n```")
    with open(a.out, "w") as out:
        for i, t in enumerate(texts):
            think = "<think>\n" if i % 2 else "<think>\n\n</think>\n\n"
            s = f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n{think}"
            out.write(",".join(map(str, tok.encode(s, add_special_tokens=False).ids)) + "\n")
    print(f"{len(texts)} prompts")


def make(a):
    import numpy as np
    c = sum(np.fromfile(p, dtype=np.int32).reshape(-1, LAYERS + 1, EXPERTS)[:, :LAYERS].sum(0).astype(np.float64)
            for p in a.stats)
    total = c.sum(1)
    if total.min() <= 0 or total.max() != total.min():
        raise SystemExit(f"the layers counted different numbers of tokens ({total.min():.0f} .. {total.max():.0f})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    (c / total[0] * TOPK).astype(np.float32).tofile(a.out)
    print(f"{total[0] / TOPK:.0f} tokens; {(c == 0).sum()} of {c.size} experts never used")


def from_profile(a):
    import numpy as np
    raw = Path(a.profile).read_bytes()
    layers, experts, n = np.frombuffer(raw[8:20], dtype="<u4")
    pairs = np.frombuffer(raw[24:24 + 4 * int(n)], dtype="<u2").reshape(-1, 2).astype(np.int64)
    slot = pairs[:, 0] * int(experts) + pairs[:, 1]
    if raw[:4] != b"STRP" or n != layers * experts or len(set(slot.tolist())) != n:
        raise SystemExit("not a ranking of all experts")
    weight = np.exp(-np.arange(int(n)) / 7260)
    out = np.zeros(int(n))
    out[slot] = weight * (10 * int(layers) / weight.sum())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.astype("<f4").tofile(a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    m = sub.add_parser("make")
    m.add_argument("stats", nargs="+")
    m.add_argument("--out", required=True)
    f = sub.add_parser("from-profile")
    f.add_argument("profile")
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prompts": prompts, "make": make, "from-profile": from_profile}[a.cmd](a)


if __name__ == "__main__":
    main()
