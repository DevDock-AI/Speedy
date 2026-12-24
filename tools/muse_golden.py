"""tools/muse_golden.py OUT.json: chats and what the model's own tokenizer class (transformers' apply_chat_template) writes for them, for serve/test_muse.py.
Needs transformers with Muse; MUSE_DIR: the model's folder.  The date is left out, as the server does."""
import hashlib
import json
import os
import random
import sys

from transformers import AutoTokenizer

M = os.environ["MUSE_DIR"] + "/INT4"     # the model's folder
T = [{"type": "function", "function": {"name": n, "description": d, "parameters": p}} for n, d, p in (
    ("read_file", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
    ("run", 'Run "a command" <now>', {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}, "env": {"type": "object"}}, "additionalProperties": True}),
    ("now", "", {}))]
rng = random.Random(3)
WORDS = ["Grüße", "line\nbreak", "  spaces  ", "<|eot|>", "a < b && c > d", "日本語", '"quoted"', "```py\nx = 1\n```", "<image>", "reasoning effort", "tab\there", "emoji-free"]


def words(n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


rows = []
tok = AutoTokenizer.from_pretrained(M)
for i in range(24):
    ms = [{"role": rng.choice(["system", "developer"]), "content": words(6)}] if i % 3 else []
    tools = T[:i % 4] if i % 4 else None
    for turn in range(1 + i % 5):
        ms.append({"role": "user", "content": words(5) if i % 2 else [{"type": "text", "text": words(3)}, {"type": "text", "text": words(2)}]})
        if turn == i % 5:
            break
        a = {"role": "assistant", "content": words(4)}
        if turn % 2 == 0:
            a["reasoning_content"] = words(5)
        if tools and turn % 3 != 2:
            a["tool_calls"] = [{"id": f"c{turn}{k}", "type": "function", "function": {"name": t["function"]["name"], "arguments": {
                "path": words(2), "timeout": rng.randint(0, 9), "flag": bool(k), "none": None, "env": {"A": [1, words(1)]}, "x": 1.5}}} for k, t in enumerate(tools)]
            if turn % 2:
                a["content"] = ""
        ms.append(a)
        ms += [{"role": "tool", "tool_call_id": c["id"], "content": words(4)} for c in a.get("tool_calls", [])]
    effort = ["low", "medium", "high", "xhigh"][i % 4]
    text = tok.apply_chat_template(ms, tools=tools, add_generation_prompt=True, tokenize=False, reasoning_effort=effort, current_date="")
    rows.append({"name": f"chat{i}", "messages": ms, "tools": tools, "effort": effort, "chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()})
json.dump(rows, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(len(rows), "chats")
