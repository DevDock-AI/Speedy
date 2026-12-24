#!/usr/bin/env python3
"""Conversations of the fast core: rewinding, parking, eviction, restart.  Needs the cards.

    conversation_test.py --record FILE -- speedy-fastcore --serve --model ... [options]
    conversation_test.py --check  FILE -- speedy-fastcore --serve --model ... [options]

Every case is one greedy request.  Where a reply starts again (RESUME) and which tokens follow must be what the recorded
program gave; some rules are also checked without a record.  --dir: a folder for conversation files, emptied first
(the restart cases run only with it).  SPEEDY_FC_KV_ARCHIVE_GB=1 in the second part makes parked conversations leave.
"""
import argparse, json, os, queue, random, shutil, subprocess, sys, threading, time

START, END, NL, ROLE = 248045, 248046, 198, {"system": 8678, "user": 846, "assistant": 74455}
ANSWER = [START, ROLE["assistant"], NL, 248068, 271, 248069, 271]     # thinking closed
failed = []


def text(seed, n):   # a made-up text: few different words, so that replies are not noise
    r = random.Random(seed)
    words = [r.randrange(1000, 20000) for _ in range(60)]
    return [r.choice(words) for _ in range(n)]


def msg(role, body):
    return [START, ROLE[role], NL] + body + [END, NL]


class Engine:
    def __init__(self, cmd, env, log):
        self.lines = queue.Queue()
        self.p = subprocess.Popen(cmd, env={**os.environ, **env}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        while not self._line(900).startswith("READY"):
            pass

    def _read(self):
        for l in self.p.stdout:
            self.lines.put(l.rstrip("\n"))
        self.lines.put(None)

    def _line(self, wait=300):
        l = self.lines.get(timeout=wait)
        if l is None:
            raise SystemExit(f"the engine ended, code {self.p.wait()}")
        return l

    def send(self, l):
        self.p.stdin.write(l + "\n")
        self.p.stdin.flush()

    def ask(self, ids, n=32, keys="", stop_prompt=0, stop_reply=0):
        self.send(f"GEN {n} {keys}{' ' if keys else ''}{','.join(map(str, ids))}")
        o, stopped = {"resume": None, "tok": []}, False
        while True:
            l = self._line()
            f = l.split()
            if l.startswith("RESUME"):
                o["resume"] = int(f[1])
            elif l.startswith("T "):
                o["tok"].append(int(f[1]))
            elif l.startswith("ERR"):
                raise SystemExit(l)
            elif l.startswith("DONE"):
                o["finish"] = f[5]
                return o
            if not stopped and ((stop_prompt and l.startswith("PP") and int(f[1]) >= stop_prompt) or (stop_reply and len(o["tok"]) >= stop_reply)):
                stopped = True
                self.send("STOP")

    def quit(self):
        self.send("QUIT")
        try:
            self.p.wait(120)
        except subprocess.TimeoutExpired:
            self.p.kill()
            raise SystemExit("the engine did not end")


class Run:
    def __init__(self, engine):
        self.e, self.out = engine, {}

    def ask(self, name, ids, want=None, stopped=False, **k):
        """want: (lowest, highest) allowed start position.  stopped: how far it came depends on the moment, not recorded"""
        o = self.e.ask(ids, **k)
        self.out[name] = {"resume": o["resume"]} if stopped else o
        if want and not want[0] <= (o["resume"] or 0) <= want[1]:
            failed.append(name)
            print(f"WRONG  {name}: starts again at {o['resume']}, expected {want[0]} to {want[1]}")
        print(f"       {name}: {len(ids)} tokens, from {o['resume']}, reply {len(o['tok'])}", flush=True)
        return o["tok"]


def reply(ids, tok):
    return ids + tok + ([] if tok and tok[-1] == END else [END]) + [NL]


def rewind_and_park(r):
    system = msg("system", text(1, 2000))
    s = len(system)
    ask = lambda seed, n: msg("user", text(seed, n)) + ANSWER
    a1 = system + ask(2, 5000)
    ra1 = r.ask("first turn", a1, (0, 0))
    a2 = reply(a1, ra1) + ask(3, 400)
    ra2 = r.ask("second turn goes on", a2, (len(a1), len(a2)))
    a3 = reply(a2, ra2) + ask(4, 9000)
    ra3 = r.ask("third turn, long", a3, (len(a2), len(a3)))
    a4 = reply(a3, ra3) + ask(5, 300)
    r.ask("fourth turn", a4, (len(a3), len(a4)))
    # rewinds: the client sends less or something else than what was computed
    r.ask("the same prompt again", a4, (len(a3) - 600, len(a4)))
    r.ask("last user message changed", reply(a3, ra3) + ask(6, 300), (len(a3) - 600, len(a4)))
    r.ask("last reply changed", a3 + text(7, 20) + [END, NL] + ask(5, 300), (s, len(a3)))
    r.ask("an early message changed", system + ask(8, 5000), (s - 64, s + 64))
    r.ask("a longer reply is cut", reply(a1, ra1[:10]) + ask(3, 400), (s - 64, len(a1) + 10))
    r.ask("changed inside the system prompt", system[:1000] + text(9, 1000) + [END, NL] + ask(2, 800), (0, 1000))
    r.ask("one token", [START], (0, 0))
    # parking: one seat, so every change of conversation parks the other one
    b1 = system + ask(20, 4000)
    rb = r.ask("B starts after the same system prompt", b1, (s - 64, s + 64))
    r.ask("back to A", a4, (len(a3) - 600, len(a4)))
    r.ask("back to B", reply(b1, rb) + ask(21, 200), (len(b1) - 64, len(b1) + 64))
    r.ask("one-shot", system + ask(30, 3000), (s - 64, s + 64), keys="ckpt=0")
    r.ask("the one-shot left nothing", system + ask(30, 3000), (s - 64, s + 64), keys="ckpt=0")
    doc = [START, ROLE["user"], NL] + text(40, 5000)   # its first token is the "one token" prompt above
    r.ask("pinned document", doc + text(41, 200) + [END, NL] + ANSWER, (0, 1), keys=f"pin={len(doc)}")
    r.ask("pinned document, other question", doc + text(42, 200) + [END, NL] + ANSWER, (len(doc), len(doc)), keys=f"pin={len(doc)}")
    # stops
    long = system + ask(50, 30000)
    r.ask("stopped in the prompt", long, (s - 64, s + 64), stop_prompt=10000, stopped=True)
    r.ask("A after the stop", a4, (len(a3) - 600, len(a4)))
    r.ask("stopped in the reply", system + ask(51, 700), (s - 64, s + 64), n=800, stop_reply=15, stopped=True)
    r.ask("A after the second stop", a4, (len(a3) - 600, len(a4)))
    r.ask("sampled", a4, keys="temperature=0.7 top_p=0.95 top_k=20 seed=7")
    if r.out["the same prompt again"]["tok"] != r.out["A after the second stop"]["tok"] and \
            r.out["the same prompt again"]["resume"] == r.out["A after the second stop"]["resume"]:
        failed.append("same start, same prompt, other reply")


def eviction(r):   # little room for parked conversations
    system = msg("system", text(1, 2000))
    p = [system + msg("user", text(100 + i, 14000)) + ANSWER for i in range(8)]
    for i, x in enumerate(p):
        r.ask(f"conversation {i + 1} of 8", x, n=16)
    for i in (7, 6, 0, 1):
        r.ask(f"back to conversation {i + 1}", p[i], n=16)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--record")
    g.add_argument("--check")
    a.add_argument("--dir", default="")
    a.add_argument("--log", default=os.devnull)
    a.add_argument("cmd", nargs=argparse.REMAINDER)
    o = a.parse_args()
    cmd = o.cmd[1:] if o.cmd[:1] == ["--"] else o.cmd
    out, log = {}, open(o.log, "w")
    if o.dir:
        shutil.rmtree(o.dir, ignore_errors=True)
        os.makedirs(o.dir)
    e = Engine(cmd, {}, log)
    r = Run(e)
    rewind_and_park(r)
    out["rewind and park"] = r.out
    e.quit()
    e = Engine(cmd, {"SPEEDY_FC_KV_ARCHIVE_GB": "1"}, log)
    r = Run(e)
    eviction(r)
    out["eviction"] = r.out
    e.quit()
    if o.dir:
        files = cmd + ["--conversation-disk", o.dir]
        x = msg("system", text(1, 2000)) + msg("user", text(200, 9000)) + ANSWER
        e = Engine(files, {}, log)
        r = Run(e)
        t = r.ask("before the restart", x)
        e.quit()
        open(os.path.join(o.dir, "left.qfk.part"), "w").close()
        e = Engine(files, {}, log)
        r.e = e
        r.ask("after the restart", reply(x, t) + msg("user", text(201, 200)) + ANSWER, (len(x) - 64, len(x) + 64))
        if os.path.exists(os.path.join(o.dir, "left.qfk.part")):
            failed.append("an unfinished file is still there after the start")
        e.quit()
        out["restart"] = r.out
    if o.record:
        json.dump(out, open(o.record, "w"), indent=0)
    else:
        old = json.load(open(o.check))
        for part, cases in out.items():
            for name, got in cases.items():
                was = old.get(part, {}).get(name)
                if got != was:
                    failed.append(f"{part}: {name}")
                    n = 0 if not was else next((i for i, (p, q) in enumerate(zip(got.get("tok", []), was.get("tok", []))) if p != q), -1)
                    print(f"OTHER  {part}: {name}: start {was and was['resume']} -> {got['resume']}, first other token {n}")
    print("conversation_test:", "FAILED: " + "; ".join(failed) if failed else "ok")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
