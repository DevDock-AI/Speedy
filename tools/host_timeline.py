#!/usr/bin/env python3
"""Where the milliseconds of a written step go, from the engine's own time stamps (SPEEDY_FC_HOST_TIMELINE=<file>, host_experts.hpp).

    python tools/host_timeline.py FILE [--layers]

Every time is a mean per step. The card's stamps lie between its kernels: a part ends where the next begins, so the parts of the first table
add up to the step. "card's part" is what the card computes itself of a layer's experts: groups in its memory and groups it reads
over the link; the two are told apart by a fit over all layers. The workers' clock is laid over the card's per step, to a few us.
"""
import argparse
import struct
import sys

RECORD = struct.Struct("<4Q3iII4x2iIi4q6i")
MARKS = 63


def read(path, bare=False):
    """[{layer: record}], a step each; only steps with all of their marks. bare: instead the steps without a mark per layer (the workers took no
    part: more rows than they take, as after a text lookup). A record: a dict of the fields"""
    names = ("begin post own end jobs missed taken number stamp".split())
    steps, now, last = [], {}, None
    data = open(path, "rb").read()
    for at in range(0, len(data) // RECORD.size * RECORD.size, RECORD.size):
        v = RECORD.unpack_from(data, at)
        r = dict(zip(names, v[:9]))
        r["layer"], r["groups"] = v[9], v[12]
        r["laps"] = v[13:17]
        r["pool"] = v[13:17] if r["taken"] and v[11] == r["number"] else None
        now.setdefault(r["stamp"], {})
        if r["layer"] in now[r["stamp"]]:  # the stamp came round again
            steps.append(now.pop(r["stamp"]))
            now[r["stamp"]] = {}
        now[r["stamp"]][r["layer"]] = r
    steps += now.values()
    steps = [s for s in steps if MARKS in s and (len(s) > 1) != bare]
    # records of one step only: all between its first and last mark
    good = [s for s in steps if all(s[MARKS]["begin"] <= r["post"] <= r["end"] <= s[MARKS]["end"] for r in s.values())]
    return sorted(good, key=lambda s: s[MARKS]["begin"])


def fit(rows):
    """least squares of y on (1, a, b)"""
    n = [[0.0] * 4 for _ in range(3)]
    for a, b, y in rows:
        x = (1.0, a, b)
        for i in range(3):
            for j in range(3):
                n[i][j] += x[i] * x[j]
            n[i][3] += x[i] * y
    for i in range(3):
        p = max(range(i, 3), key=lambda k: abs(n[k][i]))
        n[i], n[p] = n[p], n[i]
        if abs(n[i][i]) < 1e-9:
            return None
        for k in range(3):
            if k != i:
                f = n[k][i] / n[i][i]
                n[k] = [u - f * w for u, w in zip(n[k], n[i])]
    return [n[i][3] / n[i][i] for i in range(3)]


def summary(steps):
    out = {}
    add = lambda k, v: out.__setitem__(k, out.get(k, 0.0) + v / len(steps) / 1e3)
    rows, layers = [], {}
    for s in steps:
        m = s[MARKS]
        own = sorted((r for k, r in s.items() if k != MARKS), key=lambda r: r["begin"])
        before = m["begin"]
        for r in own:
            wait = r["end"] - r["own"]
            add("attention, streams, all between two layers' experts", r["begin"] - before)
            add("router, job list, post", r["post"] - r["begin"])
            add("card's part of the experts", r["own"] - r["post"])
            add("wait for the workers", wait)
            before = r["end"]
            stay = r["missed"] - r["taken"]
            rows.append((r["jobs"] - r["missed"], stay, (r["own"] - r["post"]) / 1e3))
            y = layers.setdefault(r["layer"], [0, 0, 0, 0, 0, 0])
            for i, v in enumerate((1, r["missed"], r["taken"], (r["own"] - r["post"]) / 1e3, wait / 1e3, r["jobs"])):
                y[i] += v
        add("sums of the last layer, end of the layers", m["post"] - before)
        add("output head, token", m["own"] - m["post"])
        add("drafts", m["end"] - m["own"])
        # the workers' clock: an answer is not seen before it was given, a post not before it was made
        h = [r for r in own if r["pool"]]
        if not h:
            continue
        low, high = max(r["pool"][3] - r["end"] for r in h), min(r["pool"][0] - r["post"] for r in h)
        off = (low + high) / 2
        for r in h:
            seen, ready, up, done = (t - off for t in r["pool"])
            add("w: post until seen", seen - r["post"])
            add("w: rows to whole numbers, pieces cut", ready - seen)
            add("w: gate and up", up - ready)
            add("w: down", done - up)
            add("w: done until the card saw it", max(0, r["end"] - done) if r["end"] - r["own"] > 500 else 0)
            add("w: idle while the card still computes", max(0, r["own"] - done))
    # the laps in a step's record: 0, 1 (its end seen, the next launch entered), but 2, 3 (bookkeeping done, launched) are its own
    def offset(s):
        h = [r for k, r in s.items() if k != MARKS and r["pool"]]
        return (max(r["pool"][3] - r["end"] for r in h) + min(r["pool"][0] - r["post"] for r in h)) / 2 if h else None
    between = {}
    for a, b in zip(steps, steps[1:]):
        of, x, y = offset(b), a[MARKS]["laps"], b[MARKS]["laps"]
        if of is None or not x[1] or not 0 <= b[MARKS]["begin"] - a[MARKS]["end"] < 5e6:
            continue
        for name, v in (("bookkeeping of the cache", y[2] - x[1]), ("launch", y[3] - y[2]), ("launched until the card starts", b[MARKS]["begin"] - (y[3] - of))):
            between.setdefault(name, []).append(v)
    for name, d in between.items():
        out["g: " + name] = sorted(d)[len(d) // 2] / 1e3
    gaps = [b[MARKS]["begin"] - a[MARKS]["end"] for a, b in zip(steps, steps[1:])]
    gaps = sorted(g for g in gaps if 0 <= g < 5e6)
    return out, rows, layers, gaps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--layers", action="store_true", help="a line per layer too")
    a = p.parse_args()
    steps = read(a.file)
    if not steps:
        sys.exit("no whole step in the file")
    out, rows, layers, gaps = summary(steps)
    long = [(s[MARKS]["end"] - s[MARKS]["begin"]) / 1e6 for s in read(a.file, bare=True)]
    whole = sum(s[MARKS]["end"] - s[MARKS]["begin"] for s in steps) / len(steps) / 1e6
    n = len(steps)
    missed, taken, jobs = (sum(r[k] for s in steps for l, r in s.items() if l != MARKS) / n for k in ("missed", "taken", "jobs"))
    print(f"{n} steps, {whole:.2f} ms each, {sum(gaps) / max(1, len(gaps)) / 1e6:.2f} ms between two (median {gaps[len(gaps) // 2] / 1e6 if gaps else 0:.2f}); "
          f"groups a step: {jobs:.0f}, not on the card {missed:.0f}, by the workers {taken:.0f}")
    if long:
        print(f"besides {len(long)} steps without the workers (more than 8 rows), not in the numbers below: {sum(long) / len(long):.1f} ms each, "
              f"{sum(long) / (sum(long) + whole * n):.1%} of all step time")
    for k, v in out.items():
        if not k.startswith(("w: ", "g: ")):
            print(f"  {v / 1e3:7.3f} ms  {k}")
    for k, v in out.items():
        if k.startswith("g: "):
            print(f"  {v / 1e3:7.3f} ms  between two steps (median): {k[3:]}")
    f = fit(rows)
    if f:
        print(f"  the card's part of a layer = {f[0]:.1f} us + {f[1]:.2f} us per group in its memory + {f[2]:.2f} us per group over the link")
    work = sum(v for k, v in out.items() if k in ("w: rows to whole numbers, pieces cut", "w: gate and up", "w: down"))
    print("the workers, in the same time" + (f": {work / max(1, taken):.1f} us per group" if taken else ""))
    for k, v in out.items():
        if k.startswith("w: "):
            print(f"  {v / 1e3:7.3f} ms  {k[3:]}")
    if a.layers:
        print("layer  groups  missed  workers  card us  wait us")
        for l, (c, m, t, o, w, j) in sorted(layers.items()):
            print(f"{l:5} {j / c:7.1f} {m / c:7.1f} {t / c:8.1f} {o / c:8.0f} {w / c:8.0f}")


if __name__ == "__main__":
    main()
