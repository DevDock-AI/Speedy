#!/usr/bin/env python3
"""Final link of the one-engine strata (engines/one/CMakeLists.txt).

final_link.py --cxx CXX --out OUT [--alias NAME ...] <dispatcher objects> -- <part.o files>

Links the dispatcher with every part, adding the shared libraries / system flags each part recorded in <part>.link
(tools/one/part_link.py), each once, in first-seen order.  --alias makes a symlink beside OUT (strata-inkling: the serve
layer recognises the Inkling engine by its program name).
"""
import os
import subprocess
import sys


def main(argv):
    cxx = out = None
    aliases, objs, parts = [], [], []
    i, seen_sep = 0, False
    while i < len(argv):
        a = argv[i]
        if seen_sep:
            parts.append(a)
        elif a == "--":
            seen_sep = True
        elif a in ("--cxx", "--out", "--alias"):
            v = argv[i + 1]
            i += 1
            if a == "--cxx":
                cxx = v
            elif a == "--out":
                out = v
            else:
                aliases.append(v)
        else:
            objs.append(a)
        i += 1
    if not cxx or not out or not objs or not parts:
        sys.exit("final_link.py: --cxx CXX --out OUT <objects> -- <parts>")
    flags = []
    for p in parts:
        with open(p + ".link") as f:
            for line in f:
                line = line.strip()
                if line and line not in flags:
                    flags.append(line)
    # libraries after every object that needs them; the system ones last
    tail = [f for f in flags if f in ("-pthread", "-lpthread", "-ldl", "-lrt", "-lm")]
    flags = [f for f in flags if f not in tail]
    cmd = [cxx, "-o", out + ".tmp"] + objs + parts + flags + tail
    subprocess.run(cmd, check=True)
    os.replace(out + ".tmp", out)
    for a in aliases:
        link = os.path.join(os.path.dirname(out), a)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.basename(out), link)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
