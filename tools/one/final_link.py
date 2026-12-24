#!/usr/bin/env python3
"""Final link of the one-engine speedy (engines/one/CMakeLists.txt).

final_link.py --cxx CXX --out OUT [--alias NAME ...] [--objcopy OBJCOPY --lazy-init PART=TAG ...]
              [--cuobjdump CUOBJDUMP --archs "89|120"] <dispatcher objects> -- <part.o files>

Links the dispatcher with every part, adding the shared libraries / system flags each part recorded in <part>.link
(tools/one/part_link.py), each once, in first-seen order.  --alias makes a symlink beside OUT (speedy-inkling: the serve
layer recognises the Inkling engine by its program name).
--lazy-init PART=TAG: the static initializers of the part file whose path ends in PART do not run at program start: its
.init_array becomes the section speedy_lazy_init_TAG (a copy of the part, beside OUT), which one_main.cpp runs only when
it picks that part.  So a part's CUDA kernel registrations, environment reads and static objects cost nothing in a
process that runs another engine (with CUDA_MODULE_LOADING=EAGER, a registered module is loaded into every GPU context).
--archs: the card types asked for (CMAKE_CUDA_ARCHITECTURES, "|" between them).  Every part must hold kernels for each of them, else
the link stops: such a program would start on one card and die on another.
"""
import os
import re
import subprocess
import sys


def missing_archs(cuobjdump, archs, part):
    """The card types of "86|89-real" the part file has no compiled kernels for.  "90-virtual" (PTX only), "native" and "all" name none."""
    want = [m[1] for m in (re.fullmatch(r"(\d+)(-real)?", a) for a in archs.split("|")) if m]
    have = subprocess.run([cuobjdump, "--list-elf", part], check=True, capture_output=True, text=True).stdout
    return [a for a in want if not re.search(r"\bsm_" + a + r"\b", have)]


def main(argv):
    cxx = out = cuobjdump = None
    archs = ""
    objcopy = None
    aliases, objs, parts, lazy = [], [], [], {}
    i, seen_sep = 0, False
    while i < len(argv):
        a = argv[i]
        if seen_sep:
            parts.append(a)
        elif a == "--":
            seen_sep = True
        elif a in ("--cxx", "--out", "--alias", "--objcopy", "--lazy-init", "--cuobjdump", "--archs"):
            v = argv[i + 1]
            i += 1
            if a == "--objcopy":
                objcopy = v
            elif a == "--cuobjdump":
                cuobjdump = v
            elif a == "--archs":
                archs = v
            elif a == "--lazy-init":
                k, _, t = v.partition("=")
                lazy[k] = t
            elif a == "--cxx":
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
    lost = {p: m for p in parts if cuobjdump and (m := missing_archs(cuobjdump, archs, p))}
    if lost:
        sys.exit("final_link.py: compiled without a card type that was asked for (" + archs.replace("|", ", ") + "):\n" +
                 "\n".join(f"  {p}: no kernels for {', '.join(m)}" for p, m in lost.items()))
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
    linked = []
    for p in parts:
        key = next((k for k in lazy if ("/" + p.replace(os.sep, "/")).endswith("/" + k)), None)
        tag = lazy.pop(key, None)
        if tag is None:
            linked.append(p)
            continue
        if not objcopy:
            sys.exit("final_link.py: --lazy-init needs --objcopy")
        lz = os.path.join(os.path.dirname(os.path.abspath(out)), tag + ".lazy.o")
        subprocess.run([objcopy, "--rename-section", ".init_array=speedy_lazy_init_" + tag, p, lz], check=True)
        linked.append(lz)
    if lazy:
        sys.exit("final_link.py: --lazy-init: no part file named " + ", ".join(lazy))
    cmd = [cxx, "-o", out + ".tmp"] + objs + linked + flags + tail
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
