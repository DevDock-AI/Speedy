#!/usr/bin/env python3
"""Linker launcher for one-engine parts (cmake/one_engine_part.cmake).

CMake runs `part_link.py --entry SYM --objcopy OBJCOPY -- <the program's normal link command>`.  Instead of linking an
executable this makes `<out>` a relocatable object:

  1. ld -r --force-group-allocation <objects> --start-group <static libraries> --end-group
     (only the archive members the program needs, as a normal link would pull; COMDAT groups are dissolved so that the
     final link never merges an inline function or template of one part with the same-named one of another part
     compiled for a different shape)
  2. objcopy --keep-global-symbol=SYM: every defined symbol but the entry becomes local to the part.

Shared libraries, -l / -L / -pthread / -fopenmp and -Wl,-rpath flags (and the system archives under /usr/lib and /lib)
are not linked here: they are written, one per line, to `<out>.link` for the final link (tools/one/final_link.py).
"""
import os
import subprocess
import sys


def main(argv):
    entry = objcopy = None
    i = 0
    while argv[i] != "--":
        if argv[i] == "--entry":
            entry = argv[i + 1]
        elif argv[i] == "--objcopy":
            objcopy = argv[i + 1]
        i += 2
    cmd = argv[i + 1:]
    if not entry or not objcopy or not cmd:
        sys.exit("part_link.py: --entry SYM --objcopy PATH -- <link command>")
    compiler, args = cmd[0], cmd[1:]
    out = None
    objects, archives, link = [], [], []
    j = 0
    while j < len(args):
        a = args[j]
        if a == "-o":
            out = args[j + 1]
            j += 2
            continue
        if a.startswith("@"):
            sys.exit("part_link.py: response files are not supported (" + a + ")")
        sysdir = a.startswith(("/usr/lib", "/lib"))
        if a.endswith((".o", ".obj")):
            objects.append(a)
        elif a.endswith(".a") and not sysdir:
            archives.append(a)
        elif a.endswith(".a") or ".so" in os.path.basename(a) or a.startswith(("-l", "-L", "-Wl,-rpath")) or a in (
                "-pthread", "-fopenmp", "-lpthread"):
            link.append(a)
        elif a.startswith("-Wl,--dependency-file") or a.startswith(("-O", "-g", "-D", "-m", "-f", "-W", "-s")):
            pass   # compile/optimise flags and the dependency file: nothing to link
        else:
            sys.exit("part_link.py: do not know what to do with link argument '" + a + "'")
        j += 1
    if not out or not objects:
        sys.exit("part_link.py: no -o or no objects in the link command")
    ld = subprocess.run([compiler, "-print-prog-name=ld"], capture_output=True, text=True).stdout.strip() or "ld"
    tmp = out + ".r.o"
    subprocess.run([ld, "-r", "--force-group-allocation", "-o", tmp] + objects + ["--start-group"] + archives +
                   ["--end-group"], check=True)
    subprocess.run([objcopy, "--keep-global-symbol=" + entry, tmp, out], check=True)
    os.remove(tmp)
    # the entry has to be there and defined (a part without it would link to nothing)
    # the entry has to be the ONLY global definition left (a GNU-unique 'u' symbol cannot be localised by objcopy and
    # would be merged across parts: the parts are compiled with -fno-gnu-unique, engines/one/CMakeLists.txt)
    nm = subprocess.run(["nm", "-g", "--defined-only", out], capture_output=True, text=True, check=True).stdout
    defs = [line.split() for line in nm.splitlines() if line.strip()]
    others = [d[-1] for d in defs if d[-1] != entry]
    if others:
        sys.exit("part_link.py: %s still has %d global symbol(s) besides %s, e.g. %s (GNU unique? build with -fno-gnu-unique)"
                 % (out, len(others), entry, ", ".join(others[:3])))
    if not any(d[-1] == entry and d[-2] == "T" for d in defs):
        sys.exit("part_link.py: " + out + " does not define the global entry " + entry)
    seen = []
    for a in link:
        if a not in seen:
            seen.append(a)
    with open(out + ".link", "w") as f:
        f.write("\n".join(seen) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
