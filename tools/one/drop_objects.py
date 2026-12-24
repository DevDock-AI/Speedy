#!/usr/bin/env python3
"""tools/one/drop_objects.py PART_DIR PART.part.o - free the disk of a finished engine part (engines/one, -DSPEEDY_ONE_DROP_OBJECTS=ON).

Deletes the part's object files, static libraries and CUDA intermediates. The final link needs only PART.part.o and PART.part.o.link; the next
build of this folder compiles the part again."""
import os
import sys

DROP = (".o", ".a", ".fatbin", ".cubin", ".ii", ".ptx")


def drop(folder: str, part: str) -> int:
    part = os.path.realpath(part)
    if not all(os.path.isfile(p) and os.path.getsize(p) for p in (part, part + ".link")):
        raise SystemExit(f"{part} is not finished: nothing deleted")
    freed = 0
    for d, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(d, f)
            if f.endswith(DROP) and not f.endswith(".part.o") and not os.path.islink(p):
                freed += os.path.getsize(p)
                os.unlink(p)
    return freed


if __name__ == "__main__":
    print(f"{os.path.basename(sys.argv[1])}: {drop(*sys.argv[1:3]) / 1e6:.0f} MB of object files deleted")
