#!/usr/bin/env python3
"""The new engine (src/fastcore) includes and builds nothing outside its own folder, except the system, CUDA and the Windows SDK.

  engine_border.py                      every #include and every CMakeLists.txt in the folder, by their text: no compiler needed, and the
                                        parts for Windows are looked at too
  engine_border.py --deps BUILD ...     also what a compiler really read, from ninja's record of finished builds of the engine's parts
  engine_border.py --root DIR           another source tree

"file" includes must be files of the folder; <file> includes must be in the lists below: a new one is a decision, so it is added here by hand.
Exit 1 with a list of what is wrong."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ENGINE = "src/fastcore"
CODE = {".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp", ".inc", ".def"}
# where the engine's build looks for "file" (besides the including file's own folder)
INCLUDE_DIRS = ("", "include", "mistral5", "mistral5_serve", "muse", "muse_serve")
STANDARD = set("""algorithm any array atomic barrier bit bitset cassert cctype cerrno cfloat charconv chrono cinttypes climits cmath compare complex
condition_variable coroutine csetjmp csignal cstdarg cstddef cstdint cstdio cstdlib cstring ctime deque exception filesystem format forward_list
fstream functional future initializer_list iomanip ios iosfwd iostream istream iterator latch limits list locale map memory memory_resource mutex new
numbers numeric optional ostream queue random ranges ratio regex scoped_allocator semaphore set shared_mutex source_location span sstream stack
stdexcept stop_token streambuf string string_view system_error thread tuple type_traits typeindex typeinfo unordered_map unordered_set utility
valarray variant vector version
assert.h ctype.h errno.h float.h inttypes.h limits.h locale.h math.h setjmp.h signal.h stdarg.h stddef.h stdint.h stdio.h stdlib.h string.h time.h
""".split())
SYSTEM = set("""dirent.h dlfcn.h elf.h execinfo.h fcntl.h malloc.h poll.h pthread.h sched.h spawn.h strings.h unistd.h sys/file.h sys/mman.h
sys/stat.h sys/statvfs.h sys/syscall.h sys/sysmacros.h sys/types.h sys/wait.h
arm_neon.h emmintrin.h immintrin.h intrin.h
dxgi1_4.h io.h psapi.h shellapi.h timeapi.h tlhelp32.h windows.h winioctl.h""".split())
CUDA = set("""cublas_v2.h cuda.h cuda_bf16.h cuda_fp16.h cuda_fp8.h cuda_profiler_api.h cuda_runtime.h cudaTypedefs.h""".split())
OPTIONAL = {"w4hw_tune.h"}      # looked for with __has_include: a developer's own trial values, never in the repository
# build files outside the folder that its CMakeLists.txt may name: the link tools of the one-engine program, and a check that is built where the tests are
BUILD_OUTSIDE = {"cmake/one_engine_part.cmake", "tools/one/final_link.py", "tests/fastcore/muse_vision_check.cpp"}

INCLUDE = re.compile(r'^[ \t]*#[ \t]*(?:include|include_next|import)\b[ \t]*(.*)$', re.M)
BLOCK_COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', re.S)
HAS_INCLUDE = re.compile(r'__has_include(?:_next)?\s*\(\s*([<"][^>"]+[>"])')


def inside(path: Path, folder: Path) -> bool:
    return path.resolve().is_relative_to(folder)


def without_comments(text: str) -> str:
    return BLOCK_COMMENT.sub(lambda m: re.sub(r"[^\n]", "", m.group()) if m.group().startswith("/") else m.group(), text)


def code(engine: Path) -> list[str]:
    bad = []
    defines: dict[str, set] = {}        # #include NAME: every value the folder gives NAME is looked at
    for f in engine.rglob("*"):
        if f.suffix in CODE and f.is_file():
            for name, value in re.findall(r'(?m)^[ \t]*#[ \t]*define[ \t]+(\w+)[ \t]+("[^"\n]+"|<[^>\n]+>)', f.read_text(encoding="utf-8", errors="replace")):
                defines.setdefault(name, set()).add((f, value))
    for f in sorted(engine.rglob("*")):
        if f.is_symlink() and not inside(f, engine):
            bad.append(f"{f.relative_to(engine)}: a link out of the folder")
        if f.suffix not in CODE or not f.is_file():
            continue
        text = without_comments(f.read_text(encoding="utf-8", errors="replace"))
        for m in list(INCLUDE.finditer(text)) + list(HAS_INCLUDE.finditer(text)):
            at = f"{f.relative_to(engine)}:{text.count(chr(10), 0, m.start()) + 1}"
            what = m.group(1).strip()
            named = [(f, what)] if what[:1] in ('"', "<") else sorted(defines.get(what.split()[0] if what else "", set()))
            if not named:
                bad.append(f"{at}: include of something that is not a file name: {what}")
            for by, value in named:
                q = re.match(r'"([^"]+)"|<([^>]+)>', value)
                if not q:
                    bad.append(f"{at}: cannot read {value}")
                elif q.group(2):
                    if q.group(2) not in STANDARD | SYSTEM | CUDA:
                        bad.append(f"{at}: <{q.group(2)}> is not in the lists of {Path(__file__).name}")
                elif q.group(1) not in OPTIONAL:
                    name = q.group(1)
                    found = [p for p in [f.parent / name, by.parent / name] + [engine / d / name for d in INCLUDE_DIRS] if p.is_file()]
                    if not found:
                        bad.append(f'{at}: "{name}" is not a file of the engine\'s folder')
                    elif not inside(found[0], engine):
                        bad.append(f'{at}: "{name}" is outside the engine\'s folder')
    return bad


def build_files(root: Path, engine: Path) -> list[str]:
    """Every path in a CMakeLists.txt, with the variables it is made of."""
    bad = []
    for f in sorted(list(engine.rglob("CMakeLists.txt")) + list(engine.rglob("*.cmake"))):
        text = re.sub(r"(?m)(^|\s)#.*$", r"\1", f.read_text(encoding="utf-8"))
        here = f.parent.as_posix()
        known = {"CMAKE_CURRENT_SOURCE_DIR": here, "CMAKE_CURRENT_LIST_DIR": here, "CMAKE_SOURCE_DIR": here, "PROJECT_SOURCE_DIR": here}

        def full(s: str) -> str:
            for _ in range(5):
                s = re.sub(r"\$\{(\w+)\}", lambda m: known.get(m.group(1), m.group(0)), s)
            return s
        for name, value in re.findall(r"(?:get_filename_component|set)\s*\(\s*(\w+)\s+\"?([^\s\")]+)", text):
            if os.path.isabs(full(value)):
                known[name] = Path(os.path.normpath(full(value))).as_posix()
        for word in re.findall(r'[^\s()";]+', text):
            path = full(word)
            if word.startswith(".."):
                path = str(f.parent / word)
            if not os.path.isabs(path) or re.fullmatch(r"/[\w:+-]+", word):      # (/EHsc and the like: options of the Windows compiler)
                continue
            path = Path(os.path.normpath(path))
            if path.is_relative_to(engine) or path == root:      # (the root alone is only the start of a path)
                continue
            rel = Path(os.path.relpath(path, root)).as_posix()
            if rel not in BUILD_OUTSIDE:
                bad.append(f"{f.relative_to(engine)}: names {rel}, which is outside the engine's folder")
    return bad


def read_by_compiler(build: Path, engine: Path, system: list[Path]) -> tuple[list[str], int]:
    out = subprocess.run(["ninja", "-C", str(build), "-t", "deps"], capture_output=True, text=True, check=True).stdout
    files = {line.strip() for line in out.splitlines() if line.startswith("    ")}
    if not files:
        return [f"{build}: no record of a finished build"], 0
    bad = []
    for name in sorted(files):
        p = Path(os.path.normpath(build / name))
        if not any(inside(p, d) for d in [engine, build.resolve()] + system):
            bad.append(f"{build.name}: the compiler read {p}")
    return bad, len(files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--deps", type=Path, nargs="+", default=[], metavar="BUILD")
    ap.add_argument("--system", type=Path, action="append", default=[Path("/usr"), Path("/opt")], help="a further folder of the system or of CUDA (--deps)")
    a = ap.parse_args()
    root = a.root.resolve()
    engine = root / ENGINE
    count = sum(1 for f in engine.rglob("*") if f.suffix in CODE)
    if not count:
        print(f"no source files in {engine}")
        return 1
    bad = code(engine) + build_files(root, engine)
    for b in a.deps:
        more, n = read_by_compiler(b, engine, [s.resolve() for s in a.system])
        bad += more
        print(f"{b}: {n} files read by the compiler")
    for line in bad:
        print("  " + line)
    print(f"engine border: {count} source files, {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
