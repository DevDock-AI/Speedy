#!/usr/bin/env python3
"""How much of the fast core still equals another source tree, for the kernels and the rest separately.

  fastcore_similarity.py OTHER_TREE [--root REPO] [--files] [--long]

L1  code lines that also occur in the other tree (no comments, no blank lines, spaces squeezed)
L2  the same with every identifier replaced by one token, so that renaming does not help
L3  longest run of consecutive L2-equal lines inside one function; share of functions with a run over 30 lines
L4  comment lines that also occur in the other tree
Lines without a letter or digit ("}", ");") count nowhere: they are equal in any two programs.
--files: one line per file; --long: the functions with a run over 30 lines."""
import argparse, os, re, sys

EXT = ('.cu', '.cuh', '.cpp', '.h', '.hpp')
DIRS = ('src/fastcore', 'include/speedy/fastcore')
KEYWORDS = set('''if else for while do switch case default break continue return goto const constexpr static inline extern
int unsigned signed long short char bool float double void auto struct class enum union namespace using typedef template
typename public private protected virtual override operator new delete sizeof true false nullptr this try catch throw
__global__ __device__ __host__ __forceinline__ __shared__ __constant__ __restrict__ volatile asm'''.split())
TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])+\'|\n|[^\n]', re.S)


def is_kernel(path):
    name = os.path.basename(path)
    return '/kernels/' in path or name.startswith('kernels_') or name in ('prompt_kernels.cuh', 'core_kernels.cuh')


def split(text):
    """(line number, code) and comment lines of a file."""
    code, comments, line, number = [], [], [], 1

    def end():
        s = re.sub(r'\s+', ' ', ''.join(line)).strip()
        if re.search(r'\w', s):
            code.append((number, s))
        line.clear()

    text = re.sub(r"(?<=\d)'(?=\d)", '', text)
    for m in TOKEN.finditer(text):
        t = m.group()
        if t == '\n':
            end()
            number += 1
        elif t.startswith(('//', '/*')):
            for k, part in enumerate(t.split('\n')):
                c = re.sub(r'\s+', ' ', part).strip(' /*')
                if re.search(r'\w{2}', c):
                    comments.append(c)
                if k:
                    end()
                    number += 1
        else:
            line.append(t)
    end()
    return code, comments


def anonymous(s):
    s = re.sub(r'"(?:\\.|[^"\\])*"', '"', s)
    return re.sub(r'[A-Za-z_]\w*', lambda m: m.group() if m.group() in KEYWORDS else '$', s)


def functions(text):
    """(first line, last line, name) of every outermost body that follows a ')' - namespaces and classes are looked into."""
    clean = re.sub(r"(?<=\d)'(?=\d)", '', text)
    clean = TOKEN.sub(lambda m: m.group() if len(m.group()) == 1 else re.sub(r'[^\n]', ' ', m.group()), clean)
    out, stack, line, head = [], [], 1, ''
    for c in clean:
        if c == '\n':
            line += 1
        if c == '{':
            inside = any(k for k, _, _ in stack)
            sig = re.search(r'([~\w:]+)\s*\([^;]*\)[^;(){}=]*(?::[^;]*)?$', head, re.S)
            stack.append((bool(sig) and not inside, line, sig.group(1) if sig else ''))
            head = ''
        elif c == '}':
            if stack:
                is_function, first, name = stack.pop()
                if is_function:
                    out.append((first, line, name))
            head = ''
        elif c == ';':
            head = ''
        else:
            head += c
    return out


def files(root):
    for folder, _, names in os.walk(root):
        for n in sorted(names):
            if n.endswith(EXT):
                yield os.path.join(folder, n)


def read(path):
    with open(path, errors='replace') as f:
        return f.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('other')
    ap.add_argument('--root', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    ap.add_argument('--files', action='store_true')
    ap.add_argument('--long', action='store_true')
    a = ap.parse_args()
    lines, shapes, notes = set(), set(), set()
    for p in files(a.other):
        code, comments = split(read(p))
        lines.update(s for _, s in code)
        shapes.update(anonymous(s) for _, s in code)
        notes.update(comments)
    if not lines:
        sys.exit('no source files in ' + a.other)
    total = {'kernels': [0] * 8, 'rest': [0] * 8}
    for d in DIRS:
        for p in files(os.path.join(a.root, d)):
            text = read(p)
            code, comments = split(text)
            same = {n: anonymous(s) in shapes for n, s in code}
            numbers = sorted(same)
            longest = count = over = 0
            for first, last, name in functions(text):
                run = best = 0
                for n in numbers:
                    if first < n <= last:
                        run = run + 1 if same[n] else 0
                        best = max(best, run)
                count += 1
                over += best > 30
                longest = max(longest, best)
                if a.long and best > 30:
                    print(f'  {best:5} lines  {os.path.relpath(p, a.root)}:{first} {name}')
            v = [len(code), sum(s in lines for _, s in code), sum(same.values()), len(comments), sum(c in notes for c in comments), count, over]
            t = total['kernels' if is_kernel(p) else 'rest']
            for i, x in enumerate(v):
                t[i] += x
            t[7] = max(t[7], longest)
            if a.files:
                show(os.path.relpath(p, a.root), v + [longest])
    show('kernels', total['kernels'])
    show('rest', total['rest'])
    show('all', [x + y for x, y in zip(total['kernels'][:7], total['rest'][:7])] + [max(total['kernels'][7], total['rest'][7])])


def show(name, v):
    pct = lambda x, n: f'{100.0 * x / n:5.1f} %' if n else '    -  '
    print(f'{name:44} code {v[0]:6}  L1 {pct(v[1], v[0])}  L2 {pct(v[2], v[0])}  L3 longest {v[7]:4}, over 30: {v[6]:4} of {v[5]:4} functions'
          f'  comments {v[3]:5}  L4 {pct(v[4], v[3])}')


if __name__ == '__main__':
    main()
