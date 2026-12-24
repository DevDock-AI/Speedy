"""The one-engine link (tools/one/final_link.py): only the picked part's static initializers run.  Host tools only."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++") and shutil.which("objcopy"), "needs GNU tools")
class OneLink(unittest.TestCase):
    def test_every_part_of_the_program_is_lazy(self):
        with open(os.path.join(ROOT, "engines", "one", "CMakeLists.txt"), encoding="utf-8") as f:
            parts = next(l for l in f if l.startswith("set(_parts ")).strip()[len("set(_parts "):-1].split()
        with open(os.path.join(ROOT, "src", "program", "one_main.cpp"), encoding="utf-8") as f:
            main = f.read()
        for p in parts:
            self.assertIn("SPEEDY_LAZY_PART(%s)" % p, main)
            self.assertIn("SPEEDY_RUN_PART(%s," % p, main)
        self.assertNotIn("return speedy_entry_", main)   # an entry without its initializers would run on unset objects

    def test_drop_objects(self):
        sys.path.insert(0, os.path.join(ROOT, "tools", "one"))
        import drop_objects
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "CMakeFiles", "x.dir"))
            part, obj = os.path.join(d, "speedy.part.o"), os.path.join(d, "CMakeFiles", "x.dir", "a.cu.o")
            for f in (part, obj, os.path.join(d, "libx.a"), os.path.join(d, "libkq.so")):
                with open(f, "w", encoding="utf-8") as h:
                    h.write("x")
            with self.assertRaises(SystemExit):              # not linked yet: everything stays
                drop_objects.drop(d, part)
            self.assertTrue(os.path.exists(obj))
            with open(part + ".link", "w", encoding="utf-8") as h:
                h.write("-lm")
            self.assertEqual(drop_objects.drop(d, part), 2)
            self.assertEqual(sorted(os.listdir(d)), ["CMakeFiles", "libkq.so", "speedy.part.o", "speedy.part.o.link"])

    def test_two_parts_of_the_same_file_name(self):
        with tempfile.TemporaryDirectory() as d:
            objs = []
            for p in ("a", "b"):
                os.mkdir(os.path.join(d, "part-" + p))
                src, obj = os.path.join(d, p + ".cpp"), os.path.join(d, "part-" + p, "speedy.part.o")
                with open(src, "w") as f:
                    f.write('#include <cstdio>\nnamespace { struct S { S() { std::puts("init %s"); } } s; }\nextern "C" int entry_%s() { return 0; }\n' % (p, p))
                subprocess.run(["g++", "-fPIE", "-c", src, "-o", obj], check=True)
                open(obj + ".link", "w").close()
                objs.append(obj)
            src = os.path.join(d, "main.cpp")
            with open(src, "w") as f:
                f.write('using F = void (*)(int, char**, char**);\nextern "C" F __start_speedy_lazy_init_b[], __stop_speedy_lazy_init_b[];\n'
                        'extern "C" int entry_a(); extern "C" int entry_b();\n'
                        'int main(int c, char** v) { for (F* f = __start_speedy_lazy_init_b; f != __stop_speedy_lazy_init_b; ++f) (*f)(c, v, nullptr); return c > 5 ? entry_a() : entry_b(); }\n')
            subprocess.run(["g++", "-fPIE", "-c", src, "-o", os.path.join(d, "main.o")], check=True)
            out = os.path.join(d, "prog")
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "one", "final_link.py"), "--cxx", "g++", "--out", out, "--objcopy", "objcopy",
                            "--lazy-init", "part-a/speedy.part.o=a", "--lazy-init", "part-b/speedy.part.o=b", os.path.join(d, "main.o"), "--"] + objs, check=True)
            self.assertEqual(subprocess.run([out], check=True, capture_output=True, text=True).stdout, "init b\n")

    def test_a_part_without_a_card_type_that_was_asked_for(self):
        with tempfile.TemporaryDirectory() as d:
            obj, tool, out = (os.path.join(d, n) for n in ("a.part.o", "cuobjdump", "prog"))
            with open(os.path.join(d, "a.cpp"), "w") as f:
                f.write("int main() { return 0; }\n")
            subprocess.run(["g++", "-c", os.path.join(d, "a.cpp"), "-o", obj], check=True)
            open(obj + ".link", "w").close()
            with open(tool, "w") as f:
                f.write("#!/bin/sh\necho 'ELF file 1: a.sm_89.cubin'\n")
            os.chmod(tool, 0o755)

            def link(archs):
                return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "one", "final_link.py"), "--cxx", "g++", "--out", out, "--cuobjdump", tool,
                                       "--archs", archs, os.path.join(d, "a.part.o"), "--", obj], capture_output=True, text=True)
            r = link("89|120")                                # was linked without a word and died on the RTX 50 card
            self.assertIn("a.part.o: no kernels for 120", r.stderr)
            self.assertFalse(os.path.exists(out))
            for archs in ("89", "89-real", "89|120-virtual", "native"):
                self.assertNotIn("no kernels", link(archs).stderr, archs)


if __name__ == "__main__":
    unittest.main()
