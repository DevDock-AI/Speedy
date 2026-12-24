"""tools/ci/engine_border.py: the new engine takes nothing from outside its folder, and the check sees it when it does.
python -m unittest tools.test_engine_border"""
import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ci"))
import engine_border as B  # noqa: E402


def check(root: Path) -> tuple:
    out = io.StringIO()
    with mock.patch.object(sys, "argv", ["engine_border.py", "--root", str(root)]), contextlib.redirect_stdout(out):
        return B.main(), out.getvalue()


class Border(unittest.TestCase):
    def test_this_tree(self):
        code, out = check(ROOT)
        self.assertEqual(code, 0, out)

    def test_wrong_ones_are_found(self):
        wrong = (("core.cu", '#include "speedy/core/graph.hpp"\n', "speedy/core/graph.hpp"),                    # a header of the earlier engine
                 ("muse/load.cpp", '#include "../../../include/speedy/core/graph.hpp"\n', "outside"),           # the same by its path
                 ("os_windows.cpp", "#ifdef _WIN32\n#include <speedy/core/graph.hpp>\n#endif\n", "not in the lists"),  # for Windows only
                 ("mistral5/engine.h", "#include <boost/any.hpp>\n", "not in the lists"),
                 ("CMakeLists.txt", "target_sources(speedy-fastcore PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../core/graph.cpp)\n", "src/core/graph.cpp"),
                 ("muse_serve/CMakeLists.txt", "target_include_directories(speedy-muse PRIVATE ${_fc}/../../include)\n", "names include"))
        with tempfile.TemporaryDirectory() as t:
            root = Path(t).resolve()
            shutil.copytree(ROOT / B.ENGINE, root / B.ENGINE)
            header = root / "include" / "speedy" / "core" / "graph.hpp"
            header.parent.mkdir(parents=True)
            header.write_text("#pragma once\n")
            self.assertEqual(check(root)[0], 0)
            for name, line, said in wrong:
                f = root / B.ENGINE / name
                before = f.read_bytes()
                f.write_bytes(before + b"\n" + line.encode())
                code, out = check(root)
                self.assertEqual(code, 1, name)
                self.assertIn(said, out)
                f.write_bytes(before)
            self.assertEqual(check(root)[0], 0)


if __name__ == "__main__":
    unittest.main()
