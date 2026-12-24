#!/usr/bin/env python3
"""The earlier name of speedy_tokenizer.py: runs it, so scripts that call the old name keep working."""
import os, runpy, sys
_new = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'speedy_tokenizer.py')
sys.argv[0] = _new
if __name__ == "__main__":
    runpy.run_path(_new, run_name="__main__")
else:                                   # imported under the old name: the same module
    import importlib.util as _u
    _s = _u.spec_from_file_location(__name__, _new)
    _m = _u.module_from_spec(_s); sys.modules[__name__] = _m; _s.loader.exec_module(_m)
