"""serve/test_tool_union_types.py - STRATA_TOOL_UNION_TYPES=1: anyOf/oneOf parameter types (mixed text/JSON).

    python -m unittest serve.test_tool_union_types -v
"""
import os
import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import _declared_type, coerce_value  # noqa: E402

MIXED = {"anyOf": [{"type": "string"}, {"type": "object"}]}


class UnionTypes(unittest.TestCase):
    def test_on(self):
        with unittest.mock.patch.dict(os.environ, {"STRATA_TOOL_UNION_TYPES": "1"}):
            d = _declared_type(MIXED)
            self.assertEqual(d, ["string", "object"])
            self.assertEqual(coerce_value('{"a": 1}', d), {"a": 1})
            self.assertEqual(coerce_value("42", d), "42")          # text, not the integer 42
            self.assertEqual(coerce_value("true", d), "true")
            self.assertEqual(coerce_value("plain words", d), "plain words")
            self.assertEqual(_declared_type({"oneOf": [{"type": "integer"}, {"type": "null"}]}), ["integer", "null"])
            self.assertEqual(coerce_value("7", ["integer", "null"]), 7)
            self.assertIsNone(_declared_type({"anyOf": [{"type": "string"}, {"$ref": "#/x"}]}))   # untyped branch
            self.assertEqual(_declared_type({"anyOf": [{"type": "string"}, {"enum": ["a"]}]}), "string")

    def test_off_keeps_the_old_reading(self):
        with unittest.mock.patch.dict(os.environ, {"STRATA_TOOL_UNION_TYPES": "0"}):
            self.assertIsNone(_declared_type(MIXED))
            self.assertEqual(coerce_value("42", None), 42)


if __name__ == "__main__":
    unittest.main()
