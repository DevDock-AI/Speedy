"""A tool parameter whose schema has an enum and no "type" (or a null in its enum) keeps a word value as the word."""
import unittest

from serve.frontend import coerce_value


class EnumWithoutType(unittest.TestCase):
    def declared(self, schema):
        return schema.get("type")        # what the parameter parser passes for a parameter's schema

    def test_enum_with_null(self):
        self.assertEqual(coerce_value("fast", self.declared({"enum": ["fast", None]})), "fast")

    def test_enum_without_type(self):
        self.assertEqual(coerce_value("fast", self.declared({"enum": ["fast", "slow"]})), "fast")
        self.assertEqual(coerce_value('"fast"', self.declared({"enum": ["fast", "slow"]})), "fast")

    def test_enum_with_type_list(self):
        self.assertEqual(coerce_value("fast", ["string", "null"]), "fast")


if __name__ == "__main__":
    unittest.main()
