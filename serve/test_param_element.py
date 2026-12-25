"""A file whose text ends with an XML element `<parameter ...>...</parameter>` keeps that close when it is a call's last parameter."""
import unittest

from serve import test_param_refs as T
from serve.frontend import OutputParser

TEXT = {"type": "string"}
FILES = ['<parameter name="a">1</parameter>', '<x>\n  <parameter name="a">1</parameter>\n  <parameter name="b">2</parameter>',
         '<parameter><parameter k="1">z</parameter></parameter>', '<parameter name="a">\n1\n</parameter>', '<parameter name="n"/><parameter\n  name="a">1</parameter>']
OTHERS = ['<parameter name="a"/>', 'if "<parameter x" in s: pass', '<parameter name="a">1</parameter>\n</x>', "<item>1</item>", '<parameters a="1">2</parameters>', "a </parameter> b",
          '<parameter name="a">']


class Element(unittest.TestCase):
    def test_every_call_form(self):
        for family in T.PARSERS:
            for value in FILES + OTHERS:
                for stream, step in ((False, None), (True, None), (True, 1), (True, 7)):
                    self.assertEqual(T.read(family, TEXT, value, stream, step), {"x": value}, (family, stream, step))

    def test_where_the_parameter_stands(self):
        """Last or not, with a second call or words behind it."""
        tools = [{"name": "f", "parameters": {"type": "object", "properties": {"x": TEXT, "y": TEXT}}}]
        for value in FILES + OTHERS[:-1]:
            one = f"<tool_call>\n<function=f>\n<parameter=y>\n1\n</parameter>\n<parameter=x>\n{value}\n</parameter>\n</function>\n</tool_call>"
            two = f"<tool_call>\n<function=f>\n<parameter=x>\n{value}\n</parameter>\n<parameter=y>\n1\n</parameter>\n</function>\n</tool_call>"
            for text, n in ((one, 1), (two, 1), (one + "\n" + two, 2), (one + "\nDone.", 1)):
                for step in (1, 9, len(text)):
                    p = OutputParser(thinking=False, tools=tools, stream_tools=True)
                    evs = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + p.finish()
                    self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [{"x": value, "y": "1"}] * n, (text, step))

    def test_a_close_written_twice_is_still_one(self):
        for value in ("abc\n</parameter>", "abc\n</parameter>\n</parameter>"):
            for stream, step in ((False, None), (True, None), (True, 1)):
                self.assertEqual(T.read("qwen4", TEXT, value, stream, step), {"x": "abc"})


if __name__ == "__main__":
    unittest.main()
