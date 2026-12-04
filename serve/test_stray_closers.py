"""Stray closing lines after a whole tool call (1204).  Live (HW1 step 12, Qwen3.8-Flash-Next): a `write` call with both
parameters closed ended `</parameter>\\n</\\n</invoke>\\n</function>\\n</tool_call>` and then <|im_end|>; the call was
reported as malformed.  Those lines now end the value like `</function>`; a call with an open value or a missing
required argument is still never accepted as a valid call.

    python -m unittest serve.test_stray_closers
"""
import json
import unittest

from serve.test_tool_call_lost import BODY, READ, READ_CALL, WHOLE, parse, TOOL

OPEN = "<tool_call>\n<function=write>\n"
# the tail of the real HW1 step-12 reply (ticketCache.js), with its real ending
HW1 = (OPEN + "<parameter=path>\n/tmp/dsa-5c_lrins/src/client/ticketCache.js\n</parameter>\n<parameter=content>\n"
       "export function createTicketCache() {\n  const server = new Map(); // id -> last server-confirmed ticket\n"
       "  const pending = new Map(); // id -> [status choices in click order]\n  return {\n"
       "    put(t) {\n      if (!t || !t.id) return false;\n      const ex = server.get(t.id);\n"
       "      if (ex && (t.version ?? -1) < ex.version) return false;\n      server.set(t.id, { ...ex, ...t });\n"
       "      return true;\n    },\n    isSaving: (id) => (pending.get(id) ?? []).length > 0,\n  };\n}\n\n"
       "</parameter>\n</\n</invoke>\n</function>\n</tool_call>")
VALUE_END = "isSaving: (id) => (pending.get(id) ?? []).length > 0,\n  };\n}"


def runs(text, reason="stop"):
    for recover in (False, True):
        for step in (1, 3, 7, 64, 100000):
            yield (recover, step), parse(text, step, reason, recover=recover)


class StrayClosers(unittest.TestCase):
    def test_real_hw1_step12_call_is_recovered(self):
        for key, (p, calls, content, args) in runs(HW1):
            with self.subTest(key):
                self.assertEqual([c.name for c in calls], ["write"])
                a = calls[0].arguments
                self.assertEqual(a["path"], "/tmp/dsa-5c_lrins/src/client/ticketCache.js")
                self.assertTrue(a["content"].rstrip().endswith(VALUE_END))
                self.assertNotIn("</invoke>", a["content"])
                self.assertEqual(json.loads(args), a)         # nothing of the stray lines was streamed
                self.assertEqual((content, p.lost), ("", []))

    def test_whole_write_then_next_call_both_read(self):
        for recover in (False, True):
            for step in (1, 7, 100000):
                p, calls, content, _ = parse(WHOLE + READ_CALL, step, recover=recover, tools=[TOOL, READ])
                self.assertEqual([(c.name, c.arguments.get("path")) for c in calls], [("write", "a.js"), ("read", "b")])
                self.assertEqual(calls[0].arguments["content"], BODY)
                self.assertEqual(p.lost, [])

    def test_other_stray_lines(self):
        for junk in ("</invoke>\n", "</>\n", "</parameter>\n", "</\n\n</invoke>\n\n"):
            text = OPEN + "<parameter=path>\na.js\n</parameter>\n<parameter=content>\nx = 1\n</parameter>\n" + junk + \
                "</function>\n</tool_call>"
            for key, (p, calls, content, args) in runs(text):
                with self.subTest(junk=junk, key=key):
                    self.assertEqual([c.arguments for c in calls], [{"path": "a.js", "content": "x = 1"}])

    def test_unclosed_value_is_never_a_call(self):
        text = OPEN + "<parameter=path>\na.js\n</parameter>\n<parameter=content>\nx = 1\n</\n</invoke>\n</function>\n</tool_call>"
        for key, (p, calls, content, args) in runs(text):
            with self.subTest(key):
                self.assertEqual(calls, [])
                self.assertIn("malformed", content)

    def test_missing_required_argument_is_not_a_valid_call(self):
        text = OPEN + "<parameter=content>\nx = 1\n</parameter>\n</\n</invoke>\n</function>\n</tool_call>"
        for key, (p, calls, content, args) in runs(text):
            with self.subTest(key):
                # read like any closed call without `path`: the client's schema check refuses it, nothing runs;
                # the stray lines never fill in what is missing
                for c in calls:
                    self.assertEqual(c.arguments, {"content": "x = 1"})

    def test_stray_lines_inside_a_value_stay_in_it(self):
        inner = "a\n</parameter>\n</invoke>\n<other>\nb\n"
        text = OPEN + "<parameter=path>\na.xml\n</parameter>\n<parameter=content>\n" + inner + \
            "</parameter>\n</function>\n</tool_call>"
        for key, (p, calls, content, args) in runs(text):
            with self.subTest(key):
                self.assertEqual([c.arguments["content"] for c in calls], [inner.rstrip("\n")])


if __name__ == "__main__":
    unittest.main()
