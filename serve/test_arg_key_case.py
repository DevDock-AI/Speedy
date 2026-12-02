import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from serve.frontend import OutputParser, repair_arguments, parse_tool_call  # noqa: E402


def sch(*names):
    return {"name": "t", "parameters": {"type": "object", "properties": {n: {"type": "string"} for n in names}}}


class ArgKeyCase(unittest.TestCase):
    def test_tabid(self):
        notes = []
        self.assertEqual(repair_arguments({"tabID": 3}, sch("tabId", "url"), notes), {"tabId": 3})
        self.assertEqual(len(notes), 1)

    def test_snake_camel(self):
        self.assertEqual(repair_arguments({"file_path": "a"}, sch("filePath")), {"filePath": "a"})
        self.assertEqual(repair_arguments({"filePath": "a"}, sch("file_path")), {"file_path": "a"})

    def test_ambiguous_untouched(self):
        a = {"TABID": 1}
        self.assertEqual(repair_arguments(a, sch("tabId", "tab_id")), a)

    def test_no_match_untouched(self):
        a = {"zzz": 1}
        self.assertEqual(repair_arguments(a, sch("tabId")), a)

    def test_existing_not_overwritten(self):
        a = {"tabId": 1, "tabID": 2}
        self.assertEqual(repair_arguments(a, sch("tabId")), a)

    def test_no_schema(self):
        self.assertEqual(repair_arguments({"tabID": 3}, None), {"tabID": 3})

    def test_disabled(self):
        with mock.patch.dict(os.environ, {"STRATA_TOOLCALL_ARGKEY_REPAIR": "0"}):
            self.assertEqual(repair_arguments({"tabID": 3}, sch("tabId")), {"tabID": 3})

    def test_qwen_path(self):
        c = parse_tool_call("<function=t>\n<parameter=tabID>\nabc\n</parameter>\n</function>", sch("tabId"))
        self.assertEqual(c.arguments, {"tabId": "abc"})

    def test_stream_path(self):
        text = "<tool_call><function=t><parameter=tabID>abc</parameter></function></tool_call>"
        p = OutputParser(thinking=False, tools=[sch("tabId")], stream_tools=True)
        ev = p.feed(text) + p.finish()
        self.assertEqual([e.call.arguments for e in ev if e.kind == "tool_call"], [{"tabId": "abc"}])

    def test_json_body_paths(self):
        text = '<tool_call>{"name": "t", "arguments": {"tabID": "abc"}}</tool_call>'
        for stream in (False, True):
            p = OutputParser(thinking=False, tools=[sch("tabId")], stream_tools=stream, recover=True)
            ev = p.feed(text) + p.finish()
            self.assertEqual([e.call.arguments for e in ev if e.kind == "tool_call"], [{"tabId": "abc"}], stream)

    def test_inkling_path(self):
        from serve import inkling_dialect as D
        text = D._safe_json_call("t", {"tabID": "abc"})
        p = OutputParser(thinking=False, tools=[sch("tabId")], stream_tools=False, recover=True)
        ev = p.feed(text) + p.finish()
        self.assertEqual([e.call.arguments for e in ev if e.kind == "tool_call"], [{"tabId": "abc"}])


if __name__ == "__main__":
    unittest.main()


class ReplayOwnerSession(unittest.TestCase):
    """Replay of the owner-session case (session ses_df2086ce..., 2026-11-24): the model
    meant tabId (its reasoning says "call preview_snapshot with tabId") but wrote tabID
    for the declared preview_snapshot({tabId?: string}).  The logged raw call was an
    `execute` JS body, so the raw text here is rebuilt faithfully as a direct call."""
    SCHEMA = {"name": "preview_snapshot", "parameters": {"type": "object", "properties": {
        "tabId": {"type": "string"}}}}
    RAW = ("<tool_call>\n<function=preview_snapshot>\n"
           "<parameter=tabID>\ntab_1_c12bd6fc-0c6c-4b6a-aa79-d9f43c87fc56\n</parameter>\n"
           "</function>\n</tool_call>")

    def _args(self):
        p = OutputParser(thinking=False, tools=[self.SCHEMA], stream_tools=True)
        ev = p.feed(self.RAW) + p.finish()
        return [e.call.arguments for e in ev if e.kind == "tool_call"]

    def test_on(self):
        env = {k: v for k, v in os.environ.items() if k != "STRATA_TOOLCALL_ARGKEY_REPAIR"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(self._args(), [{"tabId": "tab_1_c12bd6fc-0c6c-4b6a-aa79-d9f43c87fc56"}])

    def test_off(self):
        with mock.patch.dict(os.environ, {"STRATA_TOOLCALL_ARGKEY_REPAIR": "0"}):
            self.assertEqual(self._args(), [{"tabID": "tab_1_c12bd6fc-0c6c-4b6a-aa79-d9f43c87fc56"}])
