"""A long streamed tool call costs linear time: the call walk is not repeated on every piece of a value."""
import json
import unittest
from unittest import mock

from serve import frontend
from serve.frontend import OutputParser

TOOL = {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                         "content": {"type": "string"}}}}


def call(content: str) -> str:
    return (f"<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n{content}\n"
            "</parameter>\n</function>\n</tool_call>")


def run(text: str, step: int, stream_tools: bool = True, recover: bool = False):
    p = OutputParser(thinking=False, tools=[TOOL], stream_tools=stream_tools, recover=recover)
    evs = []
    for i in range(0, len(text), step):
        evs += p.feed(text[i:i + step])
    return evs + p.finish()


class LinearStream(unittest.TestCase):
    def test_no_walk_before_the_function_close(self):
        body = "x = 1\n" * 3000
        text = call(body)
        walks = []
        real = frontend.function_end

        def counted(t, final=False):
            walks.append(len(t))
            return real(t, final)
        with mock.patch.object(frontend, "function_end", counted):
            evs = run(text, 4)
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].arguments, {"path": "a.py", "content": body})
        # only the pieces from </function> on walk the call (a handful), not one walk per piece (~4500)
        self.assertLess(len(walks), 10)

    def test_same_events_as_one_piece(self):
        for recover in (False, True):
            for content in ("plain", "quotes </function> inside\nthe value", "a\n</parameter>\nb"):
                text = call(content) + "\nafter"
                want = [(e.kind, e.text, e.call and e.call.arguments) for e in run(text, len(text), recover=recover)]
                for step in (1, 2, 5, 13):
                    got = [(e.kind, e.text, e.call and e.call.arguments) for e in run(text, step, recover=recover)]
                    joined = lambda evs, k: "".join(t for kind, t, _ in evs if kind == k)   # noqa: E731
                    self.assertEqual([a for k, _, a in got if k == "tool_call"],
                                     [a for k, _, a in want if k == "tool_call"], (recover, content, step))
                    self.assertEqual(joined(got, "content"), joined(want, "content"))

    def test_streamed_arguments_are_the_call(self):
        body = "y = 2\n" * 500
        evs = run(call(body), 3)
        streamed = "".join(e.text for e in evs if e.kind == "tool_args")
        self.assertEqual(json.loads(streamed), {"path": "a.py", "content": body})

    def test_rewritten_buffer_starts_the_search_over(self):
        p = OutputParser(thinking=False, tools=[TOOL], stream_tools=True)
        p.buf = "<function=write>\n" + "z" * 100
        self.assertEqual(p._function_end(), -1)
        p.buf = "<function=write>\n</function>" + "z" * 200      # same length or longer, other text
        self.assertGreater(p._function_end(), 0)


if __name__ == "__main__":
    unittest.main()
