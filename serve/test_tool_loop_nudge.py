"""CPU-only tests for the tool-loop nudge (idea 5, 12-12): python -m unittest serve.test_tool_loop_nudge."""
import copy
import unittest

from serve import toolguard as g
from serve.server import Service
from serve.test_loop_breaker import chain
from serve.test_reasoning_loop_recovery import Tokenizer, RecordingEngine

EDIT = ("edit", {"path": "/app/fix.py", "old": "a = 1", "new": "a = 2"})


def notes(msgs, note=g.LOOP_NUDGE_NOTE):
    return sum(str(m.get("content")).count(note) for m in msgs if m.get("role") == "tool")


class LoopNudge(unittest.TestCase):
    def test_567_identical_edits_one_note(self):
        for res in ("File /app/fix.py not found", "Edit applied."):     # failing, and success-looking (no epoch help)
            m = chain([(*EDIT, res)] * 567)
            g.mark_loop_nudge(m)
            self.assertEqual(notes(m), 1)
            self.assertIn(g.LOOP_NUDGE_NOTE, m[6]["content"])          # the 3rd call's result
            self.assertNotIn("Note", m[4]["content"])

    def test_latest_turn_reported_only_at_the_third(self):
        self.assertEqual(g.mark_loop_nudge(chain([(*EDIT, "x")] * 2)), [])
        self.assertEqual([r["run"] for r in g.mark_loop_nudge(chain([(*EDIT, "x")] * 3))], [3])
        self.assertEqual(g.mark_loop_nudge(chain([(*EDIT, "x")] * 4)), [])

    def test_press_key_changing_results_no_nudge(self):
        steps = [("press_key", {"key": "ArrowDown"}, f"selected row {i}") for i in range(6)]
        m = chain(steps)
        self.assertEqual(g.mark_loop_nudge(m), [])
        self.assertEqual(notes(m), 0)
        m = chain(steps)                                               # the args-only backstop with the UI rule
        self.assertEqual(g.mark_repeats(m, min_times=3, skip_noted=True, ui_same_result=True), [])
        self.assertNotIn("Note", "".join(str(x.get("content")) for x in m))
        m = chain(steps)                                               # without it (old behaviour) it fired
        self.assertTrue(g.mark_repeats(m, min_times=3, skip_noted=True))

    def test_press_key_identical_results_nudged(self):
        m = chain([("press_key", {"key": "Enter"}, "screen unchanged")] * 3)
        self.assertEqual(len(g.mark_loop_nudge(m)), 1)
        m = chain([("click", {"x": 5, "y": 9}, "same")] * 3)
        self.assertTrue(g.mark_repeats(m, min_times=3, ui_same_result=True))

    def test_polling_changing_results_no_nudge(self):
        steps = [("shell", {"command": "sleep 5; tail -n 3 build.log"}, f"[{i * 10}%] building") for i in range(8)]
        m = chain(steps)
        self.assertEqual(g.mark_loop_nudge(m), [])
        self.assertEqual(notes(m), 0)

    def test_volatile_parts_ignored(self):
        steps = [("shell", {"command": "pytest"}, f"1 failed in {i}.2s at 2026-12-12 10:0{i}:00") for i in range(3)]
        self.assertEqual(len(g.mark_loop_nudge(chain(steps))), 1)

    def test_run_must_be_consecutive(self):
        other = ("read", {"path": "a"}, "text")
        m = chain([(*EDIT, "x"), (*EDIT, "x"), other, (*EDIT, "x"), (*EDIT, "x")])
        self.assertEqual(g.mark_loop_nudge(m), [])
        self.assertEqual(notes(m), 0)

    def test_new_run_gets_new_note(self):
        m = chain([(*EDIT, "x")] * 3 + [("read", {"path": "a"}, "t")] + [(*EDIT, "x")] * 3)
        g.mark_loop_nudge(m)
        self.assertEqual(notes(m), 2)

    def test_no_result_yet_no_note(self):
        m = chain([(*EDIT, "x")] * 2)
        m.append({"role": "assistant", "content": "", "tool_calls": [{"id": "z", "type": "function", "function": {
            "name": "edit", "arguments": '{"path": "/app/fix.py", "old": "a = 1", "new": "a = 2"}'}}]})
        self.assertEqual(g.mark_loop_nudge(m), [])

    def test_history_only_and_stable(self):
        base = chain([(*EDIT, "x")] * 5)
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        g.mark_loop_nudge(a)
        g.mark_loop_nudge(b[:9])
        self.assertEqual(a[:9], b[:9])

    def test_ui_names(self):
        for n in ("press_key", "browser_press_key", "click", "mcp__pw__browser_click", "type", "scroll", "keypress"):
            self.assertTrue(g.is_ui_input(n), n)
        for n in ("edit", "run_tests", "shell", "typecheck", "read_file"):
            self.assertFalse(g.is_ui_input(n), n)


class ServerWiring(unittest.TestCase):
    def svc(self, env):
        s = Service(RecordingEngine(Tokenizer(), ['x']), Tokenizer(), None)
        s.configure_toolguard(env)
        return s

    def test_flag(self):
        self.assertTrue(self.svc({}).tool_loop_nudge)
        self.assertFalse(self.svc({"SPEEDY_TOOL_LOOP_NUDGE": "0"}).tool_loop_nudge)

    def test_one_note_per_turn_with_breaker(self):
        m = chain([(*EDIT, "Edit applied.")] * 12)                # breaker misses: each "successful" write is an epoch
        self.svc({})._toolguard_prompt(m)
        tools = [x for x in m if x.get("role") == "tool"]
        self.assertTrue(all(str(t["content"]).count("[Note:") <= 1 for t in tools))
        self.assertEqual(notes(m), 1)

    def test_off_leaves_no_nudge(self):
        m = chain([(*EDIT, "Edit applied.")] * 5)
        self.svc({"SPEEDY_TOOL_LOOP_NUDGE": "0", "SPEEDY_LOOP_BREAKER": "0"})._toolguard_prompt(m)
        self.assertEqual(notes(m), 0)

    def test_press_key_backstop_quiet(self):
        m = chain([("press_key", {"key": "Tab"}, f"focus {i}") for i in range(5)])
        self.svc({})._toolguard_prompt(m)
        self.assertNotIn("[Note:", "".join(str(x.get("content")) for x in m))


if __name__ == "__main__":
    unittest.main()
