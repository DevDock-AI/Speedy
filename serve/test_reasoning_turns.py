"""A plain answer given more than once: every turn gets back the thinking it was written with, not the newest one, and two chats do not swap theirs."""
import unittest

from serve.test_reasoning_cache import Base, N

GO = {"role": "user", "content": "go on"}


class SameAnswer(Base):
    SCRIPTS = [f"plan {k}: step number {k}\n</think>\n\nOk, done." for k in range(N)]

    def turn(self, messages, path="chat", **extra):
        """One question and its answer, sent back without its thinking -> (the messages, the prompt)."""
        if path == "chat":
            data, prompt, *_ = self.post("/v1/chat/completions", {"messages": messages, **extra})
            answer = data["choices"][0]["message"]["content"]
        elif path == "messages":
            data, prompt, *_ = self.post("/v1/messages", {"max_tokens": 500, "thinking": {"type": "enabled", "budget_tokens": 400},
                                                          "system": extra.get("system", ""), "messages": messages})
            answer = "".join(b.get("text", "") for b in data["content"])
        else:
            data, prompt, *_ = self.post("/v1/responses", {"input": messages})
            answer = next(o for o in data["output"] if o["type"] == "message")["content"][0]["text"]
        self.assertEqual(answer, "Ok, done.")
        return messages + [{"role": "assistant", "content": answer}], prompt

    def test_three_equal_turns(self):
        for path in ("chat", "messages", "responses"):
            with self.subTest(path):
                self.reset()
                msgs, prompt = [], ""
                for k in range(4):
                    msgs, now = self.turn(msgs + [GO], path)
                    self.assertEqual(self.plans(now), list(range(k)))
                    self.assertTrue(now.startswith(prompt))        # the saved conversation goes on
                    prompt = now

    def test_two_chats(self):
        chats = [[{"role": "user", "content": f"I am {who}"}] for who in ("one", "two")]
        for _ in range(2):
            for i in (0, 1):
                chats[i], prompt = self.turn(chats[i])
                chats[i] = chats[i] + [GO]
        # answers 0 and 2 are the first chat's, 1 and 3 the second's
        self.assertEqual(self.plans(self.turn(chats[0])[1]), [0, 2])
        self.assertEqual(self.plans(self.turn(chats[1])[1]), [1, 3])

    def test_two_chats_that_differ_in_their_system_text(self):
        a, b = ([{"role": "system", "content": s}, GO] for s in ("You are A.", "You are B."))
        a, _ = self.turn(a)
        b, _ = self.turn(b)
        self.assertEqual(self.plans(self.turn(a + [GO])[1]), [0])
        self.assertEqual(self.plans(self.turn(b + [GO])[1]), [1])

    def test_a_system_text_that_changes_every_time(self):
        """A client with the time in it: the turns are still told apart."""
        msgs = []
        for k in range(3):
            msgs, prompt = self.turn([{"role": "system", "content": f"It is {k} o'clock."}] + msgs[1:] + [GO])
            self.assertEqual(self.plans(prompt), list(range(k)))

    def test_a_shortened_chat(self):
        """The turns before it are gone: the one reply it can be still gives its thinking, two that differ give none."""
        msgs, _ = self.turn([{"role": "user", "content": "start"}])
        msgs, _ = self.turn(msgs + [GO])
        self.assertEqual(self.plans(self.turn(msgs[2:] + [GO])[1]), [1])
        self.reset()
        for who in ("one", "two"):
            self.turn([{"role": "user", "content": who}, {"role": "assistant", "content": "Hello."}, GO])
        self.assertEqual(self.plans(self.turn([GO, {"role": "assistant", "content": "Ok, done."}, GO])[1]), [])


if __name__ == "__main__":
    unittest.main()
