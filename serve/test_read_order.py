"""serve/read_order.py: the prompt with the fewest tokens left is read first, and a long one is never starved."""
import threading
import time
import unittest
from unittest import mock

from serve import read_order, test_parallel as tp
from serve.read_order import Read, ReadOrder, common


def reads(*lefts):
    out = []
    for i, n in enumerate(lefts):
        r = Read(n)
        r.came = float(i)
        out.append(r)
    return out


class Order(unittest.TestCase):
    def test_common(self):
        a = list(range(1000))
        for n in (0, 1, 2, 499, 998, 999, 1000):
            self.assertEqual(common(a, a[:n] + [-1] * (1000 - n)), n)
        self.assertEqual(common([], a), 0)
        self.assertEqual(common(a, a + [1]), 1000)

    def test_the_next_turn_of_a_long_chat_is_a_short_read(self):
        o = ReadOrder()
        chat = list(range(90000))
        o.remember(1.0, chat + [7, 8])
        self.assertEqual(o.left(chat + [5] * 400), 400)
        self.assertEqual(o.left([3] * 500), 500)
        for k in range(read_order.KNOWN):
            o.remember(2.0 + k, [1])
        self.assertEqual(o.left(chat), 90000)

    def test_fewest_left_first_then_the_earliest(self):
        a, b, c = reads(90000, 2000, 2000)
        self.assertIs(ReadOrder.next([a, c, b], True), b)
        self.assertIsNone(ReadOrder.next([], True))

    def test_one_without_a_slot_does_not_hold_up_one_that_has_its_own(self):
        a, b = reads(90000, 500)
        a.slot = True
        self.assertIs(ReadOrder.next([a, b], False), a)
        self.assertFalse(ReadOrder.should_give_way(a, 80000, [b], False))
        self.assertTrue(ReadOrder.should_give_way(a, 80000, [b], True))

    def test_equal_ones_do_not_take_turns(self):
        a, b = reads(90000, 90000)
        self.assertFalse(ReadOrder.should_give_way(a, 89000, [b], True))
        self.assertFalse(ReadOrder.should_give_way(a, 2500, reads(1000), True))       # less than a piece to win

    def test_a_long_prompt_is_passed_by_at_most_its_own_length(self):
        """Short prompts without end: the long one reads a piece whenever nobody shorter waits, and is done in bounded time."""
        for length, short in ((90000, 3000), (20000, 9000), (5000, 1000), (100000, 60000)):
            a = reads(length)[0]
            ahead, left, t = 0, length, 1.0
            for _ in range(10000):
                b = Read(short)
                b.came = t = t + 1
                if ReadOrder.should_give_way(a, left, [b], True):
                    ReadOrder.gave_way(a, left)
                    self.assertIs(ReadOrder.next([a, b], True), b)
                    ReadOrder.took(b, [a])
                    ahead += short
                ReadOrder.took(a, [])
                left -= read_order.PIECE
                if left <= 0:
                    break
            self.assertLessEqual(left, 0)
            self.assertLessEqual(ahead, max(length, read_order.MIN_BUDGET))
            self.assertGreater(ahead, 0) if short + read_order.PIECE < length else None

    def test_what_a_read_that_gave_way_did_not_read_is_not_counted(self):
        a, b = reads(50000, 40000)
        ReadOrder.took(b, [a])
        self.assertEqual(a.passed, 40000)
        ReadOrder.gave_way(b, 30000)
        self.assertEqual((a.passed, b.left, b.slot), (10000, 30000, True))


class Service(tp.FakeEngineCase):
    def go(self, *texts, delay=0.12):
        """-> the texts in the order of their answers"""
        done, lock = [], threading.Lock()

        def one(t):
            r = self.chat(t)["choices"][0]["message"]["content"]
            with lock:
                done.append((t, r))
        ts = []
        for t in texts:
            ts.append(threading.Thread(target=one, args=(t,)))
            ts[-1].start()
            time.sleep(delay)
        for t in ts:
            t.join(40)
        self.assertFalse(any(t.is_alive() for t in ts))
        self.assertEqual([r for _, r in done], ["ok, done."] * len(texts))
        self.assertFalse(any(self.engine.slot_busy))
        return [t for t, _ in done]

    def test_short_ones_go_before_a_long_one_more_than_twice(self):
        with mock.patch.object(read_order, "PIECE", 32):
            self.start(4, more=["--shortest-first"])
            long, shorts = "long " * 600, [f"short {i}" for i in range(4)]
            self.assertEqual(self.go(long, *shorts, delay=0.25)[-1], long)
        self.assertGreater(sum(x.startswith("YIELD ") for x in self.log.read_text().splitlines()), 2)

    def test_the_guard_ends_it(self):
        with mock.patch.object(read_order, "PIECE", 32), mock.patch.object(read_order, "MIN_BUDGET", 0), \
                mock.patch.object(read_order.Read, "lets", lambda s, o: o.came < s.came):
            self.start(4, more=["--shortest-first"])
            self.go("long " * 600, "short")
        self.assertFalse(any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))

    def test_more_requests_than_slots(self):
        with mock.patch.object(read_order, "PIECE", 32):
            self.start(2, more=["--shortest-first"])
            self.go("long " * 600, "lung " * 500, "mid " * 200, "short a", "short b", "short c", delay=0.05)

    def test_another_engine_is_as_before(self):
        self.start(2)
        self.go("long " * 100, "short")
        self.assertNotIn("read_order", self.engine.__dict__)


if __name__ == "__main__":
    unittest.main()
