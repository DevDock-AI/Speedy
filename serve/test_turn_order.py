"""Requests that wait for the engine's single turn get it in the order they came, however long they wait."""
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ClientGone, MockEngine, Service

ROOT = Path(__file__).resolve().parents[1]


class Order(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        p = mock.patch.object(server, "QUEUE_BEAT_S", 0.05)
        p.start()
        self.addCleanup(p.stop)

    def queue(self, waiters):
        """Starts them one after another behind a turn that is taken for longer than each of their waits -> the order they were served in."""
        order, threads = [], []
        self.svc.fifo.acquire()
        for i, wait in enumerate(waiters):
            t = threading.Thread(target=wait, args=(lambda i=i: order.append(i),), daemon=True)
            t.start()
            threads.append(t)
            time.sleep(0.03)
        time.sleep(0.6)
        self.svc.fifo.release()
        for t in threads:
            t.join(10)
            self.assertFalse(t.is_alive())
        self.assertFalse(self.svc.fifo.locked())
        return order

    def chat(self, served):
        for kind, _ in self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, threading.Event()):
            if kind not in ("ping", "done"):
                served()
                break

    def picture(self, served):
        with self.svc._turn(threading.Event()):
            served()

    def start(self, served):
        with self.svc._inference_fifo(time.monotonic() + 30, threading.Event()):
            served()

    def plain(self, served):
        with self.svc.fifo:
            served()

    def test_chats(self):
        seen = self.queue([self.chat] * 8)
        self.assertEqual(seen, list(range(8)))

    def test_every_kind_of_waiting(self):
        self.assertEqual(self.queue([self.chat, self.picture, self.start, self.plain] * 2), list(range(8)))

    def test_one_that_leaves_holds_nobody_up(self):
        gone = threading.Event()

        def leaves(served):
            try:
                with self.svc._turn(gone):
                    served()
            except ClientGone:
                pass
        threading.Timer(0.3, gone.set).start()
        self.assertEqual(self.queue([self.chat, leaves, self.chat, self.picture]), [0, 2, 3])

    def test_a_client_that_does_not_read_its_keep_alive_holds_nobody_up(self):
        self.svc.fifo.acquire()
        slow = self.svc.run(self.svc.tok.encode("hi"), False, None, 8, {}, threading.Event())
        self.assertEqual(next(slow), ("ping", None))                 # it stands first, and is not waiting now
        self.svc.fifo.release()
        done = []
        t = threading.Thread(target=self.chat, args=(lambda: done.append(1),), daemon=True)
        t.start()
        t.join(5)
        self.assertEqual(done, [1])
        self.assertIn("done", [k for k, _ in slow])                 # and gets its turn when it comes back
        self.assertFalse(self.svc.fifo.locked())


class TheLock(unittest.TestCase):
    def test_as_a_lock(self):
        from serve.turn import TurnLock
        lock = TurnLock()
        self.assertTrue(lock.acquire(blocking=False))
        self.assertTrue(lock.locked())
        self.assertFalse(lock.acquire(blocking=False))
        self.assertFalse(lock.acquire(timeout=0.01))
        lock.release()
        self.assertFalse(lock.locked())
        self.assertRaises(RuntimeError, lock.release)
        self.assertEqual(lock.line, [])

    def test_one_holder_at_a_time(self):
        from serve.turn import TurnLock
        lock, inside, worst = TurnLock(), [], []

        def work(k):
            for i in range(200):
                with lock.place() as p:
                    while not p.acquire(timeout=0.0005 * (k % 3)):
                        pass
                    inside.append(k)
                    worst.append(len(inside))
                    inside.pop()
                    lock.release()
        threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual((max(worst), len(worst), lock.locked(), lock.line), (1, 1600, False, []))


if __name__ == "__main__":
    unittest.main()
