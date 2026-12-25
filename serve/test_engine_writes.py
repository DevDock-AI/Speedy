"""Every command to the engine is written whole: two threads never mix their lines, and a write that hangs does not keep the engine from being closed."""
import queue
import threading
import time
import unittest
from unittest import mock

from serve.server import EngineDied, SpeedyEngine


class Pipe:
    """Takes a line in pieces, as a full pipe does."""

    def __init__(self):
        self.got, self.closed, self.hang = "", False, None

    def write(self, text):
        if self.hang:
            self.hang.wait(20)
        for at in range(0, len(text), 3):
            self.got += text[at:at + 3]
            time.sleep(0.0005)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class Proc:
    def __init__(self):
        self.stdin, self.stdout, self.ended = Pipe(), Pipe(), []

    def poll(self):
        return 0 if self.ended else None

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        self.ended.append("terminate")
        if self.stdin.hang:
            self.stdin.hang.set()


def engine(*answers):
    e = SpeedyEngine.__new__(SpeedyEngine)
    e.proc, e.wlock, e.lines = Proc(), threading.Lock(), queue.Queue()
    e.batch, e.can_stop, e.silence_s, e.glm_engine = 0, True, 5.0, False
    e.pump, e.log, e.alive = None, None, lambda: True
    e.exit_code = lambda: 0
    for a in answers:
        e.lines.put(a)
    return e


class Writes(unittest.TestCase):
    def together(self, e, call):
        """`call` beside a thread that sends long lines of its own -> the other lines the engine reads."""
        long, pipe = "BGEN 0 " + ",".join(str(i) for i in range(60)), e.proc.stdin
        t = threading.Thread(target=lambda: [e._send(long) for _ in range(3)])
        t.start()
        time.sleep(0.005)
        try:
            call()
        except (ValueError, EngineDied):                         # the made-up engine's "ERR no"
            pass
        t.join()
        lines = pipe.got.splitlines()
        self.assertEqual(lines.count(long), 3, lines)
        return [x for x in lines if x != long]

    def test_vram(self):
        e = engine("ERR no")
        self.assertEqual(self.together(e, lambda: e._vram(512, 1)), ["VRAM 512"])

    def test_session_file(self):
        e = engine("ERR no")
        self.assertEqual(self.together(e, lambda: e.session_file("save", "/x/y")), ["SAVE /x/y"])

    def test_generate_and_its_stop(self):
        e = engine("T 5", "T 6", "DONE 2 3 1.0 1.0 stop")

        def run():
            g = e.generate([1, 2, 3], 9, {}, threading.Event())
            next(g)
            g.close()
        got = self.together(e, run)
        self.assertRegex(got[0], r"^GEN 9.* 1,2,3$")
        self.assertEqual(got[1:], ["STOP"])

    def test_close_while_a_write_hangs(self):
        e = engine()
        p = e.proc
        p.stdin.hang = threading.Event()
        t = threading.Thread(target=lambda: e._send("GEN"), daemon=True)
        t.start()
        time.sleep(0.02)
        t0 = time.monotonic()
        with mock.patch("serve.server.ENGINE_WRITE_WAIT_S", 0.2, create=True):
            e.close()
        self.assertLess(time.monotonic() - t0, 5)
        self.assertEqual(p.ended, ["terminate"])
        t.join(5)


if __name__ == "__main__":
    unittest.main()
