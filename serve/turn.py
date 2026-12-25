"""The engine's single turn: a lock that goes to whoever has waited longest.

A threading.Lock taken with a timeout forgets the waiter each time the timeout runs out, so a request that sends keep-alives while it waits
went to the back each time.  Here it keeps its place in the line between two waits."""
from __future__ import annotations

import contextlib
import threading


class Place:
    """One waiter's place in the line of a TurnLock; `with lock.place() as p:` leaves the line at its end (the lock itself stays held)."""

    def __init__(self, lock: "TurnLock"):
        self.lock, self.event = lock, threading.Event()
        self.waiting = self.given = False

    def __enter__(self):
        with self.lock.guard:
            self.lock.line.append(self)
        return self

    def __exit__(self, *exc):
        with self.lock.guard:
            if self in self.lock.line:
                self.lock.line.remove(self)

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        lock = self.lock
        with lock.guard:
            if not lock.held:                      # free: nobody is waiting at this moment
                lock.held = True
                return True
            if not blocking:
                return False
            self.waiting = True
        try:
            self.event.wait(None if timeout < 0 else timeout)
        except BaseException:
            with lock.guard:
                self.waiting, given, self.given = False, self.given, False
            if given:
                lock.release()
            raise
        with lock.guard:
            self.waiting, given, self.given = False, self.given, False
            self.event.clear()
        return given


class TurnLock:
    """Used like a threading.Lock.  One whose waiter is not waiting just now (it sends a keep-alive, or its client does not read) is passed over
    and stays in the line."""

    def __init__(self):
        self.guard = threading.Lock()
        self.held = False
        self.line: list[Place] = []

    def place(self) -> Place:
        return Place(self)

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        with self.place() as p:
            return p.acquire(blocking, timeout)

    def release(self) -> None:
        with self.guard:
            if not self.held:
                raise RuntimeError("release of a turn that nobody holds")
            for p in self.line:
                if p.waiting:
                    p.waiting, p.given = False, True
                    p.event.set()
                    return                         # handed over: it stays held
            self.held = False

    def locked(self) -> bool:
        return self.held

    def __enter__(self):
        self.acquire()
        return True

    def __exit__(self, *exc):
        self.release()


def place(lock):
    """A place in the line of `lock`; any other lock is its own."""
    return lock.place() if isinstance(lock, TurnLock) else contextlib.nullcontext(lock)
