"""Which prompt is read next, for an engine that says shortest_first=1 in its INFO line: the one with the fewest tokens left, looked at
again at every piece border.  What is left counts, not how long the prompt is: the next turn of a long chat is a short read.

The guard: a prompt lets later ones pass only until they have read as many tokens as it has itself (at least MIN_BUDGET), then it goes
first and gives way no more.  So a long prompt waits for later ones at most about as long as its own reading takes.

The callers hold SpeedyEngine.slot_cv."""
from __future__ import annotations

import time
from collections import OrderedDict

PIECE = 2048            # giving way for less than a piece gains nothing
MIN_BUDGET = 16384
KNOWN = 16              # the chats whose tokens are remembered


def common(a: list[int], b: list[int]) -> int:
    """How many tokens two texts share at their start."""
    lo, hi = 0, min(len(a), len(b))
    if a[:hi] == b[:hi]:
        return hi
    while hi - lo > 1:                      # a[:lo] is equal, a[:hi] is not
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


class Read:
    """One request's reading, from its arrival to its first token."""

    def __init__(self, left: int):
        self.came, self.left, self.slot = time.monotonic(), left, False      # slot: it has one already
        self.budget, self.passed = max(MIN_BUDGET, left), 0                  # tokens of later prompts that may go / went first
        self.over: list[Read] = []                                          # those this one went before

    def lets(self, other: "Read") -> bool:
        return other.came < self.came or self.passed + other.left <= self.budget


class ReadOrder:
    def __init__(self):
        self.known: OrderedDict[float, list[int]] = OrderedDict()

    def remember(self, key: float, tokens: list[int]) -> None:
        self.known[key] = tokens
        self.known.move_to_end(key)
        while len(self.known) > KNOWN:
            self.known.popitem(last=False)

    def left(self, prompt: list[int]) -> int:
        """What is left to read of a new prompt, by the chats seen last (the engine looks for itself: this only orders)."""
        return max(1, len(prompt) - max((common(prompt, k) for k in list(self.known.values())), default=0))

    @staticmethod
    def next(waiting: list[Read], free: bool) -> Read | None:
        """The one that reads next.  free: there is a slot for one that has none."""
        run = [r for r in waiting if r.slot or free] or waiting
        if not run:
            return None
        best = min(run, key=lambda r: (r.left, r.came))
        due = [r for r in run if r is not best and not r.lets(best)]
        return min(due, key=lambda r: r.came) if due else best

    @staticmethod
    def took(mine: Read, waiting: list[Read]) -> None:
        mine.over = [r for r in waiting if r is not mine and r.came < mine.came]
        for r in mine.over:
            r.passed += mine.left

    @staticmethod
    def gave_way(mine: Read, left: int) -> None:
        for r in mine.over:                 # what it did not read did not go before them
            r.passed -= min(left, mine.left)
        mine.over, mine.left, mine.slot = [], left, True

    @classmethod
    def should_give_way(cls, mine: Read, left: int, waiting: list[Read], free: bool) -> bool:
        run = [r for r in waiting if (r.slot or free) and r.left + PIECE < left and mine.lets(r)]
        return bool(run) and cls.next(waiting, free) in run
