"""Which engine of the one `speedy` program runs Qwen4: the new core ("new", --engine fastcore) on every PC where it can start, the engine of the
earlier releases ("old") where it cannot. The limits here are the program's own (file format, video memory, RAM, number of cards), not a list of
PCs somebody measured: setup then starts the new core on the person's PC and asks it a few questions (tools/core_check.py).
setup_qwen4.py, setup.py --check and the tests use this one place; `./setup.sh --core new|old` overrides it, and an update never changes a config
that is already installed.

The program has this rule itself (src/fastcore/include/speedy/fastcore/setup_rule.h) and answers `speedy --plan --json`: after use_program() it is
asked. The numbers below are for a PC without the program yet, which is every first install, or with an older one; tests hold the two together."""
from __future__ import annotations

import json
import os
import subprocess
from typing import NamedTuple

CORES = ("auto", "new", "old")
MIN_CC = 7.5                               # RTX 20: the oldest cards a release program is built for
NEW_CORE_CC = 8.6                          # RTX 30: the new core's kernels use matrix instructions that RTX 20 cards do not have
MIN_CARD_GIB = 7.4                         # an 8 GB card as nvidia-smi counts it: the parts without experts take 6.6 GB at the shortest context
MAX_CARDS = 3                              # four and more would run layer by layer, a way this server was never tested with
BIG_GIB, SECOND_GIB = 19.5, 9.5            # a 20 GB card, a 10 GB card: the PC the presets were measured on
CONTEXTS = (1048576, 524288, 262144, 131072)
# bytes, src/fastcore/include/speedy/fastcore/pp_plan.h (tp_fixed_real, fitted to measured loads; tools/test_engine_pick.py compares the two)
EXPERTS = {6: 40 * 256 * 4 * 602112, 4: 16.6e9}   # all experts with 6 bits (the default) and with 4 (--fast-4bit)
CARD_FIXED, CARD_SHARED, CARD_TOKEN = 4.4e9, 2.2e9, 1.1 * 10 * (1040 + 64)
CARD_TAKEN = 0.02 * 2 ** 30, 350e6         # what is not free on an empty card: a part of each GiB, and the driver's own
FEW_IN_RAM = 4e9                           # up to this many bytes of experts in RAM cost little speed
LEAST_RAM = 15.0                           # GiB, a 16 GB PC: experts that find no room in RAM either stay in a file on the SSD (tried with cards of 8 to 20 GB)
OPEN_SHARE = "0.75"                        # one card without room for all experts: this part of its room follows the chat (20 GB: 186 against 142 tokens/s)
SMALL_CARD_IN_RAM = 15e9                  # bytes of experts in RAM with 6 bits: 18.0e9 on a 16 GB card, 13.8e9 on a 20 GB one
TWELVE_IN_RAM = 19.5e9, 22e9                # the same on cards of 11 and 12 GB: 21.6e9 and 20.6e9
# One card alone: bits per expert weight that fit its size, and whether tests on such a card have allowed them as the default. Up to the size in
# GiB; a "20 GB" card has 19.6 to 20. No row is allowed yet, so expert_bits() says 6 everywhere.
BITS_BY_SIZE = ((9, 4, False), (13, 4, False), (17, 4, False), (21, 4, False), (float("inf"), 6, True))


class Pick(NamedTuple):
    engine: str                            # "new" or "old"
    why: str                               # one sentence for the person


class Plan(NamedTuple):
    cards: list                            # positions in the list that was given, the biggest card first
    context: int                           # tokens; the program shortens it itself when less memory is free
    split: str                             # --split: shares of the experts, "" = the program's own
    in_ram: float                          # bytes of experts that find no room on the cards (estimate)
    measured: bool                         # two cards of 20 + 10 GB or more on which the presets hold as they are


_PROGRAM = None                            # (program, environment) that answers --plan --json
_ANSWERS: dict = {}


def use_program(engine, libs: list = ()) -> bool:
    """From now on ask this `speedy` instead of the numbers here, if it knows --plan."""
    global _PROGRAM
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([*libs, os.environ.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep))
    _PROGRAM = None
    _ANSWERS.clear()
    try:
        r = subprocess.run([str(engine), "--engines"], capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError):
        return False
    if r.returncode == 0 and any(x.startswith("plan:") and "qwen4" in x.split() for x in r.stdout.splitlines()):
        _PROGRAM = (str(engine), env)
    return _PROGRAM is not None


def _ask(family: str, cards: list, system: str, ram: float, **wishes) -> dict | None:
    """The program's "setup" answer for a PC, None without a program that answers."""
    if _PROGRAM is None:
        return None
    pc = {"system": system, "cards": [{"total": v * 2 ** 30, "generation": c or 0} for v, c in cards], "ram": {"total": ram * 2 ** 30}, "wishes": wishes}
    line = json.dumps(pc)
    if (family, line) not in _ANSWERS:
        try:
            r = subprocess.run([_PROGRAM[0], "--plan", "--json", "--family", family, "--pc", "-"], input=line + "\n", capture_output=True, text=True, timeout=60, env=_PROGRAM[1])
            _ANSWERS[family, line] = json.loads(r.stdout.splitlines()[0])["setup"]
        except (OSError, subprocess.SubprocessError, ValueError, IndexError, KeyError, TypeError):
            _ANSWERS[family, line] = None
    return _ANSWERS[family, line]


def _free(gib: float) -> float:
    return gib * (2 ** 30 - CARD_TAKEN[0]) - CARD_TAKEN[1]


def _fixed(n: int, context: int) -> float:
    return CARD_FIXED + CARD_SHARED / n + CARD_TOKEN * context / n


def _shares(vram: list, context: int) -> list:
    """The part of the experts each card gets: by the room beside all else when two or three cards differ by more than 1 GiB, 30 % to 70 % for a
    pair (the program's own rule for small pairs, small_split), else even."""
    n = len(vram)
    room = [max(0.0, _free(v) - _fixed(n, context)) for v in vram]
    if n == 1 or max(vram) - min(vram) <= 1 or not sum(room):
        return [1 / n] * n
    if n == 2:
        a = min(0.7, max(0.3, round(room[0] / sum(room) * 20) / 20))
        return [a, 1 - a]
    return [r / sum(room) for r in room]


def _in_ram(vram: list, context: int, bits: int) -> float:
    n = len(vram)
    return sum(max(0.0, EXPERTS[bits] * s - max(0.0, _free(v) - _fixed(n, context))) for v, s in zip(vram, _shares(vram, context)))


def _fits(vram: list, context: int) -> bool:
    """Would the program keep this context? It plans small cards by the measured parts and bigger ones more carefully (tp_fixed_need)."""
    n = len(vram)
    small = min(vram) < (18 if n == 1 else 14 if n == 2 else 0)
    need = _fixed(n, context) if small else 2.48e9 + 5.46e9 / n + 24.8e3 * context / n
    return _free(min(vram)) >= need


def new_core_plan(cards: list, bits: int = 6) -> Plan | None:
    """The cards, the context and the split for the new core on [(VRAM in GiB, compute capability)]; None: no card can run it."""
    a = _ask("qwen4", cards, "linux", 0.0, bits=bits)
    if a is not None:
        return Plan(a["cards"], a["context"], ",".join(f"{s:.2f}" for s in a["split"]), a["in_ram"], a["measured"]) if a["cards"] else None
    order = sorted((i for i, (v, c) in enumerate(cards) if v >= MIN_CARD_GIB and (not c or c >= NEW_CORE_CC)), key=lambda i: -cards[i][0])[:MAX_CARDS]
    if not order:
        return None
    vram = [cards[i][0] for i in order]
    pair = len(vram) > 1 and vram[0] >= BIG_GIB and SECOND_GIB <= vram[1] < 14
    if pair or _in_ram(vram[:2], CONTEXTS[1], bits) <= FEW_IN_RAM:
        order, vram = order[:2], vram[:2]  # two hold it, or are the pair that was measured: a third one only adds waiting
    if pair:
        return Plan(order, CONTEXTS[0], "", _in_ram(vram, CONTEXTS[0], bits), True)
    context = next((c for c in CONTEXTS[:2] if _fits(vram, c) and _in_ram(vram, c, bits) <= FEW_IN_RAM), 0)
    if not context:
        context = CONTEXTS[2] if _fits(vram, CONTEXTS[2]) and (len(vram) > 1 or vram[0] >= 15) else CONTEXTS[3]
    split = ""
    if len(vram) > 1 and max(vram) - min(vram) > 1 and min(vram) >= (14 if len(vram) == 2 else 0):   # (smaller pairs: the program does it itself)
        split = ",".join(f"{s:.2f}" for s in _shares(vram, context))
    return Plan(order, context, split, _in_ram(vram, context, bits), False)


def can_run(model: str, quant: str, system: str = "linux", cards: list | None = None, ram: float = 0.0, bits: int = 6) -> str:
    """Why the new core cannot start here at all, or "" when it can. Without `cards`: only the model file and the system."""
    if model != "qwen4":
        return "this model runs on its own engine"
    if quant != "Q4_K_XL":
        return "the new core reads Qwen4-35B-A3B UD-Q4_K_XL only"
    if system != "linux":
        return "the new core is for Linux only in this release"
    if cards is None:
        return ""
    a = _ask("qwen4", cards, system, ram, bits=bits)
    if a is not None:
        return a["cannot"]
    if not cards:
        return "the new core needs an NVIDIA card"
    if all(c and c < NEW_CORE_CC for _, c in cards):
        return "the new core needs an RTX 30 card or newer"
    if any(c and c < NEW_CORE_CC for _, c in cards):
        return "the new core needs RTX 30 cards or newer, and the program for a PC with an RTX 20 card is built without it"
    plan = new_core_plan(cards, bits)
    if plan is None:
        return "the new core needs a card with 8 GB of video memory or more"
    if 0 < ram < LEAST_RAM:
        return f"the new core needs a PC with 16 GB of RAM or more (here {ram:.0f} GiB)"
    return ""


def pick_engine(model: str, quant: str, cards: list, system: str = "linux", ram: float = 0.0, bits: int = 6) -> Pick:
    """`cards`: [(VRAM in GiB, compute capability such as 8.6, 0 = not known)]; `ram` in GiB, 0 = not known."""
    no = can_run(model, quant, system, cards, ram, bits)
    if no:
        return Pick("old", no)
    a = _ask("qwen4", cards, system, ram, bits=bits)
    if a is not None:
        return Pick(a["engine"], a["why"])
    plan = new_core_plan(cards, bits)
    if bits == 6 and plan.measured and all(round(cards[i][1], 1) == 8.6 for i in plan.cards):
        return Pick("new", "measured on RTX 3080 20 GB + 10 GB: about 300 instead of 227 tokens/s")
    return Pick("new", "it can run on these cards; measured on RTX 3080, 4090, 5090, RTX PRO 4000 and PRO 6000 (one run each on the rented cards)")


FLASH_NEXT_CONTEXT = 229376               # the longest chat the new core was planned for with Qwen3.8-Flash-Next
FLASH_NEXT_RAM = 88                        # GiB: 48 GB of experts beside the cards, the core's own tables and the system (75 in use when measured)


def flash_next_no(size: str, context: int, cards: list, system: str, ram: float) -> str:
    """Why the new core is not offered for this Qwen3.8-Flash-Next install, "" when it is: Unsloth's UD-Q4_K_XL on Linux with two cards of at
    least the measured sizes. `cards` as in pick_engine; `context` 0: none asked for."""
    a = _ask("qwen38", cards, system, ram, quant=size, **({"max-context": context} if context else {}))
    if a is not None:
        return a["cannot"]
    if size != "UD-Q4_K_XL":
        return "the new core reads Unsloth's UD-Q4_K_XL of this model only"
    if system != "linux":
        return "the new core is for Linux only in this release"
    if any(c < NEW_CORE_CC for _, c in cards):
        return "the new core needs RTX 30 cards or newer"
    vram = sorted((v for v, _ in cards), reverse=True)
    if len(vram) != 2 or vram[0] < BIG_GIB or vram[1] < SECOND_GIB:
        return "for this model the new core needs two cards, of 20 GB and 10 GB or more"
    if context > FLASH_NEXT_CONTEXT:
        return f"the new core takes chats of up to {FLASH_NEXT_CONTEXT} tokens with this model"
    if ram < FLASH_NEXT_RAM:
        return f"the new core needs about {FLASH_NEXT_RAM} GiB of RAM for this model (here {ram:.0f} GiB)"
    return ""


def open_share(plan: Plan, bits: int = 6) -> str:
    """SPEEDY_FC_EC_OPEN for this plan, "" to leave it out. The program takes no more RAM for it than it has to spare."""
    return OPEN_SHARE if bits == 6 and len(plan.cards) == 1 and plan.in_ram > FEW_IN_RAM else ""


def draft_rule(plan: Plan, bits: int = 6) -> dict:
    """On one card under 20 GB every drafted token brings experts from RAM: the draft head's own confidence decides between 1 and 3 drafts instead of
    always 2 (16 GB: 122 against 116 tokens/s, 12 GB: 81 against 75, 8 GB: 50 against 46). From 20 GB on the block drafter writes; it has its own rule."""
    if bits != 6 or len(plan.cards) != 1 or plan.in_ram < SMALL_CARD_IN_RAM:
        return {}
    rule = {"SPEEDY_FC_MTP_CONF": "1", "SPEEDY_FC_MTP_CONF_KMIN": "1", "SPEEDY_FC_MTP_CONF_KMAX": "3", "SPEEDY_FC_MTP_TAU": "0.6"}
    if TWELVE_IN_RAM[0] < plan.in_ram < TWELVE_IN_RAM[1]:  # with the processor's help, two rounds: 132.7 against 130.1 tokens/s; no gain with 8 and 16 GB
        rule.update({"SPEEDY_FC_MTP_CONF_KMIN": "0", "SPEEDY_FC_MTP_CONF_FIRST": "0.6", "SPEEDY_FC_MTP_CONF_KMAX": "2"})
    return rule


def processor_helps(plan: Plan, bits: int = 6) -> dict:
    """On one card under 20 GB the processor computes a part of the experts that are not on the card; the program leaves it off by itself where
    that saves no time, with fewer than 6 cores and with less than 40 GB of RAM."""
    return {"SPEEDY_FC_HOST_EXPERTS": "auto"} if bits == 6 and len(plan.cards) == 1 and plan.in_ram >= SMALL_CARD_IN_RAM else {}


def expert_bits(cards: list, asked: int | None = None, table: tuple = BITS_BY_SIZE) -> int:
    """Bits per expert weight for the new core on this PC. What the person asked for always counts; several cards keep 6. Not used by setup yet."""
    if asked is not None:
        return asked
    plan = new_core_plan(cards)
    if plan is None or len(plan.cards) != 1:
        return 6
    size = cards[plan.cards[0]][0]
    return next(bits if allowed else 6 for upto, bits, allowed in table if size <= upto)


def fast_4bit_hint(cards: list, ram: float = 0) -> str:
    """One line about the named choice, where one card is too small for all experts with 6 bits; "" elsewhere, and with 40 GiB of
    RAM or more on cards of 12 GB and less: there the processor's help makes 6 bits faster (12 GB: 131 against 125 tokens/s, 8 GB: 95 against 71)."""
    plan = new_core_plan(cards)
    if plan is None or len(plan.cards) != 1 or plan.in_ram <= FEW_IN_RAM or (ram >= 40 and plan.in_ram > TWELVE_IN_RAM[0]):
        return ""
    return ("this card is too small for all experts with 6 bits; this keeps them with 4 bits: about 275 instead of 166 tokens/s on an "
            "RTX 3080 20 GB, less exact on long texts")
