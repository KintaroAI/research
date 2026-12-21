"""Tasks 00255 and 00256. Spatial shifts, fixed letter substitution and passive Discs."""
import hashlib
from pathlib import Path

import numpy as np

import shift_data as S
from shift_data import render

CYCLE = np.random.default_rng(255).permutation(16).astype(np.uint8)
RANK = np.argsort(CYCLE)
LENGTH = 500
SOLO = (0, 48000, 96000)
MIXED = (0, 96000, 192000, 480000, 720000, 959500, 960000, 963000, 972000,
         1008000, 1056000, 1104000, 1152000, 1200000, 1202000, 1206000)
TAPE_HASH = "ff181d1a357aa435017f49db2899d8402478a79766c8b60aa8591cbb9a388711"


def substitute(ids, turns):
    return CYCLE[(RANK[ids] + turns) % 16]


def exam(rule):
    ref = S.exam("right")
    if rule == "A":
        return ref
    if rule != "D":
        raise ValueError("Expected a letter rule")
    page = ref["history"][0, :, -1]
    turns = (np.arange(7)[:, None] + np.arange(-23, 9))//7
    block = substitute(page[None, :, None], turns[:, None, :, None])
    return dict(history=block[:, :, :24].copy(), future=block[:, :, 24:].copy(),
                recordings=ref["recordings"])


def schedule(other, solo):
    if other not in ("D", "Discs"):
        raise ValueError("Unknown partner")
    if solo:
        return [(other, i) for i in range(192)]
    plan = [("A", i) if i%2 == 0 else (other, i//2) for i in range(1920)]
    plan.extend(("A", i) for i in range(1920, 2400))
    plan.extend((other, i) for i in range(960, 972))
    return plan


def grid(rule, number):
    if rule not in ("A", "D") or number < 0:
        raise ValueError("Unknown letter episode")
    return np.random.default_rng([241 if rule == "A" else 255, 1, number]).permutation(16).astype(np.uint8)


def episode(rule, number):
    first = grid(rule, number)
    turns = np.arange(LENGTH)[:, None]//7
    if rule == "A":
        return first[(np.arange(16)-turns) % 16]
    return substitute(first, turns)


def check_grids():
    """Reject overlap, including arbitrary compositions of both rule cycles."""
    def key(board):
        # Spatial rotation and a global offset in cycle rank commute. Quotient out both.
        r = RANK[board]
        rotations = r[(np.arange(16)[:, None]+np.arange(16)) % 16]
        return min(row.tobytes() for row in ((rotations-rotations[:, :1]) % 16).astype(np.uint8))
    boards = [grid(rule, i) for rule, i in schedule("D", False)]
    boards.extend(exam("A")["history"][0, :, -1])
    if len({key(b) for b in boards}) != len(boards):
        raise ValueError("Board orbits overlap")
    for rule in ("A","D"):
        ex = exam(rule)
        if np.any(np.all(ex["future"][:, :, 6:7] == ex["history"], axis=-1)):
            raise ValueError("Answer already in context")


def discs(path: Path):
    frames = np.load(path, allow_pickle=False, mmap_mode="r")
    if (frames.dtype != np.uint8 or frames.shape != (500000,64,64)
            or hashlib.sha256(frames).hexdigest() != TAPE_HASH):
        raise ValueError("Expected the original vm-00196 seed 1 Discs frames")
    return frames


def frames(rule, index, tape):
    if rule == "Discs":
        return tape[index*LENGTH:(index+1)*LENGTH].copy()
    return render(episode(rule,index))
