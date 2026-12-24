"""Task 00437. A single visible obstacle that changes only with the target."""
from functools import lru_cache

import numpy as np

import cursor_world as base
import square_world as squares

ARMS = ("Ordinary", "Explorer")
TICKS = (0, 500, 3000, 6000, 12000, 25000, 50000, 75000, 100000)
END = TICKS[-1]
AUDIT = (1, 50000, END-1, END)
SEED, LIGHT_SEED, TEST_SEED = 43701, 43702, 43703
GRAY = 122


def paint(frame, block):
    y, x = divmod(int(block), 6)
    frame[..., 17+8*y:24+8*y, 9+8*x:16+8*x] = GRAY
    return frame


def draw(cursor, target, block):
    return paint(squares.draw(cursor, target), block)


def signal(cursor, target, block, action, lights):
    return paint(squares.signal(cursor, target, action, lights), block)


def move(cursor, action, block):
    dest = base.move(cursor, action)
    return cursor if dest == block else dest


def reserved(g):
    return g ^ 1, g + (6 if g//6 % 2 == 0 else -6)


def trials():
    paired, axial, bent = [], [], []
    for g in range(36):
        h, v = reserved(g)
        paired.extend((h+v-g, g, b) for b in (v, h))
        for c in range(36):
            for b in (h, v):
                if c == b or c == g:
                    continue
                if c//6 == g//6 or c % 6 == g % 6:
                    if base.distance(c, g) == 1+base.distance(c, b):
                        axial.append((c, g, b))
                elif b == v and c//6 == v//6 and c != h+v-g:
                    bent.append((c, g, b))
    return np.asarray(paired+sorted(axial)+sorted(bent), np.int16)


@lru_cache(maxsize=36)
def options(cursor):
    """Route labels affect sampling only. Every action is chosen from pixels."""
    groups = ([], [])
    for goal in range(36):
        if cursor == goal:
            continue
        route = {cell for cell, _ in base.path(cursor, goal)}
        for block in range(36):
            if block not in (cursor, goal, *reserved(goal)):
                groups[int(block in route)].append((goal, block))
    return tuple(tuple(group) for group in groups)


@lru_cache(maxsize=1024)
def candidates(cursor, old_block, on_path):
    return tuple(pair for pair in options(cursor)[on_path] if pair[1] != old_block)


class Game:
    def __init__(self):
        self.rng = np.random.default_rng(SEED)
        self.reset = True
        self.current = None

    def refresh(self, cursor):
        old = self.current[2] if self.current is not None else -1
        pool = candidates(cursor, old, int(self.rng.integers(2)))
        goal, block = pool[self.rng.integers(len(pool))]
        self.current = (cursor, goal, block)
        self.used = 0
        self.reset = False

    def start(self):
        self.refresh(int(self.rng.integers(36)))

    def act(self, action):
        if self.reset:
            raise RuntimeError("Reset the game before acting")
        c, g, b = self.current
        if action == "C" and c == g:
            self.refresh(c)
        else:
            self.current = (move(c, action, b), g, b)
            self.used += 1
            self.reset = self.used == 12
        return self.current
