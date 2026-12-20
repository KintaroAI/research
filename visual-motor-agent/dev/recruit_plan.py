"""Task 00219. Visit timing and a three-way, newest-only inactivity budget."""
import numpy as np

BLOCK = 2_000
BRANCH = 240_000
INTRO = 244_000
END = 340_000
WITHDRAW = END - 12_000
ROUTES = ("court", "discs", "orbit")
CHECKPOINTS = (244000, 246000, 262000, 292000, 316000, 328000, 334000, 340000)
RULES = ("Plain", "Hunger", "Known")
SPECS = {f"{rule}_s{seed}": (rule, seed)
         for seed in (1, 2) for rule in ("Base", *RULES)}


def visits(seed, base):
    if seed not in (1, 2):
        raise ValueError("Invalid order")
    old = (seed-1, 2-seed)
    if base:
        return old * (BRANCH // (2*BLOCK))
    return old * (INTRO // (2*BLOCK)) + (2, *old) * ((END-INTRO) // (3*BLOCK))


def labels(origins, seed, base):
    """Known and Base only. Assignment depends on the last observed frame."""
    return np.asarray(visits(seed, base), dtype=np.int8)[(origins + 31)//BLOCK]


class Hunger:
    """Observe only raw choices. Count time without a newest row, irrespective of replay."""
    def __init__(self):
        self.idle = [0, 0, 0]
        self.left = 0
        self.target = None

    def choose(self, raw):
        choice = raw.copy()
        action = 0
        if not self.left and max(self.idle) >= 500:
            self.target = self.idle.index(max(self.idle))
            self.left = 100
        if self.left:
            if raw[0] == self.target:
                self.left = 0
                action = 2
            else:
                choice[0] = self.target
                self.left -= 1
                action = 1
        self.idle = [0 if choice[0] == i else value+1 for i, value in enumerate(self.idle)]
        return choice, action
