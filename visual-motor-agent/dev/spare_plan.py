"""Task 00220. Recruit the spare when both incumbent experts repeatedly miss."""
from collections import deque

import numpy as np

from recruit_plan import BLOCK, BRANCH, CHECKPOINTS, END, INTRO, ROUTES, WITHDRAW, labels, visits


RULES = ("Known", "Plain", "Novel")
SPECS = {f"{rule}_s{seed}": (rule, seed)
         for rule in ("Base", *RULES) for seed in (1, 2)}
CONTROL = tuple(r for r, (rule, _) in SPECS.items() if rule in ("Base", "Known"))


def thresholds(errors):
    """Use only earlier raw winners and errors, separately for A and B."""
    if errors.shape != (40000, 2) or errors.dtype != np.int64 or errors.min() < 0:
        raise ValueError("Expected the last 40,000 pairs of newest squared errors")
    winners = errors.argmin(1)
    result = []
    for i in range(2):
        sample = errors[winners == i, i]
        if not len(sample):
            raise ValueError("An incumbent has no calibration wins")
        result.append(int(np.sort(sample)[(95*len(sample)-1)//100]))
    return result


class Novelty:
    """Only a persistent, shared miss can open the next 100-row opportunity."""
    def __init__(self):
        self.recent = deque(maxlen=64)
        self.until = self.retry = self.row = 0

    def choose(self, raw, surprise):
        row = self.row
        self.row += 1
        self.recent.append(bool(surprise))
        opened = (row >= self.retry and surprise and len(self.recent) == 64
                  and sum(self.recent) >= 48)
        if opened:
            self.until = row + 100
            self.retry = row + 500
        action = 0
        choice = raw.copy()
        if row < self.until:
            if not surprise or raw[0] == 2:
                action = 3 if not surprise else 2
                self.until = row
            else:
                choice[0] = 2
                action = 1
        return choice, action, opened
