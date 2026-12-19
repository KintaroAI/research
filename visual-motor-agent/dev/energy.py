"""Task 00217. Let energy, inactivity or surprise affect learning only."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

import learning_mask as M


class Budget:
    """Route a batch using only its errors and the history of earlier batches.

    No clock is reset at world boundaries. Each row goes to A (0), B (1)
    or both (2). Action codes describe the intervention on the newest row.
    """
    withdraw = 12000
    cap = 256
    idle_limit = 500
    burst = 100
    history = 100
    joint = 500

    def __init__(self, rule, steps):
        if rule not in M.ENERGY_RULES or steps < self.withdraw + M.T.WIDTH:
            raise ValueError("Unexpected rule or length")
        self.rule = rule
        self.remaining = steps - self.withdraw - M.T.WIDTH + 1
        self.count = 0
        self.debt = np.zeros(2, dtype=np.int64)
        self.idle = [0, 0]
        self.wins_b = deque(maxlen=self.history)
        self.recent = deque(maxlen=self.history)
        self.left = 0

    def choose(self, error):
        if error.shape != (M.T.BATCH, 2) or error.dtype != np.int64:
            raise ValueError("Expected 8 pairs of int64 squared errors")
        raw = error.argmin(1).astype(np.int8)
        self.count += 1
        if self.count > self.remaining:
            return raw, 0
        if self.rule == "C":
            return (np.full_like(raw, 2), 3) if self.count <= self.joint else (raw, 0)

        fatigue = self.rule in ("A", "D", "E")
        selected = ((error * (self.cap + self.debt)).argmin(1).astype(np.int8)
                    if fatigue else raw.copy())
        action = 0
        if self.rule != "A":
            action = self.guarantee(selected, raw, int(error[0, raw[0]]))
            if self.rule == "E":
                self.wins_b.append(int(raw[1:].sum()))
            if self.rule == "F":
                self.recent.append(int(error[0, raw[0]]))
            self.idle[selected[0]] = 0
            self.idle[1-selected[0]] += 1

        if fatigue:
            b = int(selected.sum())
            delta = M.T.BATCH - 2*b
            self.debt[0] = min(self.cap, max(0, self.debt[0] + delta))
            self.debt[1] = min(self.cap, max(0, self.debt[1] - delta))
        return selected, action

    def guarantee(self, selected, raw, best):
        if self.left == 0:
            idle = int(self.idle[1] > self.idle[0])
            if self.idle[idle] >= self.idle_limit:
                if self.rule == "E":
                    n = (M.T.BATCH - 1) * len(self.wins_b)
                    wins = sum(self.wins_b)
                    if 10 * (wins if idle else n-wins) >= n:
                        return 5
                self.trigger = 1
            elif (self.rule == "F" and self.idle[idle] >= self.history
                  and best * self.history > 2 * sum(self.recent)):
                self.trigger = 2
            else:
                return 0
            self.recipient, self.left = idle, self.burst
        selected[0] = self.recipient
        if raw[0] == self.recipient:
            self.left = 0
            return 4
        self.left -= 1
        return self.trigger


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "tapes"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--run", choices=M.ENERGY_SPECS, required=True)
    args = p.parse_args()
    start, rule, _ = M.spec(args.run)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        M.life(**vars(args), policy=Budget(rule, M.CYCLES[start][-1]))
