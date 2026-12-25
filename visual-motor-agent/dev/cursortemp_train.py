"""Tasks 00441–00442. Sample Explorer's action after its usual familiarity adjustment."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
from cursorblock_train import RATE, START, W, interact, restore
from cursorboost_train import PRACTICE
from cursortrace_train import Credit
from priming_audit import require
from ratecontrol import manifest
from square_world import COMMANDS

TRACE = "e80b6e0e2ca3658af68e43ed9d8f8e9f166ca09d450c7f6ee073036506194f07"
ARMS = ("Low", "Medium", "Adaptive")
SEED = 44101


def draw(scores, temperature, u):
    # Compute in float64. Pin the last boundary to one despite rounding.
    weights = np.exp((scores-scores.max())/temperature)
    cdf = np.cumsum(weights/weights.sum())
    cdf[-1] = 1.
    return COMMANDS[cdf.searchsorted(u, side="right")]


class Sampler:
    def __init__(self, arm, n):
        self.arm = arm
        self.level = {"Low": 3, "Medium": 5, "Adaptive": 1, "Repeat": 0}[arm]
        self.seed = SEED
        self.uniform = np.random.default_rng(self.seed).random(n)
        self.greedy = np.empty(n, "S1")
        self.temperature = np.empty(n, np.float64)

    def choose(self, i, pixels, penalty, greedy, start, repeated):
        if self.arm == "Repeat":
            # The previous outcome is known before this decision. A target change
            # or timeout starts fresh even if the previous attempt ended in a loop.
            self.level = 5 if repeated and not start else 0
        elif self.arm == "Adaptive":
            if start:
                self.level = 1
            elif repeated:
                self.level = min(5, self.level+2)
            else:
                self.level = max(1, self.level-1)
        self.temperature[i] = self.level/100
        self.greedy[i] = greedy
        if self.level == 0:
            return greedy
        scores = pixels.mean((0, 2, 3), dtype=np.float64) - penalty
        return draw(scores, self.temperature[i], self.uniform[i])


def train(out, practice, trace, vision, arm):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training device")
    files = manifest(practice, PRACTICE)
    name = f"practice/optimizer/{START}.npz"
    with np.load(checked(practice, files, name), allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == START, "Wrong inherited Adam clock")
    control = checked(trace, manifest(trace, TRACE), "arms/Trace/weights/0.npy")
    np.testing.assert_array_equal(state["weights"], np.load(control, allow_pickle=False), strict=True)
    model = restore(vision, state, "Slow", RATE)
    model.opt.steps.fill_(START)
    credit = Credit("Trace", model.opt.weights, W.END)
    model.adjust_gradient = credit.adjust
    interact(out, model, arm, number=427 if arm == "Repeat" else 426, parent_hash=files[name], credit=credit,
             sampler=Sampler(arm, W.END))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, "Repeat"), required=True)
    for flag in ("out", "practice", "trace", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
