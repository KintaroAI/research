"""Task 00439. Only change Explorer's step size after the world confirms success."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
from cursorblock_train import RATE, START, interact, restore
from priming_audit import require
from ratecontrol import manifest

PRACTICE = "3d0ea99abe9466444af071539495702d7a26fbc1a5003114e5152513a3024328"


class Boost:
    high, length = 4.5e-6, 4
    audit = 20  # Covers the control's first successful click at decision 15 and the return to base.

    def __init__(self):
        self.until = 0

    def rate(self, tick, hit):
        if hit:
            self.until = tick + self.length - 1
        return self.high if tick <= self.until else RATE


def train(out, practice, vision):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training device")
    files = manifest(practice, PRACTICE)
    name = f"practice/optimizer/{START}.npz"
    with np.load(checked(practice, files, name), allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == START, "Wrong inherited Adam clock")
    control = checked(practice, files, "arms/Explorer/weights/0.npy")
    np.testing.assert_array_equal(state["weights"], np.load(control, allow_pickle=False), strict=True)
    model = restore(vision, state, "Slow", RATE)
    model.opt.steps.fill_(START)
    interact(out, model, "Explorer", number=424, parent_hash=files[name], boost=Boost())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
