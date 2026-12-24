"""Task 00440. On a hit, reuse a fading average of this attempt's movement gradients."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from command_train import checked
from cursorblock_train import RATE, START, interact, restore
from cursorboost_train import PRACTICE
from folio_eval import archive
from priming_audit import require
from ratecontrol import manifest

BOOST = "ff8cd5b5fec68ef0f33d9a9be9ab41a994869a05d0998d266d2e83412dca08ec"
MEAN = 3.2028e-6
ARMS = ("Mean", "Trace")


class Credit:
    """A single vector, scaled at the moment the game confirms the click."""
    decay = .75
    audit = 20

    def __init__(self, arm, weights, decisions):
        self.strength = .5 if arm == "Trace" else 0.
        self.rate = RATE if self.strength else MEAN
        self.mass = 0.
        self.history = np.empty((decisions, 3), np.float32)
        self.flags = weights.new_zeros(3)
        self.trace = torch.zeros_like(weights) if self.strength else None

    def observed(self, i, move, hit, timeout):
        # The flags live at a stable device address for the captured update graph.
        clear = hit or timeout
        if hit:
            require(self.mass > 0., "Hit without a move on this attempt")
        gain = self.strength/self.mass if hit else 0.
        self.history[i] = move, clear, gain
        self.mass = 0. if clear else self.decay*self.mass + move
        if self.trace is not None:
            self.flags.copy_(torch.from_numpy(self.history[i]))

    @torch.no_grad()
    def adjust(self, gradient):
        move, clear, gain = self.flags.unbind()
        combined = gradient + gain*self.trace
        self.trace.copy_((self.trace*self.decay + move*gradient)*(1-clear))
        return combined

    def save(self, folder, t):
        if self.trace is not None and t in (self.audit, 99999, 100000):
            archive(folder/f"trace_{t}.npy", self.trace.cpu().numpy(), False)


def train(out, practice, boost, vision, arm):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training device")
    files = manifest(practice, PRACTICE)
    reference = checked(boost, manifest(boost, BOOST), "summary.json")
    prior = json.loads(reference.read_text())["arms"]["Boost"]["exposure"]
    require(prior["mean_rate"] == MEAN, "Wrong constant-rate control")
    name = f"practice/optimizer/{START}.npz"
    with np.load(checked(practice, files, name), allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == START, "Wrong inherited Adam clock")
    control = checked(practice, files, "arms/Explorer/weights/0.npy")
    np.testing.assert_array_equal(state["weights"], np.load(control, allow_pickle=False), strict=True)
    model = restore(vision, state, "Slow", MEAN if arm == "Mean" else RATE)
    model.opt.steps.fill_(START)
    credit = Credit(arm, model.opt.weights, 100000)
    if credit.trace is not None:
        model.adjust_gradient = credit.adjust
    interact(out, model, arm, number=425, parent_hash=files[name], credit=credit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    for flag in ("out", "practice", "boost", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
