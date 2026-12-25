"""Task 00444. Repeat the original no-teacher Explorer on the students' RTX 3090."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
from cursorblock_train import RATE, START, interact, restore
from cursorboost_train import PRACTICE
from priming_audit import require
from ratecontrol import manifest


def train(out, practice, vision):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the vm-00429 training device")
    files = manifest(practice, PRACTICE)
    name = f"practice/optimizer/{START}.npz"
    with np.load(checked(practice, files, name), allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == START, "Wrong inherited Adam clock")
    control = checked(practice, files, "arms/Explorer/weights/0.npy")
    np.testing.assert_array_equal(state["weights"], np.load(control, allow_pickle=False), strict=True)
    model = restore(vision, state, "Slow", RATE)
    model.opt.steps.fill_(START)
    # The original loop selects the familiarity policy by the exact name Explorer.
    # Keep that name in the metadata and publish the completed run under Control.
    dest = out/"arms"/"Control"
    dest.parent.mkdir(exist_ok=True, parents=True)
    work = out.with_name("."+out.name+"-control")
    require(not dest.exists() and not work.exists(), "Control output already exists")
    work.mkdir()
    interact(work, model, "Explorer", number=429, parent_hash=files[name])
    (work/"arms"/"Explorer").rename(dest)
    (work/"arms").rmdir()
    work.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
