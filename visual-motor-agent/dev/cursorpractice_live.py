"""Task 00438. Resume the visible-practice predictor in the original obstacle world."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_train import digest
from cursorblock_train import RATE, START, W, interact, restore
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
import shared_vision


def train(out, parent, vision, arm):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training device")
    manifest(parent, SOURCE)
    folder = out/"practice"
    info = json.loads((folder/"info.json").read_text())
    require(info["number"] == 423 and info["parent"] == SOURCE and info["updates"] == START
            and info["vision"] == shared_vision.SHA256 and info["lr"] == 3.e-5, "Wrong practice")
    path = folder/"optimizer"/f"{START}.npz"
    with np.load(path, allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == START, "Wrong Adam clock")
    np.testing.assert_array_equal(state["weights"], np.load(folder/"weights"/f"{START}.npy",
                                                           allow_pickle=False), strict=True)
    model = restore(vision, state, "Slow", RATE)
    model.opt.steps.fill_(START)
    interact(out, model, arm, number=423, parent_hash=digest(path.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=W.ARMS, required=True)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
