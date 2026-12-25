"""Task 00445. Hold teacher pressure at the time average of vm-00429 Reward."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from cursorteach_train import Teacher, train
from priming_audit import require
from ratecontrol_check import manifest, verified

TEACHERS = "6419cbc1355c7ac1a83ce8fd321092f3db945156d7ab7c4096d45d987a79b50f"
MEAN = 0.571546


def average(penalty):
    """Compute the mean of the nominal coefficients, before float32 rounding."""
    reduced = penalty == np.float32(.1)
    require(penalty.ndim == 1 and penalty.size and penalty.dtype == np.float32
            and bool(np.all(reduced | (penalty == 1.))), "Invalid Reward coefficients")
    return float(1 - Fraction(9 * int(reduced.sum()), 10 * penalty.size))


def check_source(teachers):
    files = manifest(teachers, TEACHERS)
    summary = json.loads(verified(teachers, files, "summary.json").read_text())
    with np.load(verified(teachers, files, "arms/Reward/stream.npz"), allow_pickle=False) as f:
        penalty = f["penalty"]
    require(summary["number"] == 429 and penalty.shape == (100000,)
            and average(penalty) == MEAN == summary["arms"]["Reward"]["exposure"]["mean_penalty"],
            "Different mean penalty in vm-00429")
    print("Verified vm-00429 Reward mean", MEAN, flush=True)


class MeanTeacher(Teacher):
    length = 0
    base_penalty = MEAN

    def __init__(self, arm, net, student, n):
        require(arm == "Mean", "Wrong constant-penalty arm")
        super().__init__("Slow", net, student, n)
        self.hit_penalty = MEAN


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "vision", "teachers"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    check_source(args.teachers)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args.out, args.practice, args.vision, "Mean", teacher_type=MeanTeacher, number=430)
