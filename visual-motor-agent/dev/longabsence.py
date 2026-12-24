"""Task 00421. Four 100k blocks with one shared predictor per learning rule."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from priming_audit import require
import ratecontrol as base
import ratecontrol_eval


ARMS = ("Ordinary", "Slow", "Random", "Thirty")
BUDGETS = dict(Ordinary=base.WIDTH, Slow=base.WIDTH, Random=base.K, Thirty=3*base.K)
RATES = dict(Ordinary=3e-5, Slow=base.RATES["Dense"], Random=3e-5, Thirty=3e-5)
END = 400000
SAVES = (0, 500, 2000, 10000, 25000, 50000, 75000, 100000,
         *(start+d for start in (100000, 200000, 300000)
           for d in (32, 100, 500, 1000, 2000, 4000, 10000, 25000, 50000, 75000, 100000)))
AUDIT = (31, 32, 100000, 100001, 200000, 200001, 300000, 300001, 399999, END)
FRAMES = "e5de4b9f065607be560f55b56e73731c95245110465bb42b7661720eb48c5b6c"


def arrange(visits):
    """vm-00402 visits are interleaved Discs, A, Breakout, each lasting 2k ticks."""
    discs, letters, court = (visits[i::3] for i in range(3))
    require(len(letters) >= 100 and len(discs) >= 50 and len(court) >= 50, "Incomplete visits")
    return np.concatenate((letters[:50], discs[:50], court[:50], letters[50:100]))


def train(out, arm, vision, discs, million):
    parent, recording = base.source_data(discs, million)
    blocks = arrange(recording.numpy().reshape(500, 2000, 64, 64))
    require(hashlib.sha256(blocks).hexdigest() == FRAMES, "Unexpected long visits")
    tape = torch.from_numpy(blocks.reshape(END, 64, 64))
    random = BUDGETS[arm] != base.WIDTH
    require(("3090" if random else "4090") in torch.cuda.get_device_name(), "Wrong training card")
    with torch.cuda.stream(torch.cuda.Stream()):
        base.fit(out, arm, vision, parent, tape, "Random" if random else "Dense",
                 BUDGETS[arm], RATES[arm], SAVES, AUDIT, FRAMES, dict(million=base.MILLION))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("train", "eval"):
        cmd = modes.add_parser(name)
        for option in ("out", "vision"):
            cmd.add_argument("--"+option, type=Path, required=True)
        if name == "train":
            for option in ("discs", "million"):
                cmd.add_argument("--"+option, type=Path, required=True)
            cmd.add_argument("--arm", choices=ARMS, required=True)
        else:
            cmd.add_argument("--follow", action="store_true")
    options = vars(parser.parse_args())
    torch.use_deterministic_algorithms(True)
    if options.pop("mode") == "train":
        train(**options)
    else:
        require("4090" in torch.cuda.get_device_name(), "Wrong evaluation card")
        ratecontrol_eval.evaluate(arms=ARMS, saves=SAVES, **options)
