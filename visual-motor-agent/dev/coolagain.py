"""Task 00394. Exact transfer of the vm-00376 update rule to the second stream."""
from pathlib import Path
import sys

import numpy as np

import livecool
from livecool import ARMS, FULL, MEDIA_RULE, Router, SAVES, STRIDE, Cooldown, load_weights
from liveagain import FRAMES, SEED


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check as check
    def decisions(arm, costs, stride, length):
        selected, writers = check.decisions(arm, costs, stride, length)
        with np.load(out/arm/"training.npz") as f:
            writers[livecool.mask(f["losses"])] = 5
        return selected, writers
    check.audit(out, vision, discs, prior, workers, replay, number, seed=321, policy=decisions)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        livecool.compare(*map(Path, sys.argv[2:]))
    else:
        livecool.main(sys.modules[__name__], 379)
