"""Task 00397. Update the selected model eight ticks later on new data at the same total budget."""
from pathlib import Path
import sys

import numpy as np

from folio_eval import archive
import livefive
from livefive import ARMS, FRAMES, FULL, SAVES, SEED, STRIDE, load_weights
from priming_audit import require

MEDIA_RULE = "Updates occur 8 ticks between decisions, except the last. Quarter needs over 25% improvement."


class Router(livefive.Router):
    def __init__(self, arm):
        super().__init__(arm)
        self.wait = None
        self.t = 31

    def observe(self, costs):
        require(self.wait is None, "Outstanding training decision")
        self.wait = 8
        return super().observe(costs)

    def write(self):
        self.t += 1
        if self.wait is None:
            return 5
        if self.wait == 0 or self.t == 48000:
            self.wait = None
            return self.previous
        self.wait -= 1
        return 5


def decisions(arm, costs, stride, length):
    import five_check
    selected = five_check.decisions(arm, costs)
    writers = np.full(length-31, 5, np.uint8)
    writes = np.arange(32, length+1, stride)+8
    require(writes[-1] == length+8, "Expected a decision at the final tick")
    writes[-1] = length
    writers[writes-32] = selected
    return selected, writers


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check
    livefive_check.audit(out, vision, discs, prior, workers, replay, number, policy=decisions)


def compare(out, control):
    for arm in ARMS:
        with np.load(out/arm/"training.npz") as a, np.load(control/arm/"training.npz") as b:
            for k in ("chosen", "active", "scores"):
                np.testing.assert_array_equal(a[k][:1], b[k][:1], strict=True)
            early = np.flatnonzero(b["writes"] < 5)+32
            late = np.flatnonzero(a["writes"] < 5)+32
            np.testing.assert_array_equal(early, np.arange(32, 48001, 16))
            np.testing.assert_array_equal(late[:-1], early[:-1]+8)
            require(late[-1] == 48000 and len(late) == 2999, "Mismatched update budget")
        clips = [np.load(p/arm/"live.npy", mmap_mode="r")[:1] for p in (out, control)]
        np.testing.assert_array_equal(*clips, strict=True)
    archive(out/"timing.json", dict(first_control=32, first_delayed=40, common_last=48000,
                                    shifted_windows=2998, updates=2999), False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        livefive.main(sys.modules[__name__], 382)
