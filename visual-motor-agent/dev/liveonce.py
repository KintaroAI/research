"""Task 00392. Learn only on the exact window for which all five made a forecast."""
from pathlib import Path
import sys

import numpy as np

from folio_eval import archive
import livefive
from livefive import ARMS, FRAMES, FULL, SAVES, SEED, STRIDE, load_weights

MEDIA_RULE = "One update per scored forecast. Quarter needs over 25% improvement to switch."


class Router(livefive.Router):
    def __init__(self, arm):
        super().__init__(arm)
        self.ready = False

    def observe(self, costs):
        self.ready = True
        return super().observe(costs)

    def write(self):
        if self.ready:
            self.ready = False
            return self.previous
        return 5


def decisions(arm, costs, stride, length):
    import five_check
    winners = five_check.decisions(arm, costs)
    writers = np.full(length-31, 5, np.uint8)
    writers[::stride] = winners
    return winners, writers


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check
    livefive_check.audit(out, vision, discs, prior, workers, replay, number, policy=decisions)


def compare(out, control):
    for arm in ARMS:
        with np.load(out/arm/"training.npz") as a, np.load(control/arm/"training.npz") as b:
            for k in ("writes", "losses", "chosen", "active", "scores"):
                np.testing.assert_array_equal(a[k][:1], b[k][:1], strict=True)
            if a["writes"][1] != 5 or b["writes"][1] == 5:
                raise ValueError("Expected first different update at tick 33")
        clips = [np.load(p/arm/"live.npy", mmap_mode="r")[:1] for p in (out, control)]
        np.testing.assert_array_equal(*clips, strict=True)
    archive(out/"prefix.json", dict(matched_updates=1, first_skip=33, matched_clips=1), False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        livefive.main(sys.modules[__name__], 377)
