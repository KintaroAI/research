"""Task 00390. Suspend gradient updates for 31 ticks after a different writer wins."""
from pathlib import Path
import sys

import numpy as np

from folio_eval import archive
import livefive
from livefive import ARMS, FRAMES, FULL, SAVES, SEED, STRIDE, load_weights
from priming_audit import require

MEDIA_RULE = "Both pause updates for 31 ticks after a writer change. Quarter requires over 25% improvement."


class Router(livefive.Router):
    def __init__(self, arm):
        super().__init__(arm)
        self.remaining = 0

    def observe(self, costs):
        before = self.previous
        winner = super().observe(costs)
        if before is not None and winner != before:
            self.remaining = 31
        return winner

    def write(self):
        if self.remaining:
            self.remaining -= 1
            return 5  # Sentinel outside the five possible indices.
        return self.previous


def decisions(arm, costs, stride, length):
    """Audit separately by unioning the discarded intervals."""
    import five_check
    selected = five_check.decisions(arm, costs)
    writers = np.repeat(selected, stride)[:length-31]
    for onset in stride*(np.flatnonzero(selected[1:] != selected[:-1])+1):
        writers[onset:onset+31] = 5
    return selected, writers


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check
    livefive_check.audit(out, vision, discs, prior, workers, replay, number, policy=decisions)


def compare(out, control, *, stride=STRIDE):
    """Check the common updates, decisions and predictions before the first pause."""
    summary = {}
    for arm in ARMS:
        def load(root):
            with np.load(root/arm/"training.npz") as f:
                return dict(f)
        a, b = load(out), load(control)
        require((b["writes"] < 5).all(), "Control already paused")
        j = int(np.flatnonzero(a["writes"] == 5)[0])
        require(j % stride == 0 and j > 0, "Expected a writer handoff")
        before = j//stride+1
        for k in ("writes", "losses"):
            np.testing.assert_array_equal(a[k][:j], b[k][:j], strict=True)
        for k in ("chosen", "active", "scores"):
            np.testing.assert_array_equal(a[k][:before], b[k][:before], strict=True)
        require(a["chosen"][before-1] != a["chosen"][before-2], "Unexpected first pause")
        live = [np.load(p/arm/"live.npy", mmap_mode="r")[:before] for p in (out, control)]
        np.testing.assert_array_equal(*live, strict=True)
        summary[arm] = dict(matched_updates=j, first_skip=j+32, matched_clips=before)
    archive(out/"prefix.json", summary, False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        livefive.main(sys.modules[__name__], 375)
