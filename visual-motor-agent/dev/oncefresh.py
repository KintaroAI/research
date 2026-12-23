"""Task 00398. Reuse the sparse policies on the precommitted third recording."""
from pathlib import Path
import sys

import numpy as np

from folio_eval import archive
from freshfive import FRAMES, SEED, STREAM
import livefive
from liveonce import ARMS, FULL, MEDIA_RULE, Router, SAVES, STRIDE, decisions, load_weights


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check
    livefive_check.MOVIES[SEED] = (FRAMES, STREAM)
    livefive_check.audit(out, vision, discs, prior, workers, replay, number, seed=SEED, policy=decisions)


def compare(out, control):
    # Only Quarter has a dense control on this recording.
    left, right = (root/"Quarter" for root in (out, control))
    with np.load(left/"training.npz") as a, np.load(right/"training.npz") as b:
        for k in ("writes", "losses", "chosen", "active", "scores"):
            np.testing.assert_array_equal(a[k][:1], b[k][:1], strict=True)
        if a["writes"][1] != 5 or b["writes"][1] == 5:
            raise ValueError("Expected first different update at tick 33")
    clips = [np.load(p/"live.npy", mmap_mode="r")[:1] for p in (left, right)]
    np.testing.assert_array_equal(*clips, strict=True)
    archive(out/"prefix.json", dict(control="Quarter", matched_updates=1,
                                    first_skip=33, matched_clips=1), False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        livefive.main(sys.modules[__name__], 383)
