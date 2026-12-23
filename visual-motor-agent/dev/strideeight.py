"""Task 00400. Learn on every eight-frame block without overlapping targets."""
from pathlib import Path
import sys

import numpy as np

from folio_eval import archive
import livefive
from liveonce import ARMS, FRAMES, FULL, Router, SAVES, SEED, decisions, load_weights

STRIDE = 8
MEDIA_RULE = "One update per eight frames. Quarter needs over 25% improvement to switch."


def shared(trace, live):
    """Subsample by issue tick for the shared set of prediction questions."""
    n = len(trace["chosen"])
    if n != 5997 or len(live) != n:
        raise ValueError("Wrong forecast cadence")
    np.testing.assert_array_equal(np.flatnonzero(trace["writes"] < 5), np.arange(n)*STRIDE)
    loss = trace["scores"][np.arange(n), trace["chosen"]]
    np.testing.assert_array_equal(trace["losses"][::STRIDE], loss, strict=True)
    return {k:trace[k][::2] if k in ("active", "chosen", "scores") else trace[k]
            for k in trace}, live[::2]


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check as check
    check.audit(out, vision, discs, prior, workers, replay, number,
                stride=STRIDE, policy=decisions)
    frames, labels = check.movie(prior, SEED)
    report = {}
    for arm in ARMS:
        folder = out/arm
        with np.load(folder/"training.npz") as trace:
            sub, clips = shared(trace, np.load(folder/"live.npy", mmap_mode="r"))
        item = check.live_outcomes(sub, frames, labels, clips, 16)
        # Only the predictions are paired. Update and switch counts are not.
        report[arm] = {w:{k:v for k, v in scores.items() if k not in ("switches", "writes")}
                       for w, scores in item["by_world"].items()}
    archive(out/"shared.json", report, False)


def compare(out, control):
    for arm in ARMS:
        with np.load(out/arm/"training.npz") as a, np.load(control/arm/"training.npz") as b:
            for k in ("scores", "losses", "writes", "active", "chosen"):
                np.testing.assert_array_equal(a[k][:1], b[k][:1], strict=True)
            if a["writes"][8] == 5 or b["writes"][8] != 5:
                raise ValueError("Expected the extra update at tick 40")
        frames = [np.load(p/arm/"live.npy", mmap_mode="r")[:1] for p in (out, control)]
        np.testing.assert_array_equal(*frames, strict=True)
    archive(out/"prefix.json", dict(matched_updates=1, extra_at=40, matched_clips=1), False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        livefive.main(sys.modules[__name__], 385)
