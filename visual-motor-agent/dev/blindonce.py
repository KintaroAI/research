"""Task 00399. Score identical windows but assign sparse updates at random."""
import argparse
from pathlib import Path
import sys

import numpy as np

import blindfive
from blindfive import ARMS, FRAMES, FULL, SAVES, SEED, STRIDE, load_weights
from folio_eval import archive
import livefive

MEDIA_RULE = "One update per decision. Shuffle draws every 16 ticks. Hold draws every 256 ticks."


class Router(blindfive.Router):
    def observe(self, costs):
        self.ready = True
        return super().observe(costs)

    def write(self):
        if self.ready:
            self.ready = False
            return self.previous
        return 5


def decisions(arm, costs, stride, length):
    selected, _ = blindfive.decisions(arm, costs, stride, length)
    writers = np.full(length-31, 5, np.uint8)
    writers[::stride] = selected
    return selected, writers


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check
    livefive_check.audit(out, vision, discs, prior, workers, replay, number,
                         arms=ARMS, policy=decisions)


def compare(out, control, budget):
    with np.load(budget/"Greedy"/"training.npz") as other:
        times = other["writes"] < 5
    for arm in ARMS:
        with np.load(out/arm/"training.npz") as x, np.load(control/arm/"training.npz") as y:
            for key in ("chosen", "active"):
                np.testing.assert_array_equal(x[key], y[key], strict=True)
            np.testing.assert_array_equal(x["writes"] < 5, times, strict=True)
            for key in ("scores", "losses", "writes"):
                np.testing.assert_array_equal(x[key][:1], y[key][:1], strict=True)
            actual = x["scores"][np.arange(len(x["chosen"])), x["chosen"]]
            np.testing.assert_array_equal(actual, x["losses"][times], strict=True)
    archive(out/"control.json", dict(count=int(times.sum()), same_schedule=True,
                                     same_first_update=True), False)


def media():
    """Annotate random choices on the opening slide of the live movie."""
    import livefive_media as m
    parser = argparse.ArgumentParser()
    for key in ("out", "vision", "discs", "prior"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args(sys.argv[2:])
    standard = m.intro

    def introduction(data):
        page = standard(data)
        page.box(15, 440, 945, 484, page.image.getpixel((0, 0)))
        page.text(28, 464, "The random schedule ignores errors. A colored square marks who learns now.", 16)
        return page

    try:
        m.intro = introduction
        m.render(args.out, args.prior, spec=sys.modules[__name__], number=384)
    finally:
        m.intro = standard


if __name__ == "__main__":
    if sys.argv[1:2] == ["media"]:
        media()
    elif sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        livefive.main(sys.modules[__name__], 384)
