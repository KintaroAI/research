"""Task 00288. Audit the open feedback schedule and independently score all images."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import bursts_data
import confirm_audit as C
import hidden_data
from priming_audit import require


ARMS = ("One", "Two", "Three", "Four")
RUNS = tuple((a,t) for t in C.A.SAVES for a in ARMS)


def runs(mask):
    """Return half-open reversal intervals in order of observation."""
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    pairs = changes.reshape(-1, 2)
    require(np.all(pairs[1:,0]-pairs[:-1,1] >= 8), "Fewer than eight clean windows between bursts")
    return [(int(a),int(b)) for a,b in pairs]


def check_noise(mask):
    require(mask.dtype == bool and mask.shape == (7936,), "Invalid open mask")
    require(not mask[:3328].any() and not mask[6400:].any(), "Feedback outside R and N")
    rng = np.random.default_rng([288,2])
    for base in (3328,4864):
        sizes = [2]*6 + [3]*4 + [0]*14
        rng.shuffle(sizes)
        counts = Counter()
        for length, take in zip([40,80,56,80]*6, sizes, strict=True):
            indices = np.flatnonzero(mask[base:base+length])
            if take:
                counts[len(indices)] += 1
                start = 8+int(rng.integers(length-15-take))
                require(np.array_equal(indices, np.arange(start,start+take)), "Open burst mismatch")
                require(start >= 8 and length-start-take >= 8, "Open burst at block edge")
            else:
                require(not len(indices), "Changed unselected block")
            base += length
        require(counts == {2:6, 3:4}, "Wrong per-rule burst counts")
    seq = runs(mask[hidden_data.order()])
    require(Counter(b-a for a,b in seq) == {2:12, 3:8}, "Wrong burst lengths in feedback order")


def audit(out, source, previous):
    require(bursts_data.ARMS == ARMS, "Wrong policies")
    flips = bursts_data.test_noise()
    check_noise(flips)
    manifest = json.loads((out/"manifest.json").read_text())
    require(manifest["flips"]["test"] == np.flatnonzero(flips).tolist(), "Open reversal indices")
    C.forecasts(out, source, previous, C.H.inputs(source), flips, runs=RUNS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "previous"):
        parser.add_argument("--"+key, type=Path, required=True)
    audit(**vars(parser.parse_args()))
