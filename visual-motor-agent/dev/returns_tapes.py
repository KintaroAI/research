"""Check task 00210 replay causality and exact stream prefixes against vm-00193."""
import argparse
from pathlib import Path
import numpy as np

from cadence_check import read, replay, require
import cadence_tape as T
from returns_plan import LENGTH


def check(out, previous, seed):
    draws = replay(seed, LENGTH)
    full = {}
    prefix = {}
    for domain in T.DOMAINS:
        frames, starts, success, full[domain] = T.load(out, domain, seed, length=LENGTH)
        np.testing.assert_array_equal(starts, draws)
        original = read(previous / 'tapes' / f'{domain}_s{seed}' / 'meta.json')
        prefix[domain] = dict(ticks=T.LENGTH, updates=T.LENGTH-T.WIDTH+1,
                              frames=T.digest(frames[:T.LENGTH]),
                              replay=T.digest(starts[:T.LENGTH-T.WIDTH+1]))
        require(prefix[domain] == original["record"] and
                T.digest(success[:T.LENGTH]) == original["success"], (domain, seed, "prefix mismatch"))
        print(domain, seed, "matched all vm-00193 prefix hashes and", len(starts), "causal replay rows")
    return full, prefix


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--previous', type=Path, required=True)
    a = p.parse_args()
    for s in (1, 2):
        check(a.out, a.previous, s)
