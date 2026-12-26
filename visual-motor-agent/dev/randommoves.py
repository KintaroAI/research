"""Task 481. Explore uniformly on 5% of commands and observe real consequences."""
import argparse
from pathlib import Path

import numpy as np
import torch

import longmentor as pair
from ratecontrol_check import manifest, verified

REFERENCE = '1a884c68d3f646359f0da0ae7e9a19357149a4d0bdb0e319fdd580e76a4c5054'
SEED = 48101
COUNT = 600


def schedule():
    rng = np.random.default_rng(SEED)
    directions = np.full(pair.STOP, -1, dtype=np.int8)
    for begin in range(pair.START, pair.STOP, pair.START):
        positions = begin+np.sort(rng.choice(pair.START, COUNT, replace=False))
        directions[positions] = rng.integers(0, 4, COUNT, dtype=np.int8)
    return directions


def run(reference, **paths):
    # Fix the intervention stream before any observations or live decisions.
    forced = schedule()
    metadata = dict(random_seed=SEED, random_per_block=COUNT, reference=REFERENCE)
    files = manifest(reference, REFERENCE)
    verified(reference, files, 'config.json')
    verified(reference, files, 'mazes.npz')
    print('Scheduled directions', np.bincount(forced[forced >= 0]).tolist())
    pair.run(**paths, forced=forced, metadata=metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'previous', 'vision', 'parent', 'control', 'first', 'reference'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = vars(parser.parse_args())
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**args)
