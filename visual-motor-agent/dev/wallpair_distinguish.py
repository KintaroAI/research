"""Can the same board prompt a correct obstruction and a correct displacement?"""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from mazecursor_verify import step
from paired_eval import boards
from priming_audit import require
from wallpair_train import TICKS


def distinguish(starts, guesses):
    """Cross each internal obstruction with each open direction from the same cell."""
    old = np.repeat(starts, 4, axis=0)
    expected, _, contact = step(old, np.tile(np.arange(4), len(starts)))
    wall = contact.reshape(-1, 4)
    opened = (expected[:, 0] != old[:, 0]).reshape(-1, 4)
    correct = (guesses == expected.reshape(-1, 4, 3)).all(-1)
    pairs = wall[:, :, None] & opened[:, None, :]
    both = pairs & correct[:, :, None] & correct[:, None, :]
    relevant = pairs.any((1, 2))
    all_correct = relevant & (correct | ~(wall | opened)).all(1)
    return dict(pairs=int(pairs.sum()), both=int(both.sum()), starts=int(relevant.sum()),
                any_pair=int(both.any((1, 2)).sum()), all=int(all_correct.sum()),
                copied_on_open=int(((guesses == starts[:, None]).all(-1) & opened).sum()))


def read(out):
    with np.load(out/'eval/probes.npz', allow_pickle=False) as z:
        starts = z['starts']
    results = {}
    for tick in TICKS:
        with np.load(out/f'eval/{tick}/predictions.npz', allow_pickle=False) as z:
            guesses = boards(z['inserted'][:, :4, 0])
            require(guesses.shape == (len(starts), 4, 3), 'Need four directions')
            results[str(tick)] = distinguish(starts, guesses)
        print(tick, results[str(tick)])
    archive(out/'distinguish.json', results, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    read(parser.parse_args().out)
