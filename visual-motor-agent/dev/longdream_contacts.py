"""Task 469. Locate the first broken board in saved fixed walks and collisions."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require


def events(path, index):
    """Whether all boards are correct before, through, and one step after each event."""
    prefix = np.logical_and.accumulate(path, axis=1)
    i = np.arange(len(path))[:, None]
    require(index.ndim == 2 and index.shape[0] == len(path), "Event list shape")
    require(((index >= 1) & (index < path.shape[1])).all(), "Expected at least one prior step")
    following = index+1 < path.shape[1]
    return dict(before=prefix[i, index-1], through=prefix[i, index],
                next_eligible=following & prefix[i, index],
                next_correct=following & prefix[i, np.minimum(index+1, path.shape[1]-1)])


def compare(first, last):
    """Pair on routes with a correct pre-event history in both evaluations."""
    shared = first['before'] & last['before']
    a, b = first['through'], last['through']
    return {name: mask.sum(0).tolist() for name, mask in (
        ('eligible', shared), ('both', a & b & shared), ('gained', ~a & b & shared),
        ('lost', a & ~b & shared), ('neither', ~a & ~b & shared))}


def measure(out):
    root = out/'eval'
    result = {}
    for mode in ('walk', 'wall'):
        checks = {}
        for tick in (500000, 1000000):
            with np.load(root/str(tick)/(mode+'.npz'), allow_pickle=False) as z:
                good = z['exact']
                require(good.shape == (288, 32) and z['scored'].all(), "Incomplete fixed script")
                if mode == 'walk':
                    states = z['after']
                    arrived = states[:, :, 0] == states[:, :, 1]
                    require(z['moved'].all() and arrived.any(1).all(), "Expected goal and movement")
                    index = arrived.argmax(1)[:, None]
                else:
                    walls = z['wall']
                    require((walls.sum(1) == 8).all() and np.array_equal(~walls, z['moved']),
                            "Expected eight internal walls")
                    index = walls.nonzero()[1].reshape(len(good), 8)
                    require((np.diff(index, axis=1) >= 2).all(), "Expected movement between walls")
                if not checks:
                    common = index.copy()
                np.testing.assert_array_equal(index, common)
                checks[str(tick)] = events(good, index)
        result[mode] = {t: {k: mask.sum(0).tolist() for k, mask in checks[t].items()} for t in checks}
        result[mode]['matched'] = compare(*checks.values())
        print(mode, result[mode], flush=True)
    archive(root/'contacts.json', result, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    measure(parser.parse_args().out)
