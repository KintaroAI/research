"""Post-hoc reading of the very same true and restored tiles in vm455."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require


def diagnose(y, z):
    """Count tiles and frames separately. Extra obstacles may coexist with missed ones."""
    require(y.shape == z.shape and y.shape[-1] == 36 and y.max() <= 4 and z.max() <= 5, 'Invalid tiles')
    counts = np.bincount((6*y+z).ravel(), minlength=30).reshape(5, 6)
    extra = ((y != 4) & (z == 4)).any(-1)
    missed = ((y == 4) & (z != 4)).any(-1)
    return dict(matrix=counts.tolist(), extra=int(extra.sum()), missed=int(missed.sum()),
                exact=int((~extra & ~missed & (z != 5).all(-1)).sum()))


def run(out):
    report = dict(rows=['empty', 'cross', 'ring', 'both', 'obstacle'], extra_column='tie')
    with np.load(out/'scores.npz', allow_pickle=False) as z:
        for key in ('small', 'large'):
            row = diagnose(z['truth'][:, -8:], z[key+'_labels'][:, -8:])
            require(row['exact'] == z[key+'_blocks'][:, -8:].sum(), 'Obstacle counts disagree')
            report[key] = row
            print(key, row)
    archive(out/'confusion.json', report, False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    run(ap.parse_args().out)
