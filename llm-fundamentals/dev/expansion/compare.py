"""Conditional, paired bootstrap for the four objective contrasts on study rows."""
import sys
from pathlib import Path

import numpy as np

from event_memory.common import dump
from .check_windows import paired_intervals


def align(out, name):
    with np.load(out/f'{name}.npz') as raw:
        return {k:raw[k] for k in raw}


def compare(out):
    report = {}
    for arm, other in [('R','RC'), ('RP','RCP'), ('R','RP'), ('RC','RCP')]:
        delta = report[f'{other}-{arm}'] = {}
        for variant in ['clean', 'middle']:
            by_set = delta[variant] = {}
            for dataset in ['stories','roles']:
                left, right = (align(out, f'{m}-{variant}-{dataset}') for m in (arm, other))
                by_set[dataset] = paired_intervals(left, right)
    dump(out/'paired.json', report)


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
