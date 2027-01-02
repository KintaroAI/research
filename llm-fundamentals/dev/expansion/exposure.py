"""F679 supplementary counts of exact training hits and errors on intact words."""
import sys
from pathlib import Path

import numpy as np

from event_memory.common import dump
from .compare import align
from .panels import sample


def records(x):
    a = np.ascontiguousarray(x, dtype='<u2')
    return a.view('V'+str(a.shape[1]*2)).ravel()


def check(root, out):
    train = np.memmap(root/'exp_00257/001_corpus/train.bin', mode='r', dtype='<u2')
    starts, actual = sample(train, 12000, 96, 679)
    np.testing.assert_array_equal(starts, align(out, 'draws')['starts'])
    study = {s:align(out, 'original-clean-'+s)['x'] for s in ['stories','roles']}
    results = {}
    # Compare complete or aligned eight-ID spans. One hit per study row.
    for label, offsets in [('full', [0]), ('only_middle', [4]), ('any_child', [0,4,8])]:
        width = 16 if label == 'full' else 8
        mask = {k:np.zeros(len(x), dtype=bool) for k,x in study.items()}
        for offset in offsets:
            seen = np.sort(records(actual[:, offset:offset+width]))
            for key, x in study.items():
                target = records(x[:, :16] if width == 16 else x[:, 4:12])
                hit = np.minimum(len(seen)-1, np.searchsorted(seen, target))
                mask[key] |= seen[hit] == target
        results[label] = {k:int(v.sum()) for k,v in mask.items()}
    for arm in ['R','RC','RP','RCP']:
        row = align(out, arm+'-middle-roles')
        gold = np.lib.stride_tricks.sliding_window_view(row['x'], 8, axis=1)[:, ::4]
        complete = (gold == row['ids']).all((1,2)) & (row['family'] < 2)
        missed = (row['y'] != row['prediction']).any(1)
        results[arm] = dict(complete=int(complete.sum()), failed=int((missed & complete).sum()))
    print(results)
    dump(out/'exposure.json',results)


if __name__ == '__main__':
    check(*map(Path, sys.argv[1:]))
