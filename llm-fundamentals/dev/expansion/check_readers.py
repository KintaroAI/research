"""Independent F680 CPU recount from saved integer predictions."""
from itertools import product
from numbers import Integral

import numpy as np


def _require(ok, label):
    if not ok:
        raise ValueError('F680 recount: ' + label)


def _panel(rows):
    y, form, pair = (np.asarray(rows[k]) for k in ('y', 'template', 'pair'))
    _require(y.shape == (6144, 3) and form.shape == (6144,) and pair.shape == (6144, 2)
             and all(a.dtype.kind in 'iu' for a in (y, form, pair)), 'panel format')
    _require(np.array_equal(pair, np.sort(y[:, ::2], axis=1)), 'actor pair')
    # Every ordered pair at distance 11–13 occurs in each familiar template
    # with all eight objects. Check coverage without relying on row ordering.
    y, form = y.astype(int), form.astype(int)
    d = (y[:, 0] - y[:, 2]) % 32
    _require(((y >= 0) & (y < [32, 8, 32])).all() and ((0 <= form) & (form < 4)).all()
             and np.isin(np.minimum(d, 32-d), [11, 12, 13]).all()
             and len(np.unique(np.c_[y, form], axis=0)) == len(y), 'familiar study coverage')
    return y, form


def _counts(y, form, pred):
    _require(pred.shape == y.shape and pred.dtype.kind in 'iu'
             and ((pred >= 0) & (pred < [32, 8, 32])).all(), 'prediction format')
    # For each wrong field, assign the error to its true person and mention.
    ix, field = np.nonzero(pred != y)
    people = field != 1
    r, c = ix[people], field[people]
    first = int(np.sum(c == 2 * (form[r] % 2)))
    return dict(n=len(y), exact=len(y)-len(np.unique(ix)),
                per_name=np.bincount(y[r, c], minlength=32).tolist(),
                first=first, second=len(r)-first, item=len(ix)-len(r))


def check(rows, results):
    """Check per-person, mention, item and full-transfer counts."""
    y, form = _panel(rows)
    _require(bool(results), 'no conditions')
    for condition, readers in results.items():
        _require(bool(readers), 'no readers for ' + condition)
        for seed, stats in readers.items():
            key = f'{condition}__{seed}'
            expected = _counts(y, form, np.asarray(rows[key]))
            for field, value in expected.items():
                actual = stats[field]
                scalars = actual if field == 'per_name' else [actual]
                _require(isinstance(scalars, list) and all(isinstance(i, Integral)
                         and not isinstance(i, bool) for i in scalars) and actual == value,
                         key + ' ' + field)
    return True


def _self_test():
    cases = [(a, b, item, t) for a, b, item, t in product(range(32), range(32), range(8), range(4))
             if abs(a-b) in (11, 12, 13, 19, 20, 21)]
    g, r, obj, t = np.array(cases).T
    y = np.c_[g, obj, r]
    p = y.copy()
    p[0] = [11, 7, 0]       # both roles swapped and item wrong
    p[1, 2] = 0             # recipient mentioned first
    p[2, 0] = 11            # giver mentioned first
    rows = dict(y=y, pair=np.sort(y[:, ::2], axis=1), template=t, read__1=p)
    names = [0]*32
    names[0] = names[11] = 2
    good = dict(n=6144, exact=6141, per_name=names, first=3, second=1, item=1)
    check(rows, {'read': {'1': good}})
    for bad in [dict(first=1, second=3), dict(per_name=names[::-1]),
                dict(exact=6139), dict(item=True), dict(item=0)]:
        try:
            check(rows, {'read': {'1': {**good, **bad}}})
        except ValueError:
            continue
        raise AssertionError(bad)


if __name__ == '__main__':
    _self_test()
