"""F678 independent CPU recount. Uses NumPy and saved rows only."""
from itertools import combinations

import numpy as np


VARIANTS = ('original', 'reverse', 'mention_swap', 'splice', 'rewrite',
            'binary_splice', 'binary_rewrite')


def require(ok, why):
    if not ok:
        raise ValueError(f'F678 recount: {why}')


def _quartets(rows):
    """Identify the four variations by semantic labels, without relying on row order."""
    y, form = rows['y'], rows['template']
    pair = np.sort(y[:, ::2], axis=1)
    family, flip = form // 2, y[:, 0] > y[:, 2]
    require(np.array_equal(rows['pair'], pair), 'actor identities')
    require(np.array_equal(rows['family'], family), 'grammar families')
    require(np.array_equal(rows['flip'], flip), 'transfer direction')
    wanted = {(a, b) for a, b in combinations(range(32), 2) if min(b-a, 32-b+a) in (11, 12, 13)}
    require(set(map(tuple, pair)) == wanted, 'study pairs')
    require(form.min() >= 0 and form.max() < 8, 'template range')
    require(y[:, 1].min() >= 0 and y[:, 1].max() < 8, 'object range')
    _, group, count = np.unique(np.column_stack([pair, y[:, 1], family]), axis=0,
                                return_inverse=True, return_counts=True)
    require(len(count) == len(wanted)*8*4 and np.all(count == 4), 'missing quartet')
    grid = np.full((len(count), 2, 2), -1)
    grid[group.ravel(), form%2, flip.astype(int)] = np.arange(len(y))
    require(grid.min() >= 0, 'missing variation')
    q = grid.reshape(-1, 4)
    outer = rows['x'][:, [0, 1, 2, 3, 12, 13, 14, 15]]
    require(np.all(outer[q] == outer[q[:, :1]]), 'changing filler')

    # The F271 subjects and objects have fixed single-piece positions.
    places = np.array([(1, 4, 6), (6, 4, 1)]*3 + [(1, 5, 3), (6, 4, 0)])
    tokens = np.take_along_axis(rows['x'][:, 4:12], places[form], axis=1)
    for cols, size in (([0, 2], 32), ([1], 8)):
        identities = np.column_stack([y[:, cols].ravel(), tokens[:, cols].ravel()])
        require(len(np.unique(identities, axis=0)) == size and
                len(np.unique(identities[:, 1])) == size, 'role-to-word mapping')
    return grid


def check(rows, results):
    """Check all six counts for every arm, including roles on intact middle words."""
    x, y = rows['x'], rows['y']
    require(x.shape == (len(y), 16) and y.shape == (len(x), 3), 'panel shape')
    grid = _quartets(rows)
    index = grid.reshape(-1, 4)
    f = rows['family'][index[:, 0]]
    cells = {'familiar': f < 2, **{f'f{i}': f == i for i in range(4)}}
    # Axis one changes the wording, axis two changes transfer direction.
    for variant, partner in [('reverse', grid[:, ::-1, ::-1]),
                             ('mention_swap', grid[:, ::-1, :])]:
        for suffix in ('_ids', '_roles'):
            require(np.array_equal(rows[variant+suffix][grid], rows['original'+suffix][partner]),
                    variant+suffix+' mismatch')
    familiar = {}
    for variant in VARIANTS:
        ids, roles = rows[variant+'_ids'], rows[variant+'_roles']
        require(ids.shape == (len(x), 8) and ids.dtype.kind in 'iu' and
                ids.min() >= 0 and ids.max() < 10000, variant+' decoded IDs')
        require(roles.shape == y.shape and roles.dtype.kind in 'iu' and
                np.all((roles >= 0) & (roles < [32, 8, 32])), variant+' role codes')
        fields = roles == y
        exact = fields.all(axis=1)
        tokens = ids == x[:, 4:12]
        intact = tokens.all(axis=1)
        for label, select in cells.items():
            i = index[select]
            counts = dict(n=i.size, exact=exact[i].sum(), quartets=exact[i].all(1).sum(),
                          tokens=tokens[i].sum(), windows=intact[i].sum(),
                          conditional=(exact[i] & intact[i]).sum())
            if 'fields' in results[variant][label]:
                counts['fields'] = fields[i].sum((0, 1)).tolist()
            for key, value in counts.items():
                require(results[variant][label][key] == value, f'{variant}/{label}/{key} expected {value}')
            if label == 'familiar':
                familiar[variant] = counts
    direct = familiar['original']
    passed = (20*direct['exact'] >= 19*direct['n'] and
              40*direct['quartets'] >= 9*direct['n'] and
              20*familiar['reverse']['exact'] <= direct['n'])
    if 'passed' in results:
        require(passed == results['passed'], 'qualification decision')
    return True


def pair_intervals(rows, baseline='original', seed=678, draws=5000):
    """Paired differences in familiar triple accuracy, as proportions, conditional on fitted models."""
    use = rows['family'] < 2
    gold = rows['y'][use]
    _, ix, counts = np.unique(rows['pair'][use], axis=0, return_inverse=True, return_counts=True)
    require(len(counts) == 96 and np.all(counts == 64), 'unbalanced familiar pair panel')
    rng = np.random.default_rng(seed)
    boot = rng.integers(96, size=(draws, 96))
    reference = (rows[baseline+'_roles'][use] == gold).all(1)
    report = {}
    for variant in VARIANTS:
        current = (rows[variant+'_roles'][use] == gold).all(1)
        delta = current.astype(int) - reference.astype(int)
        rates = np.bincount(ix.ravel(), weights=delta)/counts
        interval = np.quantile(rates[boot].mean(1), [.025, .975])
        report[variant] = dict(delta=float(rates.mean()), interval=interval.tolist(),
                               gained=int((delta > 0).sum()), lost=int((delta < 0).sum()))
    return report
