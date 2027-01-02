"""CPU recount from F679 predictions. Run this module directly for synthetic checks."""
import numpy as np


def _require(ok, message):
    if not ok:
        raise ValueError('F679 recount: ' + message)


def _compare(expected, actual, label):
    for field, value in expected.items():
        _require(field in actual and np.array_equal(actual[field], value),
                 f'{label}/{field} expected {value}')


def _roles(row, results, passage, middle):
    y, pred = row['y'], row['prediction']
    _require(pred.shape == y.shape == (len(passage), 3), 'role shape')
    family, form, pair = row['family'], row['template'], row['pair']
    _require(np.array_equal(form//2, family) and np.all((family >= 0) & (family < 4)), 'families')
    _require(np.array_equal(pair, np.sort(y[:, ::2], axis=1)), 'unordered pairs')
    flip = y[:, 0] > y[:, 2]
    _require(np.array_equal(row['flip'], flip), 'directions')
    # Derive groups from semantic identities rather than consecutive row numbers.
    _, groups, counts = np.unique(np.column_stack((pair, y[:, 1], family)), axis=0,
                                  return_inverse=True, return_counts=True)
    _require((counts == 4).all(), 'incomplete quartet')
    grid = np.full((len(counts), 4), -1)
    grid[groups.ravel(), 2*(form%2)+flip] = np.arange(len(y))
    _require(grid.min() >= 0, 'incomplete role variation')
    correct = pred == y
    right = correct.all(1)
    exact = middle.all(1)
    fam = family[grid[:, 0]]
    masks = dict(familiar=fam < 2, **{f'f{i}': fam == i for i in range(4)})
    for key, mask in masks.items():
        ii = grid[mask]
        stats = dict(n=ii.size, exact=right[ii].sum(), quartets=right[ii].all(1).sum(),
                     fields=correct[ii].sum((0, 1)), tokens=middle[ii].sum(),
                     windows=exact[ii].sum(), conditional=(right[ii] & exact[ii]).sum())
        _compare(stats, results['roles'][key], 'roles/'+key)
    familiar = (family < 2) & passage
    _compare(dict(familiar_exact_passage=familiar.sum(), familiar_both=(familiar & right).sum()),
             results, 'familiar')


def check(row, results, variant):
    """Recount observed and guessed positions separately from the stored consensus.

    Argmax IDs suffice to score the consensus but cannot reconstruct averaging
    when the two component distributions disagree.
    """
    x, ids, text = row['x'], row['ids'], row['consensus']
    n = len(x)
    _require(x.shape == text.shape == (n, 16) and ids.shape == (n, 3, 8), 'window shape')
    _require(variant in ('clean', 'middle', 'left', 'right'), 'unknown input variant')
    token = text == x
    passage = token.all(1)
    # A token is observed if any unmasked input covers it, including duplicates.
    visible = np.zeros(16, dtype=bool)
    exact = np.empty((n, 3), dtype=bool)
    for i, side in enumerate(('left', 'middle', 'right')):
        span = slice(4*i, 4*i+8)
        if side != variant:
            visible[span] = True
        exact[:, i] = (ids[:, i] == x[:, span]).all(1)
    earlier = ids[:, :2, 4:].reshape(n, 8)
    later = ids[:, 1:, :4].reshape(n, 8)
    agree = earlier == later
    right = earlier == x[:, 4:12]
    stats = dict(n=n, tokens=token.sum(), passage=passage.sum(), windows=exact.sum(0),
                 triple=exact.all(1).sum(), both=(agree & right).sum(), clash=(~agree).sum(),
                 wrong=(agree & ~right).sum(), observed=token[:, visible].sum(),
                 covered=token[:, visible].all(1).sum(), guess=token[:, ~visible].sum())
    _compare(stats, results, variant)
    if 'y' in row and 'prediction' in row:
        _roles(row, results, passage, ids[:, 1] == x[:, 4:12])
    return True


def _outcomes(row):
    x, text, ids = row['x'], row['consensus'], row['ids']
    passage = (text == x).all(1)
    child = [(ids[:, i] == x[:, 4*i:4*i+8]).all(1) for i in range(3)]
    out = dict(passage=passage, tokens=(text == x).mean(1), triple=np.logical_and.reduce(child),
               left=child[0], middle=child[1], right=child[2])
    if 'prediction' in row:
        role = (row['y'] == row['prediction']).all(1)
        out.update(familiar_role=role, familiar_both=role & passage)
    return out


def paired_intervals(before, after, *, clusters=None, seed=679, draws=5000):
    """95% intervals for after minus before, as proportions, with paired cluster resampling.

    Natural rows use 'story' if supplied, else one cluster per row. Transfer
    rows use actor pairs, and only the familiar fields restrict to families 0–1.
    Explicit cluster IDs override both. Fits and the evaluation corpus are fixed.
    """
    n = len(before['x'])
    for key in ('x', 'y', 'family', 'pair', 'story'):
        if key in before or key in after:
            _require(np.array_equal(before[key], after[key]), 'unaligned '+key)
    if clusters is None:
        clusters = before['pair'] if 'y' in before else (
            before['story'] if 'story' in before else np.arange(n))
    clusters = np.asarray(clusters)
    _require(len(clusters) == n and draws > 0, 'bootstrap inputs')
    left, right = _outcomes(before), _outcomes(after)
    report = {}
    for familiar in (False, True):
        names = [key for key in left if key.startswith('familiar_') == familiar]
        if not names:
            continue
        mask = before['family'] < 2 if familiar else np.ones(n, bool)
        delta = np.column_stack([right[key][mask].astype(float)-left[key][mask] for key in names])
        _, codes, count = np.unique(clusters[mask], axis=0, return_inverse=True, return_counts=True)
        codes = codes.ravel()
        sums = np.stack([np.bincount(codes, weights=col) for col in delta.T], axis=1)
        m = len(count)
        _require(m > 0, 'empty bootstrap')
        rng = np.random.default_rng(seed)
        samples = np.empty((draws, len(names)))
        batch = max(1, 262144//m)
        for i in range(0, draws, batch):
            chunk = samples[i:i+batch]
            ix = rng.integers(m, size=(len(chunk), m))
            chunk[:] = sums[ix].sum(1)/count[ix].sum(1)[:, None]
        bounds = np.percentile(samples, [2.5, 97.5], axis=0)
        for j, name in enumerate(names):
            report[name] = dict(n=len(delta), clusters=m, delta=float(delta[:, j].mean()),
                                interval=bounds[:, j].tolist())
    return report


def _self_test():
    def fixture(n):
        x = np.arange(n*16).reshape(n, 16)
        return dict(x=x, ids=np.stack([x[:, :8], x[:, 4:12], x[:, 8:]], 1), consensus=x.copy())

    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('damaged fixture accepted')

    good = fixture(2)
    all_ok = dict(n=2, passage=2, tokens=32, windows=[2]*3, triple=2, both=16, clash=0,
                  wrong=0, observed=32, covered=2, guess=0)
    assert check(good, all_ok, 'clean')
    row = fixture(2)
    # One clash resolved correctly, an agreed error, a clash with neither
    # prediction right, and errors at both exclusive endpoints.
    row['ids'][0, 0, [0, 4]] = [80, 81]
    row['ids'][1, 0, 5] = row['ids'][1, 1, 1] = 82
    row['ids'][1, 1, 4] = 83
    row['ids'][1, 2, [0, 7]] = [84, 85]
    row['consensus'][0, 0] = 80
    row['consensus'][1, [5, 8, 15]] = [82, 84, 85]
    expected = dict(n=2, passage=0, tokens=28, windows=[0, 1, 1], triple=0,
                    both=13, clash=2, wrong=1, observed=28, covered=0, guess=0)
    assert check(row, expected, 'middle')
    assert check(row, dict(expected, observed=21, covered=1, guess=7), 'left')
    assert check(row, dict(expected, observed=21, covered=0, guess=7), 'right')
    reject(lambda: check(row, dict(expected, wrong=0), 'clean'))
    ci = paired_intervals(row, good, clusters=[1, 1], draws=50)
    assert ci['tokens']['interval'] == [.125, .125] and ci['passage']['delta'] == 1.
    probe = fixture(16)
    form = np.repeat(np.arange(8), 2)
    y = np.tile([[0, 2, 1], [1, 2, 0]], (8, 1))
    probe.update(y=y, template=form, family=form//2, pair=np.tile([0, 1], (16, 1)),
                 flip=y[:, 0], prediction=y.copy())
    probe['prediction'][0] = y[1]
    one = dict(n=4, exact=4, fields=[4, 4, 4], quartets=1, tokens=32, windows=4, conditional=4)
    groups = {f'f{i}': one for i in range(4)}
    groups['f0'] = dict(one, exact=3, quartets=0, conditional=3, fields=[3, 4, 3])
    groups['familiar'] = dict(n=8, exact=7, quartets=1, fields=[7, 8, 7],
                              tokens=64, windows=8, conditional=7)
    stats = dict(n=16, passage=16, tokens=256, windows=[16]*3, triple=16, both=128,
                 clash=0, wrong=0, observed=256, covered=16, guess=0, roles=groups,
                 familiar_exact_passage=8, familiar_both=7)
    assert check(probe, stats, 'clean')
    reject(lambda: check(probe, dict(stats, familiar_both=8), 'clean'))
    ci = paired_intervals(probe, dict(probe, prediction=y), draws=50)
    assert ci['familiar_role']['interval'] == [.125, .125]
    print('F679 synthetic CPU recount checks passed')


if __name__ == '__main__':
    _self_test()
