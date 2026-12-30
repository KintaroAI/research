"""F436. Pay for the predictions actually needed by each reading rule."""
import numpy as np

from hedge_probe import mix
from indirect_probe import bits

INDEXES = ('Lexical', 'Mixed')
CONDITIONS = ('Present', 'Missing')
POLICIES = ('Hard', 'Strict', 'Fixed', 'Soft')


def limits(gap):
    # Always fit on the F430 calibration cases.
    assert gap.shape == (2048,) and np.isfinite(gap).all()
    high = np.sort(gap)[::-1]
    return dict(Hard=float(high[102]), Strict=float(high[20]))


def read(a, b, keep, rule):
    """a prices recent-only text, b prices that text with a candidate before it."""
    assert rule in POLICIES and a.shape == b.shape and len(keep) == len(a)
    if rule == 'Fixed':
        prior = np.where(keep[:, None], .75, .0625)
        weights = np.broadcast_to(prior, a.shape)
        costs = -np.logaddexp2(np.log2(prior)-b, np.log2(1-prior)-a)
    else:
        costs, weights = mix(a, b, keep, 'Soft' if rule == 'Soft' else 'Hard')
    positions = 8*95 + (weights[:, 0] > 0)*127 + (weights[:, 0] < 1)*63
    return costs, weights, positions


def trajectories(k, a, cut, policy):
    pos = policy if policy == 'Strict' else 'Hard'
    keep = a[k+'Margin'] > cut[pos]
    recent = bits(a['Recent'][-len(keep):])
    other = bits(a[k+'Future'])
    assert other.shape == recent.shape == (len(keep), 32)
    costs, weights, positions = read(recent, other, keep, policy)
    saved = (recent-costs).mean(1)
    loss = -32*saved
    stats = dict(accepted=int(keep.sum()), positions=int(positions.sum()), bits=float(costs.mean()),
                 gain=float(saved.mean()), old=float(saved[::2].mean()), middle=float(saved[1::2].mean()),
                 hurt=int((loss > 1e-10).sum()), gross=float(np.maximum(-saved, 0).mean()),
                 worst=float(loss.max()), over_two=int((loss > 2+1e-10).sum()),
                 first=float(weights[:, 0].mean()), last=float(weights[:, -1].mean()))
    raw = {k+policy+'Keep': keep, k+policy+'Cost': costs, k+policy+'Weight': weights}
    return saved, stats, raw


def bootstrap(deltas, seed):
    x = np.column_stack(list(deltas.values()))
    n = len(x)
    assert n % 4 == 0
    rng = np.random.default_rng(seed)
    avg = []
    for _ in range(50):
        draw = rng.integers(n//4, size=(100, 4, n//4), dtype='i4')
        row = 2*draw+np.array([0, 1, n//2, n//2+1])[None, :, None]
        offsets = row.reshape(100, n)+np.arange(100)[:, None]*n
        w = np.bincount(offsets.ravel(), minlength=100*n).reshape(100, n)
        avg.append((w@x)/n)
    ci = np.percentile(np.vstack(avg), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(v.mean()), bounds=ci[:, j].tolist())
            for j, (k, v) in enumerate(deltas.items())}


def judge(tests):
    # Each row gives present retention margin, missing gain and missing advantage.
    # All quantities are positive in the favorable direction.
    def okay(x):
        return all(retain >= 0 and gain >= -.005 and change > 0
                   for retain, gain, change in x)
    if not okay([row[0] for row in tests]):
        return 'negative'
    if not okay([row[1] for row in tests]):
        return 'inconclusive'
    return 'success'


def report(a, cutoffs, seed):
    rows, raw, deltas = {}, {}, {}
    for method in INDEXES:
        for condition in CONDITIONS:
            k = condition+method
            for rule in POLICIES:
                name = k+rule
                gain, rows[name], data = trajectories(k, a, cutoffs[method], rule)
                raw.update(data)
                deltas[name] = gain
                if rule != 'Hard':
                    deltas[name+'-Hard'] = gain-deltas[k+'Hard']
                    if condition == 'Present':
                        deltas[name+'-90'] = gain-.9*deltas[k+'Hard']
            deltas[k+'Soft-Fixed'] = deltas[k+'Soft']-deltas[k+'Fixed']
    ci = bootstrap(deltas, seed)
    status = {}
    for rule in POLICIES[1:]:
        tests = []
        for idx in INDEXES:
            criteria = [ci['Present'+idx+rule+'-90'], ci['Missing'+idx+rule],
                        ci['Missing'+idx+rule+'-Hard']]
            tests.append(([e['mean'] for e in criteria], [e['bounds'][0] for e in criteria]))
        status[rule] = judge(tests)
    return dict(cutoffs=cutoffs, rows=rows, intervals=ci, decision=status, seed=seed), raw


def controls(prices, other, keep):
    near = np.testing.assert_allclose
    assert prices.shape == other.shape == (32, 32)
    assert keep.any() and not keep.all()
    high = np.arange(2048, dtype='f8')
    test = limits(high)
    assert test == dict(Hard=1945., Strict=2027.)
    assert (high > test['Hard']).sum() == 102 and (high > test['Strict']).sum() == 20
    tied = high.clip(max=1500.)
    assert all(not (tied > v).any() for v in limits(tied).values())
    for rule in POLICIES:
        z, w, pos = read(prices, other, keep, rule)
        assert np.isfinite(z).all() and np.isfinite(w).all()
        assert (w >= 0).all() and (w <= 1).all()
        if rule in ('Soft', 'Fixed'):
            prior = np.where(keep, .75, .0625)
            near(w[:, 0], prior)
            assert (pos == 950).all()
        else:
            near(z, np.where(keep[:, None], other, prices))
            assert (pos == np.where(keep, 887, 823)).all()
        if rule == 'Soft':
            expected = -np.logaddexp2(np.log2(prior)-other.sum(1), np.log2(1-prior)-prices.sum(1))
            near(z.sum(1), expected, rtol=0, atol=1e-10)
            assert ((z-prices).sum(1) <= -np.log2(1-prior)+1e-10).all()
        for j in range(32):
            altered = other.copy()
            altered[:, j:] += 13
            price, weight, _ = read(prices, altered, keep, rule)
            np.testing.assert_array_equal(weight[:, :j+1], w[:, :j+1])
            np.testing.assert_array_equal(price[:, :j], z[:, :j])
        z2, w2, _ = read(prices[::-1], other[::-1], keep[::-1], rule)
        near(z2[::-1], z)
        near(w2[::-1], w)
        q = np.array([[.25, .25, .5], [.5, .375, .125]])
        p = -np.log2(q)
        toy, weights, _ = read(p, p[::-1], np.array([True, False]), rule)
        for j in range(3):
            prior = weights[:, j, None]
            dist = prior*q[::-1]+(1-prior)*q
            near(dist.sum(1), 1.)
            near(dist[:, j], np.exp2(-toy[:, j]))
    # Both lists, three margins. Check point and interval failures separately.
    base = np.tile([0., -.005, .01], (2, 2, 1))
    assert judge(base) == 'success'
    for j in range(2):
        for k in range(3):
            x = base.copy()
            x[j, 1, k] -= .01
            assert judge(x) == 'inconclusive'
            x[j, 0] = x[j, 1]
            assert judge(x) == 'negative'
