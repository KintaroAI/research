"""F495. Keep the pairing within each body and the eight name strata fixed."""
import numpy as np

from storytime_panel import ANCHORS, N

ORDERS = {'DenseLong': 'DDDD', 'LearnedLong': 'TTTT', 'LocalFirstLong': 'LLTT',
          'TreeFirstLong': 'TTLL', 'LocalLong': 'LLLL'}


def preferences(scores):
    assert scores.shape[-2:] == (2, 2) and np.isfinite(scores).all()
    price = scores[..., 0]-scores[..., 1]
    wins = (price[..., 0] > 0) & (price[..., 1] < 0)
    influence = (price[..., 0]-price[..., 1])/2
    return wins, influence


def metrics(scores):
    wins, signal = preferences(scores)
    return dict(wins=int(wins.sum()), mean=float(signal.mean()), median=float(np.median(signal)),
                positive=int((signal > 0).sum()), unchanged=int((signal == 0).sum()),
                groups=wins.reshape(8, 8).sum(0).tolist())


def checks(controls):
    assert set(controls) == set(ORDERS)
    for x in controls.values():
        assert set(x) == set(ANCHORS)
    all_near = all(x['Near']['wins'] >= 16 for x in controls.values())
    global_ok = any(x['Near']['wins'] >= 32 and x['Short']['wins'] >= 16
                    for k, x in controls.items() if k != 'LocalLong')
    blind = all(x['Blind']['wins'] == 0 and x['Blind']['unchanged'] == N for x in controls.values())
    return dict(all_near=all_near, global_anchor=global_ok, blind=blind)


def draws():
    rng = np.random.default_rng(4952)
    return (rng.integers(8, size=(5000, 8, 8))*8+np.arange(8)).reshape(5000, N)


def compare(a, b, ix):
    y = a.astype('i8')-b.astype('i8')
    ends = np.quantile(y[ix].mean(1), [.025, .975])
    return dict(gained=int((a & ~b).sum()), lost=int((b & ~a).sum()),
                rate=float(y.mean()), bounds=ends.tolist())


def judge(count, names, lower):
    if count < 10 or names < 3:
        return 'negative'
    return 'success' if lower > 0 else 'inconclusive'


def summarize(raw):
    control = {k: {c: metrics(raw[k+c]) for c in ANCHORS} for k in ORDERS}
    assert all(checks(control).values())
    results, tests = {}, {}
    wins = {k: preferences(raw[k+'Long'])[0] for k in ORDERS}
    ix = draws()
    for name, order in ORDERS.items():
        x = raw[name+'Long']
        solved = wins[name]
        near = preferences(raw[name+'Near'])[0]
        stats = metrics(x)
        delta = {ref: compare(solved, target, ix) for ref, target in wins.items()}
        stats['paired'] = dict(delta, Near=compare(solved, near, ix))
        if 'T' in order:
            choice = raw[name+'Open']
            assert choice.shape == (N, 2, 4, 4, 8)
            by_layer = (choice == raw['Longcue'][:, None, None, None, None]//8).any((3, 4))
            either = by_layer.any(2)
            both = either.all(1)
            stats['opens'] = dict(by_layer=by_layer.sum((0, 1)).tolist(), queries=int(either.sum()),
                                  both=int(both.sum()), won_both=int((both & solved).sum()),
                                  won_neither=int((solved & ~either.any(1)).sum()))
        if name == 'LocalLong':
            assert not solved.any()
            np.testing.assert_array_equal(x[:, 0], x[:, 1])
        else:
            tests[name] = judge(stats['wins']-int(wins['LocalLong'].sum()), np.count_nonzero(stats['groups']),
                                delta['LocalLong']['bounds'][0])
        results[name] = stats
    return dict(per_reader=results, control=control, decision=tests)
