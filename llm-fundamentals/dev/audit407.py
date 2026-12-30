"""F407. Reconstruct both routes in probability space directly from the two source archives."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest, load


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def wins(scores):
    return np.all(np.diff(scores, axis=-1).squeeze(2)*[-1, 1] > 0, axis=1)


def main(out, root):
    cfg = load(out/'setup.json')
    report = load(out/'verified.json')
    assert report == load(out/'scores.json') and report['setup'] == digest(out/'setup.json')
    for k, h in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py')) == h
    assert digest(out/'predictions.npz') == report['raw']['predictions']
    pred = read(out/'predictions.npz')
    assert len(pred) == 144
    data = {}
    for j, tag in [(400, 'backtrack'), (404, 'protected')]:
        p = root/f'exp_{j:05d}'/('001_'+tag)
        assert digest(p/'verified.json') == cfg['archives'][str(j)]
        assert digest(p/'reads.npz') == load(p/'verified.json')['raw']['reads']
        data[j] = read(p/'reads.npz')
    base = data[400]
    pos = base['cue']//64
    near = pos == 2
    recent = wins(base['Recent'])
    p = 1+11*base['TreeAccept'][0, :, None, None]
    original = wins(p*np.exp2(base['TreeWalk'][0])+(16-p)*np.exp2(base['Suffix']))
    old = original & ~near
    assert old.sum() == 46 and recent.sum() == 116
    assert np.array_equal(original, data[404]['OldTreeWalk'])

    def groups(v):
        return np.bincount(pos, weights=v, minlength=3)[::-1].astype(int).tolist()

    def check(w, r):
        assert groups(w) == r['wins'] and groups(w & old) == r['recovered']
        assert groups(w & ~recent) == r['gains'] and int((recent & ~w).sum()) == r['losses']
        assert int((w & recent).sum()) == r['retained']

    def pair(w, v, earlier=False):
        rng = np.random.default_rng(4042)
        diff = w.astype(int)-v
        resamples = np.zeros(5000)
        for i in range(2 if earlier else 3):
            resamples += diff[pos == i][rng.integers(128, size=(5000, 128))].sum(1)
        keep = ~near if earlier else np.ones(384, bool)
        return dict(mean=float(diff[keep].mean()),
                    ci=np.percentile(resamples/keep.sum(), [2.5, 97.5]).tolist(),
                    gains=groups(w & ~v & keep), losses=groups(~w & v & keep))

    soft = {}
    for tag, row in report['result'].items():
        a, method, form, length = tag.split('-')
        source = data[int(a)]
        long = np.exp2(source[method+form])
        short = np.exp2(base['Recent' if length == '160' else 'Suffix'])
        gates = source[method+'Accept']
        assert row['accepted'] == groups(gates[0])
        long_size = source[method+form+'Path'].shape[-1]*64+(96 if a == '400' else 160)
        width = int(length)
        n = gates[0].sum()
        expected = dict(Force=920+long_size, Hard=920+(n*long_size+(384-n)*width)/384,
                        Soft=920+long_size+width)
        for policy, wt in [('Force', np.full(gates.shape, 16)), ('Hard', 16*gates),
                           ('Soft', np.where(gates, 12, 1))]:
            assert expected[policy] == row[policy]['positions']
            weights = wt[:, :, None, None]
            y = (long*weights+short*(16-weights))/16
            live = np.stack([y[coin, i] for i, coin in enumerate(base['coins'])])
            live[:, 1] = np.stack([y[1-coin, i, 1] for i, coin in enumerate(base['coins'])])
            for route, prob in [('fixed', y[0]), ('live', live)]:
                score = pred.pop(f'{tag}-{policy}-{route}')
                np.testing.assert_allclose(np.exp2(score), prob, rtol=1e-12, atol=0.)
                w = wins(prob)
                np.testing.assert_array_equal(w, wins(score))
                check(w, row[policy][route])
                if route == 'fixed' and policy == 'Soft':
                    assert groups(w & gates[0]) == row[policy]['accepted_wins']
                    assert groups(w & ~gates[0]) == row[policy]['declined_wins']
                    soft[a, method, form, length] = w
    assert not pred and len(soft) == 24
    for tag, row in report['tests'].items():
        source, method, length = tag.split('-')
        w = soft[source, method, 'Walk', length]
        check(w, row)
        net = pair(w, recent)
        assert net == row['net']
        for control in ('Anchor', 'Unrelated'):
            assert row['older'][control] == pair(w, soft[source, method, control, length], True)
        fail = (w & recent).sum() < 111 or (w & old).sum() < 23 or w.sum() < 136
        result = 'negative' if fail else 'success' if net['ci'][0] > 0 else 'inconclusive'
        assert result == row['decision']
    assert len(report['tests']) == 8 and report['decision'] == report['tests']['400-Tree-160']['decision']
    contrasts = report['contrasts']
    assert len(contrasts) == 12
    for tag, effect in contrasts.items():
        kind, x, y = tag.split('-')
        if kind == 'LongerShort':
            lhs, rhs = soft[x, y, 'Walk', '160'], soft[x, y, 'Walk', '96']
        elif kind == 'TreeMinusRare':
            lhs, rhs = soft[x, 'Tree', 'Walk', y], soft[x, 'Rare', 'Walk', y]
        else:
            assert kind == 'OriginalMinusProtected'
            lhs, rhs = soft['400', x, 'Walk', y], soft['404', x, 'Walk', y]
        assert effect == pair(lhs, rhs)
    print('CPU verified all 144 score arrays, fixed and live gates, paired edits, budgets, intervals and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
