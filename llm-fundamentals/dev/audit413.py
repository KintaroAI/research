"""F413. Independent CPU reconstruction from locked records and long-view probabilities."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest, load
from freshnames_check import checked

eq = np.testing.assert_array_equal


def wins(x):
    return (np.diff(x, axis=2).squeeze(2)*[-1, 1] > 0).all(1)


def main(out, data):
    checked(out)
    report = load(out/'verified.json')
    assert report == load(out/'scores.json') and report['setup'] == digest(out/'setup.json')
    assert report['raw']['reads'] == digest(out/'reads.npz')
    cfg = load(out/'setup.json')
    assert cfg['source'] == digest(out/'source.json') and cfg['qualified'] == digest(out/'qualified.json')
    for k, h in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py')) == h
    for key in ('Suffix', 'Located'):
        assert min(cfg['pilot'][key]) >= (2 if key == 'Located' else 0)
    assert not any(cfg['pilot']['Suffix'])
    with np.load(out/'reads.npz', allow_pickle=False) as z:
        a = dict(z)
    assert all(np.isfinite(v).all() for v in a.values())
    with np.load(out/'panel.npz', allow_pickle=False) as z:
        pairs = z['context'].reshape(3, 72, 2, 288)[:, 8:].reshape(-1, 2, 288)
        bg = z['fill']
    diff = pairs[:, 0] != pairs[:, 1]
    eq(diff.sum(1), np.ones(192))
    eq(a['cue'], diff.argmax(1))
    pos = a['cue']//64
    eq(np.bincount(pos), [64]*3)
    eq(a['Suffix'][:, 0], a['Suffix'][:, 1])
    eq(a['Recent'][pos != 2, 0], a['Recent'][pos != 2, 1])
    eq(a['Query'], np.broadcast_to(pairs[:, 0, 192:], (2, 192, 96)))
    home = a['home']
    assert len(np.unique(home[:, 0]//64)) == 192
    assert (home[:, 0] % 64).min() >= 2 and (home[:, 0] % 64).max() <= 61
    eq(np.diff(home, axis=1), np.ones((192, 2)))
    eq(np.sort(np.r_[a['filler'], home.ravel()]), np.arange(24576))
    eq(np.sort(a['address']), np.arange(24576))
    for j in (0, 1):
        bank = a['Bank'][j]
        eq(bank[a['filler']], bg[:-2])
        eq(bank[-2:], bg[-2:])
        for i, coin in enumerate(a['coins']):
            eq(bank[home[i]].ravel(), pairs[i, int(coin) ^ j, :192])
    eq((a['Bank'][0] != a['Bank'][1]).sum(), 192)
    target = home[np.arange(192), pos]
    recent = wins(a['Recent'])
    rules = data/'exp_00386/001_confirm'
    assert digest(rules/'verified.json') == cfg['f386']
    assert digest(rules/'setup.json') == load(rules/'verified.json')['setup']
    policies = load(rules/'setup.json')['rules']

    def bands(v):
        return np.bincount(pos, weights=v, minlength=3)[::-1].astype(int).tolist()

    def compare(x, y, k=3):
        diff = x.astype(int)-y
        rng = np.random.default_rng(4133)
        totals = np.zeros(5000)
        for j in range(k):
            totals += diff[pos == j][rng.integers(64, size=(5000, 64))].sum(1)
        return dict(mean=diff[pos < k].mean(), ci=np.percentile(totals/(64*k), [2.5, 97.5]).tolist(),
                    gains=bands((diff > 0) & (pos < k)), losses=bands((diff < 0) & (pos < k)))

    for control in ('Full', 'Located', 'Recent', 'Suffix'):
        eq(bands(wins(a[control])), report['controls'][control])
    w = np.where(a['TreeAccept'][0, :, None, None], 12, 1)
    earlier = wins(w*np.exp2(a['TreeWalk'][0])+(16-w)*np.exp2(a['Suffix'])) & (pos < 2)
    eq(bands(earlier), report['old'])
    walks = {}
    for name, key in (('Tree', 'Two'), ('Rare', 'Rare2')):
        row = report['result'][name]
        gate = policies[key]
        z = (a[name+'features']-gate['mean'])/gate['sd']
        b = gate['beta']
        score = b[0]+b[1]*z[:, :, 0]+b[2]*z[:, :, 1]
        np.testing.assert_allclose(score, a[name+'score'], atol=1e-11, rtol=0)
        accepted = score > gate['threshold']
        eq(accepted, a[name+'Accept'])
        eq(bands(accepted[0]), row['accepted'])
        rank = a[name+'observed'].sum(3).argmin(2)
        eq(rank, a[name+'rank'])
        top = a[name+'Top']
        assert top.min() >= 0 and top.max() < 24576
        times = np.take_along_axis(top, rank[:, :, None], axis=2).squeeze(2)
        eq(times, a[name+'AnchorTime'])
        eq(bands((top[0] == target[:, None]).any(1)), row['covered'])
        eq(bands(times[0] != times[1]), row['changed'])
        eq((times < 2).sum(1), row['padded'])
        eq([bands(times[0] == home[:, j]) for j in [2, 1, 0]], row['slots'])
        fixed = {}
        for mode in ('Anchor', 'Walk', 'Unrelated'):
            path = a[name+mode+'Path']
            eq(path[:, :, -1], times)
            if mode == 'Walk':
                eq(path, times[:, :, None]+[-2, -1, 0])
            if mode == 'Unrelated':
                assert np.isin(path[:, :, :2], a['filler']).all()
                assert np.all(np.diff(np.sort(path, axis=2), axis=2) > 0)
                for j in (0, 1):
                    eq(path[j, :, :2], [choices[choices != t][:2] for t, choices in
                                        zip(times[j], a['sample'], strict=True)])
            found = (path == target[None, :, None]).any(2)
            eq(bands(found[0]), row[mode]['reached'])
            long = np.exp2(a[name+mode])
            eq(long[:, :, 0][~found], long[:, :, 1][~found])
            width = 96+64*path.shape[2]
            assert width == (160 if mode == 'Anchor' else 288)
            for size, short in [(96, np.exp2(a['Suffix'])), (160, np.exp2(a['Recent']))]:
                for policy, wt in [('Force', np.full_like(rank, 16)), ('Hard', 16*accepted),
                                   ('Soft', np.where(accepted, 12, 1))]:
                    entry = row[mode][str(size)][policy]
                    weight = wt[:, :, None, None]
                    y = (long*weight+short*(16-weight))/16
                    costs = np.where(wt[0] > 0, width, 0)+np.where(wt[0] < 16, size, 0)
                    assert entry['positions'] == 2*(95+127+159)+63+95+costs.mean()
                    live = np.empty_like(y[0])
                    for i, coin in enumerate(a['coins']):
                        live[i, 0] = y[coin, i, 0]
                        live[i, 1] = y[1-coin, i, 1]
                    for route, values in [('fixed', y[0]), ('live', live)]:
                        hit = wins(values)
                        eq(bands(hit), entry[route]['wins'])
                        eq(bands(hit & earlier), entry[route]['recovered'])
                        eq(int((hit & recent).sum()), entry[route]['retained'])
                        if route == 'fixed':
                            eq(bands(hit & accepted[0]), entry['accepted_wins'])
                            if policy == 'Soft':
                                fixed[mode, size] = hit
        claim = report['tests'][name]
        h = walks[name] = fixed['Walk', 160]
        keep, recover = int((recent & h).sum()), int((earlier & h).sum())
        assert keep == claim['retained'] and recover == claim['recovered']
        assert claim['net'] == compare(h, recent)
        assert claim['longer'] == compare(h, fixed['Walk', 96])
        assert claim['older'] == {k: compare(h, fixed[k, 160], 2) for k in ('Anchor', 'Unrelated')}
        if earlier.sum() < 8 or recent.sum() == 0:
            status = 'inconclusive'
        elif keep < np.ceil(111*recent.sum()/116) or recover < np.ceil(earlier.sum()/2) or h.sum()-recent.sum() < 10:
            status = 'negative'
        else:
            status = 'success' if claim['net']['ci'][0] > 0 else 'inconclusive'
        assert claim['decision'] == status
    assert report['tree_vs_rare'] == compare(walks['Tree'], walks['Rare'])
    assert report['decision'] == report['tests']['Tree']['decision']
    print('CPU confirmed bank alignment, passage choices, probabilities, gates, costs, intervals and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
