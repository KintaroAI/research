"""F404. Independently recount all placements, pair outcomes, costs and decisions on CPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest, load

eq = np.testing.assert_array_equal


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def prior_inputs(root, cfg, a):
    dirs = {j: root/f'exp_{j:05d}'/('001_'+tag) for j, tag in
            [(325, 'suffix'), (376, 'width'), (386, 'confirm'), (400, 'backtrack')]}
    for j, p in dirs.items():
        assert cfg['f'+str(j)] == digest(p/'verified.json')
        assert digest(p/'setup.json') == load(p/'verified.json')['setup']
        if j != 400:
            assert digest(p/'source.json') == load(p/'setup.json')['source']
            assert digest(p/'panel.npz') == load(p/'source.json')['panel']
    x = read(dirs[325]/'panel.npz')['context'][np.arange(408) % 136 >= 8]
    edit = x[:, 0] != x[:, 1]
    eq(edit.sum(1), np.ones(384))
    eq(edit.argmax(1), a['cue'])
    orig = dirs[400]/'reads.npz'
    assert digest(orig) == load(dirs[400]/'verified.json')['raw']['reads']
    old = read(orig)
    for tag in ('Recent', 'Full', 'Located', 'Suffix'):
        eq(a[tag], read(dirs[325]/('results-'+tag+'.npz'))['names'])
    p = np.where(old['TreeAccept'][0], 12, 1)[:, None, None]
    eq(wins(p*np.exp2(old['TreeWalk'][0])+(16-p)*np.exp2(old['Suffix'])), a['OldTreeWalk'])
    assert a['OldTreeWalk'].sum() == 53
    eq(a['coins'], old['coins'])
    eq(a['address'], old['address'])
    eq(a['sample'], old['sample'])
    eq(a['home'], old['home'][:, :2])
    eq(a['filler'], np.concatenate([old['filler'], old['home'][:, 2]]))
    eq(np.sort(np.r_[a['filler'], a['home'].ravel()]), np.arange(24576))
    eq(np.sort(a['address']), np.arange(24576))
    fill386 = read(dirs[386]/'panel.npz')['fill'][256:]
    fill376 = read(dirs[376]/'panel.npz')['fill'][256:1410]
    for swap in [0, 1]:
        seq = np.stack([pair[int(coin) ^ swap] for pair, coin in zip(x, a['coins'], strict=True)])
        eq(a['Query'][swap], seq[:, -160:-64])
        bank = a['Bank'][swap]
        eq(bank[a['home'][:, 0]], seq[:, :64])
        eq(bank[a['home'][:, 1]], seq[:, 64:128])
        eq(bank[old['filler']], np.vstack((fill386, fill376[:768])))
        eq(bank[-2:], fill376[768:770])
        eq(bank[old['home'][:, -1]], fill376[770:])
    return load(dirs[386]/'setup.json')['rules']


def wins(p):
    return ((p[:, 0, 0] - p[:, 0, 1]) > 0) & ((p[:, 1, 0] - p[:, 1, 1]) < 0)


def main(out, root):
    cfg = load(out/'setup.json')
    report = load(out/'verified.json')
    assert report == load(out/'scores.json') and report['setup'] == digest(out/'setup.json')
    for k, h in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py')) == h
    assert digest(out/'reads.npz') == report['raw']['reads']
    a = read(out/'reads.npz')
    assert all(np.isfinite(v).all() for v in a.values())
    rules = prior_inputs(root, cfg, a)
    pos = a['cue']//64
    eq(np.bincount(pos), [128, 128, 128])
    recent = wins(a['Recent'])
    sought = a['OldTreeWalk'] & (pos < 2)
    assert (a['OldTreeWalk'] & ~recent).sum() == 47 and (recent & ~a['OldTreeWalk']).sum() == 110
    assert recent.sum() == 116 and sought.sum() == 46 and np.all(pos[sought] < 2)
    idx = np.arange(384)
    target = np.full(384, -2, int)
    for j in (0, 1):
        target[pos == j] = a['home'][pos == j, j]

    def counts(v):
        return np.bincount(pos, weights=v, minlength=3)[::-1].astype(int)

    def contrast(left, right, k):
        values = left.astype(int)-right.astype(int)
        rng = np.random.default_rng(4042)
        totals = np.zeros(5000)
        for j in range(k):
            sample = values[pos == j]
            totals += sample[rng.integers(128, size=(5000, 128))].sum(1)
        return dict(mean=float(values[pos < k].mean()), ci=np.percentile(totals/(128*k), [2.5, 97.5]).tolist())

    for tag in ('Recent', 'Located', 'Full', 'Suffix'):
        eq(report['result'][tag], counts(wins(a[tag])))
    eq(report['result']['F400'], counts(a['OldTreeWalk']))
    store = {}
    for name, key in [('Tree', 'Two'), ('Rare', 'Rare2')]:
        row = report['result'][name]
        r = rules[key]
        rank = a[name+'observed'].sum(3).argmin(2)
        eq(rank, a[name+'rank'])
        x = (a[name+'features']-r['mean'])/r['sd']
        b = r['beta']
        score = b[0]+b[1]*x[:, :, 0]+b[2]*x[:, :, 1]
        np.testing.assert_allclose(score, a[name+'score'], rtol=0, atol=1e-11)
        ok = score > r['threshold']
        eq(ok, a[name+'Accept'])
        eq(counts(ok[0]), row['accepted'])
        eq(counts(ok[0] != ok[1]), row['changed_gate'])
        candidates = a[name+'Top']
        t = np.take_along_axis(candidates, rank[:, :, None], axis=2).squeeze(2)
        assert candidates.min() >= 0 and candidates.max() < 24576
        eq(t, a[name+'AnchorTime'])
        eq((t == 0).sum(1), row['padded'])
        eq(counts(t[0] != t[1]), row['changed'])
        eq(counts((candidates[0] == target[:, None]).any(1)), row['available'])
        eq([counts(t[0] == a['home'][:, j]) for j in (1, 0)], row['slots'])
        recap = {}
        for mode, length in [('Anchor', 224), ('Walk', 288), ('Unrelated', 288)]:
            paths = a[name+mode+'Path']
            eq(paths[:, :, -1], t)
            assert paths.shape == (2, 384, (length-160)//64)
            if mode == 'Walk':
                eq(paths[:, :, 0], t-1)
            if mode == 'Unrelated':
                assert np.isin(paths[:, :, 0], a['filler']).all()
                assert (paths[:, :, 0] != t).all()
                for j in (0, 1):
                    eq(paths[j, :, 0], [next(i for i in options if i != winner)
                                       for options, winner in zip(a['sample'], t[j], strict=True)])
            read_cue = (paths == target[None, :, None]).any(2)
            eq(counts(read_cue[0]), row[mode]['found'])
            eq(counts(read_cue[0] & sought), row[mode]['found_prior'])
            cost = row[mode]['positions']
            assert cost == dict(Force=920+length, Soft=1080+length,
                                Hard=float(920+np.where(ok[0], length, 160).mean()))
            absent = ~read_cue & (pos < 2)
            proba = np.exp2(a[name+mode])
            eq(proba[:, :, 0][absent], proba[:, :, 1][absent])
            for tag, wt in [('Soft', 1+11*ok), ('Hard', 16*ok), ('Force', np.full_like(ok, 16, dtype=int))]:
                long = wt[:, :, None, None]
                y = long*proba+(16-long)*np.exp2(a['Recent'])
                live = np.stack([y[a['coins'] ^ j, idx, j] for j in (0, 1)], axis=1)
                for source, table in [('fixed', y[0]), ('live', live)]:
                    v = wins(table)
                    entry = row[mode][tag][source]
                    eq(counts(v), entry['wins'])
                    eq(counts(v & sought), entry['recovered'])
                    assert (v & recent).sum() == entry['retained']
                    if source == 'fixed' and tag == 'Soft':
                        eq(counts(v & ok[0]), row[mode][tag]['accepted'])
                        recap[mode] = v
        w = store[name] = recap['Walk']
        test = report['tests'][name]
        assert test['net'] == contrast(w, recent, 3)
        for k in ('Anchor', 'Unrelated'):
            assert test['older'][k] == contrast(w, recap[k], 2)
        assert test['retained'] == (w & recent).sum()
        assert test['recovered'] == (w & sought).sum()
        bad = (w & recent).sum() <= 110 or (w & sought).sum() <= 22 or w.sum() < 136
        status = 'negative' if bad else 'success' if test['net']['ci'][0] > 0 else 'inconclusive'
        assert test['decision'] == status
    assert report['tree_vs_rare'] == contrast(store['Tree'], store['Rare'], 3)
    assert report['decision'] == report['tests']['Tree']['decision']
    print('Confirmed bank/query isolation, route choices, fixed and live pairs, budgets, intervals and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
