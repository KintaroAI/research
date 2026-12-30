"""F418 self-audit. Recount the contrasts without the writer, adapter or GPU."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load


def arrays(path):
    with np.load(path) as z:
        return dict(z)


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-10)


def controls(x, y, d):
    groups = defaultdict(list)
    for i, a in enumerate(x):
        groups[tuple(a[-2:])].append(i)
    matched = []
    rows = np.arange(len(x))
    donor = rows.copy()
    for ending in sorted(groups):
        ids = groups[ending]
        if len(ids) > 1:
            matched.append(ids)
            for i, item in enumerate(ids):
                donor[item] = ids[i-1]
    assert len(matched) == 1083
    active = donor != rows
    assert active.sum() == 4441
    mask = np.array([[k not in prefix for k in targets] for prefix, targets in zip(x, y)])
    absent = np.array([[k not in x[i] and k not in x[donor[i]] and active[i] for k in targets]
                       for i, targets in enumerate(y)])
    assert mask.all(1).sum() == 1053 and absent.sum() == 24799
    for key, expected in [('eligible',active), ('neither',absent), ('unseen',mask),
                          ('strict',mask.all(1)), ('ending',donor), ('exchange',rows ^ 4096)]:
        np.testing.assert_array_equal(d[key], expected)
    return matched, active, mask, absent


def costs(v, name, expected):
    p = v[name+'_sample'].astype('f8')
    z = np.log(np.exp(p-p.max(2, keepdims=True)).sum(2))+p.max(2)
    select = np.take_along_axis(p, expected[:len(p), :, None], axis=2).squeeze(-1)
    np.testing.assert_array_equal(select, v[name+'_chosen'][:len(p)])
    np.testing.assert_array_equal(p.argmax(2), v[name+'_pred'][:len(p)])
    same(z, v[name+'_total'][:len(p)])
    a = v[name+'_total']-v[name+'_chosen']
    assert a.shape == (8192, 16) and np.isfinite(a).all() and a.min() >= 0.
    return a*np.log2(np.e)


def check_intervals(effects, estimates, n, seed):
    """Draw indices and directly sum sampled rows, including their valid counts."""
    labels = list(estimates)
    a = np.column_stack([estimates[k][0] for k in labels])
    b = np.column_stack([estimates[k][1] for k in labels])
    center = a.sum(0)/b.sum(0)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(100):
        m = rng.integers(n, size=(50, n))
        draws.append(a[m].sum(axis=1)/b[m].sum(axis=1))
    ci = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    for j, pair in enumerate(labels):
        h = effects[pair[0]][pair[1]]
        same(h['mean'], center[j])
        same(h['ci95'], ci[:, j])


def analyze(s, raw, group, active, mask, absent):
    rates, direct, swapped = {}, {}, {}
    eligible = mask.all(1)
    for k, (x, exchange_end, exchange_any) in raw.items():
        direct[k], swapped[k] = x[:, :8], exchange_end[:, :8]
        a = direct[k]
        rates[k] = a.sum()/a.size
        report = s['summary'][k]
        same(report['immediate'], rates[k])
        same(report['first'], x[:, 0].mean())
        same(report['delayed'], x[:, -8:].mean())
        same(report['exclusive'], a[eligible].mean())
        same(report['unseen'], a[mask].mean())
        same(report['matched'], a[active].mean())
        same(report['swapped'], swapped[k][active].mean())
        same(report['matched_gain'], swapped[k][active].mean()-a[active].mean())
        same(report['neither_gain'], swapped[k][absent].mean()-a[absent].mean())
        same(report['delayed_gain'], exchange_end[active, -8:].mean()-x[active, -8:].mean())
        same(report['exchange_gain'], exchange_any[:, :8].mean()-rates[k])
        if k in ('Tail', 'Last', 'Blank'):
            np.testing.assert_array_equal(x, exchange_end)
        if k == 'Blank':
            np.testing.assert_array_equal(x, exchange_any)
    story, cluster = {}, {}
    for k in ('Sibling', 'Split'):
        a = direct[k]
        for other in ('Copy', 'Shift', 'Blank', 'Tail', 'Last', 'Pool', 'Full'):
            story[k, other] = (direct[other].mean(1)-a.mean(1), np.ones(len(a)))
        story[k,'strict'] = ((direct['Copy']-a).mean(1)*eligible, eligible.astype(float))
        story[k,'delayed'] = ((raw['Copy'][0][:, 8:]-raw[k][0][:, 8:]).mean(1), np.ones(len(a)))
        for label, selected in (('ending', np.ones_like(absent)), ('neither', absent)):
            delta = swapped[k]-a
            differences = [delta[g][selected[g]].sum() for g in group]
            sizes = [selected[g].sum() for g in group]
            cluster[k,label] = (differences, sizes)
    check_intervals(s['effects'], story, len(active), 4182)
    check_intervals(s['effects'], cluster, len(group), 4183)
    for k in ('Sibling', 'Split'):
        info = s['results'][k]
        if rates['Full'] < rates['Blank']:
            same(info['fraction'], (rates['Blank']-rates[k])/(rates['Blank']-rates['Full']))
        else:
            assert info['fraction'] is None
        tests = ['Copy','Shift','Blank','ending']
        for field in ('decision','practical'):
            if field == 'practical':
                tests.extend(['Last','Pool','Tail'])
            h = s['effects'][k]
            yes = min(h[j]['mean'] for j in tests) >= .02
            yes &= min(h[j]['mean'] for j in ('neither','strict')) > 0
            passed = min(h[j]['ci95'][0] for j in tests+['neither','strict']) > 0
            assert info[field] == ('negative' if not yes else 'success' if passed else 'inconclusive')
    assert s['decision'] == s['results']['Sibling']['decision']


def main(out, root):
    cfg = load(out/'setup.json')
    s = load(out/'verified.json')
    assert s == load(out/'scores.json') and s['setup'] == digest(out/'setup.json')
    for k, h in s['raw'].items():
        assert digest(out/(k+'.npz')) == h
    d = arrays(out/'inputs.npz')
    z = arrays(root/'exp_00348/001_gap/panel.npz')
    rows = z['windows'][z['arrival'].flatten(), :]
    np.testing.assert_array_equal(rows[512:, 80:120], d['report'])
    np.testing.assert_array_equal(rows[:512, 80:120], d['pilot'])
    train = arrays(root/'exp_00379/001_arrange/inputs.npz')
    assert np.unique(train['starts']).size == 262144
    np.testing.assert_array_equal(d['starts'], train['starts'])
    np.testing.assert_array_equal(d['steps'], train['steps'])
    rng = np.random.default_rng(3793)
    for epoch in d['steps'].reshape(4,-1):
        np.testing.assert_array_equal(epoch, rng.permutation(262144))
    t = np.arange(1.,4097.)
    rate = np.where(t <= 128, t/128., .55+.45*np.cos(np.pi*(t-128.)/3968.))*.001
    np.testing.assert_array_equal(d['rates'], rate.astype('f4'))
    inputs = np.memmap(root/'exp_00257/001_corpus/train.bin', mode='r', dtype='<u2')
    windows = np.lib.stride_tricks.sliding_window_view(inputs, 24)[d['starts']+40]
    from hashlib import sha256
    assert sha256(windows.tobytes()).hexdigest() == cfg['train']
    for k, a in s['training'].items():
        assert digest(out/(k+'.pt')) == a['weights'] and digest(out/(k+'.npy')) == a['log']
        losses = np.load(out/(k+'.npy')).astype(float).reshape(4,-1,2)
        assert len(losses[0]) == 1024 and np.isfinite(losses).all()
        same(losses.mean(1), a['epochs'])
        assert a['steps'] == 4096 and cfg['initial'] != a['final']
    assert set(s['training']) == {'Copy','Sibling','Shift','Split','Last','Pool','Blank'}
    for k in ('Copy','Sibling','Shift','Split'):
        assert cfg['report'][k]['exact'] >= 8111
    report = d['report']
    expected = np.column_stack([report[:,16:24],report[:,32:]])
    checks = controls(report[:, :16], expected[:,:8], d)
    outputs = {}
    for k in ['Tail','Full',*s['training']]:
        v = arrays(out/(k+'.npz'))
        outputs[k] = [costs(v, j, expected) for j in ('direct','ending','exchange')]
    analyze(s, outputs, *checks)
    print('F418 schedules, eligible exchanges, costs, sample logits, intervals and decisions reproduced',
          s['decision'])


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
