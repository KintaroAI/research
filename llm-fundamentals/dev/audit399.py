"""F399 CPU audit of source alignment, target costs, paired estimates and conclusions."""
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load


eq = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-11)


def checked(out, report, key, *names):
    p = out/(key+'.npz')
    assert digest(p) == report['raw'][key]
    with np.load(p) as z:
        return {j: z[j] for j in (names or tuple(z.files))}


def reassemble(windows, records):
    """Use source offsets rather than gathering from the shuffled text."""
    n = len(windows)
    rank = records['rank']
    slot = np.arange(n)[:, None, None]
    def source(order):
        return windows[slot, 80+16*order[:, :, None].astype(int)+np.arange(16)]
    eq(records['ids'], source(rank))
    expected = dict(Shuffle=source(rank).reshape(n, 128))
    paths = dict(TrueOrder=np.tile(np.arange(8), (n, 1)))
    for j, key in [(0, 'Child'), (1, 'Low'), (3, 'Together')]:
        order = records['choices'][:, j, :8]
        path = paths[key] = rank[np.arange(n)[:, None], order]
        eq(np.sort(path), paths['TrueOrder'])
    for key, path in paths.items():
        name = 'True' if key == 'TrueOrder' else key
        expected[name] = source(path).reshape(n, 128)
        last = path[:, -1]
        rest = np.array([[i for i in order if i != j]+[j] for order, j in zip(rank, last, strict=True)])
        expected[name+'Last'] = source(rest).reshape(n, 128)
        expected['Latest' if key == 'TrueOrder' else name+'Only'] = source(last[:, None])[:, 0]
    eq(expected['True'], windows[:, 80:208])
    eq(expected['Latest'], windows[:, 192:208])
    return expected, paths


def read_cost(packet, target):
    """All costs checked from partition and target logit. Recompute two rows from complete logits."""
    z = (packet['sample'].astype('<u4') << 16).view('<f4').astype('f8')
    assert z.shape == (2, 32, 10000) and packet['bits'].shape == target.shape
    assert np.isfinite(z).all() and np.isfinite(packet['bits']).all()
    top = z.max(2)
    logsum = top + np.log(np.exp(z-top[:, :, None]).sum(2))
    gold = z[np.arange(2)[:, None], np.arange(32), target[:2]]
    eq(gold, packet['gold'][:2])
    close(logsum, packet['partition'][:2])
    close((packet['partition']-packet['gold'])*np.log2(np.e), packet['bits'])
    return packet['bits']


def intervals(data, expected):
    """Index each contrast directly. No counting matrix or shared reduction from the study."""
    eq(sorted(data), sorted(expected))
    for key, values in data.items():
        close(np.mean(values), expected[key]['mean'])
        rng = np.random.default_rng(3991)
        n = len(values)
        draws = np.concatenate([values[rng.integers(n, size=(50, n), dtype='i4')].mean(1)
                                for _ in range(100)])
        close(np.quantile(draws, [.025, .975]), expected[key]['ci95'])


def recount(report, x, paths):
    mean = {key: v.sum(1)/32 for key, v in x.items()}
    for key, price in x.items():
        views = report['means'][key]
        for k, start, end in [('all', 0, 32), ('first', 0, 1), ('next7', 1, 8), ('end24', 8, 32)]:
            close(price[:, start:end].sum()/len(price)/(end-start), views[k])
    contrasts = {k: mean['Shuffle']-v for k, v in mean.items() if k != 'Shuffle'}
    for name in ['Child', 'Together', 'Low', 'True']:
        placed = name+'Last'
        only = 'Latest' if name == 'True' else name+'Only'
        contrasts[name+'Earlier'] = mean[placed]-mean[name]
        contrasts[name+'ShuffledSeven'] = mean[only]-mean[placed]
        if name == 'True':
            continue
        for suffix, other in [('Latest', 'Latest'), ('TrueLast', 'TrueLast'), ('Only', only)]:
            contrasts[name+'Vs'+suffix] = mean[other]-mean[name]
        truth = paths[name]
        final = truth[:, -1] == 7
        exact = np.diff(truth.astype(int), axis=1).min(1) == 1
        assert np.all(exact == (truth == np.arange(8)).all(1))
        for key, mask in [('final', final), ('wrongFinal', ~final), ('exact', exact), ('inexact', ~exact)]:
            s = report['groups'][name][key]
            assert mask.sum() == s['n']
            if mask.sum() < 100:
                assert set(s) == {'n'}
                continue
            avg = lambda a: mean[a][mask].mean()
            close(avg(name), s['cost'])
            close(avg('Shuffle')-avg(name), s['saved'])
            close(avg('Shuffle')-avg(placed), s['moved'])
            close(avg(placed)-avg(name), s['extra'])
    contrasts.update(LowVsChild=mean['Child']-mean['Low'], TogetherVsChild=mean['Child']-mean['Together'],
                     TogetherVsLow=mean['Low']-mean['Together'])
    contrasts['floor'] = contrasts['Child'] - .25*contrasts['True']
    intervals(contrasts, report['effects'])
    lo = lambda k: report['effects'][k]['ci95'][0]
    oracle, gain = (contrasts[k].mean() for k in ('True', 'Child'))
    if oracle < .02:
        assert report['recovered'] is None
        decision = 'inconclusive'
    else:
        for name in ('Child', 'Low', 'Together'):
            close(report['recovered'][name], contrasts[name].mean()/oracle)
        decision = 'success' if min(lo('Child'), lo('floor')) > 0 else 'inconclusive'
        if gain < .010 or gain < oracle/4:
            decision = 'negative'
    assert decision == report['decision']
    early = 'success' if lo('ChildEarlier') > 0 else 'inconclusive'
    assert report['earlier'] == ('negative' if contrasts['ChildEarlier'].mean() < .003 else early)


def audit(out, root):
    cfg, report = load(out/'setup.json'), load(out/'verified.json')
    assert report == load(out/'scores.json') and digest(out/'setup.json') == report['setup']
    for k, h in cfg['code'].items():
        assert digest(Path(__file__).with_name(k+'.py')) == h
    a, b = root/'exp_00386/001_confirm', root/'exp_00390/001_reassemble'
    for key, folder in [('f386', a), ('f390', b), ('f258', root/'exp_00258/001_dense')]:
        assert cfg[key] == digest(folder/'verified.json')
    assert digest(a/'source.json') == load(a/'setup.json')['source']
    assert digest(a/'panel.npz') == load(a/'source.json')['panel']
    with np.load(a/'panel.npz') as data:
        original = data['active'][256:]
    assert len(original) == 3840 == report['n']
    rows = checked(b, load(b/'verified.json'), 'Touch', 'ids', 'rank', 'choices')
    paths = np.random.default_rng(3901).permuted(np.tile(np.arange(8, dtype='u1'), (4096, 1)), axis=1)
    eq(rows['rank'], paths[256:])
    expected, order = reassemble(original, rows)
    prefixes = checked(out, report, 'prefixes')
    eq(sorted(prefixes), sorted(expected))
    y = checked(out, report, 'targets')['labels']
    eq(y, original[:, 208:240])
    cost = {}
    for k, text in expected.items():
        eq(text, prefixes[k])
        cost[k] = read_cost(checked(out, report, k), y)
    recount(report, cost, order)
    print('CPU verified', len(cost), 'prefixes per story,', len(cost)*y.size,
          'target costs, 2 complete logit rows per condition, paired intervals and both decisions', flush=True)


if __name__ == '__main__':
    assert __debug__
    audit(*map(Path, sys.argv[1:]))
