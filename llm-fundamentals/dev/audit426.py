"""F426. CPU verification of the layouts, downstream decisions and measured time claims."""
from pathlib import Path
import sys

import numpy as np

import audit386
import audit416
from audit257 import load, digest
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00414-subword-indexbatch.json'
NAMES = ['Grouped', 'Time', 'Host', 'Batch', 'Two']
F421 = 'fc3a7742e4167e9124f565bf7dc1563266ea4080f0b684bad152bd67fec946c0'
eq = np.testing.assert_array_equal
near = audit386.near


def validate(out, data):
    result = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert result == load(out/'scores.json')
    assert result['setup'] == digest(out/'setup.json') and cfg['spec_sha256'] == digest(SPEC)
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    assert result['timing_sha'] == digest(out/'timings.json')
    for k, h in cfg['code'].items():
        assert digest(HERE/(k+'.py')) == h
    for k, h in result['raw'].items():
        assert digest(out/(k+'.npz')) == h
    p = data/'exp_00421/001_timeread'
    assert cfg['f421'] == digest(p/'verified.json') == F421
    old = load(p/'verified.json')
    assert digest(p/'setup.json') == old['setup']
    assert cfg['rule'] == load(p/'setup.json')['rule']
    for k, h in old['raw'].items():
        assert digest(p/(k+'.npz')) == h
    return result, p, cfg['rule']


def cpu_layout(keys, rounds):
    """Scalar stable CPU splits. Recompute the partition tree without batched torch kernels."""
    index = np.arange(24576)
    for level in range(13):
        for group in index.reshape(1 << level, -1):
            ascending = np.sort(group)
            points = keys[ascending]
            a = points[np.argmin(points @ points.mean(0))]
            b = points[np.argmin(points @ a)]
            for iteration in range(rounds):
                order = (points @ (b-a)).argsort(kind='stable')
                if iteration+1 < rounds:
                    mean = points[order].reshape(2, -1, 128).mean(1)
                    norm = np.linalg.norm(mean, axis=1, keepdims=True)
                    a, b = mean / np.where(norm > 0, norm, 1.)
            group[:] = ascending[order]
    return index.reshape(-1, 3)


def wins(x):
    right = np.diagonal(x, axis1=1, axis2=2)
    wrong = x[:, (0, 1), (1, 0)]
    return np.all(right > wrong, axis=1)


def inspect(out, ref, label, result, rule):
    old = arrays(ref/(label+'.npz'))
    q = audit416.unit(old['query'])
    keys = audit416.unit(old['keys'])
    rows = np.arange(len(q))
    regular = cpu_layout(keys, 5)
    eq(regular, old['layout'])
    short = cpu_layout(keys, 2)
    chrono = np.argsort(old['address']).reshape(-1, 3)
    record = dict(group=old['cue']//64, recent=wins(old['Recent']))
    target = old['home'][rows, record['group']]
    reference = None

    def counts(good):
        return np.bincount(record['group'], weights=good, minlength=3)[::-1].astype(int)

    for name in NAMES:
        x = arrays(out/(label+'-'+name+'.npz'))
        eq(x['keys'], old['keys'])
        eq(x['query'], old['query'])
        eq(x['recent'], old['Recent'])
        layout = {'Time': chrono, 'Two': short}.get(name, regular)
        eq(x['layout'], layout)
        centers = audit416.nodes(keys, layout)
        eq(x['terms'], centers)
        assert sum(x[k].nbytes for k in ('layout', 'terms', 'keys')) == 10583552
        path, visits = audit416.route(q, (layout, centers), False, False)
        eq(path, x['path'])
        eq(visits, x['leaf'])
        assert path.shape[1] == 1022 and visits.shape[1] == 192
        for i in rows:
            ids = np.sort(visits[i])
            assert (np.diff(ids) > 0).all()
            order = np.argsort(-(keys[ids] * q[i]).sum(1), kind='stable')
            eq(x['ranked'][i], ids[order[:4]])
        eq(x['top'], old['address'][x['ranked'][:, :2]])
        eq(x['reference'], old['Grouped-reference'])
        rank, features = audit386.price_inputs(x['observed'], x['reference'])
        score = audit386.apply(features, rule)
        near(score, x['score'])
        near(features, x['features'])
        eq(rank, x['rank'])
        keep = score > rule['threshold']
        eq(keep, x['accepted'])
        chosen = x['top'][rows, rank]
        eq(chosen, x['time'])
        neighbors = chosen[:, None] + [-2, -1, 0]
        eq(neighbors, x['walk'])
        found = (neighbors == target[:, None]).any(1)
        eq(x['long'][~found, 0], x['long'][~found, 1])
        weight = np.where(keep, 12, 1)[:, None, None]
        full = weight * np.exp2(x['long']) + (16-weight)*np.exp2(old['Recent'])
        near(np.log2(full)-4, x['mix'])
        win = record[name] = wins(full)
        assert not (win & ~found & (record['group'] < 2)).any()
        if name in ('Grouped', 'Time'):
            for a, b in [('ranked', 'ranked'), ('observed', 'observed'), ('accepted', 'accepted'),
                         ('time', 'time'), ('long', 'WalkLong'), ('mix', 'Walk')]:
                eq(x[a], old[name+'-'+b])
        stats = result['panels'][label][name]
        eq(counts(win), stats['wins'])
        eq(counts(found), stats['reached'])
        eq(counts((chosen[:, None] == old['home']).any(1)), stats['story'])
        eq(counts((x['top'] == target[:, None]).any(1)), stats['priced'])
        assert (win & record['recent']).sum() == stats['retained']
        if name == 'Grouped':
            reference = x
        same = True
        for k in ('terms', 'layout', 'leaf', 'path', 'top', 'observed', 'rank', 'time', 'accepted', 'long', 'mix'):
            mismatch = (reference[k] != x[k]).reshape(len(x[k]), -1).any(1)
            assert mismatch.sum() == stats['changed'][k]
            if k not in ('terms', 'layout', 'leaf', 'path') and mismatch.any():
                same = False
        record[name+'Same'] = same
    print('Checked both refinement counts, placements, searches and paired scores', label, flush=True)
    return record


def recount(result, panels):
    for name in NAMES:
        rng = np.random.default_rng(4261)
        sums = np.zeros(5000)
        total = common = retained = baseline = 0
        for a in panels:
            retained += int((a[name] & a['recent']).sum())
            for k in range(2):
                old = a['group'] == k
                win = a[name][old]
                ref = a['Grouped'][old]
                diff = win.astype(int) - ref
                sums += diff[rng.integers(len(diff), size=(5000, len(diff)))].sum(1)
                total += int(win.sum())
                baseline += int(ref.sum())
                common += int((win & ref).sum())
        row = result['totals'][name]
        assert baseline == 71 and total == row['older'] and common == row['shared']
        assert retained == row['retained'] and row['exact'] == all(a[name+'Same'] for a in panels)
        near((total-baseline)/384, row['delta'])
        near(np.percentile(sums/384, [2.5, 97.5]), row['ci'])


def time_check(out, result):
    trials = load(out/'timings.json')
    assert len(trials) == 5
    stage = ['encode', 'layout', 'query', 'search', 'price', 'fetch', 'recent', 'walk']
    clock = {}
    for i, trial in enumerate(trials):
        assert [t['name'] for t in trial] == NAMES[i:]+NAMES[:i]
        for info in trial:
            p = info['panel']
            assert set(p) == {'400', '413'}
            for entry in p.values():
                assert min(entry[k] for k in stage) > 0
                assert entry['total'] >= sum(entry[k] for k in stage)
            totals = {k: p['400'][k] + p['413'][k] for k in stage+['total']}
            totals['build'] = totals['encode'] + totals['layout']
            totals['peak'] = max(p['400']['extra'], p['413']['extra'])
            clock.setdefault(info['name'], []).append(totals)
    for name, measurements in clock.items():
        report = result['timing'][name]
        for k in stage + ['total', 'build']:
            values = [entry[k] for entry in measurements]
            eq(values, report[k])
            assert sorted(values)[2] == report['median'][k]
        assert report['peak'] == max(row['peak'] for row in measurements)
        for k in ['total', 'build']:
            ratios = [measured[k]/base[k] for measured, base in zip(measurements, clock['Grouped'], strict=True)]
            eq(result['ratios'][name][k], ratios)
    ratio = result['ratios']['Batch']
    ok = result['totals']['Batch']['exact'] and sorted(ratio['build'])[2] <= .25 and sorted(ratio['total'])[2] <= .5
    n = sum(a <= .25 and b <= .50 for a, b in zip(ratio['build'], ratio['total'], strict=True))
    assert result['decision'] == ('negative' if not ok else 'success' if n >= 4 else 'inconclusive')
    speed = np.array([a['build']/b['build'] for a,b in zip(clock['Two'], clock['Batch'], strict=True)])
    eq(speed, result['ratios']['Two']['vsBatch'])
    reduced = result['totals']['Two']
    ok = sorted(speed)[2] <= .8 and reduced['older'] >= 64 and reduced['retained'] >= 167
    clear = (speed <= .80).sum() >= 4 and reduced['ci'][0] > -.03
    assert result['secondary'] == ('negative' if not ok else 'success' if clear else 'inconclusive')


def main(out, data):
    result, ref, rules = validate(out, data)
    rows = [inspect(out, ref, n, result, rules) for n in ('400', '413')]
    recount(result, rows)
    time_check(out, result)
    print('CPU audit agrees', result['decision'], result['secondary'], flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 3
    main(*map(Path, sys.argv[1:]))
