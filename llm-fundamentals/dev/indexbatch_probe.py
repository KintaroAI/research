"""F426. Timing ratios and changes through placement, search, pricing and strict name tests."""
import numpy as np

from fallback_probe import win
from indexbatch_tree import ARMS
from timeread_probe import PANELS

STAGES = ('encode', 'layout', 'query', 'search', 'price', 'fetch', 'recent', 'walk')
EXACT = ('top', 'observed', 'rank', 'time', 'accepted', 'long', 'mix')


def plan():
    return [list(ARMS[i:] + ARMS[:i]) for i in range(5)]


def timing(trials):
    assert [list(row['name'] for row in trial) for trial in trials] == plan()
    output = {}
    for name in ARMS:
        times = [next(row['panel'] for row in run if row['name'] == name) for run in trials]
        for panels in times:
            assert set(panels) == set(PANELS)
            for t in panels.values():
                assert all(np.isfinite(t[s]) and t[s] > 0 for s in (*STAGES, 'total'))
                assert t['total'] >= sum(t[s] for s in STAGES) and t['extra'] >= 0
        rows = {s: [sum(p[k][s] for k in PANELS) for p in times] for s in (*STAGES, 'total')}
        rows['build'] = [a+b for a,b in zip(rows['encode'], rows['layout'], strict=True)]
        rows['median'] = {k: float(np.median(v)) for k,v in rows.items()}
        rows['peak'] = max(t[k]['extra'] for t in times for k in PANELS)
        output[name] = rows
    return output


def ratios(times, candidate, reference, metric):
    a, b = (np.array(times[k][metric]) for k in (candidate, reference))
    return a/b


def decision(exact, build, end):
    if not exact or np.median(build) > .25 or np.median(end) > .50:
        return 'negative'
    return 'success' if ((build <= .25) & (end <= .50)).sum() >= 4 else 'inconclusive'


def reduced(build, count, retained, lower):
    if np.median(build) > .80 or 10*count < 9*71 or 20*retained < 19*175:
        return 'negative'
    return 'success' if (build <= .80).sum() >= 4 and lower > -.03 else 'inconclusive'


def summarize(data, trials):
    times = timing(trials)
    t = {name: {m: ratios(times, name, 'Grouped', m).tolist() for m in ('build', 'total')}
         for name in ARMS}
    t['Two']['vsBatch'] = ratios(times, 'Two', 'Batch', 'build').tolist()
    result = {}
    wins, earlier = {}, {}
    for p in PANELS:
        packet = data[p]
        group = packet['cue']//64
        rows = np.arange(len(group))
        target = packet['home'][rows, group]
        base = packet['Grouped']
        wins[p] = {}
        earlier[p] = group
        recent = win(base['recent'])
        record = result[p] = {}

        def count(x):
            return [int(x[group == i].sum()) for i in (2, 1, 0)]

        for name in ARMS:
            x = packet[name]
            assert np.array_equal(x['recent'], base['recent'])
            good = wins[p][name] = win(x['mix'])
            available = (x['walk'] == target[:, None]).any(1)
            assert not (good & ~available & (group < 2)).any()
            changed = {}
            for k in ('layout', 'terms', 'path', 'leaf', *EXACT):
                changed[k] = int((x[k] != base[k]).reshape(len(x[k]), -1).any(1).sum())
            record[name] = dict(wins=count(good), reached=count(available), retained=int((good & recent).sum()),
                                story=count((x['time'][:, None] == packet['home']).any(1)),
                                priced=count((x['top'] == target[:, None]).any(1)), changed=changed)
    rng = np.random.default_rng(4261)
    by_band = [(p, np.where(earlier[p] == g)[0]) for p in PANELS for g in (0, 1)]
    draws = [(p, rng.choice(indices, (5000, len(indices)))) for p, indices in by_band]
    totals = {}
    for name in ARMS:
        both = np.concatenate([wins[p][name][ix] for p, ix in by_band])
        base = np.concatenate([wins[p]['Grouped'][ix] for p, ix in by_band])
        assert len(both) == 384 and base.sum() == 71
        differences = {p: wins[p][name].astype(int) - wins[p]['Grouped'] for p in PANELS}
        sample = sum(differences[p][ix].sum(1) for p, ix in draws) / 384
        matching = all(result[p][name]['changed'][k] == 0 for k in EXACT for p in PANELS)
        totals[name] = dict(older=int(both.sum()), shared=int((both & base).sum()), exact=matching,
                            retained=sum(result[p][name]['retained'] for p in PANELS),
                            delta=float((both.astype(int) - base).mean()),
                            ci=np.quantile(sample, [.025, .975]).tolist())
    s = totals['Two']
    primary = decision(totals['Batch']['exact'], np.array(t['Batch']['build']), np.array(t['Batch']['total']))
    secondary = reduced(np.array(t['Two']['vsBatch']), s['older'], s['retained'], s['ci'][0])
    return dict(timing=times, ratios=t, panels=result, totals=totals, decision=primary, secondary=secondary)
