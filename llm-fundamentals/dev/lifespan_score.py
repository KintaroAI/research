"""F442. Known-address reads, item-paired retention and general forecast checks."""
from itertools import combinations

import numpy as np

import ordering_probe as order

ARMS = ('Bookends', 'Rotate', 'First', 'Latest')
LEVELS = ('Short', 'Long')
FLOORS = {'Short': .45, 'Long': .40}


def slots(arm, generation):
    """60 blocks, with 100 updates paying for exactly two half-batch writes per block."""
    assert arm in ARMS and 3 <= generation <= 5
    if arm != 'Rotate':
        last = generation-1
        pair = (0 if arm != 'Latest' else last, last if arm != 'First' else 0)
        return np.tile(np.array(pair, dtype='u1'), (60, 1))
    choices = np.array(list(combinations(range(generation), 2)), dtype='u1')
    assert 60 % (2*len(choices)) == 0
    rng = np.random.default_rng(44230+generation)
    table = np.vstack([rng.permutation(choices)[:, ::-1 if i % 2 else 1]
                       for i in range(60//len(choices))])
    assert (table[:, 0] != table[:, 1]).all()
    for col in table.T:
        assert (np.bincount(col, minlength=generation) == 60//generation).all()
    return table


def hits(a, ids, perm):
    assert a['decoded'].shape[1:] == ids.shape
    records = {}
    truth = {}
    for j, read in enumerate(a['decoded']):
        good = ids == read
        name = 'G'+str(j)
        truth[name] = good.all(1)
        records[name] = dict(exact=int(truth[name].sum()), tokens=int(good.sum()))
    for name in LEVELS:
        _, truth[name] = order.score(a[name], perm)
        records[name] = dict(exact=int(truth[name].sum()))
    return records, truth


def bootstrap(groups, seed):
    if not groups:
        return {}
    x = np.stack(list(groups.values()), axis=1).astype('f8')
    n = len(x)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(100):
        draw = rng.integers(n, size=(50, n), dtype='i4')
        idx = draw+n*np.arange(50)[:, None]
        weight = np.bincount(idx.ravel(), minlength=50*n).reshape(50, n)
        out.append((weight@x)/n)
    ci = np.percentile(np.vstack(out), [2.5, 97.5], axis=0)
    return {name: dict(mean=float(vec.mean()), bounds=ci[:, j].tolist())
            for j, (name, vec) in enumerate(groups.items())}


def status(complete, reads, short, long, d):
    if (not complete or reads < .85 or short < .45 or long < .40 or
            any(item['mean'] < -.05 for item in d)):
        return 'negative'
    if any(item['bounds'][0] <= -.05 for item in d):
        return 'inconclusive'
    return 'success'


def primary(overall, rotate_complete, gap):
    if not rotate_complete:
        return 'unresolved'
    if overall == 'negative' or any(row['mean'] < -.02 for row in gap):
        return 'negative'
    if overall == 'inconclusive' or any(row['bounds'][0] < -.02 for row in gap):
        return 'inconclusive'
    return 'success'


def score(all_reads, ids, perm, trained):
    """All comparisons keep train path histories separate past G2."""
    results, paths, archive, ordering = {}, {}, {}, {}
    initial, start = hits(all_reads['Start'], ids, perm)
    n0 = len(ids)
    n1 = len(perm)
    finished = {}
    for arm in ARMS:
        reference = start.copy()
        for stage in range(3, 6):
            key = arm+'G'+str(stage)
            if key not in all_reads:
                break
            rows, correct = hits(all_reads[key], ids, perm)
            assert len(correct) == stage+3
            for name, base in reference.items():
                item = rows[name]
                item['lost'] = int(np.count_nonzero(base & ~correct[name]))
                item['repaired'] = int(np.count_nonzero(~base & correct[name]))
                data = ordering if name in LEVELS else archive
                data[key+'-'+name] = correct[name].astype(int)-base
            reference['G'+str(stage)] = correct['G'+str(stage)]
            worst = min((rows['G'+str(i)]['exact'], i) for i in range(stage+1))
            results[key] = dict(metrics=rows, worst='G'+str(worst[1]), minimum=worst[0])
            if stage == 5 and trained[key]['steps'] == 6000:
                finished[arm] = correct

    for other in ARMS[1:]:
        if 'Bookends' in finished and other in finished:
            for name, right in finished['Bookends'].items():
                data = ordering if name in LEVELS else archive
                data['vs'+other+'-'+name] = right.astype(int)-finished[other][name]

    intervals = {**bootstrap(archive, 4423), **bootstrap(ordering, 4424)}
    for arm in ARMS:
        verdicts, first = [], None
        for stage in range(3, 6):
            key = arm+'G'+str(stage)
            if key not in results:
                break
            r = results[key]
            paired = [intervals[key+'-'+n] for n in r['metrics'] if n != 'G'+str(stage)]
            r['status'] = status(trained[key]['steps'] == 6000, r['minimum']/n0,
                                 *(r['metrics'][v]['exact']/n1 for v in LEVELS), paired)
            verdicts.append(r['status'])
            if r['status'] == 'negative' and first is None:
                first = stage
        assert verdicts and (len(verdicts) == 3 or first is not None)
        overall = 'success' if all(v == 'success' for v in verdicts) else 'inconclusive'
        paths[arm] = dict(status=overall if first is None else 'negative', first_failure=first)
    targets = [intervals['vsRotate-G'+str(j)] for j in (1, 2)] if (
        'Bookends' in finished and 'Rotate' in finished) else []
    outcome = primary(paths['Bookends']['status'], 'Rotate' in finished, targets)
    return dict(start=initial, stages=results, paths=paths, intervals=intervals, decision=outcome)
