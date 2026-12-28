"""F132. Rebuild the stream, common forecasts, promotion and clocks independently."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import verify_first_play as start
import verify_twice as twice
from verify_rolling_loss import past, teach, archive, read, digest, identical, END

N, STOP = 4068, 12260
METHODS = ('Single', 'Permanent', 'Rolling', 'Twice')
OPENINGS = {'02': '5f8df8b1b4b5467c6f10e933b8ebf05e5dca31c9187b75c22d2ae210536d1989',
            '03': 'c54b645650f119bf636d47b040a77663ec847e42ba461bb27c2937199c83ca65'}


def rearrange(old):
    """Reconstruct F127 piece by piece from F128 rows, including paired stories."""
    q = [iter(N+np.flatnonzero(old['fresh_labels'][:8192] == v)) for v in [False, True]]
    rng = np.random.default_rng(1272701)
    mask = np.zeros(12288, bool)
    for j in range(8):
        mask[j*1024+rng.permutation(1024)[:32+64*j]] = True
    p = np.arange(END)
    p[N:STOP] = [next(q[int(b)]) for b in mask[:8192]]
    np.testing.assert_array_equal(np.sort(p), np.arange(END))
    return dict(Fresh=old['Fresh'][p], Control=old['Control'][p], fresh_labels=mask, tests=old['tests'])


def inputs(gradual, new, out):
    teach.pin(gradual/'data.json', twice.INPUTS[2])
    teach.pin(new/'data.json', twice.INPUTS[3])
    old, material = archive(new/'data.npz'), archive(gradual/'data.npz')
    assert {k: digest(v) for k, v in old.items()} == start.PINS
    assert {k: digest(v) for k, v in material.items()} == read(gradual/'data.json')['sha256']
    data, expect = archive(out/'data.npz'), rearrange(old)
    assert data.keys() == expect.keys()
    for k in expect:
        identical(expect[k], data[k], 'from F128 '+k)
        src = dict(Fresh='Gradual', fresh_labels='labels').get(k, k)
        identical(material[src], data[k], 'from F127 '+k)
    actual = dict(schedule='Gradual', starts=OPENINGS, sha256={k: digest(x) for k, x in data.items()})
    assert read(out/'data.json') == actual
    diff = np.flatnonzero((data['Fresh'] != data['Control']).any(axis=1))
    np.testing.assert_array_equal(diff, N+np.flatnonzero(data['fresh_labels']))
    for k in ('Fresh', 'Control'):
        used = set()
        for row in np.vstack([old['pretrain'], data[k], data['tests']]):
            raw = bytes(row)
            distinct = {raw[i:i+48] for i in range(len(raw)-47)}
            assert len(raw) == 129 and used.isdisjoint(distinct)
            used.update(distinct)
        del used
    print('F127 order, F128 material, paired controls, tests and 48-byte separation verified.', flush=True)
    return old, data


def explain(single, labels, trigger):
    if trigger is None:
        return None
    indices = []
    for i in range(trigger-1, max(255, trigger-129), -1):
        values = single[i-256:i+1, :, 0]
        for region in (values[:, :32], values[:, 32:]):
            x = region.mean(axis=1, dtype=float)
            if x[-1] <= x[:-1].mean()+3*x[:-1].std(ddof=1):
                break
        else:
            indices.append(i+1)
            if len(indices) == 2:
                break
    assert indices[0] == trigger and len(indices) == 2
    saved = twice.v.backup(trigger)
    times = N+np.flatnonzero(labels)+1
    return dict(previous=indices[1], backup=saved, age=trigger-saved,
                plays=int((times <= trigger).sum()), saved=int((times <= saved).sum()))


def verify(gradual, new, out):
    prior, data = inputs(gradual, new, out)
    labels = data['fresh_labels']
    first = N+int(np.flatnonzero(labels)[0])+1
    cases, flags, choices = {}, {}, {}
    earlier, current = set(), set()
    for s in start.SEEDS:
        key = s+'/Gradual'
        teach.pin(start.origin(new, s)/'state.json', OPENINGS[s])
        opening = start.initial(new, s, prior, earlier)
        folder = out/s/'Fresh'
        records, arms = {}, {}
        monitor, records['Control', 'Monitor'] = start.inspect(
            out/s/'Control'/'Monitor', s, 'Control', 'Monitor', data, current, opening)
        ctrl = records['Control', 'Monitor']['raw']
        plain = twice.crossing(ctrl[:, :, 0])
        unchanged = monitor['alerts'].get('Rolling')
        choices[key] = {}
        flags[key] = ''.join('1' if x else '0' for x in labels)
        for arm in METHODS[:-1]:
            arms[arm], records['Fresh', arm] = start.inspect(
                folder/arm, s, 'Fresh', arm, data, current, opening)
            choices[key][arm] = ''.join(map(str, records['Fresh', arm]['updates']))
        single = records['Fresh', 'Single']['raw']
        assert twice.v.scans(single)['Rolling'] == arms['Rolling']['trigger']
        assert twice.v.scans(ctrl)['Rolling'] == unchanged
        trial, writes = twice.trajectory(folder/'Twice', s, 'Fresh', data['Fresh'], data['tests'],
                                          labels, folder/'Single', current)
        arms['Twice'] = trial
        t = trial['trigger']
        raw = archive(folder/'Twice'/'trace.npz')['online']
        held = {n: np.load(folder/'Twice'/f'test_{n:05}.npy') for n in twice.v.points('Fresh')}
        meta, stamps = twice.v.manifest(folder/'Twice', s, 'Fresh', 'Twice')
        series = twice.v.clocks(opening, meta, stamps, writes, tuple(range(0, t or END, 64)), held)
        records['Fresh', 'Twice'] = dict(trigger=t, raw=raw, updates=writes, checked=np.zeros(END, bool),
                                          series=series, held=held)
        if t:
            assert t == twice.crossing(raw[:t, :, 0])
        past.common_history(records, data)
        choices[key]['Twice'] = ''.join(map(str, writes))
        baseline = twice.v.decisions(dict(arms, Loss=arms['Rolling']),
                                     dict(Loss=unchanged, Rolling=unchanged), N)['Rolling']
        if arms['Rolling']['trigger'] is not None and arms['Rolling']['trigger'] < first:
            baseline.update(timely=False, passed=False, saved=False)
        result = twice.judge(arms, N, first, plain, baseline['passed'])
        detail = explain(single, labels, t)
        cases[key] = dict(offset=N, first=first, control=plain, rollingControl=unchanged,
                          comparison=baseline['passed'], evidence=detail, arms=arms, gates=result, rolling=baseline)
        print(key, 'Twice', t, 'plain', plain, 'evidence', detail, result, 'Rolling', baseline, flush=True)
        del records
    assert len(earlier) == len(current) == 1
    summary = read(out/'summary.json')
    teach.progress.exact_fields(summary, dict(cases=cases), 'F132')
    payload = dict(result=summary, choices=choices, labels=flags)
    assert (out/'comparison.html').read_text().count(json.dumps(payload, allow_nan=False)) == 1
    print('Verified all first crossings, forecasts on common histories, FP64 samples, clocks, costs, choices, '
          'losses, criteria and viewer.')


def compare(left, right):
    assert left.resolve() != right.resolve()
    past.same_archive(left/'data.npz', right/'data.npz', ('Fresh', 'Control', 'fresh_labels', 'tests'))
    for order in start.SEEDS:
        for name, methods in (('Fresh', METHODS), ('Control', ('Monitor',))):
            for arm in methods:
                a, b = (path/order/name/arm for path in (left, right))
                assert twice.v.manifest(a, order, name, arm) == twice.v.manifest(b, order, name, arm)
                past.same_archive(a/'trace.npz', b/'trace.npz', ('online', 'updates'))
                for f in a.glob('*.npy'):
                    identical(np.load(f), np.load(b/f.name), f.name)
                print(order, name, arm, 'all arrays, decisions, model and optimizer states match')
    for k in ('data.json', 'summary.json', 'comparison.html'):
        assert (left/k).read_bytes() == (right/k).read_bytes()
    print('Exact repeat for all ten trajectories, including models, moments, scores and viewer.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    if sys.argv[1] == '--compare':
        compare(*map(Path, sys.argv[2:]))
    else:
        verify(*map(Path, sys.argv[1:]))
