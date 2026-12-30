"""F419. Keep F417's keys and current-reader addresses. Change only cross-date scoring."""
from pathlib import Path
import hashlib
import sys
import time

import numpy as np
from audit257 import digest, load
import datecal_probe as probe

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00407-subword-datecal.json'
SOURCE = 'a04e4952dc6389a75dc37e80bc3fae376b8e2df33936935941f42d1ccb5568c7'
CODE = ('subword_datecal', 'test_subword_datecal', 'datecal_probe', 'audit419', 'audit257')


def write(path, value):
    import json
    with path.open('x') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write('\n')


def inputs(root):
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    src = root/'exp_00417/001_vintages'
    assert digest(src/'verified.json') == digest(src/'scores.json') == SOURCE
    ref = load(src/'verified.json')
    cfg = load(src/'setup.json')
    assert ref['setup'] == digest(src/'setup.json')
    corpus = root/'exp_00257/001_corpus'
    assert digest(corpus/'verified.json') == cfg['f257']
    assert digest(corpus/'report.bin') == load(corpus/'verified.json')['splits']['report']['sha']
    stream = np.memmap(corpus/'report.bin', mode='r', dtype='<u2')
    ids = stream[np.arange(2048)[:, None]*768+np.arange(64)]
    assert hashlib.sha256(ids).hexdigest() == cfg['records']
    raw = {}
    for name in ('Split', 'Practice', 'Pair', 'ranks'):
        path = src/(name+'.npz')
        assert digest(path) == ref['raw'][name]
        with np.load(path) as z:
            raw[name] = dict(z)
    for k in probe.DATES:
        n = int(np.all(raw['Pair'][k.lower()] == ids, 1).sum())
        assert n == cfg['matching']['Pair'+k]
    meta = dict(f417=SOURCE, f257=cfg['f257'], spec_sha256=digest(SPEC),
                code={k: digest(HERE/(k+'.py')) for k in CODE}, numpy=np.__version__, device='cpu')
    return meta, ids, raw, ref


def check(ids, raw, ref, rows):
    for mode, method in [('Raw', 'Saved'), ('Refresh', 'Refresh')]:
        for i in (0, 1):
            name = 'Pair'+method+'Mix'+str(i)
            np.testing.assert_array_equal(rows[mode][i], raw['ranks'][name][:, :, 0], strict=True)
    baseline = {k: rows[k] for k in ('Raw', 'Refresh')}
    views, _, _ = probe.evaluate(baseline, raw['Pair'], ids)
    for k, view in views.items():
        name = 'Pair'+k.replace('Raw', 'SavedMix').replace('Refresh', 'RefreshMix')
        assert all(ref['views'][name][field] == value for field, value in view.items())
    assert [v['top'] for v in (views['RawOld'], views['RawMiddle'],
                               views['RefreshOld'], views['RefreshMiddle'])] == [0, 3711, 3688, 3694]
    assert views['RawOld']['middleWins']+views['RawMiddle']['middleWins'] == 16383
    return views


def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    meta, ids, raw, ref = inputs(root)
    pilot = mode == 'preflight'
    if pilot:
        probe.controls()
    start = time.monotonic()
    rows = probe.winners(raw, pilot)
    elapsed = time.monotonic()-start
    meta['reference'] = check(ids, raw, ref, rows)
    setup = out/'setup.json'
    if pilot:
        counts = dict(records=len(ids), banks=4, scores=rows['Raw'].size, reference=4,
                      labels=2, examples=4, margins=6)
        gates = load(SPEC)
        obs = []
        for stage in ('input', 'control', 'measurement'):
            for test in gates[stage]:
                group = test['group']
                n = counts.pop(group)
                assert n >= test['min_count']
                obs.append(dict(metric='errors', group=group, count=n, value=0))
        assert not counts
        write(setup, dict(**meta, observations=obs))
        print('Matched anchors', {k: v['top'] for k, v in meta['reference'].items()})
        return
    cfg = load(setup)
    assert all(x['value'] == 0 for x in cfg.pop('observations')) and cfg == meta
    dest = out/'winners.npz'
    replay = mode == 'verify'
    if replay:
        with np.load(dest) as z:
            assert set(z.files) == set(rows)
            for k, v in rows.items():
                np.testing.assert_array_equal(z[k], v, strict=True)
    else:
        with dest.open('xb') as f:
            np.savez(f, **rows)
        write(out/'resources.json', dict(scoring=elapsed))
    report = probe.summary(rows, raw['Pair'], ids)
    report.update(setup=digest(setup), raw=digest(dest))
    if replay:
        assert report == load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'), report)
    print('Top one', {k: v['top'] for k, v in report['views'].items()})
    print('Calibration', report['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
