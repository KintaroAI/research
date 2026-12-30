"""CPU-only check of F227 against both frozen source studies."""
from pathlib import Path
from statistics import median
import sys

import numpy as np

import audit217
import audit223

read, sha = audit217.read, audit217.sha
ARMS = ('Dense','Fold64','Front64','Fold128')


def decision(results):
    assert set(results) == {'1461','1462'}
    ok = {}
    for label in ARMS[1:]:
        ok[label] = {}
        for gap in ('medium','far'):
            counts = [(r[label][gap]['both'],r['Dense'][gap]['both']) for r in results.values()]
            assert all(0 <= n <= 128 and 80 <= d <= 128 for n,d in counts)
            ok[label][gap] = min(n/d for n,d in counts) >= .80
    return dict(passed=ok,decision='negative' if False in ok['Fold128'].values() else 'success')


def clock(data):
    orders = (ARMS, ARMS[::-1], ('Front64','Fold128','Dense','Fold64'),
              ('Fold64','Dense','Fold128','Front64'))
    seconds = {a:[] for a in ARMS}
    peak = dict.fromkeys(ARMS,0)
    for order, trial in zip(orders,data['trials'],strict=True):
        assert tuple(r['arm'] for r in trial) == order
        for r in trial:
            assert r['peak'] >= r['resident'] > 0 and 0 < r['seconds'] < 360
            seconds[r['arm']].append(r['seconds'])
            peak[r['arm']] = max(r['peak'],peak[r['arm']])
    assert set(data['summary']) == set(ARMS)
    for arm,times in seconds.items():
        speeds = [a/b for a,b in zip(seconds['Dense'],times,strict=True)]
        assert data['summary'][arm] == dict(seconds=median(times),speedup=median(speeds),
                                            low=min(speeds),high=max(speeds),peak=peak[arm])


def check(out, late, early):
    assert __debug__
    settings = read(out/'setup.json')
    scores = read(out/'scores.json')
    assert scores['setup'] == sha(out/'setup.json')
    for name,h in settings['code'].items():
        assert h == sha(Path(__file__).with_name(name+'.py'))
    for name,folder in (('late',late),('early',early)):
        assert sha(folder/'verified.json') == settings[name]
        assert read(folder/'verified.json')['setup'] == sha(folder/'setup.json')
        source = read(folder/'setup.json')
        assert all(source[k] == settings[k] for k in ('gpu','torch','weights','report'))
        assert all(settings['code'][k] == h for k,h in source['code'].items())
    late_setup = read(late/'setup.json')
    rows = late_setup['rows']
    assert settings['stream'] == late_setup['stream']
    assert [r['group'] for r in rows] == [2]*128+[3]*128
    assert settings['cases'] == 4*len(rows)
    references = read(early/'verified.json')
    previous = read(late/'verified.json')
    assert scores['costs']['Front64'] == scores['costs']['Fold64']
    for arm in ARMS[1:]:
        assert scores['costs'][arm] == references['costs']['8192'][arm]
        audit223.check_work(8192,arm,scores['costs'][arm])
    draws = np.random.default_rng(227).choice(128,(5000,128),replace=True)
    for s,items in scores['results'].items():
        assert set(items) == set(ARMS)
        dense = items['Dense']['scores']
        np.testing.assert_allclose(dense,previous['results'][s]['Dense']['scores'],atol=1e-6,rtol=0)
        clock(scores['timings'][s])
        for arm,r in items.items():
            audit217.check_record(r,references['records'][s][arm],rows,draws)
            for key,sl in (('medium',slice(128)),('far',slice(128,256))):
                assert audit217.interval(r['scores'][sl],dense[sl],draws) == r[key]['versus_dense']
    assert scores['summary'] == decision(scores['results'])
    return dict(scores=sha(out/'scores.json'),summary=scores['summary'],
                late_scores=2*len(ARMS)*len(rows)*4)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p,*others = map(Path,sys.argv[1:])
    expected = check(p,*others)
    assert read(p/'audit.json') == expected and sha(p/'scores.json') == sha(p/'verified.json')
    print('CPU audit passed',expected)
