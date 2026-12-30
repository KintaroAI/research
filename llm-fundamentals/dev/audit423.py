"""Recount F423 from the two sets of raw GPU events and both readers' array logs."""
from pathlib import Path
from statistics import median
import sys
import numpy as np

from audit257 import digest,load
from subword_common import write


def pairs(record):
    p = record['scores']
    assert p.shape==(512,2,2) and record['cost'].shape==(64,1024)
    return (p[:,0,0]>p[:,0,1]) & (p[:,1,1]>p[:,1,0])


def audit(out,old):
    scores = load(out/'scores.json')
    assert digest(out/'fused.npz')==scores['raw']
    assert digest(out/'setup.json')==scores['setup']
    a,b = [dict(np.load(path)) for path in [out/'fused.npz',old/'Learned.npz']]
    wins,orig = pairs(a),pairs(b)
    diff = int((wins^orig).sum())
    cost = a['cost'].mean()-b['cost'].mean()
    assert [sum(m) for m in np.split(wins,[128,256])]==scores['bands']
    assert wins.sum()==scores['wins'] and diff==scores['changed']
    np.testing.assert_allclose([a['cost'].mean(),cost],[scores['bits'],scores['delta']])
    ok = bool(diff<=5 and abs(cost)<=.005)
    assert scores['fidelity']==ok
    assert len(scores['timing'])==(2 if ok else 0)
    times = []
    for trial,table in enumerate(scores['timing']):
        event = load(out/f'timing{trial}.json')
        t = {}
        for n in [1024,4096,8192,16384,32768]:
            rows = event[str(n)]
            assert set(rows)==({'Fused','Reference','Head','Dense'} if n==1024 else {'Fused','Dense'})
            for name,raw in rows.items():
                assert len(raw)==12
                ms,peak = zip(*raw)
                assert min(ms)>0 and min(peak)>0
                dt = t[n,name] = median(ms)
                cell = table[str(n)][name]
                assert cell['ms']==dt and cell['peak']==max(peak)
                assert cell['per_second']==1000/dt and cell['tokens_per_second']==1000*n/dt
                assert cell['speedup']==table[str(n)]['Dense']['ms']/dt
        times.append(t)
    for key,n,ref,goal in [('decision',1024,'Reference',2.),('crossover',32768,'Dense',1.1)]:
        successes = sum(t[n,ref]/t[n,'Fused']>=goal for t in times)
        assert scores[key]==['negative','inconclusive','success'][successes]
    for n,v in scores['counts'].items():
        length = int(n)
        span = 1
        sizes = []
        while True:
            sizes.append(length//span)
            if sizes[-1]<=64:
                break
            span *= 8
        assert v['last']==sum(min(64,x) for x in sizes) and v['depth']==len(sizes)
        assert v['entries']==v['last']-8*(len(sizes)-1)
    write(out/'verified.json',scores)
    print('CPU recount agrees on paired decisions, cost, lengths and both timing verdicts.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
