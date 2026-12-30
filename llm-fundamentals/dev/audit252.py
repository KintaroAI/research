"""F252. CPU-only selection and outcome audit, including F249 native comparisons."""
from pathlib import Path
import sys

import numpy as np

from audit217 import read,sha
from audit228 import recount
from audit249 import SEEDS,paired

LONG = ('16384','32768')


def choose(pilots):
    rules = ('Selective','Wrap','Uniform')
    rank = {}
    for s in SEEDS:
        for t in ('8192',*LONG):
            group = pilots[s][t]
            assert set(group)==({'Native'} if t=='8192' else {'Native','Offset',*rules})
            for name,r in group.items():
                x = np.asarray(r['scores'])
                assert x.shape==(8,2,2) and len(r['windows'])==8
                recount(x,r)
                assert abs(r['bpb']-np.mean(r['windows']))<1.e-10
                if t=='8192':
                    assert r['both']>=2 and r['median']>0 and r['bpb']<=1
    for i,name in enumerate(rules):
        rows = [pilots[s][t][name] for s in SEEDS for t in LONG]
        wins = [r['both'] for r in rows]
        if min(wins)>=2 and max(r['bpb'] for r in rows)<=1 and min(r['median'] for r in rows)>0:
            rank[name] = min(wins),sum(wins),-np.mean([r['bpb'] for r in rows]),-i
    return max(rank,key=rank.get,default=None)


def check(out):
    setup = read(out/'setup.json')
    data = read(out/'verified.json')
    assert data==read(out/'scores.json') and data['setup']==sha(out/'setup.json')
    assert setup['pilots']==sha(out/'pilots.json')
    assert setup['f249']==sha(out/'native.json')
    for name,h in setup['code'].items():
        assert h==sha(Path(__file__).with_name(name+'.py'))
    pilots = read(out/'pilots.json')
    pick = choose(pilots['trials'])
    assert pick and pick==pilots['choice']==data['choice']==setup['choice']
    control = read(out/'native.json')['results']
    short = control['8192']['readers']
    results = data['results']
    assert tuple(results)==LONG
    pooled = [i for i in range(128) if all(1 not in g['widths'][i] for g in setup['geometry'].values())]
    assert pooled==setup['pooled'] and len(pooled)==114
    status = 'success'
    for t,v in results.items():
        assert set(v['readers'])==set(SEEDS)
        ready = True
        for s,rec in v['readers'].items():
            for a,row in rec.items():
                raw = np.asarray(row['scores'])
                assert raw.shape==(128,2,2)
                recount(raw,row)
                recount(raw[pooled],row['pooled'])
                assert len(row['windows'])==32 and abs(row['bpb']-np.mean(row['windows']))<1.e-10
                paired(row,short[s][a],v['vs8k'][s][a])
            d = rec['Dense']
            paired(d,control[t]['readers'][s]['Dense'],v['vs_native'][s])
            ready &= d['both']*2>=128 and d['median']>0 and d['bpb']-short[s]['Dense']['bpb']<=.05
        assert ready==v['eligible']
        if not ready:
            assert 'tests' not in v and all(set(r)=={'Dense'} for r in v['readers'].values())
            if status=='success':
                status = 'inconclusive'
            continue
        for s,rec in v['readers'].items():
            assert set(rec)=={'Dense','Recent','Key4'}
            k,d,r = rec['Key4'],rec['Dense'],rec['Recent']
            saved = v['tests'][s]
            paired(k,d,saved['vs']['Dense'])
            gain = paired(k,r,saved['vs']['Recent'])
            paired(k,r,saved['pooled_vs_recent'],pooled)
            rules = dict(recall=k['both']/d['both']>=.8 and k['median']>0,
                         gain=gain,text=k['bpb']-d['bpb']<=.005)
            assert rules==saved['conditions'] and all(rules.values())==saved['passed']
            if not all(rules.values()):
                status = 'negative'
    assert data['decision']==status
    print('CPU recount',pick,status)


if __name__=='__main__':
    check(Path(sys.argv[1]))
