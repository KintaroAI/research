"""F249. Recount both Dense eligibility and Key4 tests without loading PyTorch."""
from pathlib import Path
import sys

import numpy as np

from audit217 import read,sha
from audit228 import recount
from audit242 import compare

SEEDS = ('1461','1462')


def paired(a,b,row,ix=None):
    x,y = np.asarray(a['scores']),np.asarray(b['scores'])
    if ix is not None:
        x,y = x[ix],y[ix]
    draws = np.random.default_rng(249).choice(len(x),size=(5000,len(x)))
    gain = compare(x,y,draws,row if ix is not None else row['pair'])
    if ix is None:
        costs = np.asarray(a['windows'])-b['windows']
        assert abs(costs.mean()-row['bpb'])<1.e-10
        windows = np.random.default_rng(249).choice(32,size=(5000,32))
        bounds = np.quantile(costs[windows].mean(1),(.025,.975))
        np.testing.assert_allclose(bounds,row['ci'],atol=1.e-10,rtol=0)
    return bool(gain)


def check(out):
    setup = read(out/'setup.json')
    data = read(out/'verified.json')
    assert data==read(out/'scores.json') and data['setup']==sha(out/'setup.json')
    assert setup['dense']==sha(out/'dense.json')
    for name,h in setup['code'].items():
        assert h==sha(Path(__file__).with_name(name+'.py'))
    dense = read(out/'dense.json')
    settings = ('8192','16384','32768')
    results = data['results']
    assert tuple(results)==settings
    geo = setup['geometry']
    pooled = [i for i in range(128) if all(1 not in geo[t]['widths'][i] for t in settings)]
    assert pooled==setup['pooled']
    status = 'success'
    for t in settings:
        v = results[t]
        assert set(v['readers'])==set(SEEDS)
        ready = True
        for s,rec in v['readers'].items():
            for row in rec.values():
                raw = np.asarray(row['scores'])
                assert raw.shape==(128,2,2)
                recount(raw,row)
                recount(raw[pooled],row['pooled'])
                assert len(row['windows'])==32 and abs(row['bpb']-np.mean(row['windows']))<1.e-10
            d = rec['Dense']
            if t=='8192':
                assert d==dense[s] and abs(d['bpb']-setup['controls'][s])<=.005
            else:
                for a,r in rec.items():
                    paired(r,results['8192']['readers'][s][a],v['vs8k'][s][a])
            ready &= d['both']*2>=128 and d['median']>0
        assert ready==v['eligible']
        if not ready:
            assert t!='8192' and 'tests' not in v
            assert all(set(r)=={'Dense'} for r in v['readers'].values())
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
    print('CPU recount',status)


if __name__=='__main__':
    check(Path(sys.argv[1]))
