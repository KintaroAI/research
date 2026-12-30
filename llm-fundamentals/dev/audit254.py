"""F254. Audit schedules, terminal manifests, held-out text changes and paired decisions."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit217 import read,sha
from audit228 import recount
from audit249 import SEEDS,paired


def schedule():
    seen = set()
    for seed in (1461,1462):
        seen.update(np.random.default_rng(231000+seed).permutation(200000)[:10000])
    stream = np.random.default_rng(254).permutation(100000)
    return np.array([i for i in stream if 2*i not in seen and 2*i+1 not in seen][:1000])


def check(out):
    setup = read(out/'setup.json')
    data = read(out/'verified.json')
    assert data==read(out/'scores.json') and data['setup']==sha(out/'setup.json')
    assert setup['f249']==sha(out/'native.json')
    for name,h in setup['code'].items():
        assert h==sha(Path(__file__).with_name(name+'.py'))
    ref = read(out/'native.json')['results']
    old = ref['8192']['readers']
    steps = schedule()
    assert steps.tolist()==setup['indices'] and sha256(steps).hexdigest()==setup['order']
    assert len(set(data['fits'].values()))==4
    ready = short_ok = True
    ix = setup['pooled']
    assert len(ix)==114
    for s in SEEDS:
        for a in ('Dense','Recent'):
            key = s+'-'+a
            path = out/(key+'.json')
            assert data['fits'][key]==sha(path)
            meta = read(path)
            assert meta['initial']==setup['weights'][key]
            assert meta['training']==setup['training'] and meta['order']==setup['order']
            assert meta['seconds']>0 and meta['peak']>0
            log = np.asarray(meta['updates'])
            assert log.shape==(1000,2) and np.isfinite(log).all() and (log>0).all()
            assert meta['states']=={'1000':sha(out/(key+'-1000.pt'))}
            assert meta['states']['1000']!=meta['initial']
        assert set(data['short'][s])=={'Dense','Recent','Key4'}
        for a,row in data['short'][s].items():
            delta = np.array(row['windows'])-np.array(old[s][a]['windows'])
            assert delta.shape==(32,) and abs(np.mean(row['windows'])-row['bpb'])<1.e-10
            assert abs(delta.mean()-row['delta'])<1.e-10
            windows = np.random.default_rng(249).choice(32,(5000,32))
            np.testing.assert_allclose(np.quantile(delta[windows].mean(1),(.025,.975)),
                                       row['ci'],atol=1.e-10,rtol=0)
            assert row['passed']==(delta.mean()<=.01)
            short_ok &= row['passed']
        rec = data['readers'][s]
        for row in rec.values():
            raw = np.asarray(row['scores'])
            assert raw.shape==(128,2,2) and len(row['windows'])==32
            recount(raw,row)
            recount(raw[ix],row['pooled'])
            assert abs(np.mean(row['windows'])-row['bpb'])<1.e-10
        d = rec['Dense']
        paired(d,ref['16384']['readers'][s]['Dense'],data['vs_native'][s])
        ready &= d['both']>=64 and d['median']>0 and d['bpb']-old[s]['Dense']['bpb']<=.05
    assert data['eligible']==ready
    passed = ready and short_ok
    if ready:
        for s,rec in data['readers'].items():
            assert set(rec)=={'Dense','Recent','Key4'}
            k,d,r = rec['Key4'],rec['Dense'],rec['Recent']
            check = data['tests'][s]
            paired(k,d,check['vs']['Dense'])
            gain = paired(k,r,check['vs']['Recent'])
            paired(k,r,check['pooled_vs_recent'],ix)
            rules = dict(recall=k['both']/d['both']>=.8 and k['median']>0,
                         gain=gain,text=k['bpb']-d['bpb']<=.005)
            assert rules==check['conditions'] and all(rules.values())==check['passed']
            passed &= all(rules.values())
    else:
        assert not data['tests'] and all(set(rec)=={'Dense'} for rec in data['readers'].values())
    assert data['decision']==('success' if passed else 'negative')
    print('CPU recount',data['decision'],'Dense qualified',ready,'8K guard',short_ok)


if __name__=='__main__':
    check(Path(sys.argv[1]))
