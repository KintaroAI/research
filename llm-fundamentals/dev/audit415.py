"""F415. Independent CPU recount from single-cue scores and token losses."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load, digest


def read(out, arm, report):
    data = np.load(out/(arm+'.npz'))
    assert digest(out/(arm+'.npz'))==report['raw']
    assert all(np.isfinite(v).all() for v in data.values())
    z = data['scores']
    assert z.shape==(512,2,2) and data['cost'].shape==(64,1024)
    signed = z[:,[0,1],[0,1]]-z[:,[0,1],[1,0]]
    ok = (signed.min(1)>0).astype(int)
    assert [int(ok[start:end].sum()) for start,end in ((0,128),(128,256),(256,512))]==report['bands']
    assert int(ok.sum())==report['wins']
    np.testing.assert_allclose(np.median(signed.mean(1)),report['median'],atol=1e-12)
    cost = data['cost'].mean(1)
    np.testing.assert_allclose(cost.mean(),report['bits'],atol=1e-12)
    if 'hits' in data:
        assert data['hits'].shape==(512,2,4,4)
        np.testing.assert_allclose(data['hits'].max(3).max(2).mean(),report['seen'])
        assert np.all(data['counts'][1]<=np.arange(1,1025))
        np.testing.assert_allclose(data['counts'].mean(1),report['reads'])
        assert list(data['counts'][:,-1])==report['last']
    return ok,cost


def audit(out):
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    train = np.load(out/'training.npz')
    assert digest(out/'training.npz')==r['training']
    assert len(set(train['rows'].ravel()))==1600
    assert train['stats'].shape==(800,4) and np.isfinite(train['stats']).all()
    assert [digest(out/f'phase{i}.pt') for i in (1,2)]==r['stages']
    a,c = read(out,'Learned',r['Learned'])
    for ref in ('Latest','Dense','Mean'):
        b,d = read(out,ref,r[ref])
        gen = np.random.default_rng(4152)
        for metric,delta in enumerate((a-b,d-c)):
            draws = gen.choice(delta,size=(5000,len(delta))).mean(axis=1)
            bounds = np.percentile(draws,[2.5,97.5])
            np.testing.assert_allclose([delta.mean(),*bounds],r['vs'+ref][metric],atol=1e-12)
    dl,lc,_ = r['vsMean'][0]
    db,lb,_ = r['vsMean'][1]
    intact = bool(a.sum()*10>=9*r['Dense']['wins'] and c.mean()<=r['Dense']['bits']+.02
                  and min(np.subtract(r['Learned']['bands'],[80,80,128]))>=0)
    effect = 'negative'
    if min(dl+.01,db+.005)>=0 and max(dl-.01,db-.005)>=0:
        effect = 'success' if ((dl>=.01 and lc>0) or (db>=.005 and lb>0)) else 'inconclusive'
    assert (intact,effect,effect if intact else 'negative')==(r['substitute'],r['distillation'],r['decision'])
    print('CPU recount agrees on all four readers and three comparisons.')


if __name__=='__main__':
    audit(Path(sys.argv[1]))
