"""Recount the hard rival test from F276 wire bytes on CPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00264-subword-open.json'


def standardized(data,val,key):
    def rows(bank):
        return bank[key].view('<f2').reshape(-1,512).astype('f8')
    r = rows(data)-np.average(rows(val),axis=0)
    return r / np.maximum(np.sqrt((r*r).sum(-1,keepdims=True)),1.e-30)


def credit(matrix,t,r):
    rows = []
    for m,a,b in zip(matrix,t,r,strict=True):
        sub = []
        for z,c,d in [(m,a,b),(m.T,a.argsort(),b.argsort())]:
            for j in range(4):
                x,y = z[j,c[j]],z[j,d[j]]
                sub.append(.5 if min(x,y)>=max(x,y)-1e-9 else float(x>y))
        rows.append(sub)
    return np.array(rows).reshape(len(rows),2,4)


def audit(out,f257,f258,f263,f270,f278):
    result = load(out/'verified.json')
    assert result==load(out/'scores.json')
    setup = load(out/'setup.json')
    assert result['setup']==digest(out/'setup.json') and setup['spec_sha256']==digest(SPEC)
    plan = load(SPEC)
    assert plan['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for row,observed in zip(plan['input']+plan['control']+plan['measurement'],setup['observations'],strict=True):
        assert (row['group'],row['metric'])==(observed['group'],observed['metric'])
        assert observed['count']>=row['min_count'] and row['limit']==observed['value']==0
    for filename,h in setup['code'].items():
        assert digest(HERE/(filename+'.py'))==h
    for path,n in [(f257,257),(f258,258),(f263,263),(f270,270),(f278,278)]:
        assert digest(path/'verified.json')==setup[f'f{n}']
    for name,h in result['raw'].items():
        assert digest(out/(name+'.npz'))==h
    benchmark = load(f278/'verified.json')
    assert benchmark['decision']=='success' and benchmark['counts']['hard']>=64
    assert digest(f278/'labels.npz')==benchmark['raw']['labels.npz']
    keys = np.load(f278/'labels.npz')
    truth,rival = keys['hard_truth'],keys['hard_rival']
    n = len(truth)
    data,val = np.load(out/'Mean-hard.npz'),np.load(out/'Mean-val.npz')
    assert val['qwire'].shape==(1024,1024) and val['pwire'].shape==(256,1024)
    def rows(k):
        return standardized(data,val,k).reshape(n,4,-1,512)
    q = rows('qwire')[:,:,0]
    def best(k):
        return np.einsum('nid,njkd->nijk',q,rows(k)).max(axis=3)
    opened = best('predicted')
    matrices = dict(Open=opened,Root=best('pwire'),Rotated=opened[:,:,[3,0,1,2]])
    samples = np.random.default_rng(2751).integers(0,n,(5000,n))
    def check(x,record):
        assert abs(x.mean()-record['estimate'])<1.e-12
        np.testing.assert_allclose(np.percentile(x[samples].mean(1),[2.5,97.5]),record['ci95'],atol=1.e-12)
        return record['ci95'][0]
    views = result['views']['hard']['Mean']
    hits = {}
    for name,matrix in matrices.items():
        np.testing.assert_allclose(matrix,data[name],rtol=0,atol=1e-12)
        values = credit(matrix,truth,rival)
        rec = views[name]['two']
        assert values[:,0].mean()==rec['forward'] and values[:,1].mean()==rec['backward']
        hits[name] = values.mean(axis=(1,2))
        np.testing.assert_array_equal(hits[name],rec['episodes'])
        check(hits[name],rec)
    primary = views['Open']['two']
    ok = (primary['estimate']>=.6 and primary['ci95'][0]>.5 and
          min(primary['forward'],primary['backward'])>.5)
    for name in ('Root','Rotated'):
        ok &= check(hits['Open']-hits[name],result['gains'][name]['two'])>0
    assert result['decision']==('success' if ok else 'negative')
    stronger = bool(ok)
    for name,rules in benchmark['lexical']['hard'].items():
        stronger &= check(hits['Open']-rules['two']['episodes'],result['lexical'][name]['two'])>0
    assert result['beyond']==stronger
    print('F276 independent CPU recount',n,'hard groups',primary['estimate'],result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
