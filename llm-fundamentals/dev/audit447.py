"""F447. Independent CPU checks of both controls, costs and paired intervals."""
from pathlib import Path
import sys

import numpy as np

import audit443
from audit257 import digest, load
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00435-subword-padfold.json'
PIN = '51e2b6d26c9ba622b23e1c6b0ed707cc4603d3acf3d14a0fb53dec935e157702'
eq = np.testing.assert_array_equal
near = audit443.near
N = 1396


def validate(out,src,ref,rule):
    score,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert score==load(out/'scores.json') and score['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert cfg['f443']==digest(src/'verified.json')==PIN and cfg['rule']==rule
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for k,h in score['raw'].items():
        assert digest(out/(k+'.npz'))==h
    old = load(src/'setup.json')
    for k in ('transfer','pilot','frozen','device'):
        assert cfg[k]==old[k]
    pilot = cfg['pilot']['96']
    assert pilot['count']==86 and min(pilot['wrong'],pilot['recent'])-pilot['true']>=.02
    assert score['cost']==ref['cost']
    total = 2*((N+511)//512)*512
    assert score['per_arm']==dict(total=total,real=2*N,copies=280,
                                  comparisons=total*(1022+192),positions=total*(920+255+127))
    return score,cfg


def compare(out,src,data,cfg,score,both):
    changed,affected = {},set()
    for b in (0,1):
        tag = f'g96-b{b}-'
        take = data['eligible'][data['query'][b]]
        ids = data['query'][b,take]
        eq(ids,both[b]['asked'])
        assert len(ids)==N and (both[b]['source']>=0).sum()==[700,696][b]
        for suffix in ('read','route'):
            old = arrays(src/(tag+suffix+'.npz'))
            new = arrays(out/(tag+suffix+'.npz'))
            assert sorted(old)==sorted(new)
            for k,value in new.items():
                if k.endswith('-path'):
                    continue
                if len(value)!=N:
                    eq(old[k],value,strict=True)
                    continue
                rows = np.unique(np.nonzero(value!=old[k])[0])
                assert (rows>=1024).all()
                total = changed.setdefault(k,np.zeros(2,dtype=int))
                total += [(rows<1376).sum(),(rows>=1376).sum()]
            if suffix=='route':
                eq(new['Wide-visited'],new['Fold-visited'])
                continue
            for gap in (0,32):
                with np.load(src/f'g{gap}-b{b}-read.npz') as z:
                    eq(z['recent'][take],new['recent'],strict=True)
            eq(np.flatnonzero((old['recent']!=new['recent']).any(1)),np.arange(1376,N))
            affected.update(ids[1376:].tolist())
            values = {k:new[k][np.argsort(ids)] for k in ('recent','located')}
            if b==0:
                ref = values
            else:
                for k in ref:
                    eq(values[k],ref[k],strict=True)
    assert len(affected)==39 and sorted(affected)==cfg['mismatch']
    assert {k:v.tolist() for k,v in changed.items()}==score['changes']


def verify_table(out,both,data):
    ids = np.r_[both[0]['asked'],both[1]['asked']]
    have = np.r_[both[0]['source'],both[1]['source']]>=0
    merged = arrays(out/'table96.npz')
    assert sorted(merged)==sorted(both[0])==sorted(both[1])
    for side,mask in enumerate((have,~have)):
        take = np.flatnonzero(mask)
        order = take[np.argsort(ids[take])]
        eq(ids[order],np.flatnonzero(data['eligible']))
        for k,value in merged.items():
            near(value[side],np.r_[both[0][k],both[1][k]][order])
    return merged


def vectors(table,summary):
    for side,name in enumerate(('present','missing')):
        row = summary[name]
        assert row['trials']==N
        for k,a in table.items():
            if k not in ('asked','source'):
                near(row[k],a[side].sum() if a.dtype==bool else a[side].mean())
    a,b = table['Regroup'],table['Wide']
    hit = table['Regroup-covered'][0].astype(float)-table['Wide-covered'][0]
    return np.column_stack((a[0]-b[0],a[1]-b[1],a[1],hit))


def bootstrap(ref,u,v,seed,count):
    # Index whole stories directly, independent of the runner's count matrix.
    rng = np.random.default_rng(seed)
    joined = np.column_stack((u,v,v-u))
    def sample():
        ix = rng.integers(N,size=(250,N))
        return np.column_stack([x[ix].mean(1) for x in joined.T])
    d = np.vstack([sample() for _ in range(count//250)])
    intervals = np.vstack((joined.mean(0),np.percentile(d,[2.5,97.5],axis=0))).T
    for key,part in zip(('before','after','change'),np.split(intervals,3),strict=True):
        report = ref[key]
        for j,k in enumerate(('present','missing','vsRecent')):
            near(part[j],report[k])
        near(part[3],report['coverage']['96'])
        if key!='change':
            audit443.check(report)
    return ref['after']['verdict']


def main(out,root):
    src = root/'exp_00443/001_repfold'
    ref,rule,data,model = audit443.validate(src,root)
    x,cfg = validate(out,src,ref,rule)
    both = [audit443.replay(out,96,b,data,rule,model) for b in range(2)]
    compare(out,src,data,cfg,x,both)
    first = vectors(arrays(src/'table96.npz'),x['before'])
    second = vectors(verify_table(out,both,data),x['after'])
    assert x['decision']==bootstrap(x['primary'],first,second,4432,5000)
    assert x['secondary']==bootstrap(x['sensitivity'],first,second,4471,100000)
    print('CPU confirmed paired controls, changes, costs and intervals',x['decision'],x['secondary'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
