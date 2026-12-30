"""F388. Recompute ordering, placement inference and writer effects from saved logits."""
from pathlib import Path
from itertools import permutations
import sys
import numpy as np
from audit257 import digest,load
from audit359 import verify_interval


def audit(out,root):
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    cfg=load(out/'setup.json')
    for d in cfg['checks'].values():
        for v in d.values():assert v['exact']>=.99
    for k,h in r['raw'].items():assert digest(out/(k+'.npz'))==h
    schedules=set()
    for k,y in r['training'].items():
        schedules.add(y['initial'])
        path=out/(k+'.npy')
        assert digest(path)==y['log'] and digest(out/(k+'.pt'))==y['weights']
        x=np.load(path)
        assert np.isfinite(x).all() and x.shape==(4096,3)
    assert len(schedules)==2 and len(r['training'])==7
    old=root/'exp_00379/001_arrange'
    new=root/'exp_00384/001_switchboard'
    with np.load(out/'inputs.npz') as z,np.load(old/'inputs.npz') as ref:
        for k,t in [('starts','starts'),('wrong','bad'),('steps','steps')]:
            np.testing.assert_array_equal(z[k],ref[t])
        flags=z['gap'].reshape(-1,256)
        assert (flags.sum(1)==128).all()
        test=np.random.default_rng(3881).permuted(np.tile(np.arange(256)<128,(1024,1)),axis=1)
        np.testing.assert_array_equal(test,flags)
    paths=np.array(list(permutations(range(4))))
    scored={}
    for name,methods in r['views'].items():
        anchor=old if name.startswith('Old') else new
        with np.load(anchor/(name.removeprefix('Old')+'.npz')) as z:perm=z['perm']
        with np.load(out/(name+'.npz')) as z:votes=dict(z)
        np.testing.assert_array_equal(votes.pop('perm'),perm)
        h=scored[name]={}
        for key,x in votes.items():
            assert np.isfinite(x).all()
            mass=np.exp(x-x.max((1,2),keepdims=True))
            if mass.shape[1]==2:
                estimate=mass.sum(2).argmax(1).mean()
                assert estimate==r['usage'][name][key]
            ix=mass.sum(1).argmax(1)
            pos=np.take_along_axis(perm.astype('i8'),paths[ix],axis=1)
            h[key]=(pos==np.arange(4)).all(1).astype(float)
            rates=methods[key]
            assert abs(h[key].mean()-rates['exact'])<1.e-12
            assert abs((np.diff(pos,axis=1)==1).mean()-rates['edges'])<1.e-12
            prec=np.array([pos[:,i]<pos[:,j] for i in range(4) for j in range(i+1,4)]).mean()
            assert abs(prec-rates['precedence'])<1.e-12
    for k,prefix in [('Main',''),('Old','Old')]:
        a,b=prefix+'Contiguous',prefix+'Gap'
        far=scored[b]
        avg={t:(x+scored[a][t])/2 for t,x in far.items()}
        rec=r['summary'][k]
        for t in avg:assert avg[t].mean()==rec['means'][t]
        for contrast,e in rec['effects'].items():
            left,right=contrast.split('-')
            for label,ar in [('mean',avg),('gap',far)]:verify_interval(ar[left]-ar[right],e[label])
        for arm,l in [('SplitJoint','decision'),('SiblingJoint','sibling')]:
            v=rec['effects'][arm+'-CopyJoint']
            diff=v['mean']['mean']>=.05 and v['gap']['mean']>=-.02
            clear=v['mean']['ci95'][0]>0 and v['gap']['ci95'][0]>-.02
            if arm=='SplitJoint':
                u=rec['effects'][arm+'-SplitRandom']['mean']
                diff=diff and u['mean']>=.1
                clear=clear and u['ci95'][0]>0
            assert rec[l]==('negative' if not diff else 'success' if clear else 'inconclusive')
        t='SplitJoint'
        acc=.5*(1-r['usage'][a][t]+r['usage'][b][t])
        assert rec['distance']==acc
        assert rec['deployed']==(acc>=.8 and far[t].mean()>=.15 and scored[a][t].mean()>=.5)
    assert r['decision']==r['summary']['Main']['decision']
    print('F388 reproduced schedules, probabilities, orders, intervals and both decisions',r['decision'])


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
