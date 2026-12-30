"""F394. Marginalize, arrange and resample independently on CPU."""
from pathlib import Path
from itertools import permutations
import sys
import numpy as np
from audit257 import digest,load
from audit359 import verify_interval

eq=np.testing.assert_array_equal


def near(x,y):np.testing.assert_allclose(x,y,atol=1.e-12,rtol=0)


def audit(out,root):
    r,c=load(out/'scores.json'),load(out/'setup.json')
    assert r==load(out/'verified.json') and r['setup']==digest(out/'setup.json')
    for k,h in c['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    for k,h in r['raw'].items():assert digest(out/(k+'.npz'))==h
    for k,x in r['training'].items():
        assert x['initial']==c['initial']
        assert x['weights']==digest(out/(k+'.pt')) and x['log']==digest(out/(k+'.npy'))
        a=np.load(out/(k+'.npy'))
        assert a.shape==(4096,3) and np.isfinite(a).all()
    for row in c['checks'].values():
        assert all(v['count']==15360 and v['exact']>=.99 for v in row.values())
    paths=np.array(list(permutations(range(4))))
    prior=root/'exp_00388/001_transferread'
    assert digest(prior/'verified.json')==c['f388']
    for key,t in r['results'].items():
        hits,dist=[],[]
        rng=np.random.default_rng(3591)
        for gap,label in enumerate(('Contiguous','Gap')):
            name=('' if key=='Main' else key)+label
            z=dict(np.load(out/(name+'.npz')))
            ranks=z.pop('perm')
            if key=='New':eq(ranks,rng.permuted(np.tile(np.arange(4,dtype='u1'),(3840,1)),axis=1))
            else:
                with np.load(prior/(name+'.npz')) as ref:
                    eq(ranks,ref['perm'])
                    eq(z['Split'],ref['SplitJoint'])
            p={}
            for k,x in z.items():
                assert np.isfinite(x).all()
                p[k]=np.exp(x-np.logaddexp.reduce(x.reshape(len(x),-1),1)[:,None,None])
            p['Mix']=np.mean([p['Near'],p['Far']],axis=0)
            hit,ds={},{}
            for k,a in p.items():
                ix=(a[:,0]+a[:,1]).argmax(1)
                positions=ranks[np.arange(len(ranks))[:,None],paths[ix]].astype(int)
                hit[k]=(positions==np.arange(4)).all(1).astype(float)
                ds[k]=(a.sum(2).argmax(1)==gap).mean()
                result=t['views'][label][k]
                near(result['distance'],ds[k])
                near(result['exact'],hit[k].mean())
                near(result['edges'],(np.diff(positions,axis=1)==1).mean())
                near(result['precedence'],np.mean([positions[:,i]<positions[:,j]
                                                   for i in range(3) for j in range(i+1,4)]))
            hits.append(hit)
            dist.append(ds)
        first,second=hits
        for k,row in t['combined'].items():
            confidence=(dist[0][k]+dist[1][k])/2
            near(row['average'],np.mean([first[k],second[k]]))
            near(row['distance'],confidence)
            assert row['deployed']==(first[k].mean()>=.5 and second[k].mean()>=.15 and confidence>=.8)
        near(t['known'],np.mean([first['Near'],second['Far']]))
        near(t['either'],np.mean([np.logical_or(d['Near'],d['Far']) for d in hits]))
        for k,ref in [('Blend','Near'),('Far','Near'),('Mix','Blend')]:
            h=t['changes'][k]
            verify_interval(first[k]-first[ref],h['near'])
            verify_interval(second[k]-second[ref],h['gap'])
            ok=h['near']['mean']>=-.05-1.e-12 and h['gap']['mean']>=.03-1.e-12
            good=h['near']['ci95'][0]>-.05 and h['gap']['ci95'][0]>0
            assert h['decision']==('negative' if not ok else 'success' if good else 'inconclusive')
        print('Verified',key,flush=True)
    assert r['decision']==r['results']['New']['changes']['Blend']['decision']


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
