"""F424 CPU recount of new constraints, donor masks and paired intervals."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest, load
from audit418 import arrays, same, costs, check_intervals, controls


def audit(out, root):
    old=root/'exp_00418/001_bridge'
    cfg=load(out/'setup.json')
    s=load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert cfg['f418']==digest(old/'verified.json')
    initial=load(old/'verified.json')
    d=arrays(old/'inputs.npz')
    assert initial['raw']['inputs']==digest(old/'inputs.npz')
    rng=np.random.default_rng(3793)
    for z in d['steps'].reshape(4,-1):
        np.testing.assert_array_equal(z,rng.permutation(262144))
    t=np.arange(1.,4097.)
    rate=np.where(t<=128,t/128.,.55+.45*np.cos(np.pi*(t-128.)/3968.))*.001
    np.testing.assert_array_equal(d['rates'],rate.astype('f4'))
    x=d['report']
    y=np.column_stack([x[:,16:24],x[:,32:]])
    groups,active,mask,absent=controls(x[:,:16],y[:,:8],d)
    strict=mask.all(1)
    assert min(z['exact'] for z in cfg['report'].values())>=8111
    fits={'WR','RW','WW','Permute','First','Overlap','Tree','CopyTree','PoolDirect','TreeDirect'}
    assert set(s['training'])==fits
    assert s['wires']['Tree']==s['wires']['TreeDirect']
    assert s['training']['Tree']['messages']==s['training']['TreeDirect']['messages']
    assert s['training']['PoolDirect']['messages']==initial['training']['Pool']['messages']
    for k,v in s['training'].items():
        assert v['weights']==digest(out/(k+'.pt')) and v['log']==digest(out/(k+'.npy'))
        assert v['steps']==4096 and v['final']!=cfg['initial']
        a=np.load(out/(k+'.npy'))
        assert a.shape==(4096,2) and np.isfinite(a).all()
        same(a.astype('f8').reshape(4,-1,2).mean(1),v['epochs'])
        np.testing.assert_allclose(np.array(cfg['calibration'][k])*np.array(cfg['scale'][k]),
                                   cfg['calibration']['PoolDirect'],rtol=1e-6)
    direct,matched={},{}
    for k in s['summary']:
        q=out if k in fits else old
        path=q/(k+'.npz')
        assert digest(path)==(s if k in fits else initial)['raw'][k]
        v=arrays(path)
        a,b,_=[costs(v,n,y) for n in ('direct','ending','exchange')]
        result=s['summary'][k]
        same(result['first'],a[:,0].mean())
        same(result['immediate'],a[:,:8].mean())
        same(result['delayed'],a[:,8:].mean())
        same(result['strict'],a[strict,:8].mean())
        same(result['same_end'],b[active,:8].mean()-a[active,:8].mean())
        same(result['neither'],b[:,:8][absent].mean()-a[:,:8][absent].mean())
        direct[k]=a[:,:8]
        matched[k]=b[:,:8]
    contrasts, clusters={},{}
    for k,details in s['effects'].items():
        for field in details:
            if field in direct:
                contrasts[k,field]=(direct[field].mean(1)-direct[k].mean(1),np.ones(len(x)))
            elif field=='strict':
                contrasts[k,field]=((direct['Last']-direct[k]).mean(1)*strict,strict.astype(float))
            else:
                assert field in ('neither','ending')
                subset=absent if field=='neither' else np.ones_like(absent)
                delta=matched[k]-direct[k]
                clusters[k,field]=([delta[g][subset[g]].sum() for g in groups],
                                   [subset[g].sum() for g in groups])
    check_intervals(s['effects'],contrasts,len(x),4182)
    check_intervals(s['effects'],clusters,len(groups),4183)
    for k,key in [('Tree','decision'),('TreeDirect','direct')]:
        e=s['effects'][k]
        eligible=['Last','Split','ending']
        yes=min(e[i]['mean'] for i in eligible)>=.02 and e['Pool']['mean']>=-.02
        eligible+=['strict','neither']
        yes &= min(e[i]['mean'] for i in eligible)>0
        clear=min(e[i]['ci95'][0] for i in eligible)>0 and e['Pool']['ci95'][0]>-.02
        assert s[key]==('negative' if not yes else 'success' if clear else 'inconclusive')
    lo,hi=s['effects']['Permute']['Pool']['ci95']
    assert s['permutation']==(lo>-.02 and hi<.02)
    print('F424 scales, training, logits sample, losses, intervals and decisions verified',s['decision'])


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
