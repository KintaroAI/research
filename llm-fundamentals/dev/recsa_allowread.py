"""F517. Use F452's local and distant cosines on F516's archived vocabulary scores."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest,write,observations

SPEC=HERE.parent/'tasks/00505-recsa-permission.json'
CODE=['recsa_allowread','test_recsa_allowread','audit517','subword_common']
ARMS=('Local','Group','Choose','Rotate','Blend','Displaced','Equal')
CASES=('Gap','Lead')
eq=np.testing.assert_array_equal


def permissions(local,ends,remote,indices):
    best=np.array([max(local[a:b],default=-2.) for a,b in zip(ends[:-1],ends[1:],strict=True)])
    delta=remote[indices].astype('f8')-best.astype('f8')
    bits=np.where(np.diff(ends)==0,200.,delta/.07/np.log(2))
    return np.exp2(-np.logaddexp2(0.,-bits)),bits>0


def mix(a,b,p):
    w=p[:,None,None]
    with np.errstate(divide='ignore'):
        return np.logaddexp2(a+np.log2(1-w),b+np.log2(w))


def wins(z):
    return ((z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])).astype(int)


def decision(ci,threshold,ok=True):
    if not ok or ci[0]<threshold:
        return 'negative'
    return 'success' if ci[1]>0 else 'inconclusive'


def keep(lead,gap,near=295,far=88):
    return lead*20>=near*19 and gap*10>=far*9


def setup(f452,f516):
    cfg=dict(spec_sha256=digest(SPEC),code={k:digest(HERE/(k+'.py')) for k in CODE},numpy=np.__version__)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for n,folder in [(452,f452),(516,f516)]:
        r=load(folder/'verified.json')
        assert r==load(folder/'scores.json')
        assert digest(folder/'outputs.npz')==r['raw'] and digest(folder/'setup.json')==r['setup']
        cfg['f'+str(n)]=digest(folder/'verified.json')
    assert load(f516/'setup.json')['f452']==cfg['f452']
    a={}
    with np.load(f452/'outputs.npz') as d,np.load(f516/'outputs.npz') as v:
        for k in ['chosen','tgt']:
            eq(v[k],d[k])
            a[k]=v[k]
        for c in CASES:
            p=c+'16384_'
            prob,hard=permissions(*(d[p+k] for k in ('local','ends','remote','tree')))
            eq(prob,d[p+'Bounded_weight'])
            eq(d[p+'positions'][d[p+'tree']]//8*8,v[c+'Group_address'][:,0])
            a[c+'prob']=prob
            a[c+'hard']=hard
            for name,arm in [('Local','Age4'),('Group','Group')]:
                for k in ['_scores','_first']:
                    a[c+name+k]=v[c+arm+k]
                assert wins(a[c+name+'_scores']).sum()==r[c][arm]['pairs']
    assert wins(a['LeadLocal_scores']).sum()==295 and wins(a['GapGroup_scores']).sum()==88
    return cfg,a


def interval(delta):
    x=delta[:192]+delta[192:]
    ix=np.random.default_rng(5171).integers(192,size=(5000,192))
    return [int(x.sum()),*np.percentile(x[ix].sum(1),[2.5,97.5]).tolist()]


def run(a):
    result={}
    totals={k:np.zeros(384,dtype=int) for k in ARMS}
    for c in CASES:
        p=a[c+'prob']
        h=a[c+'hard']
        left,right=a[c+'Local_scores'],a[c+'Group_scores']
        for k,u in [('Choose',h),('Rotate',np.roll(h,192))]:
            for what in ['_scores','_first']:
                selector=u[:,None,None] if what=='_scores' else u[:,None]
                a[c+k+what]=np.where(selector,a[c+'Group'+what],a[c+'Local'+what])
        for k,v in [('Blend',p),('Displaced',np.roll(p,192)),('Equal',np.full_like(p,.5))]:
            a[c+k+'_scores']=mix(left,right,v)
        table=result[c]=dict(accept=int(h.sum()),weight=float(p.mean()))
        ok={k:wins(a[c+k+'_scores']) for k in ARMS}
        anchor=ok['Group' if c=='Gap' else 'Local']
        for k,w in ok.items():
            totals[k]+=w
            row=table[k]=dict(pairs=int(w.sum()),same=int((w*anchor).sum()),
                              gain=interval(w-ok['Group']))
            if c+k+'_first' in a:
                first=a[c+k+'_first']==a['tgt']
                row.update(first=int(first.sum()),both=int(first.all(1).sum()))
    for k,control in [('Choose','Rotate'),('Blend','Displaced')]:
        held=keep(result['Lead'][k]['same'],result['Gap'][k]['same'])
        gain=interval(totals[k]-totals['Group'])
        assigned=interval(totals[k]-totals[control])
        result[k]=dict(retained=held,gain=gain,assigned=assigned,
                       decision=decision(gain,10,held),attribution=decision(assigned,5))
    return result


def main(mode,out,*args):
    cfg,a=setup(*args)
    path=out/'setup.json'
    if mode=='preflight':
        from test_recsa_allowread import checks
        checks()
        cfg['observations']=observations(SPEC,dict(archives=(0,2),routes=(0,768),outcomes=(0,2),
                                               rule=(0,4),gates=(0,4)))
        out.mkdir(exist_ok=True,parents=True)
        write(path,cfg)
        print('References, permissions, mixing and identity arithmetic passed')
        return
    saved=load(path)
    assert all(saved[k]==v for k,v in cfg.items()) and not any(o['value'] for o in saved['observations'])
    r=run(a)
    raw=out/'outputs.npz'
    if mode=='verify':
        with np.load(raw) as ref:
            assert set(ref.files)==set(a)
            for k,v in a.items():
                eq(v,ref[k],strict=True)
    else:
        with raw.open('xb') as f:
            np.savez(f,**a)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),dict(**r,setup=digest(path),raw=digest(raw)))
    print(r['Choose'],r['Blend'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ['preflight','run','verify']
    main(sys.argv[1],*map(Path,sys.argv[2:]))
