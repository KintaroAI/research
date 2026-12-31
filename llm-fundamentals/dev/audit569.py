"""F569. Sort every prefix pair and derive Bayesian costs from joint path evidence."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load

eq=np.testing.assert_array_equal


def near(a,b,tol=2.e-7):
    np.testing.assert_allclose(a,b,rtol=1.e-9,atol=tol)


def independent(x,start,n,h):
    pairs=x[:-2].astype('i8')+65536*x[1:-1].astype('i8')
    order=np.argsort(pairs,kind='stable')
    rank=np.empty_like(order)
    rank[order]=np.arange(len(order))
    stats=np.zeros((n,8),dtype='<u2')
    for lo in range(0,n,8192):
        t=np.arange(start+lo,start+min(lo+8192,n))
        out=stats[lo:lo+len(t)]
        before=rank[t-2,None]-np.arange(1,17)
        index=order[before]+2
        valid=(before>=0)&(pairs[index-2]==pairs[t-2,None])&(index>=t[:,None]-h)&(index<t[:,None])
        length=valid.astype('i4')*2
        for k in range(3,17):
            length+=((length==k-1)&(x[index-k]==x[t-k,None]))
        best=length.max(1)
        keep=(length==best[:,None])&valid
        out[:,0]=best
        out[:,1]=keep.sum(1)
        out[:,2]=(keep&(x[index]==x[t,None])).sum(1)
        out[:,3]=(keep&(x[index-17]==x[t,None])).sum(1)
        out[:,4]=valid.sum(1)
        out[:,5]=(keep&(t[:,None]-index>512)).sum(1)
        out[:,6]=(np.minimum(14,length-1)*valid).sum(1)
        out[:,7]=np.where(keep,t[:,None]-index,h+1).min(1)%(h+1)
    return stats


def check(events,cost,base,w,posterior,damage):
    lengths=events[:,0]
    a=np.array([0.,1./1024,1./128,1./16,.25,.5])
    prior=np.log2([.95]+[.01]*5)
    eq(cost[lengths==0],base[lengths==0])
    eq(w[lengths==0],0.)
    for j,(low,high) in enumerate(((2,2),(3,3),(4,7),(8,16))):
        ind=(lengths>=low)&(lengths<=high)
        if not ind.any():
            near(posterior[j],np.exp2(prior))
            continue
        p=base[ind]
        prob=events[ind,3 if damage else 2].astype(float)/events[ind,1]
        logs=np.log2(1-a+np.exp2(p[:,None])*prob[:,None]*a)
        weights=logs.cumsum(0)+prior
        scale=np.logaddexp2.reduce(weights,1)
        after=np.exp2(weights-scale[:,None])
        before=np.vstack([np.exp2(prior),after[:-1]])
        near(w[ind],before@a)
        near(cost[ind],p-np.diff(scale,prepend=0))
        near(after[-1],posterior[j])
    assert (cost-base).max()<=1+1.e-9
    assert (cost-base).cumsum().max()<=-4*np.log2(.95)+1.e-7


def audit(out,root):
    from recsa_tape_data import streams
    data,_=streams(root,False)
    prev=root/'exp_00567/001_tape'
    info=load(out/'verified.json')
    assert info==load(out/'scores.json') and info['setup']==digest(out/'setup.json')
    for i,tag in enumerate(('Stories','Plays')):
        assert digest(out/(tag+'.npz'))==info['files'][tag]
        r=dict(np.load(out/(tag+'.npz')))
        row=info['results'][tag]
        with np.load(prev/(tag+'.npz')) as f:
            p={k:f[k].ravel() for k in ('Local512','Local','History')}
        base=p['Local512']
        for name,h in [('Near',512),('Long',16384)]:
            event=independent(data[tag],32768,len(base),h)
            eq(r[name+'Events'],event)
            total=row['stats'][name]
            assert total['visits']==event[:,4].sum() and total['tests']==event[:,6].sum()
            assert total['longest']==event[:,0].max() and total['active']==(event[:,0]>0).sum()
            near([total['peak'],total['worst']],[(r[name]-base).max(),(r[name]-base).cumsum().max()])
            for m,(l,u) in zip(total['bands'],[(2,2),(3,3),(4,7),(8,16)]):
                use=(event[:,0]>=l)&(event[:,0]<=u)
                eq([m['n'],m['correct'],m['older'],m['votes']],
                   [use.sum(),(event[use,2]>0).sum(),(event[use,5]>0).sum(),event[use,1].sum()])
                near(m['saved'],(base[use]-r[name][use]).sum())
            print('Checked all',tag,name,'wins and addresses',flush=True)
        for name in ('Near','Long','Broken','PlusLocal','PlusHistory'):
            events=r['NearEvents' if name=='Near' else 'LongEvents']
            b=p[name[4:]] if name.startswith('Plus') else base
            check(events,r[name],b,r[name+'Weight'],r[name+'Final'],name=='Broken')
            near(r[name+'Weight'].mean(),row['table'][name]['weight'])
            near(r[name+'Final'],row['table'][name]['last'])
            p[name]=r[name]
        use=events[:,1]>0
        fixed=base.copy()
        fixed[use]=-np.log2(.99*np.exp2(-base[use])+.01*events[use,2]/events[use,1])
        near(fixed,r['OnePercent'])
        p['OnePercent']=fixed
        for name,v in p.items():
            near([v.mean(),(base-v).mean()],[row['table'][name]['mean'],row['table'][name]['gain']])
        mean={k:v.reshape(-1,512).mean(1) for k,v in p.items()}
        long=mean['Long']
        d=dict(gain=mean['Local512']-long,damage=mean['Broken']-long,near=mean['Near']-long,
               history=mean['History']-mean['PlusHistory'],combo=long-mean['PlusHistory'],
               local=mean['Local']-mean['PlusLocal'],fixed=mean['Local512']-mean['OnePercent'])
        n=len(long)
        idx=np.random.default_rng(5671+i).integers(n,size=(5000,n//64),dtype='i4')
        for k,x in d.items():
            win=np.stack([np.roll(x,-j) for j in range(64)]).mean(0)
            near(row['ci'][k],[x.mean(),*np.percentile(win[idx].mean(1),[2.5,97.5])],1.e-10)
        m=.010 if i else .001
        for key,limits in [('value',dict(gain=m,damage=m/2)),('longer',dict(near=m/2))]:
            ok=all(d[k].mean()>=v for k,v in limits.items())
            sure=all(row['ci'][k][1]>0 for k in limits)
            assert row['decision'][key]==('negative' if not ok else 'success' if sure else 'inconclusive')
        print('Reconstructed posteriors, intervals and decisions',tag,flush=True)


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
