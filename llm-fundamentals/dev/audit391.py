"""F391. Recompute the causal posterior directly from observed prefix likelihoods."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load

near=lambda x,y:np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)


def verify(q,r):
    rng=np.random.default_rng(3911)
    samples=np.concatenate([q[rng.integers(len(q),size=(100,len(q)))].mean(1) for _ in range(50)])
    near(q.mean(),r['mean'])
    near(np.percentile(samples,[2.5,97.5]),r['bounds'])


def main(out,root):
    cfg=load(out/'setup.json')
    data=load(out/'verified.json')
    assert data==load(out/'scores.json') and data['setup']==digest(out/'setup.json')
    for k,h in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    for n,s in [(376,'width'),(383,'finalists'),(386,'confirm')]:
        folder=root/f'exp_{n:05d}'/('001_'+s)
        assert digest(folder/'verified.json')==cfg['f'+str(n)]
        for name,h in load(folder/'verified.json')['raw'].items():
            assert digest(folder/(name+'.npz'))==h
    decisions=[]
    for n,src in [(383,'finalists'),(386,'confirm')]:
        current=root/f'exp_{n:05d}'/('001_'+src)
        earlier=root/'exp_00376/001_width' if n==383 else current
        source=np.load(earlier/'bank.npz')
        order=source['query']
        has=np.r_[np.isin(np.arange(3840),source['bank'][0])]
        aidx=order[0].argsort()
        bidx=3840+order[1].argsort()
        yes,no=np.where(has,aidx,bidx),np.where(has,bidx,aidx)
        a=np.load(earlier/'references.npz')['suffix'][order.ravel()]
        if n==383:
            b=np.load(current/'forced.npz')['Two']
            use=np.load(current/'choices.npz')['accept-Two'][0]
        else:
            b=np.load(current/'read-Two.npz')['forced']
            use=np.load(current/'choice-Two.npz')['accepted']
        path=out/(str(n)+'.npz')
        assert digest(path)==data['raw'][str(n)]
        bits=np.load(path)
        r=data['panels'][str(n)]
        results={}
        for k,p0,p1 in [('Hard',0,1),('Half',0,.5),('Quarter',0,.25),('ThreeQuarters',0,.75),
                        ('Soft',.0625,.75),('Always',.5,.5),('Update',0,.5)]:
            p=np.where(use,p1,p0)
            weights=np.broadcast_to(p[:,None],a.shape)
            if k in ('Soft','Always','Update'):
                # Odds of the observed prefix under winner vs suffix, excluding this ID.
                ratio=2.**np.c_[np.zeros(len(a)),np.cumsum(a-b,axis=1)[:,:-1]]
                weights=weights*ratio/(1-weights+weights*ratio)
            prediction=-np.log2(weights*np.exp2(-b)+(1-weights)*np.exp2(-a))
            near(weights,bits['w'+k])
            near(prediction,bits[k])
            excess=(prediction-a).sum(1)
            results[k]=x=-excess/32
            t=r['rows'][k]
            near(t['saved'],x[yes].mean())
            near(t['harm'],-x[no].mean())
            near([t['worst'],t['worst_open'],t['worst_shut']],
                 [excess.max(),excess[use].max(),excess[~use].max()])
            for label,idx in [('present',yes),('missing',no)]:
                ix=idx[use[idx]]
                v=t[label]
                assert v['opened']==len(ix)
                near([v['first'],v['last']],weights[ix][:,[0,-1]].mean(0))
            expected=(2*(95+127+159)+63+95)*len(a)+127*(p!=1).sum()+191*(p!=0).sum()
            assert expected==t['positions']
        c=r['intervals']
        h,t=results['Hard'],results['Half']
        verify(t[yes]-.9*h[yes],c['savings'])
        verify(t[no]-.5*h[no],c['harm'])
        for k in ['Half','Update']:
            verify((results[k]-h)[yes],c[k+'present'])
            verify((results[k]-h)[no],c[k+'missing'])
        ok=(t[yes].mean()>=.9*h[yes].mean() and t[no].mean()>=.5*h[no].mean() and
            r['rows']['Half']['positions']<=1.05*r['rows']['Hard']['positions'])
        bounds=min(c[j]['bounds'][0] for j in ('savings','harm'))>0
        result='negative' if not ok else 'success' if bounds else 'inconclusive'
        assert r['status']==result
        decisions.append(result)
        print(n,'verified',result,flush=True)
    assert data['decision']==min(decisions,key=['negative','inconclusive','success'].index)


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
