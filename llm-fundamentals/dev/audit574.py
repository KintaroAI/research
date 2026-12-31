"""F574. Rebuild joint probabilities on CPU without the original posterior routine."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit569 import near

TRIPLE=('Interrupted','Removed','Intact')
TAPES=('Stories','Plays')
POLICIES=[('Guard',.05,512),('Half',.5,512),('One',.01,512),('Short',.05,128)]


def posterior(base,e):
    y=base.copy()
    for start in range(0,len(base),128):
        chunk=slice(start,start+128)
        p=base[chunk]
        votes=e[chunk]
        w=np.array([0.,1/1024,1/128,1/16,1/4,1/2])
        ratio=votes[:,:,2]/np.maximum(votes[:,:,1],1)*np.exp2(p)
        prices=np.log2(1-w+ratio[:,:,None]*w)
        for low,high in [(2,2),(3,3),(4,7),(8,16)]:
            m=(votes[:,:,0]>=low)&(votes[:,:,0]<=high)
            evidence=(prices*m[:,:,None]).cumsum(1)+np.log2([.95]+[.01]*5)
            y[chunk]-=np.diff(np.logaddexp2.reduce(evidence,2),axis=1,prepend=0.)
    return y


def joint(a,b,p,clock):
    x,y=[v.reshape(-1,clock).cumsum(1) for v in (a,b)]
    z=-np.logaddexp2(np.log2(1-p)-x,np.log2(p)-y)
    w=np.exp2(np.log2(p)+np.c_[np.zeros(len(y)),(z-y)[:,:-1]])
    assert (z-x).max()<=-np.log2(1-p)+1.e-7
    return np.diff(z,axis=1,prepend=0).reshape(a.shape),w.reshape(a.shape)


def verify(out,root,tag,info):
    path=out/(tag+'.npz')
    assert digest(path)==info['files'][tag]
    raw=dict(np.load(path))
    triplet=tag in TRIPLE
    f=np.load(root/('exp_00564/001_phase' if triplet else 'exp_00567/001_tape')/(tag+'.npz'))
    g=np.load(root/('exp_00572/001_vspans' if triplet else 'exp_00569/001_echo')/(tag+'.npz'))
    y=f['Local512'].reshape(-1,512)
    small=g['Small' if triplet else 'NearEvents'].reshape(-1,512,8)
    full=g['Full' if triplet else 'LongEvents'].reshape(-1,512,8)
    a=posterior(y,small)
    copy=posterior(f['Local'].reshape(y.shape),full)
    b=posterior(f['History'].reshape(y.shape),full)
    r=dict(Base=y,Anchor=a,Copy=copy,Both=b)
    for k,p,h in POLICIES:
        r[k],w=joint(a,b,p,h)
        r[k+'Copy']=joint(a,copy,p,h)[0]
        if k=='Guard':
            r['Weight']=w
    if not triplet:
        for k in ('Displaced','Adjacent'):
            r[k]=joint(a,posterior(f[k].reshape(y.shape),full),.05,512)[0]
        r['Carry']=g['Near'].reshape(y.shape)
    for k in ('Guard','Anchor','GuardCopy','Weight'):
        near(r[k],raw[k])
    end=f['end']
    def cut(x):
        return np.stack([v[j-128:j] for v,j in zip(x,end)]) if triplet else x
    d={k:cut(x).mean(1) for k,x in r.items()}
    t=info['table'][tag]
    for k,x in d.items():
        near(raw['mean'+k],x)
        near(x.mean(),t['cost'][k],1.e-10)
    extra=cut(raw['Guard']-raw['Anchor'])
    near([extra.sum(1).max(),extra.max(),(a-r['Guard']).mean()],[t['worst'],t['peak'],t['whole']])
    assert int((extra.sum(1)>1.e-10).sum())==t['harm']
    assert (cut(raw['Guard']-raw['GuardCopy']).sum(1)>1.e-10).sum()==t['lossVsCopy']
    print('Verified forecasts and exposure',tag,flush=True)
    return d


def audit(out,root):
    info=load(out/'verified.json')
    assert info==load(out/'scores.json') and digest(out/'setup.json')==info['setup']
    rows={t:verify(out,root,t,info) for t in TRIPLE+TAPES}
    a,b,c=[rows[t] for t in TRIPLE]
    idx=np.random.default_rng(5741).integers(2048,size=(5000,2048),dtype='i4')
    for rule,_,_ in POLICIES:
        case=info['cases'][rule]
        ci=case['ci']
        ix=a[rule+'Copy']-a[rule]
        iy=b[rule+'Copy']-b[rule]
        mx=ix-.8*(a['Copy']-a['Both'])
        my=iy-.8*(b['Copy']-b['Both'])
        diff=dict(gain=ix,specific=ix-iy,margin=mx,net=mx-my,overAnchor=a['Anchor']-a[rule],
                  removed=b['Anchor']-b[rule],intact=c['Anchor']-c[rule])
        for k,v in diff.items():
            near(ci[k],[v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])],1.e-10)
        margins=[np.array(ci[k]) for k in ('margin','net')]
        margins+=[np.array(ci[k])+.002 for k in ('removed','intact')]
        for i,t in enumerate(TAPES):
            r=rows[t]
            n=len(r['Guard'])
            sample=np.random.default_rng(5671+i).integers(n,size=(5000,n//64),dtype='i4')
            tests={'gain':'Anchor','base':'Base','carry':'Carry'}
            if rule=='Guard':
                names=['GuardCopy','Displaced','Adjacent']
                tests.update({k:k for k in names})
                low=min(ci[t][k][1] for k in names)
                avg=min(ci[t][k][0] for k in names)
                expected='negative' if avg<.0005 else 'success' if low>0 else 'inconclusive'
                assert info['controls'][t]==expected
            for k,name in tests.items():
                v=r[name]-r[rule]
                run=np.stack([np.roll(v,-j) for j in range(64)]).mean(0)
                q=np.quantile(run[sample].mean(1),[.025,.975])
                near(ci[t][k],[v.mean(),*q],1.e-10)
            margins.append(np.array(ci[t]['gain'])+.00015)
        point,lower,_=np.min(margins,axis=0)
        assert case['decision']==('negative' if point<0 else 'success' if lower>=0 else 'inconclusive')
    print('F574 verified all advantages, uncertainty and eligibility criteria')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
