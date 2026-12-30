"""F391. Predict before incorporating the next observation into the view weights."""
import numpy as np

# Prior on retrieved view if accepted, if declined, and whether to update.
POLICIES=dict(Hard=(1.,0.,False),Half=(.5,0.,False),Update=(.5,0.,True),
              Soft=(.75,.0625,True),Always=(.5,.5,True),
              Quarter=(.25,0.,False),ThreeQuarters=(.75,0.,False))


def mix(a,b,accept,policy):
    assert a.shape==b.shape and len(a)==len(accept)
    pos,neg,live=POLICIES[policy]
    prior=np.where(accept,pos,neg)
    weights=np.empty_like(a,dtype='f8')
    costs=np.empty_like(weights)
    with np.errstate(divide='ignore'):
        w=np.log2(prior)
        u=np.log2(1-prior)
    for j in range(a.shape[1]):
        weights[:,j]=np.exp2(w)
        f=u-a[:,j]
        g=w-b[:,j]
        z=np.logaddexp2(f,g)
        costs[:,j]=-z
        if live:u,w=f-z,g-z
    assert np.isfinite(costs).all() and np.isfinite(weights).all()
    if live:
        with np.errstate(divide='ignore'):
            expected=-np.logaddexp2(np.log2(1-prior)-a.sum(1),np.log2(prior)-b.sum(1))
        np.testing.assert_allclose(costs.sum(1),expected,atol=1e-10,rtol=0)
        assert np.all((costs-a).sum(1)<=-np.log2(1-prior)+1e-10)
    return costs,weights


def positions(keep,policy):
    yes,no,_=POLICIES[policy]
    p=np.where(keep,yes,no)
    return int(920*len(keep)+191*(p>0).sum()+127*(p<1).sum())


def decision(saved,harm,ratio,lo_saved,lo_harm):
    if saved<0 or harm<0 or ratio>1.05:return 'negative'
    if lo_saved<=0 or lo_harm<=0:return 'inconclusive'
    return 'success'


def intervals(d):
    rng=np.random.default_rng(3911)
    x=np.column_stack(list(d.values()))
    assert x.shape[0]==3840
    y=np.concatenate([x[rng.integers(3840,size=(50,3840))].mean(1) for _ in range(100)])
    return {k:dict(mean=float(d[k].mean()),bounds=np.quantile(y[:,i],[.025,.975]).tolist())
            for i,k in enumerate(d)}


def measure(x):
    rows,hist,gains={},{},{}
    a,b,accepted=x['suffix'],x['past'],x['accepted']
    yes,no=x['present'],x['missing']
    for k in POLICIES:
        c,w=mix(a,b,accepted,k)
        hist[k],hist['w'+k]=c,w
        total=(c-a).sum(1)
        gains[k]=g=-total/32
        rows[k]=dict(saved=float(g[yes].mean()),harm=float(-g[no].mean()),
                     positions=positions(accepted,k),worst=float(total.max()),
                     worst_open=float(total[accepted].max()),worst_shut=float(total[~accepted].max()))
        for label,ix in [('present',yes),('missing',no)]:
            eligible=ix[accepted[ix]]
            rows[k][label]=dict(opened=int(len(eligible)),last=float(w[eligible,-1].mean()),
                                first=float(w[eligible,0].mean()))
    t=gains['Hard']
    d=dict(savings=gains['Half'][yes]-.90*t[yes],harm=gains['Half'][no]-.5*t[no])
    for k in ('Half','Update'):
        for label,idx in [('present',yes),('missing',no)]:
            d[k+label]=gains[k][idx]-t[idx]
    ci=intervals(d)
    ratio=rows['Half']['positions']/rows['Hard']['positions']
    status=decision(ci['savings']['mean'],ci['harm']['mean'],ratio,ci['savings']['bounds'][0],ci['harm']['bounds'][0])
    return dict(rows=rows,intervals=ci,status=status),hist


def controls():
    near=np.testing.assert_allclose
    a=-np.log2(np.tile([.2,.1,.3,.15,.25],(4,1)))
    b=-np.log2(np.tile([.6,.1,.025,.025,.25],(4,1)))
    use=np.array([True,False,True,False])
    for name,(yes,no,live) in POLICIES.items():
        z,w=mix(a,b,use,name)
        near(w[:,0],np.where(use,yes,no))
        for j in range(5):
            p=w[:,j,None]*np.exp2(-b)+(1-w[:,j,None])*np.exp2(-a)
            near(p.sum(1),1)
            near(np.exp2(-z[:,j]),p[:,j])
            changed=b.copy()
            changed[:,j:]+=15
            z2,w2=mix(a,changed,use,name)
            near(w2[:,:j+1],w[:,:j+1])
            near(z2[:,:j],z[:,:j])
        near(mix(a,a,use,name)[0],a)
        q=mix(a[::-1],b[::-1],use[::-1],name)
        near(q[0][::-1],z)
        near(q[1][::-1],w)
    assert positions(use,'Half')==positions(use,'Hard')+254
    args=[0,0,1.05,.001,.001]
    assert decision(*args)=='success'
    for i in range(5):
        t=args.copy()
        t[i]+=.01 if i==2 else -.01
        assert decision(*t)==('negative' if i<3 else 'inconclusive')
