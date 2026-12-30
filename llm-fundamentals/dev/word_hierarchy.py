"""F350. A label-free hierarchy and category diagnostics kept separate."""
import numpy as np


def unit(a):
    x=a-a.mean(0)
    n=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(n).all() and (n>0).all()
    return x/n


def prototypes(pair,indices):
    familiar,edited=pair
    fresh=edited[0].reshape(768,512)
    contexts=np.repeat(np.arange(48)%2,16)
    matched=edited[2:].reshape(64,768,512)
    natural=np.stack([a[i].mean(0,dtype='f8') for a,idx in zip(
        (fresh,familiar.reshape(768,512)),indices,strict=True) for i in idx])
    out={'Matched':matched.mean(1,dtype='f8'),'Natural':natural}
    for side in range(2):
        out['Split'+str(side)]=matched[:,contexts==side].mean(1,dtype='f8')
    return {key:unit(z) for key,z in out.items()}


def hierarchy(v):
    n=len(v)
    weights=np.ones(2*n-1,dtype='i4')
    sim=np.full((2*n-1,2*n-1),-np.inf)
    sim[:n,:n]=v@v.T
    np.fill_diagonal(sim,-np.inf)
    steps=[]
    valid=np.ones(2*n-1,dtype=bool)
    valid[n:]=False
    for t in range(n,2*n-1):
        i,j=np.unravel_index(sim.argmax(),sim.shape)
        assert i<j<t and np.isfinite(sim[i,j])
        steps.append((i,j))
        weights[t]=weights[i]+weights[j]
        valid[[i,j]]=False
        new=(sim[i,valid]*weights[i]+sim[j,valid]*weights[j])/weights[t]
        sim[t,valid]=sim[valid,t]=new
        sim[[i,j],:]=sim[:,[i,j]]=-np.inf
        valid[t]=True
    return np.array(steps,dtype='i4')


def purity(tree,labels):
    # Only a merge connecting two class members from separate children
    # can be their lowest common ancestor. Count each pair exactly once.
    m,n=labels.shape
    k=int(labels.max()+1)
    branches=list(np.eye(k,dtype='i2')[labels].transpose(1,0,2))
    numerator=np.zeros((m,k))
    pairs=np.zeros((m,k))
    for i,j in tree:
        a,b=branches[i],branches[j]
        both=a+b
        pairs+=a*b
        numerator+=(a*b*both)/int(both[0].sum())
        branches.append(both)
    assert (pairs>0).all()
    return numerator/pairs


def neighbors(sim):
    assert sim.shape==(64,64)
    a=np.concatenate((sim[:32,32:],sim[32:,:32]))
    best=a.max(1,keepdims=True)-a<=1e-9
    return best/best.sum(1,keepdims=True)


def view(v,order,labels):
    tree=hierarchy(v[order])
    result=purity(tree,labels[:,order])
    null=result[1:].mean(1)
    truth=result[0]
    votes=neighbors(v@v.T)
    hit=(votes*(labels[0,:,None]==np.tile(labels[0,:32],(64,1)))).sum(1)
    return dict(purity=float(truth.mean()),groups=truth.tolist(),q99=float(np.quantile(null,.99)),
                null_mean=float(null.mean()),p=float(((null>=truth.mean()).sum()+1)/(len(null)+1)),
                hit=float(hit.mean()),by_bank=hit.reshape(2,-1).mean(1).tolist(),
                by_group=hit.reshape(2,8,4).mean((0,2)).tolist()),dict(
                    data=v,order=order,tree=tree,votes=votes,hit=hit,null=null)


def verdict(rate,gain,nearest,smallest,breadth,q99):
    checks=dict(purity=rate>=.35,better=gain>=.1-1e-12,nearest=nearest>=.375,banks=smallest>=.25,
                breadth=breadth>=6)
    return dict(checks=checks,decision='negative' if not all(checks.values()) else
                'success' if rate>q99 else 'inconclusive')


def decide(v):
    main=v['Adjacent']['Binary-Matched']
    rate=main['purity']
    return verdict(rate,rate-max(v[k]['Binary-Matched']['purity'] for k in ('Initial','Rotated')),
                   main['hit'],min(main['by_bank']),sum(x>.125 for x in main['by_group']),main['q99'])


def controls():
    a=np.repeat(np.eye(3),3,axis=0)
    h=hierarchy(a)
    assert (purity(h,np.array([np.arange(9)//3]))==1).all()
    assert (neighbors(np.ones((64,64)))==1/32).all()
    rng=np.random.default_rng(3502)
    x=unit(rng.normal(size=(16,12)))
    def merges(order):
        groups=[{i} for i in order]
        sequence=hierarchy(x[order])
        live=set(range(len(x)))
        for i,j in sequence:
            def cost(t):
                return np.mean(x[list(groups[t[0]])]@x[list(groups[t[1]])].T)
            assert cost((i,j))>=max(cost((u,v)) for u in live for v in live if u<v)-1e-12
            live.difference_update({i,j})
            live.add(len(groups))
            groups.append(groups[i]|groups[j])
        return groups[len(x):]
    assert merges(np.arange(len(x)))==merges(rng.permutation(len(x)))
    args=[.35,.1,.375,.25,6,.3]
    assert verdict(*args)['decision']=='success'
    for i in range(6):
        bad=args.copy()
        bad[i]+=.1 if i==5 else -.05
        assert verdict(*bad)['decision']==('inconclusive' if i==5 else 'negative')
