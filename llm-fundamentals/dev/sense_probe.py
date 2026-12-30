"""F363. Two independent decisions per direction with all candidates spelled alike."""
from itertools import product
import numpy as np

FLIPS=np.asarray(list(product((False,True),repeat=8)))
ARMS=('Copy','Unpaired','Paired')
KINDS=('Message','Key')
VIEWS=('Natural','Context','Change')
SHORTCUTS=('Marker','Previous','Bag-Natural','Bag-Context')


def bags(x):
    assert x.ndim==2
    z=np.zeros((len(x),10000),np.uint8)
    z[np.arange(len(x))[:,None],x]=1
    return z


def vectors(raw):
    a=raw.astype(float).reshape(8,16,-1)
    assert np.isfinite(a).all()
    a-=a.mean(axis=1,keepdims=True)
    norm=np.linalg.norm(a,axis=2,keepdims=True)
    return np.divide(a,norm,where=norm>0,out=np.zeros_like(a)).reshape(8,4,2,2,-1)


def distances(raw):
    # The last two axes of each matrix are passages. No reference ids enter here.
    v=vectors(raw)
    left,right=v[:,:,0],v[:,:,1]
    return left@right.swapaxes(-1,-2)


def votes(sim):
    assert sim.shape==(8,4,2,2) and np.isfinite(sim).all()
    # Independent retrieval. There is no joint matching constraint.
    scores=np.stack((sim,sim.swapaxes(-1,-2)),axis=2)
    good=scores.max(-1,keepdims=True)-scores<=1e-9
    return good/good.sum(-1,keepdims=True)


def summary(sim):
    v=votes(sim)
    # Each ordered side contains one of each use, in the same order.
    h=np.diagonal(v,axis1=-2,axis2=-1)
    words=h.mean((1,2,3))
    null=np.where(FLIPS,1-words,words).mean(1)
    metrics=dict(rate=float(h.mean()),ways=h.mean((0,1,3)).tolist(),
                 terms=words.tolist(),p=float((null>=h.mean()).mean()),
                 greater=int((words>.5).sum()))
    return metrics,dict(sim=sim,votes=v,hit=h,null=null)


def representations(data):
    natural,context=np.split(data.astype('f8'),2)
    return dict(Natural=natural,Context=context,Change=natural-context)


def shortcuts(natural,context):
    return dict(Marker=bags(natural[:,7:8]),Previous=bags(natural[:,6:7]),
                **{'Bag-Natural':bags(natural),'Bag-Context':bags(context)})


def verdict(rate,ways,greater,gap,p):
    checks=dict(total=rate>=.625,directions=min(ways)>=.55,
                coverage=greater>=6,margin=gap>=.05-1e-12)
    decision=('negative' if not all(checks.values()) else
              'success' if p<=.05 else 'inconclusive')
    return dict(checks=checks,decision=decision)


def decide(results,kind,view):
    other=[a+'-'+kind+'-Natural' for a in ('Copy','Unpaired')]+list(SHORTCUTS)
    if view=='Change':
        other.extend(a+'-'+kind+'-Change' for a in ('Copy','Unpaired'))
        other.extend('Paired-'+kind+'-'+t for t in ('Natural','Context'))
    item=results['Paired-'+kind+'-'+view]
    best=max(results[k]['rate'] for k in other)
    delta=item['rate']-best
    rival=sorted(k for k in other if results[k]['rate']==best)
    return dict(verdict(item['rate'],item['ways'],item['greater'],delta,item['p']),
                gap=delta,rival=rival)


def controls():
    one=np.tile(np.eye(2),(64,1))
    sim=distances(one)
    for a,target in ((sim,1.),(sim[:,:,::-1,:],0.),(sim*0,.5)):
        x,z=summary(a)
        assert x['rate']==target and x['ways']==[target]*2
        assert x['p']==(1/256 if target==1 else 1)
        assert np.all(z['hit']==target) and np.allclose(z['null'].mean(),.5)
    # One exact tie cannot spend the other's vote.
    scores=np.tile(np.array([[0.,0.],[.6,.5]]),(8,4,1,1))
    assert summary(scores)[0]['ways']==[.25,.5]
    args=[.625,[.55,.70],6,.05,.05]
    assert verdict(*args)['decision']=='success'
    for i,x in enumerate([.624,[.549,.7],5,.049,.051]):
        v=args.copy()
        v[i]=x
        assert verdict(*v)['decision']==('inconclusive' if i==4 else 'negative')
