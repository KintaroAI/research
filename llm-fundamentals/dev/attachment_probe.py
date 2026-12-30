"""F368. Compare assignment swaps in all four order combinations without labels."""
import numpy as np
from attachment_panel import N,SHAPE

ARMS=('Copy','Unpaired','Paired')
BASE=('Copy-Key','Unpaired-Key','Counts','First')
FLIPS=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).astype(bool)


def counted(ids):
    x=np.zeros((len(ids),10000),np.uint8)
    np.add.at(x,(np.arange(len(x))[:,None],ids),1)
    return x


def local(ids,sorted_ids,table):
    """The last two diagnostics receive explicitly separated actors."""
    assert sorted_ids.shape==ids.shape==(N,16)
    blocks=sorted_ids.reshape(-1,8)
    return dict(Counts=counted(ids),First=counted(ids[:,:1]),
                LocalCounts=counted(blocks).reshape(N,-1),
                LocalTable=table[blocks].mean(1,dtype='f8').reshape(N,-1))


def centered(raw):
    z=raw.astype(float).reshape(*SHAPE,-1)
    assert np.isfinite(z).all()
    # For each word and pair of names, center all sixteen occurrences.
    z-=z.mean((1,3,4,5),keepdims=True)
    norm=np.linalg.norm(z,axis=-1,keepdims=True)
    return np.divide(z,norm,where=norm>0,out=np.zeros_like(z))


def similarity(raw):
    z=centered(raw)
    left,right=z[:,:,:,0],z[:,:,:,1]
    # Rows of each matrix are queries, columns are the two alternatives.
    forward=np.einsum('wgnqid,wgnrjd->wgnqrij',left,right)
    reverse=forward.swapaxes(3,4).swapaxes(5,6)
    return np.stack((forward,reverse),axis=3)


def measure(sim):
    assert sim.shape==(8,2,2,2,2,2,2,2) and np.isfinite(sim).all()
    winners=sim.max(axis=-1,keepdims=True)-sim<=1e-9
    votes=winners/winners.sum(-1,keepdims=True)
    # Only here do we compare the assignment labels.
    hit=np.diagonal(votes,axis1=-2,axis2=-1)
    terms=hit.reshape(8,-1).mean(1)
    null=np.where(FLIPS,1-terms,terms).mean(1)
    by=lambda axis:np.moveaxis(hit,axis,0).reshape(2,-1).mean(1).tolist()
    matched=np.eye(2,dtype=bool)
    result=dict(rate=float(hit.mean()),words=terms.tolist(),breadth=int((terms>.5).sum()),
                ways=by(3),names=by(2),sets=by(1),
                orders=[float(hit[...,m,:].mean()) for m in (matched,~matched)],
                p=float((null>=hit.mean()).mean()),ties=int((hit==.5).sum()))
    return result,dict(sim=sim,votes=votes,hit=hit,null=null)


def score(raw):
    return measure(similarity(raw))


def decision(score,margin):
    checks=dict(total=score['rate']>=.625,directions=min(score['ways'])>=.55,
                orders=min(score['orders'])>=.6,coverage=score['breadth']>=6,gap=margin>=.05)
    return dict(checks=checks,decision='negative' if not all(checks.values()) else
                'success' if score['p']<=.05 else 'inconclusive')


def verdict(views):
    primary=views['Paired-Key']
    best=max(views[k]['rate'] for k in BASE)
    gap=primary['rate']-best
    return dict(decision(primary,gap),gap=gap,best=[k for k in BASE if views[k]['rate']==best])


def controls():
    _,_,_,side,order,label=np.indices(SHAPE)
    for feature,truth,orders in ((label,1.,[1.,1.]),(label^side,0.,[0.,0.]),
                                 (label^order,.5,[1.,0.]),(label*0,.5,[.5,.5])):
        v,z=score(np.eye(2)[feature.ravel()])
        assert v['rate']==truth and v['orders']==orders and v['ways']==[truth]*2
        assert z['null'].mean()==.5 and v['p']==(1/256 if truth==1 else 1.)
    a=dict(rate=.625,ways=[.55,.7],orders=[.6,.65],breadth=6,p=.05)
    assert decision(a,.05)['decision']=='success' and decision(a,.049)['decision']=='negative'
    for k,bad in dict(rate=.624,ways=[.549,.8],orders=[.9,.599],breadth=5,p=.051).items():
        assert decision(dict(a,**{k:bad}),.05)['decision']==(
            'negative' if k!='p' else 'inconclusive')
