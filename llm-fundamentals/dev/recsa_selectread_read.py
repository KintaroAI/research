"""F573. Group-only policy decisions and physical conditional F546 Shared calls."""
import numpy as np

from recsa_sharedprice_read import Meter,joint,prior,one
from recsa_utility_model import issued

GROUP = 64


def route(gap):
    groups = gap.reshape(-1,GROUP)
    assert np.isfinite(groups).all() and groups.min()>=0
    half = np.zeros_like(groups,dtype=bool)
    np.put_along_axis(half,np.argsort(groups,axis=1,kind='stable')[:,:32],True,axis=1)
    selected = dict(Gap=groups<=np.log(3.),Half=half)
    rng = np.random.default_rng(5731)
    orders = np.stack([rng.permutation(GROUP) for _ in groups])
    masks = dict(Both=np.ones_like(gap,dtype=bool),First=np.zeros_like(gap,dtype=bool))
    for k,z in selected.items():
        random = np.zeros_like(z)
        for row,order,count in zip(random,orders,z.sum(1),strict=True):
            row[order[:count]] = True
        masks[k] = z.ravel()
        masks['Random'+k] = random.ravel()
    return masks


def charge(n,pad):
    return (382*n+255*pad,224*n+128*pad)


def batch(models,q,y,records,cosine,take):
    lm,scorer = models
    assert len(q)==GROUP and take.shape==(GROUP,) and take.dtype==bool
    counter = Meter(lm)
    ref,recent = joint(counter,q,y)
    price,a = joint(counter,q,y,records[:,0])
    # A single read duplicates only *observed outputs*. No second LM call.
    obs = np.stack((price,price),1)
    views = np.stack((recent,a,a),1)
    sim = np.repeat(cosine[:,0:1],2,axis=1)
    ids = np.flatnonzero(take)
    pad = ((len(ids)+31)//32)*32
    if pad:
        padded = np.resize(ids,pad)
        price2,b = joint(counter,q[padded],y[padded],records[padded,1])
        obs[ids,1] = price2[:len(ids)]
        views[ids,2] = b[:len(ids)]
        sim[ids,1] = cosine[ids,1]
    w = prior(scorer,obs,ref,sim)
    if not take.all():
        w[~take] = one(w[~take],np.zeros((~take).sum(),int))
    actual = (counter.hidden_rows,counter.output_rows)
    assert actual == charge(GROUP,pad)
    return dict(observed=obs,reference=ref,w=w,read=views,cost=issued(w,views),
                counts=np.asarray([len(ids),pad,*actual]))


def inputs(a,ix):
    return tuple(a[k][ix] for k in ('q','y','records','cosine'))
