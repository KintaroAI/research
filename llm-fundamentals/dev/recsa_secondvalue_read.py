"""F576. Run the first read before the gate. Its forecast is reused in either outcome."""
import numpy as np

from recsa_sharedprice_read import joint,Meter,prior,one
from recsa_utility_model import issued
from recsa_selectread_read import charge
import recsa_secondvalue_model as model


def single(scorer,first,ref,cos):
    price = np.stack((first,first),1)
    return one(prior(scorer,price,ref,cos[:,[0,0]]),np.zeros(len(first),int))


def choose(name,scores,cos,first,ref,w,rules,random):
    if name in ('Both','First','Random'):
        use = random if name=='Random' else np.full(64,name=='Both')
        return use,use.astype('f8')
    if name=='Weak':
        score = (first[:,32:]-ref).mean(1)
    else:
        if name in ('Visible','Address'):
            x = model.features(scores,cos,first,ref,w[:,1])
        else:
            x = model.ranking(scores,cos)
        score = model.evaluate(name,x,rules)
    return model.quota(score),score


def batch(models,name,q,y,records,cos,scores,rules=None,random=None):
    lm,scorer = models
    meter = Meter(lm)
    ref,recent = joint(meter,q,y)
    first,left = joint(meter,q,y,records[:,0])
    pre = name in ('Visible','Address','First')
    w = single(scorer,first,ref,cos) if pre else np.zeros((64,3))
    use,score = choose(name,scores,cos,first,ref,w,rules,random)
    assert use.sum()==dict(First=0,Both=64).get(name,32)
    x = {}
    if name=='First':
        x['features'] = model.features(scores,cos,first,ref,w[:,1])
    # Only selected rows reach the second LM call. Every selection is already
    # aligned to the F258 32-row microbatch, including the training controls.
    views = np.stack((recent,left,left),1)
    obs = np.stack((first,first),1)
    if use.any():
        second,right = joint(meter,q[use],y[use],records[use,1])
        views[use,2] = right
        obs[use,1] = second
        w[use] = prior(scorer,obs[use],ref[use],cos[use])
    if not pre and not use.all():
        w[~use] = single(scorer,first[~use],ref[~use],cos[~use])
    counts = np.array([int(use.sum()),int(use.sum()),meter.hidden_rows,meter.output_rows])
    assert tuple(counts[2:])==charge(64,use.sum())
    x.update(reference=ref,observed=obs,read=views,cost=issued(w,views),w=w,counts=counts,
             take=use,score=score)
    return x


def given(a,ix):
    return tuple(a[k][ix] for k in ('q','y','records','cosine','scores'))


def run(models,name,a,rules=None,random=None):
    batches = []
    for i in range(0,6144,64):
        ix = slice(i,i+64)
        batches.append(batch(models,name,*given(a,ix),rules,None if random is None else random[ix]))
    return {k:(np.stack if k=='counts' else np.concatenate)([b[k] for b in batches]) for k in batches[0]}
