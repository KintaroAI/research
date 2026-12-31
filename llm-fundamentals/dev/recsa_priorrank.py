"""F526. Compare static candidate corrections on shortlists and complete banks."""
import numpy as np
from recsa_rerank import contrast
from recsa_mentions import MASK

ARMS = ('Original','Key','Alone','Displaced','Simple')


def feature(keys,lex):
    x = keys[...,:24]
    both,start,end = [np.r_[lex[k],False] for k in ('both','start','end')]
    boundary = both[x].any(-1)|(end[x[...,:-1]]&start[x[...,1:]]).any(-1)
    return (4*boundary+2*(x==MASK).any(-1)+(keys[...,24:]==MASK).any(-1)).astype('i4')


def means(bins,score):
    n = np.bincount(bins.ravel(),minlength=8)
    mass = np.bincount(bins.ravel(),weights=score.ravel(),minlength=8)
    return np.where(n==0,score.astype(float).mean(),mass/np.maximum(1,n))


def order(z,v,simple):
    cols = [z,z+v,v,z+np.roll(v,len(v)//2),z+simple]
    return np.argsort(-np.stack(cols),axis=1,kind='stable')[:,:8]


def fixed(ids,logits,values,simple):
    return np.stack([idx[order(z,values[idx],simple[idx])] for idx,z in zip(ids,logits,strict=True)],axis=1)


def full(borders,logits,values,simple):
    return np.stack([l+order(logits[l:r],values[l:r],simple[l:r])
                     for l,r in zip(borders,borders[1:])],axis=1)


def describe(rank,target,joint=None):
    pos = target['positions'][rank]
    cue = target['cue']
    hit = pos//8==cue[None,:,None]//8
    base = hit[0,:,0]
    out = {}
    for i,arm in enumerate(ARMS):
        ok = hit[i,:,0]
        out[arm] = dict(hits=int(ok.sum()),exact=int((pos[i,:,0]==cue).sum()),
                 eight=int(hit[i].any(1).sum()),oracle=int((ok&target['oracle']).sum()),
                 gained=int((ok&~base).sum()),lost=int((~ok&base).sum()),shared=int((ok&base).sum()))
    key = hit[1,:,0]
    out['change'] = {v:contrast(key,hit[i,:,0],target['swap']) for i,v in enumerate(ARMS) if i!=1}
    if joint is not None:
        prior = target['positions'][joint]//8==cue//8
        out['change']['Joint'] = contrast(key,prior,target['swap'])
        out['joint'] = int(prior.sum())
        out['same_joint'] = int((key&prior).sum())
        out['joint_recoveries'] = int((key&prior&~base).sum())
    return out


def decision(gain,joint=24):
    if gain[0]<10 or 5*gain[0]<4*joint:
        return 'negative'
    return 'success' if gain[1]>0 else 'inconclusive'


def checks(lex):
    assert decision([20,1,38])=='success'
    assert decision([19,1,36])=='negative'
    assert decision([20,0,38])=='inconclusive'
    assert decision([9,1,16],8)=='negative'
    x = np.zeros((256,48),int)
    sep = np.flatnonzero(lex['both'])
    assert len(sep)
    x[:128,0] = sep[0]
    x[::2,10] = MASK
    x[:64,30] = MASK
    b = feature(x,lex)
    np.testing.assert_array_equal(b[[0,1,64,129,130]],[7,5,6,0,2])
    np.testing.assert_array_equal(means(np.array([1,1,2]),np.array([2.,4.,0.])),
                                  [2,3,0,2,2,2,2,2])
    z = np.array([1.,.9,.8,.7])
    v = np.array([0,0,1.,0])
    np.testing.assert_array_equal(order(z,v,v*0)[:,0],[0,2,2,0,0])
    return 7


def report_bins(learned,score,raw):
    bins = raw['feature']
    cue = raw['cue']
    same = raw['positions']==np.repeat(cue,np.diff(raw['borders']))
    assert same.sum()==384
    return [dict(id=i,train=int((learned==i).sum()),mean=float(score[i]),
                 bank=int((bins==i).sum()),cue=int((same&(bins==i)).sum()))
            for i in range(8)]
