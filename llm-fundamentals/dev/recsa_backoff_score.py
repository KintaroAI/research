"""F570. Preserve entire streams, separate the score of whole words."""
import numpy as np
from recsa_tape_score import verdict

NAMES=('Base','Frequency','Previous','Phrases','Broken','Long','Counts','CountsPlus','Blend')
CATEGORIES=('All','Speaker','NoLetters','Whole','OtherLetters','Letters')


def draw(x,idx):
    v=x.reshape(-1,512).sum(1)
    extended=np.r_[0.,v,v[:63]].cumsum()
    return (extended[64:]-extended[:-64])[idx].sum(1)


def summarize(tag,r):
    text=tag=='Stories'
    labels=r['labels']
    n=len(labels)//512
    idx=np.random.default_rng(5671 if text else 5672).integers(n,size=(5000,n//64),dtype='i4')
    groups={}
    for j,category in enumerate(CATEGORIES):
        selected=np.ones_like(labels,dtype=bool) if j==0 else labels>=3 if j==5 else labels==j
        if not selected.any():
            continue
        counts=int(selected.sum())
        who=groups[category]=dict(n=counts,mean={k:float(r[k][selected].mean()) for k in NAMES})
        who['total']={k:float((r[k][selected]-r['Phrases'][selected]).sum()) for k in ('Base','Previous')}
        if category in ('All','Whole'):
            sizes=draw(selected.astype('i4'),idx)
            assert sizes.min()>0
            ci=who['ci']={}
            for k in ('Previous','Broken','Base','CountsPlus','Long'):
                x=(r[k]-r['Phrases'])*selected
                ci[k]=[float(x.sum()/counts),*np.percentile(draw(x,idx)/sizes,[2.5,97.5]).tolist()]
            f=.001 if text else .05
            who['decision']=verdict(ci,dict(Previous=f,Broken=f))
    return groups
