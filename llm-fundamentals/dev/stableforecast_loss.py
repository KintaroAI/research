"""F396. Protect a stored format during two-level forecast training."""
import torch
from torch.nn import functional as F
from subword_common import Step
import scale_heads as scale

ARMS=('Practice','Fixed')
TESTS=('ShortContiguous','LongContiguous','ShortGap','LongGap')


def old_loss(student,source,ids):
    with torch.no_grad():root=source.tree(ids)[-1]
    logits,_=student.tree.descend(root,3)
    return F.cross_entropy(logits.float().flatten(0,1),ids.flatten())


def objective(student,source,x,arm):
    total,*parts=scale.objective(student,x,'Both')
    extra=old_loss(student,source,x[:,64:].contiguous()) if arm=='Practice' else total.new_zeros(())
    return total+.25*extra,*parts,extra


class Update(scale.net.Update):
    def __init__(self,student,source,x,arm):
        assert arm in ARMS
        Step.__init__(self,student,x,lambda m,b:objective(m,source,b,arm))


def rule(past,new,short,long,delta,bounds):
    if past<.85 or new<.85 or short<.45 or long<.40 or min(delta)<-.05-1.e-12:return 'negative'
    return 'success' if min(bounds)>-.05 else 'inconclusive'


def controls():
    args=[.85,.85,.45,.4,[-.05,.1],[-.049,.01]]
    assert rule(*args)=='success'
    for i in range(6):
        values=args.copy()
        if i<4:values[i]-=.01
        else:values[i]=[-.051,.1]
        assert rule(*values)==('negative' if i<5 else 'inconclusive')


def recovery(a):
    hit=(a['original']==a['ids']).all(1)
    summary={}
    for k in ('original','old','new'):
        same=a[k]==a['ids']
        good=same.all(1)
        summary[k]=dict(exact=int(good.sum()),lost=int((hit&~good).sum()),
                        repaired=int((~hit&good).sum()),token=float(same.mean()))
    return summary


def decision(scores,ok,ref):
    d={k:scalechange(ok[k],ref[k]) for k in TESTS}
    gaps=[d[k] for k in TESTS[:2]]
    status=rule(scores['old']['exact']/2048,scores['new']['exact']/2048,
                *(ok[k].mean() for k in TESTS[:2]),
                [z['mean'] for z in gaps],[z['ci95'][0] for z in gaps])
    return dict(delta=d,status=status)


def scalechange(a,b):
    from ordering_probe import interval
    return interval(a.astype(float)-b)
