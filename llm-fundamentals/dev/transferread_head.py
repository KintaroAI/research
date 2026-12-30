"""F388. Compare ordering features under the same downstream training."""
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
import arrange_head as prior
from subword_common import Step

WRITERS=('Copy','Sibling','Split')
PAIR=('Contiguous','Gap')


def arms(writer):
    return ('One','Joint','Random') if writer=='Split' else ('One','Joint')


def placements(starts,stream):
    rng=np.random.default_rng(3881)
    gap=rng.permuted(np.tile(np.arange(256)<128,(len(starts)//256,1)),axis=1).ravel()
    near=24+np.arange(64)
    far=(32*np.arange(4)[:,None]+np.arange(16)).ravel()
    index=starts[:,None]+np.where(gap[:,None],far,near)
    return stream[index].reshape(-1,4,16),gap.astype('i8')


class Joint(prior.Head):
    def __init__(self):
        super().__init__()
        self.second=deepcopy(self.ff[-1])

    def outputs(self,x):
        h=self.ff[:3](x)
        return self.ff[-1](h).float(),self.second(h).float()

    def logits(self,x):
        def path(u):
            a,q,k=u.split((4,64,64),dim=-1)
            edges=(q@k.transpose(1,2)).float()/8
            return (a[:,self.paths,self.slots].sum(2)
                    +edges[:,self.paths[:,:-1],self.paths[:,1:]].sum(2))
        return torch.cat([path(p) for p in self.outputs(x)],1)


def make(device,arm):
    torch.manual_seed(3794)
    return (prior.Head() if arm=='One' else Joint()).to(device)


def update(m,table,bad,gap,batch,arm):
    def loss(model,index):
        x=table.index_select(0,index).float()
        y=bad.index_select(0,index) if arm=='Random' else torch.zeros_like(index)
        if arm=='One':
            a,b=model.terms(x)
            logits=a+b
        else:
            logits=model.logits(x)
            y=y+gap.index_select(0,index)*24
        return F.cross_entropy(logits,y),(logits.argmax(1)==y).float().mean()
    return Step(m,batch,loss)


def combine(y):
    # Exactly the F379 path scores for each projection.
    s=np.stack([prior.scores(z,'Random')['Random'] for z in y],1)
    order=np.logaddexp.reduce(s,axis=1)
    distance=np.logaddexp.reduce(s,axis=2)
    return s,order,distance


def rule(average,gap,low,lower,random=None,random_low=None):
    if average<.05 or gap<-.02 or (random is not None and random<.10):return 'negative'
    if low<=0 or lower<=-.02 or (random_low is not None and random_low<=0):return 'inconclusive'
    return 'success'


def summarize(pred,perm):
    rates,winning,score={}, {}, {}
    for part,models in pred.items():
        rates[part],winning[part],score[part]={},{},{}
        for label,a in models.items():
            y=np.logaddexp.reduce(a,1)
            v,h=prior.mark(y,perm[part])
            if a.shape[1]==2:
                flag=np.logaddexp.reduce(a,2).argmax(1)
                score[part][label]=float(flag.mean())
            rates[part][label],winning[part][label]=v,h.astype(float)
    summary={}
    for panel in ('','Old'):
        near,far=[winning[panel+k] for k in PAIR]
        means={k:(near[k]+far[k])*.5 for k in near}
        effect={}
        for a,b in [('SplitJoint','CopyJoint'),('SiblingJoint','CopyJoint'),
                    ('SplitJoint','SplitRandom'),('SplitOne','CopyOne'),
                    *[(k+'Joint',k+'One') for k in WRITERS]]:
            effect[a+'-'+b]=dict(mean=prior.order.interval(means[a]-means[b]),
                                gap=prior.order.interval(far[a]-far[b]))
        def criteria(k):
            v=effect[k+'Joint-CopyJoint']
            g,h=v['mean'],v['gap']
            control=effect['SplitJoint-SplitRandom']['mean']
            extra=[control['mean'],control['ci95'][0]] if k=='Split' else []
            return rule(g['mean'],h['mean'],g['ci95'][0],h['ci95'][0],*extra)
        k='SplitJoint'
        acc=(1-score[panel+PAIR[0]][k]+score[panel+PAIR[1]][k])*.5
        summary[panel or 'Main']=dict(means={j:float(v.mean()) for j,v in means.items()},
            distance=acc,effects=effect,decision=criteria('Split'),sibling=criteria('Sibling'),
            deployed=bool(near[k].mean()>=.50 and far[k].mean()>=.15 and acc>=.80))
    return dict(views=rates,summary=summary,usage=score,decision=summary['Main']['decision'])
