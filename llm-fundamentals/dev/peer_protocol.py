"""F428. Cross the source for the mean without changing the literal or recipient."""
import numpy as np
import torch

import anchor_protocol as anchor
import listener_adapter as bridge
from listener_score import bootstrap

FITS = ('BB','AB','BA','WB','TreeB','SplitB')
ORIGINAL = {'AA':(418,'Pool'), 'WA':(424,'WR'), 'TreeA':(424,'Tree'),
            'SplitA':(418,'Split'), 'FullA':(418,'Full'), 'TailA':(418,'Tail')}
CROSS = ('BA','AB','SwapA','SwapB')
SEED = 4281


def raw(k, readers, writers, src):
    recipient = readers[k[-1]]
    if k == 'TreeB':
        return anchor.raw('Tree',recipient,writers,src)
    if k == 'SplitB':
        return bridge.messages('Split', recipient, writers['Split'], src)
    assert k in ('AA','BA','BB','AB','WB','WA')
    source = writers['Split'].base if k[0]=='W' else readers[k[0]]
    body = source.table(src[:,:15]).mean(1)
    return torch.stack([body,recipient.table(src[:,15])],1)


@torch.no_grad()
def factor(k, readers, writers, calib):
    assert len(calib)==4096
    if k=='SplitB':
        return torch.ones(2,device=calib.device)
    current = anchor.rms(raw(k,readers,writers,calib))
    ref = anchor.rms(raw(k[-1]*2,readers,writers,calib))
    mult = (ref/current).float()
    assert (mult>0).all() and torch.isfinite(mult).all() and mult[1].item()==1.
    torch.testing.assert_close(current*mult,ref,rtol=1.e-6,atol=1.e-8)
    return mult


@torch.no_grad()
def pack(k, readers, writers, ids, scale):
    return torch.cat([(raw(k,readers,writers,z)*scale[None,:,None]).half()
                      for z in ids.split(1024)])


def verdict(effect, pair):
    bound = True
    for k in pair:
        a = effect[k]
        if (a['own']['mean']<-.02 or a['W']['mean']<.02 or
                a['ending']['mean']<.02 or a['neither']['mean']<=0):
            return 'negative'
        bound &= (a['own']['ci95'][0]>-.02 and
                  min(a[j]['ci95'][0] for j in ('W','ending','neither'))>0)
    return 'success' if bound else 'inconclusive'


def assess(cost, arc):
    summary, stories, groups = {}, {}, {}
    clean = {k:v['direct'] for k,v in cost.items()}
    for k,x in clean.items():
        start = x[:,:8]
        delta = cost[k]['ending'][:,:8]-start
        summary[k] = dict(immediate=float(start.mean()),first=float(x[:,0].mean()),
                          delayed=float(x[:,8:].mean()), strict=float(start[arc['strict']].mean()),
                          matching=float(delta[arc['eligible']].mean()),
                          neither=float(delta[arc['neither']].mean()))
        if k not in CROSS:
            continue
        who = k[-1]
        for name,base in [('own', who+who), ('W','W'+who), ('tree','Tree'+who),
                          ('split','Split'+who)]:
            diff = clean[base]-x
            stories[k,name] = (diff[:,:8].sum(1),np.full(len(x),8))
            if name=='own':
                stories[k,'strict'] = (diff[:,:8].sum(1)*arc['strict'],8*arc['strict'])
                stories[k,'delayed'] = (diff[:,8:].sum(1),np.full(len(x),8))
        for name,m in [('ending',np.broadcast_to(arc['eligible'][:,None],delta.shape)),
                       ('neither',arc['neither'])]:
            groups[k,name] = ((delta*m).sum(1),m.sum(1))
    effects={k:{} for k in CROSS}
    for table in [bootstrap(stories,4182),bootstrap(groups,4183,arc['cluster'])]:
        for (k,name), a in table.items():
            effects[k][name] = a
    return dict(summary=summary,effects=effects,decision=verdict(effects,CROSS[:2]),
                frozen=verdict(effects,CROSS[2:]))
