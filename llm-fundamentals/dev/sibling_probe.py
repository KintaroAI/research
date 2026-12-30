"""Quantify semantic transfer, following the same packet, and local prediction separately."""
from functools import lru_cache
import numpy as np
import breadth_probe as breadth


def dim(x):
    y=x.astype('f8')-x.mean(0,dtype='f8')
    g=y.T@y
    return float(np.trace(g)**2/max(1e-40,np.square(g).sum()))


def gallery(x,valid,source,y,pos):
    features=x.reshape(9,*breadth.SHAPE,-1)
    scores=breadth.cross(features,valid.mean(0,dtype='f8'))
    s=breadth.performance(scores,features,source,y.reshape(source.shape),pos)
    s.update(dimension=dim(x[:768]))
    return s


def neighbor_hits(forecast,other):
    # Each 8 consecutive rows of the report grid are 768 tokens apart.
    # For each of two 32-token halves and each direction, hold position fixed.
    pred=forecast.astype('f8').reshape(-1,8,2,2,512).transpose(0,2,3,1,4)
    target=other.astype('f8').reshape(-1,8,2,2,512).transpose(0,2,3,1,4)
    sim=pred@target[:,:,::-1].swapaxes(-1,-2)
    return breadth.votes(sim).diagonal(axis1=-2,axis2=-1).copy()


@lru_cache
def draws(n):
    return np.random.default_rng(3274).integers(n,size=(5000,n),dtype='i4')


def estimate(x):
    rows=np.asarray(x,dtype='f8').reshape(len(x),-1).mean(1)
    return dict(estimate=float(rows.mean()),ci95=np.quantile(rows[draws(len(rows))].mean(1),[.025,.975]).tolist())


def summarize(d,words,pos):
    info={}
    for name in ['key','raw']:
        info[name]=gallery(d[name],d[name+'valid'],words,d['open16'],pos)
    for tag in ('new','old','donor'):
        correct=d['ids']==d[tag]
        info[tag]=dict(token=estimate(correct),exact=estimate(correct.all(1)))
    hit=neighbor_hits(d['pred'],d['other'])
    info.update(forecast=estimate(hit),directions=hit.mean(axis=(0,1,3)).tolist(),
                input_dim=dim(d['other']),prediction_dim=dim(d['pred']))
    return info,dict(hit=hit,correct=(d['ids']==d['new']).all(1).astype('f8'))


def margins(k,lower,copy,passages,held):
    return dict(category=k['intact']['estimate']>=.25, joint=k['joint']['estimate']>=.2,
                directions=min(k['directions'])>.125, general=sum(a>.125 for a in k['families'])>=6,
                spread=k['largest']<=.05, paired=min(lower)>0, exact=copy>=.85,
                within_five=passages>=-.05-1e-12, predictive=held>0)


def decision(scores,units):
    target=scores['Sibling']['key']
    paired={'neutral':breadth.delta(target['intact'],target['neutral'])}
    for other in ('Shift','Copy'):
        for field in ('intact','joint'):
            paired[other+field]=breadth.delta(target[field],scores[other]['key'][field])
    lo=[s['ci95'][0] for s in paired.values()]
    paired['text']=estimate(units['Sibling']['correct']-units['Copy']['correct'])
    paired['forecast']=estimate(units['Sibling']['hit']-units['Shift']['hit'])
    checks=margins(target,lo,scores['Sibling']['new']['exact']['estimate'],
                   paired['text']['estimate'],paired['forecast']['ci95'][0])
    # Local prediction is a separate diagnostic, not a condition for the transfer screen.
    passed=all(v for k,v in checks.items() if k!='predictive')
    return dict(verdicts=checks,paired=paired,decision='success' if passed else 'negative')


def controls():
    choices=np.tile(np.eye(8),(9,48,2,1,1))
    assert breadth.assess(choices)['intact'].diagonal(axis1=-2,axis2=-1).sum()==768
    assert not breadth.assess(np.roll(choices,1,-1))['intact'].diagonal(axis1=-2,axis2=-1).any()
    k=dict(intact=dict(estimate=.25),joint=dict(estimate=.2),directions=[.3,.2],
           families=[.2]*6+[0]*2,largest=.05)
    def gate(**kw):
        params=dict(k=k,lower=[.1],copy=.85,passages=-.05,held=.1)
        return all(margins(**{**params,**kw}).values())
    assert gate() and not gate(lower=[0]) and not gate(held=0)
    assert not gate(copy=.849) and not gate(passages=-.051)
    assert not gate(k={**k,'largest':.051}) and not gate(k={**k,'joint':{'estimate':.19}})
