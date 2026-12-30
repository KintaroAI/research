"""F382. Hold support fixed and carry each query word through all six uses."""
import numpy as np

from alias_lookup import BASE
from alias_schedule import TYPES


def words(schedule,traces,name):
    prediction=np.empty((12,2,32),int)
    for e,a in np.ndindex(12,2):
        query=schedule['query'][e,a]
        assert (query//32==1-e//6).all()
        classes=schedule['route'][e,a].argsort()[traces[name+'-pred'][e,a]]
        prediction[e,a,query%32]=classes
    return prediction


def interval(samples):
    return np.quantile(samples,[.025,.975],axis=0).tolist()


def analyze(schedule,traces,indices):
    predictions=words(schedule,traces,'Paired')
    count=len(indices['selected'])
    null=np.zeros((count,2),int)
    for e,y in enumerate(predictions):
        null+=(indices['permute'][:,:,1-e//6]==y).sum(2)
    observed=(predictions==TYPES[:32]).sum((0,2))
    p=((1+(null>=observed).sum(0))/(count+1)).tolist()
    boot={}
    means={}
    for name in ('Paired',*BASE):
        hit=words(schedule,traces,name)==TYPES[:32]
        data=np.empty((count,12,2),np.uint8)
        for e,a in np.ndindex(12,2):
            data[:,e,a]=hit[e,a][indices['selected'][:,a,1-e//6]].sum(1)
        arr=data/32.
        boot[name]=arr.prod(2).mean(1)
        means[name]=float(hit.mean(2).prod(1).mean())
        if name=='Paired':
            axes=arr.mean(1)
    delta=boot['Paired']-np.maximum.reduce([boot[k] for k in BASE])
    gap=means['Paired']-max(means[k] for k in BASE)
    summary=dict(axis=interval(axes),joint=interval(boot['Paired']),gap=gap,
                 gap_bounds=interval(delta),p=p,observed=observed.tolist())
    values=dict(boot,axes=axes,gap=delta,null=null)
    return summary,values


def verdict(metrics,analysis):
    gates=dict(axis=min(metrics['axis'])>=.25,joint=metrics['joint']>=.0625,gap=analysis['gap']>=.01)
    robust=dict(permutations=max(analysis['p'])<=.01,lower=analysis['gap_bounds'][0]>0)
    return dict(point=gates,checks=robust,
                decision='negative' if not all(gates.values()) else
                         'success' if all(robust.values()) else 'inconclusive')


def controls(schedule,indices):
    v=dict(axis=[.25,.25],joint=.0625)
    a=dict(gap=.01,p=[.01,.009],gap_bounds=[.0001,.03])
    assert verdict(v,a)['decision']=='success'
    for k,bad in dict(axis=[.9,.249],joint=.0624).items():
        assert verdict(dict(v,**{k:bad}),a)['decision']=='negative'
    for k,bad in dict(gap=.009,p=[.011,.005],gap_bounds=[0.,.03]).items():
        assert verdict(v,dict(a,**{k:bad}))['decision']==('negative' if k=='gap' else 'inconclusive')
    z=schedule['expected']
    y=(z+1)%8
    traces={k+'-pred':y for k in BASE}
    traces['Paired-pred']=z
    check,data=analyze(schedule,traces,indices)
    assert check['gap']==1. and check['gap_bounds']==[1.,1.]
    assert (data['axes']==1).all() and (data['Paired']==1.).all()
