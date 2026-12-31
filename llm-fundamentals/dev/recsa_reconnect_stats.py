"""F554. One measured block clock and one sequence-level fallback guarantee."""
import numpy as np
from recsa_reconnect_data import VIEWS

METHODS=('Local32','Local96','Local512','Tree','Adjacent','Far')


def mixture(a,b,n):
    x=np.stack([a,b],-1).reshape(-1,n,2)
    logw=np.full_like(x[:,0],-1.)
    updates=[]
    for cost in x.transpose(1,0,2):
        joint=logw-cost
        z=np.logaddexp2(joint[:,0],joint[:,1])
        logw=joint-z[:,None]
        updates.append(-z)
    y=np.stack(updates,1)
    excess=(y.sum(1)-x.sum(1).min(1)).max()
    assert excess<=1+1e-10
    return y.reshape(a.shape),float(excess)


def check(ci,old):
    cond={'gain':.020,'Intact':-.005,'Removed':-.005}
    if not old:
        cond.update(adjacent=.010,far=.010,specific=.010)
    if any(ci[k][0]<v for k,v in cond.items()):
        return 'negative'
    for k in cond:
        if k in ('Intact','Removed'):
            if ci[k][1]<-.005:
                return 'inconclusive'
        elif ci[k][1]<=0.:
            return 'inconclusive'
    return 'success'


def stats(allrows):
    summary={}
    losses={}
    for tag,r in allrows.items():
        bases=[*METHODS,'Age4','Protected']
        if tag=='Interrupted':
            bases.append('Supplied')
        bounds={}
        for name in ('Adjacent','Tree','Far'):
            for prefix,width in [('Carry',128),('Reset',32)]:
                key=prefix+name
                r[key],bounds[key]=mixture(r['Local512'],r[name],width)
                bases.append(key)
        cost=losses[tag]={k:r[k].mean(1) for k in bases}
        summary[tag]=dict(means={k:float(x.mean()) for k,x in cost.items()},excess=bounds,
                          harmed=int((cost['CarryTree']>cost['Local512']).sum()),
                          blocks=r['CarryTree'].reshape(-1,4,32).mean((0,2)).tolist(),
                          scores=int(r['work'].sum()))
    rng=np.random.default_rng(5541)
    pick=rng.integers(2048,size=(5000,2048),dtype='i4')
    outcomes={}
    ci={}
    for k in ('Local512','Protected'):
        gap={tag:losses[tag][k]-losses[tag]['CarryTree'] for tag in VIEWS}
        x=losses['Interrupted']
        effects=dict(gain=gap['Interrupted'],Removed=gap['Removed'],Intact=gap['Intact'])
        if k=='Local512':
            effects.update(specific=gap['Interrupted']-gap['Removed'],
                           adjacent=x['CarryAdjacent']-x['CarryTree'],far=x['CarryFar']-x['CarryTree'])
        ci[k]={j:[float(row.mean()),*np.percentile(row[pick].mean(1),[2.5,97.5]).tolist()]
               for j,row in effects.items()}
        outcomes[k]=check(ci[k],k=='Protected')
    return dict(summary=summary,ci=ci,outcomes=outcomes,decision=outcomes['Local512'],
                work=dict(inputs=(543+191)*4,projections=256,queries=4))
