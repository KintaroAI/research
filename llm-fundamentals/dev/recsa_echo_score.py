"""F569. Separate evidence of any gain from evidence for keeping a longer history."""
import numpy as np
from recsa_tape_score import intervals,verdict

ARMS=('Long','Near','Broken','OnePercent','PlusLocal','PlusHistory')


def thresholds(tag):
    minimum=.001 if tag=='Stories' else .010
    return dict(value=dict(gain=minimum,damage=minimum/2),longer=dict(near=minimum/2))


def report(tag,raw,prices):
    allrows={k:x.ravel() for k,x in prices.items()}|{k:raw[k] for k in ARMS}
    base=allrows['Local512']
    table={}
    for k,row in allrows.items():
        table[k]=dict(mean=float(row.mean()),gain=float((base-row).mean()))
        if k+'Weight' in raw:
            w=raw[k+'Weight']
            table[k].update(weight=float(w.mean()),last=raw[k+'Final'].tolist())
    stats={}
    for name in ('Near','Long'):
        events=raw[name+'Events']
        used=events[:,0]>0
        counts=events.astype('i4')
        gain=base-raw[name]
        ids=np.digitize(counts[:,0],[3,4,8])
        bands=[]
        for i in range(4):
            take=(ids==i)&used
            picked=counts[take]
            bands.append(dict(n=int(take.sum()),correct=int((picked[:,2]>0).sum()),
                              older=int((picked[:,5]>0).sum()),votes=int(picked[:,1].sum()),
                              saved=float(gain[take].sum())))
        stats[name]=dict(visits=int(counts[:,4].sum()),tests=int(counts[:,6].sum()),
                         longest=int(counts[:,0].max()),bands=bands,active=int(used.sum()),
                         peak=float(-gain.min()),worst=float((-gain).cumsum().max()))
    pairs=dict(gain=('Local512','Long'),damage=('Broken','Long'),near=('Near','Long'),
               history=('History','PlusHistory'),combo=('Long','PlusHistory'),
               local=('Local','PlusLocal'),fixed=('Local512','OnePercent'))
    diff={k:(allrows[a]-allrows[b]).reshape(-1,512).mean(1) for k,(a,b) in pairs.items()}
    ci=intervals(tag,diff)
    return dict(table=table,stats=stats,ci=ci,
                decision={k:verdict(ci,t) for k,t in thresholds(tag).items()})
