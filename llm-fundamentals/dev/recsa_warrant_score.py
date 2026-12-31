"""F574. Paired returns, protected natural streams and address-specific evidence."""
import numpy as np
from recsa_warrant_data import TRIPLE,TEXTS,RULES
from recsa_phase_score import crop
from recsa_tape_score import intervals


def summary(tag,r,end):
    def views(x):
        return crop(x,end-128) if tag in TRIPLE else x
    y={k:views(x) for k,x in r.items()}
    excess=y['Guard']-y['Anchor']
    gain=y['GuardCopy']-y['Guard']
    table=dict(cost={k:float(v.mean()) for k,v in y.items()},
               harm=int((excess.sum(1)>1.e-10).sum()),peak=float(excess.max()),
               worst=float(excess.sum(1).max()),lossVsCopy=int((gain.sum(1)<-1.e-10).sum()),
               whole=float((r['Anchor']-r['Guard']).mean()))
    return table,{k:v.mean(1) for k,v in y.items()}


def decision(checks):
    if any(v[0]<threshold for v,threshold in checks):
        return 'negative'
    return 'success' if all(v[1]>=threshold for v,threshold in checks) else 'inconclusive'


def measures(rows):
    x,y,z=[rows[t] for t in TRIPLE]
    n=len(x['Both'])
    idx=np.random.default_rng(5741).integers(n,size=(5000,n),dtype='i4')
    cases={}
    for rule in RULES:
        def gain(t):
            return t[rule+'Copy']-t[rule]
        def retain(t):
            return gain(t)-.8*(t['Copy']-t['Both'])
        d=dict(gain=gain(x),specific=gain(x)-gain(y),margin=retain(x),
               net=retain(x)-retain(y),intact=z['Anchor']-z[rule],removed=y['Anchor']-y[rule],
               overAnchor=x['Anchor']-x[rule])
        ci={k:[float(v.mean()),*np.percentile(v[idx].mean(1),[2.5,97.5]).tolist()]
            for k,v in d.items()}
        for tag in TEXTS:
            t=rows[tag]
            vs=dict(gain=t['Anchor']-t[rule],carry=t['Carry']-t[rule],base=t['Base']-t[rule])
            if rule=='Guard':
                vs.update({k:t[k]-t[rule] for k in ('GuardCopy','Displaced','Adjacent')})
            ci[tag]=intervals(tag,vs)
        criteria=[(ci[k],0.) for k in ('margin','net')]
        criteria.extend((ci[k],-.002) for k in ('removed','intact'))
        criteria.extend((ci[t]['gain'],-.00015) for t in TEXTS)
        cases[rule]=dict(decision=decision(criteria),ci=ci)
    controls={}
    for t in TEXTS:
        d=cases['Guard']['ci'][t]
        y=[d[k] for k in ('GuardCopy','Displaced','Adjacent')]
        controls[t]=('negative' if min(z[0] for z in y)<.0005 else
                     'inconclusive' if min(z[1] for z in y)<=0 else 'success')
    return dict(cases=cases,controls=controls)
