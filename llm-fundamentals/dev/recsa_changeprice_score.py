"""F582. Freeze all downstream mixtures and retain F581's deployment requirements."""
import numpy as np

from recsa_alarm_data import schedules,issue,estimate,mix
from recsa_alarm_score import outcome,crop,TRIPLE
from recsa_changeprice_data import CONTROLS
from recsa_changeprice_model import RULES

eq = np.testing.assert_array_equal


def forecast(lib,r,k,take):
    visible = issue(r['Local'],r['Local96'],r['Tree'],take.reshape(-1,4))
    if k=='Never':
        visible = r['Local']
    after = np.stack([estimate(lib,y,e)[0] for y,e in zip(visible.reshape(-1,512),
                                                           r['FullVotes'],strict=True)])
    return mix(r['Anchor'],after,.05,512)[0]


def evaluate(lib,tag,r,ctrl,selected):
    earlier = schedules(r)
    phase = r['phase']
    lag = 32*np.arange(16)-phase[:,None]
    diff = np.clip(r['address']//8*8-60,0,15616)-(15873+phase-4224)[:,None]
    inside = (lag>=0)&(lag<128)&(abs(diff)<128)
    anchor = crop(r['Anchor'],phase)
    values = dict(Anchor=anchor.mean(1))
    stats,raw = {},{}
    for k in (*CONTROLS,*RULES):
        take = earlier[k] if k in CONTROLS else selected[k]
        cost = forecast(lib,r,k,take)
        active = crop(cost,phase)
        gain = crop(r['Never'],phase)-active
        values[k] = active.mean(1)
        values[k+'Calls'] = take.sum(1)
        if k in CONTROLS:
            eq(ctrl[k+'Calls'],take)
            eq(ctrl['mean'+k],values[k])
            if k=='Suffix':
                eq(cost,ctrl['Suffix'])
            if k in ('Original','Never','Four'):
                eq(take,r[k+'Calls'])
                eq(cost,r[k])
        raw[k+'Calls'] = take
        if k in RULES:
            raw[k] = cost
        stats[k] = dict(cost=float(active.mean()),calls=int(take.sum()),total=int(take.size),
                        coverage=float(crop(take.repeat(32,1),phase).mean()),
                        contact=int((take&inside).any(1).sum()) if tag=='Interrupted' else None,
                        harm=int(((active-anchor).sum(1)>1.e-10).sum()),
                        by32=gain.reshape(-1,4,32).mean((0,2)).tolist())
    raw.update({'mean'+k:v for k,v in values.items()})
    return raw,stats,values


def decisions(rows):
    a,b,c = [rows[t] for t in TRIPLE]
    n = len(a['Never'])
    idx = np.random.default_rng(5792).integers(n,size=(5000,n//64),dtype='i4')
    def interval(x):
        prefix = np.r_[0.,x,x[:63]].cumsum()
        blocks = (prefix[64:]-prefix[:-64])/64
        return [float(x.mean()),*np.percentile(blocks[idx].mean(1),[2.5,97.5]).tolist()]
    def net(k):
        return (a['Never']-a[k])-(b['Never']-b[k])
    ref = net('Original')
    cases = {}
    for k in (*CONTROLS,*RULES):
        d = dict(gain=a['Never']-a[k],specific=net(k),extra=net(k)-net('Four'),reference=ref,
                 margin=net(k)-.8*ref,intact=c['Anchor']-c[k],
                 budget=.25*c['OriginalCalls']-c[k+'Calls'])
        ci = {label:interval(v) for label,v in d.items()}
        cases[k] = dict(ci=ci,decision='reference' if k in ('Original','Never','Four') else outcome(ci))
    contrast = {k:interval(net('Detect')-net(k)) for k in RULES if k!='Detect'}
    return dict(cases=cases,over=contrast,decision=cases['Detect']['decision'])
