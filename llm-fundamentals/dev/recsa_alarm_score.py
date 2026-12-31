"""F581. Reuse F579's complete reporting rules and add a margin over Four."""
import numpy as np
from recsa_permute_score import decision,crop
from recsa_alarm_data import OLD,RULES
from recsa_defer_data import TRIPLE


def collect(tag,r,raw):
    phase=r['phase']
    lag=32*np.arange(16)-phase[:,None]
    diff=np.clip(r['address']//8*8-60,0,15616)-(15873+phase-4224)[:,None]
    inside=(lag>=0)&(lag<128)&(abs(diff)<128)
    anchor=crop(r['Anchor'],phase)
    rows={'Anchor':anchor.mean(1)}
    stats={}
    for k in (*OLD,*RULES):
        calls=raw[k+'Calls']
        cost=crop(raw[k],phase)
        gain=crop(raw['Never'],phase)-cost
        rows[k]=cost.mean(1)
        rows[k+'Calls']=calls.sum(1)
        stats[k]=dict(cost=float(cost.mean()),calls=int(calls.sum()),total=int(calls.size),
                      coverage=float(crop(calls.repeat(32,1),phase).mean()),
                      harm=int(((cost-anchor).sum(1)>1.e-10).sum()),
                      contact=int((calls&inside).any(1).sum()) if tag=='Interrupted' else None,
                      by32=gain.reshape(-1,4,32).mean((0,2)).tolist())
    return stats,rows


def outcome(ci):
    _,deploy=decision(ci)
    if deploy=='negative' or ci['extra'][0]<=0:
        return 'negative'
    return 'success' if ci['extra'][1]>0 and deploy=='success' else 'inconclusive'


def scores(rows):
    a,b,c=(rows[t] for t in TRIPLE)
    n=len(a['Never'])
    idx=np.random.default_rng(5792).integers(n,size=(5000,n//64),dtype='i4')
    def interval(x):
        prefix=np.r_[0.,x,x[:63]].cumsum()
        v=((prefix[64:]-prefix[:-64])/64)[idx].mean(1)
        return [float(x.mean()),*np.percentile(v,[2.5,97.5]).tolist()]
    def net(k):
        return (a['Never']-a[k])-(b['Never']-b[k])
    out={}
    base=net('Original')
    for k in (*OLD,*RULES):
        d=dict(gain=a['Never']-a[k],specific=net(k),extra=net(k)-net('Four'),
               reference=base,margin=net(k)-.8*base,intact=c['Anchor']-c[k],
               budget=.25*c['OriginalCalls']-c[k+'Calls'])
        ci={label:interval(v) for label,v in d.items()}
        out[k]=dict(ci=ci,decision=outcome(ci) if k in RULES else 'reference')
    return out
