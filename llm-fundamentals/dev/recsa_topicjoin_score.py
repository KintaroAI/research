"""F589. Test from the first returning token, paired across shifts of the same speech."""
import numpy as np
from recsa_topicjoin_data import NAMES,H,TRIPLE
from recsa_phase_score import crop
from recsa_defer_score import classify


def summary(tag,r,phase):
    lag=np.arange(16)*32-phase[:,None]
    at=np.clip(r['address']//8*8-60,0,15616)-(H+phase-4096-r['width'])[:,None]
    contact=((at>-128)&(at<r['width'][:,None]))&(lag>=0)&(lag<128)
    stats={}
    rows={}
    for k in ('Anchor',*NAMES):
        x=crop(r[k],phase)
        rows[k]=x.mean(1)
        stats[k]=dict(cost=float(x.mean()),whole=float(r[k].mean()))
        if k=='Anchor':
            continue
        gain=crop(r['Never'],phase)-x
        calls=r[k+'Calls']
        rows[k+'Calls']=calls.sum(1)
        saved=crop(r['Anchor'],phase)-x
        stats[k].update(calls=int(calls.sum()),total=int(calls.size),
                        contact=int((calls&contact).any(1).sum()) if tag=='Interrupted' else None,
                        coverage=float(crop(calls.repeat(32,1),phase).mean()),
                        harm=int((saved.sum(1)<-1.e-10).sum()),
                        worst=float(-saved.sum(1).min()),peak=float(-saved.min()),
                        by32=gain.reshape(-1,4,32).mean((0,2)).tolist(),
                        byphase=[float(gain[phase//96==j].mean()) for j in range(4)])
    return stats,rows


def decision(ci):
    core=[ci['gain'],ci['specific']]
    point=all(r[0]>=.005 for r in core)
    positive=all(r[1]>0 for r in core)
    primary='negative' if not point else 'success' if positive else 'inconclusive'
    d=classify([ci['margin'],ci['budget'],np.array(ci['intact'])+.002])
    if ci['reference'][0]<=0:
        d='negative'
    elif ci['reference'][1]<=0 and d=='success':
        d='inconclusive'
    return primary,min([primary,d],key=['negative','inconclusive','success'].index)


def results(rows):
    a,b,c=[rows[t] for t in TRIPLE]
    n=len(a['Never'])
    idx=np.random.default_rng(5792).integers(n,size=(5000,n//64),dtype='i4')
    def estimate(x):
        prefix=np.r_[0.,x,x[:63]].cumsum()
        v=((prefix[64:]-prefix[:-64])/64)[idx].mean(1)
        return [float(x.mean()),*np.percentile(v,[2.5,97.5]).tolist()]
    def gain(t,k):
        return t['Never']-t[k]
    base=gain(a,'Original')-gain(b,'Original')
    cases={}
    for k in NAMES:
        net=gain(a,k)-gain(b,k)
        d=dict(gain=gain(a,k),removed=gain(b,k),specific=net,reference=base,
               margin=net-.8*base,intact=c['Anchor']-c[k],
               budget=.25*c['OriginalCalls']-c[k+'Calls'],pace=a['Pace']-a[k])
        ci={key:estimate(v) for key,v in d.items()}
        main,total=decision(ci)
        cases[k]=dict(ci=ci,decision=main,deployment=total)
    return cases
