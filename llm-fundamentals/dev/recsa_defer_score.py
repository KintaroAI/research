"""F575. Separate opportunity reductions from improvements to forecasts."""
import numpy as np
from recsa_defer_data import TRIPLE,NAMES
from recsa_phase_score import crop
from recsa_tape_score import intervals


def process(tag,raw,end):
    rows={}
    stats={}
    def zone(x):
        return crop(x,end-128) if tag in TRIPLE else x
    for key in ('Anchor',*NAMES):
        cost=zone(raw[key])
        rows[key]=cost.mean(1)
        stats[key]=dict(cost=float(cost.mean()))
        if key=='Anchor':
            continue
        calls=raw[key+'Calls']
        rows[key+'Calls']=calls.sum(1)
        saved=zone(raw['Anchor'])-cost
        loss=(raw[key]-raw['Anchor']).cumsum(1)
        assert loss.max()<=-np.log2(.95)+1.e-8
        stats[key].update(peak=float(-saved.min()),worst=float(-saved.sum(1).min()),
                          calls=int(calls.sum()),blocks=int(calls.size),
                          coverage=float(zone(calls.repeat(32,1)).mean()),
                          comparisons=int(calls.sum())*126)
    return stats,rows


def classify(entries):
    if any(row[0]<0 for row in entries):
        return 'negative'
    return 'success' if all(row[1]>=0 for row in entries) else 'inconclusive'


def score(rows):
    a,b,c=(rows[k] for k in TRIPLE)
    n=len(a['Anchor'])
    idx=np.random.default_rng(5751).integers(n,size=(5000,n),dtype='i4')
    cases={}
    for k in NAMES:
        def gain(x):
            return x['Never']-x[k]
        def margin(x):
            return gain(x)-.8*(x['Never']-x['Original'])
        d=dict(gain=gain(a),specific=gain(a)-gain(b),margin=margin(a),
               net=margin(a)-margin(b),pace=a['Pace']-a[k],intact=c['Anchor']-c[k],
               removed=b['Anchor']-b[k],over=a['Anchor']-a[k])
        ci={key:[float(x.mean()),*np.percentile(x[idx].mean(1),[2.5,97.5]).tolist()]
            for key,x in d.items()}
        gates=[ci['margin'],ci['net'],np.array(ci['intact'])+.002,np.array(ci['removed'])+.002]
        for tag in ('Stories','Plays'):
            t=rows[tag]
            diff=dict(gain=t['Anchor']-t[k],passage=gain(t),
                      calls=.25*t['OriginalCalls']-t[k+'Calls'],pace=t['Pace']-t[k])
            ci[tag]=intervals(tag,diff)
            gates.append(np.array(ci[tag]['gain'])+.00015)
        gates.append(ci['Stories']['calls'])
        cases[k]=dict(ci=ci,decision=classify(gates),strict=classify(gates+[ci['Plays']['calls']]))
    return cases
