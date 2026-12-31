"""F546. Matched log-score comparisons, timing and prespecified verdicts."""
import numpy as np


def bootstrap(shards,table):
    rng = np.random.default_rng(5462)
    draw = np.zeros((5000,len(table)))
    for k in np.unique(shards):
        ix = np.flatnonzero(shards == k)
        for i in range(0,5000,250):
            sel = ix[rng.integers(len(ix),size=(250,len(ix)))]
            for j,x in enumerate(table.values()):
                draw[i:i+250,j] += x[sel].sum(1)
    bounds = np.percentile(draw/len(shards),[2.5,97.5],axis=0)
    return {k:[float(v.mean()),*ci.tolist()] for (k,v),ci in zip(table.items(),bounds.T,strict=True)}


def drift(ref,candidate):
    previous,actual = ref['w'],candidate['w']
    error = abs(candidate['observed']-ref['observed'])
    return dict(changed=int((actual[:,1:].argmax(1) != previous[:,1:].argmax(1)).sum()),
                price=float(error.mean()),largest=float(error.max()),
                weight=float(abs(previous[:,0]-actual[:,0]).mean()),
                max_weight=float(abs(previous[:,0]-actual[:,0]).max()))


def summary(values):
    gain = values.mean(2)
    harmed = values.sum(2)<0
    result = dict(balanced=float(gain.mean()))
    for j,k in enumerate(('present','missing')):
        loss = np.maximum(-values[j].sum(1),0.)
        result[k] = dict(saved=float(gain[j].mean()),first=float(values[j,:,0].mean()),
                         harmed=int(harmed[j].sum()),lost=float(loss.sum()),worst=float(loss.max()))
    return result


def report(a,traces,controls):
    ix = a['pairs']
    all_costs = {**{k:v['cost'] for k,v in traces.items()},**controls}
    differences = {k:(a['suffix']-v)[ix] for k,v in all_costs.items()}
    gains = {k:d.mean(2) for k,d in differences.items()}
    base,x = gains['Three'],gains['Shared']
    tests = dict(present=x[0],missing=x[1],balanced=x.mean(0),
                 present90=x[0]-.90*base[0],balanced90=(x-.90*base).mean(0),
                 extra=base[1]-x[1],harm=(x[1]<0).astype('f8')-(base[1]<0))
    for k,z in gains.items():
        if k not in ('Recent','Shared'):
            tests['vs_'+k] = (x-z).mean(0)
    return dict(arms={k:summary(v) for k,v in differences.items()},
                baseline=float(a['suffix'].mean()),stories=len(ix[0]),
                effects=bootstrap(a['shard'][ix[0]],tests),
                drift={k:drift(traces['Three'],traces[k]) for k in ('Quick','Shared','Tail')})


def outcome(ok,confident):
    return 'negative' if not ok else 'success' if confident else 'inconclusive'


def decision(arms,effects,times):
    a,b = arms['Shared'],arms['Three']
    y = b['present']['saved']
    quality = outcome(
        min(y,b['balanced'])>0 and a['balanced'] >= .95*b['balanced'] and
        a['present']['saved'] >= .95*y and effects['vs_Exchange'][0]>0,
        min(effects[k][1] for k in ('present90','balanced90','vs_Exchange'))>0)
    safety = outcome(effects['extra'][0] <= .001 and effects['harm'][0] <= .02,
                     effects['extra'][2] < .002)
    ratios = times['Shared']
    time = outcome(ratios['reader']['ratio'] <= .85 and ratios['total']['ratio'] < 1.,True)
    parts = (quality,safety,time)
    return dict(quality=quality,safety=safety,speed=time,
                decision=outcome('negative' not in parts,'inconclusive' not in parts))
