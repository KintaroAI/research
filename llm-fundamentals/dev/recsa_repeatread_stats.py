"""F549. Bootstrap the two original quality tests over complete arrival streams."""
import numpy as np
from recsa_sharedprice_stats import summary,drift,outcome


def draws():
    rng = np.random.default_rng(5491)
    return np.column_stack([rng.integers(12,size=(5000,12))+shift for shift in (0,12)])


def interval(labels,sample):
    block = labels.reshape(24,128).mean(1)
    return [float(block.mean()),*np.percentile(block[sample].mean(1),[2.5,97.5]).tolist()]


def measure(panel,traces,controls):
    ix = panel['pairs']
    costs = {**{k:z['cost'] for k,z in traces.items()},**controls}
    repeated = traces['Pointer']['copy'][ix]>0
    assert repeated.shape == (2,3072,32)
    assert repeated.any() and not repeated.all()
    change = {k:(panel['recent']-v)[ix] for k,v in costs.items()}
    arms = {}
    for k,d in change.items():
        arms[k] = summary(d)
        for i,label in enumerate(('present','missing')):
            mask = repeated[i]
            arms[k][label].update(repeated=int(mask.sum()),copyable=float(d[i][mask].mean()),
                                  other=float(d[i][~mask].mean()))
    gains = {k:d.mean(2) for k,d in change.items()}
    x,b,p = gains['Shared'],gains['Three'],gains['Pointer']
    effects = dict(present90=x[0]-.90*b[0],balanced90=(x-.90*b).mean(0),
                   extra=b[1]-x[1],harm=(x[1]<0)*1.-(b[1]<0),missing=x[1],
                   saved=x.mean(0),exchange=(x-gains['Exchange']).mean(0),
                   three=(x-b).mean(0),quick=(x-gains['Quick']).mean(0),
                   pointer=(x-p).mean(0),tail=(x-gains['TailPrior']).mean(0),
                   present_pointer=p[0],missing_pointer=p[1],balanced_pointer=p.mean(0),
                   count=(p-gains['Count']).mean(0),wrong=(p-gains['Wrong']).mean(0))
    sample = draws()
    intervals = {k:interval(v,sample) for k,v in effects.items()}
    comparison = {k:drift(traces['Three'],traces[k]) for k in ('Shared','Tail','Quick')}
    metrics = dict(arms=arms,effects=intervals,drift=comparison,
                   hits=int((panel['source']>0).sum()),baseline=float(panel['recent'].mean()))
    return dict(**metrics,**decision(arms,intervals)),gains


def contrasts(cases):
    sample = draws()
    a,b = cases['RareKeys'],cases['Even']
    return {k:interval((a[k]-b[k]).mean(0),sample) for k in ('Shared','Pointer','Three')}


def decision(rows,ci):
    b = rows['Three']
    y = b['present']['saved']
    x = rows['Shared']
    base = min(y,b['balanced'])>0
    quality = outcome(base and x['present']['saved'] >= .95*y and
                      x['balanced'] >= .95*b['balanced'] and ci['exchange'][0]>0,
                      min(ci[k][1] for k in ('exchange','balanced90','present90'))>0)
    safety = outcome(ci['extra'][0]<=.001 and ci['harm'][0]<=.02,ci['extra'][2]<.002)
    shared = outcome('negative' not in (quality,safety),'inconclusive' not in (quality,safety))
    better = outcome(ci['three'][0]>0,ci['three'][1]>0)
    ok = b['balanced']>0 and rows['Pointer']['balanced']>=.60*b['balanced']
    ok &= min(ci[k][0] for k in ('count','wrong'))>=.003
    ok &= ci['present_pointer'][0]>=.010 and ci['missing_pointer'][0]>=-.003
    clear = min(ci[k][1] for k in ('count','wrong','balanced_pointer'))>0
    pointer = outcome(ok,clear and ci['missing_pointer'][1]>=-.003)
    return dict(shared=shared,pointer=pointer,quality=quality,safety=safety,improved=better,
                decision=outcome('negative' not in (shared,pointer),'inconclusive' not in (shared,pointer)))
