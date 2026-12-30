"""F286. Reuse F278 directions, fractional ties and episode-level paired draws."""
from pathlib import Path
import numpy as np

import bridge_probe
import synopsis_gallery as gallery
import keyrate_codec as codec

SPEC = Path(__file__).resolve().parent.parent/'tasks/00274-subword-keyrate.json'
ARMS = ('Synopsis','Next')
SPLITS = ('hard','random')
METHODS = ('Fit','Sample','Sketch')


def occupancy(ids,bins):
    """One row per field in a code. Entropies are marginal, not joint rates."""
    counts = np.stack([np.bincount(c,minlength=bins) for c in ids.T])
    assert counts.shape==(ids.shape[1],bins)
    p = counts/len(ids)
    h = -(p*np.log2(np.where(p>0,p,1.))).sum(1)
    used = (counts>0).sum(1)
    return dict(mean_used=float(used.mean()),minimum_used=int(used.min()),
                max_share=float(p.max()),mean_bits=float(h.mean()),minimum_bits=float(h.min()),
                constant=int((used==1).sum()))


def describe(wire,x,symbols=None):
    key = wire.view('V'+str(wire.shape[1]))
    _,counts = np.unique(key,return_counts=True)
    top = float(counts.max()/len(wire))
    variance = float(x.var(axis=0,dtype='f8').sum())
    info = dict(n=len(x),unique=len(counts),top=top,variance=variance,
                collapsed=variance<.001 or top>.05)
    if symbols is not None:
        info['occupancy'] = occupancy(symbols,2 if symbols.shape[1]==wire.shape[1]*8 else 4096)
    return info


def matrix(q,p):
    assert q.shape==p.shape
    z = q.reshape(len(q)//4,4,-1) @ p.reshape(len(p)//4,4,-1).transpose(0,2,1)
    assert np.isfinite(z).all()
    return z


def correlation(a,b):
    x,y = [z-z.mean((1,2),keepdims=True) for z in (a,b)]
    denom = np.sqrt((x*x).sum()*(y*y).sum())
    return float((x*y).sum()/denom) if denom>0 else 0.


def agreement(sim,raw,labels):
    a,b = [dict(bridge_probe.choices(m,labels)) for m in (sim,raw)]
    result = {}
    for k in a:
        score = np.minimum(a[k],b[k]).sum(3)
        result[k] = float(score.mean())
        if k=='two' and labels['exact'].any():
            flag = labels['exact']
            reverse = np.take_along_axis(flag,labels['truth'].argsort(1),axis=1)
            result['exact_two'] = float(score[np.stack([flag,reverse],axis=1)].mean())
    return result


def record(sim,raw,labels,stats):
    return dict(score=gallery.evaluate(sim,labels),correlation=correlation(sim,raw),
                agreement=agreement(sim,raw,labels),spread=stats)


def costs(width,book,projection):
    """Fixed-width storage. This table counts the collection of passages only."""
    assert width in (3,12,48,1024) and book in (0,4096*512*2)
    return dict(bytes_per_key=width,dictionary=book,projection=projection,centers=8192,
                passage_bytes=width*2560,query_bytes=width*2560,
                index=book+width*2560,million=book+width*10**6,
                break_even=book//(1024-width)+1 if width<1024 else None)


def gate(test,raw):
    hard = test['hard']
    def strong(row):
        z = row['score']['two']
        return (z['estimate']>.60 and min(z['forward'],z['backward'])>.5 and
                not any(v['collapsed'] for v in row['spread'].values()))
    checks = dict(raw=strong(raw['hard']),useful=strong(hard))
    for split,k in [('hard','two'),('random','four')]:
        checks[split+'_retained'] = test[split]['paired']['Raw'][k]['ci95'][0]>-.05
        checks[split+'_similar'] = test[split]['correlation']>=.8
    return checks


def finish(views,lexical):
    checks,passed = {},[]
    for name,row in views.items():
        for split,r in row.items():
            comparisons = {'trigram':lexical[split]['trigram']}
            if name!='Raw':
                comparisons['Raw'] = views['Raw'][split]['score']
            if name.startswith('Fit'):
                for method in ('Sample','Sketch'):
                    comparisons[method] = views[method+name[3:]][split]['score']
            r['paired'] = {k:gallery.paired(r['score'],v) for k,v in comparisons.items()}
    for m in codec.GROUPS:
        name = 'Fit'+str(12*m)
        checks[name] = gate(views[name],views['Raw'])
        if all(checks[name].values()):
            passed.append(12*m)
    return dict(checks=checks,passed=passed,shortest=min(passed,default=None))
