"""F582. Recognize a return from local predictions already scored on the last 32 IDs."""
import numpy as np
from recsa_defer_data import release
from recsa_selective_gate import fit,evaluate

RULES = ('Detect','Peak','Total','Suffix20')
eq = np.testing.assert_array_equal


def preceding(r):
    def previous(long,initial):
        z = r[long].reshape(-1,16,32)
        return np.concatenate((r[initial][::4,None],z[:,:-1]),axis=1).reshape(-1,32)
    return previous('Local512','V512'),previous('Local96','V96'),previous('Local32','V96')


def features(x,y,z):
    vals = []
    for c in (x,y,z,x-y,x-z,y-z):
        for width in (4,8,16,32):
            v = c[:,-width:]
            vals.extend((v.mean(1),v.std(1),v.max(1),v.min(1)))
        vals.append(c[:,::-1].cumsum(1).max(1))
    ans = np.column_stack(vals)
    assert np.isfinite(ans).all() and ans.shape==(len(x),102)
    return ans


def allowed(r):
    raw = release(r['Local'],r['Local512'],r['History_calls'])
    return raw['Original'],raw['Four']


def masks(tag,r):
    old,four = allowed(r)
    eq(old,r['original'])
    eq(four,r['four'])
    fitrows = old & ~four
    labels = np.zeros_like(old)
    if tag=='Stories':
        fitrows[992:] = False
    if tag=='Interrupted':
        at = r['end']-r['left']
        age = 32*np.arange(16)-at[:,None]
        labels = (age>=0)&(age<128)
        eq(labels.sum(1),4)
    return fitrows,labels


def training(rows):
    counts = {}
    samples,targets = [],[]
    for tag in ('Interrupted','Intact','Stories'):
        r = rows[tag]
        fitrows,labels = masks(tag,r)
        signals = [v[fitrows.ravel()] for v in preceding(r)]
        samples.append(features(*signals))
        targets.append(labels[fitrows])
        counts[tag] = dict(n=int(fitrows.sum()),positive=int(targets[-1].sum()))
    x,y = np.vstack(samples),np.concatenate(targets)
    assert y.any() and not y.all()
    rule = fit(x,y/y.sum(),(~y)/(~y).sum())
    return rule,counts


def scores(r,rule):
    x,y,z = preceding(r)
    f = features(x,y,z)
    a = evaluate(rule,f)
    rows = dict(Detect=a,Peak=x.max(1),Total=x.sum(1),Suffix20=(x-y)[:,::-1].cumsum(1).max(1))
    return {k:q.reshape(-1,16) for k,q in rows.items()}


def cutoff(old,four,signal):
    assert np.all(~four|old)
    cap = int(old.sum())//5
    n = cap-int(four.sum())
    available = signal[old&~four]
    assert 0<=n<len(available)
    threshold = np.sort(available)[::-1][n]
    return float(threshold)


def calibrate(stories,rule):
    original,four = (v[1024:] for v in allowed(stories))
    meta = dict(original=int(original.sum()),four=int(four.sum()),limit=int(original.sum())//5)
    cut,used = {},{}
    for k,signal in scores(stories,rule).items():
        v = signal[1024:]
        cut[k] = cutoff(original,four,v)
        used[k] = int((four|(original&(v>cut[k]))).sum())
        assert meta['four']<=used[k]<=meta['limit']
    meta.update(threshold=cut,admitted=used)
    return meta


def deploy(r,rule,cuts):
    old,four = allowed(r)
    signals = scores(r,rule)
    calls = {k:four|(old&(z>cuts[k])) for k,z in signals.items()}
    assert all((~m|old).all() and (~four|m).all() for m in calls.values())
    return calls,signals
