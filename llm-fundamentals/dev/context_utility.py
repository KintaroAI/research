"""F287. Frozen defaults and paired likelihood comparisons."""
from functools import lru_cache
import numpy as np
from repair_wire import pack14,take14

N = 2048
PRIMARY = 'Hybrid8tail'


def tails(x,k):
    assert x.shape[1]==64 and 1<=k<=64 and x.max()<10000 and x.min()>=0
    blob = [pack14(row[-k:]) for row in x]
    assert all(len(b)==(k*14+7)//8 for b in blob)
    z = np.asarray([take14(b,k) for b in blob],dtype='<u2')
    np.testing.assert_array_equal(z,x[:,-k:])
    return z,np.frombuffer(b''.join(blob),dtype='u1').reshape(len(x),-1)


def matched(width):
    return 'Last'+str(min(64,width*8//14))


def contexts(ids,readers):
    widths = {key:len(row[0][0]) for key,row in readers.items()}
    need = {1,8,16,32,64}|{min(64,(v+k)*8//14) for v in widths.values() for k in (0,14)}
    c,w,archive = {},{},{}
    for k in sorted(need):
        tag = 'Last'+str(k)
        c[tag],archive[tag] = tails(ids,k)
        w[tag] = archive[tag].shape[1]
    def replace(x):
        return np.column_stack((x[:,:56],c['Last8']))
    def donor(y):
        return np.roll(y,len(y)//2,axis=0)
    c['Other'] = donor(ids)
    c['Other8tail'] = replace(c['Other'])
    for k,(wire,pred,_) in readers.items():
        c[k],w[k] = pred,widths[k]
        c[k+'8tail'],w[k+'8tail'] = replace(pred),widths[k]+14
        if k=='Hybrid':
            c['Swapped8tail'] = replace(donor(pred))
    return c,w,archive


@lru_cache(maxsize=1)
def resample(n):
    draws = np.random.default_rng(2871).integers(0,n,(5000,n))
    return np.stack([np.bincount(x,minlength=n) for x in draws]).astype('f8')/n


def gap(row):
    assert row.ndim==1
    return dict(delta=float(row.mean()),ci95=np.quantile(resample(len(row))@row,[.025,.975]).tolist())


def summary(costs,preds,targets,widths):
    full = 'Last64'
    results = {}
    for k,raw in costs.items():
        pred = preds[k]
        def point(z,v,x,y):
            return dict(bits=float(z.mean()),accuracy=float((v==x).mean()),agreement=float((v==y).mean()))
        comparisons = {full:None}
        if k in widths:
            comparisons[matched(widths[k])] = None
        if k.endswith('8tail'):
            comparisons.update(Last8=None)
            if k[:-5] in costs:
                comparisons[k[:-5]] = None
        if k==PRIMARY:
            comparisons['Swapped8tail'] = None
        for ref in comparisons:
            diff = raw-costs[ref]
            comparisons[ref] = dict(first=gap(diff[:,0]),mean=gap(diff.mean(axis=1)))
        results[k] = dict(mean=point(raw,pred,targets,preds[full]),
                          first=point(raw[:,0],pred[:,0],targets[:,0],preds[full][:,0]),
                          positions=raw.mean(0).tolist(),width=widths.get(k),against=comparisons)
    base = results[PRIMARY]['against']
    gates = {k:base[k]['mean']['ci95'][1]<(0.05 if k==full else 0.)
             for k in ('Last8','Hybrid','Swapped8tail',full)}
    ok = all(gates.values())
    return dict(arms=results,checks=gates,decision='success' if ok else 'negative',
                efficient=ok and base['Last62']['mean']['ci95'][1]<0)
