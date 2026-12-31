"""F567. Circular intervals for contiguous text with partly overlapping banks."""
import numpy as np

ARMS=('Local512','Local96','Local32','Local','Tree','History','Always','Equal','Displaced','Adjacent')
TESTS=dict(value=dict(gain=.001,displaced=.0005,adjacent=.0005),
           safety=dict(safe=-.005),budget=dict(skips=.4))


def verdict(d,tests):
    if any(d[k][0]<v for k,v in tests.items()):
        return 'negative'
    for k,v in tests.items():
        if d[k][1]<(v if k in ('skips','safe') else 0.) or (k not in ('safe','skips') and d[k][1]==0):
            return 'inconclusive'
    return 'success'


def intervals(tag,d):
    rng=np.random.default_rng(5671 if tag=='Stories' else 5672)
    n=len(d['gain'])
    assert n%64==0
    idx=rng.integers(n,size=(5000,n//64),dtype='i4')
    def interval(y):
        extended=np.r_[0.,y,y[:63]].cumsum()
        means=(extended[64:]-extended[:-64])/64
        assert len(means)==n
        return [float(y.mean()),*np.percentile(means[idx].mean(1),[2.5,97.5]).tolist()]
    return {k:interval(v) for k,v in d.items()}


def measures(tag,r,size):
    table={}
    for k in ARMS:
        extra=r[k]-r['Local']
        table[k]=dict(cost=float(r[k].mean()),bpb=float(r[k].sum()/size),
                      gain=float(-extra.mean()),harmed=int((extra.sum(1)>1.e-9).sum()),
                      peak=float(extra.max()),vs512=float((r['Local512']-r[k]).mean()))
    for k in ('History','Always','Equal','Displaced','Adjacent'):
        calls=r.get(k+'_calls',r['History_calls'])
        assert (r[k]-r['Local512']).mean(1).max()<.005
        table[k]['calls']=int(calls.sum())
    def delta(k):
        return (r[k]-r['History']).reshape(-1,512).mean(1)
    d=dict(gain=delta('Local'),safe=delta('Local512'),displaced=delta('Displaced'),
           adjacent=delta('Adjacent'),skips=1-r['History_calls'].reshape(-1,16).mean(1),
           always=delta('Local')-delta('Always'),equal=delta('Local')-delta('Equal'))
    ci=intervals(tag,d)
    return dict(table=table,ci=ci,decisions={k:verdict(ci,v) for k,v in TESTS.items()},
                work=int(r['work'].sum()),keys=len(r['work'])*1024)
