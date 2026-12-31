"""F455. Pair predictions by story and separate exposure, coverage and winning."""
import numpy as np

import runfair_tree as tree
import runstream_probe as prior
import runstream_tree as rt

eq = np.testing.assert_array_equal
CANDIDATES = ('Fair','Catch','Pages','FairAlign')
OWNER = {name:name for name in tree.BASE}|{v:k for k,v in tree.FAIR.items()}


def pair(records,expected,stop):
    ids = np.concatenate([r['asked'] for r in records])
    source = np.concatenate([r['source'] for r in records])
    order = np.lexsort((ids,source<0)).reshape(2,-1)
    eq(ids[order],np.tile(expected,(2,1)))
    assert (source[order[0]]>=0).all() and (source[order[1]]<0).all()
    # Determine the eligible pair from the write offsets only after scoring.
    order = order[:,source[order[0]]<stop]
    assert order.shape==(2,1211 if stop==tree.STOPS[0] else 1396)
    paired = {k:np.concatenate([r[k] for r in records])[order] for k in records[0]}
    for k in ('located','recent'):
        eq(paired[k][0],paired[k][1])
    for name in tree.ARMS:
        assert not paired[name+'-reached'][1].any()
        assert not (paired[name+'-won'] & ~paired[name+'-covered']).any()
        assert not (paired[name+'-covered'] & ~paired[name+'-reached']).any()
    return paired


def ledger(traces,stop):
    results = {}
    for name,record in traces.items():
        ledger = record['ledger'][:stop//rt.BLOCK]
        totals = prior.work(name,ledger)
        totals['reference'] = int(traces['Log']['ledger'][:len(ledger),9].sum())
        totals.pop('reset')
        results[name] = totals
    return results


def stats(table,arm,stop):
    aliases = {'all':0,'old':-1,'new':1}
    y = table['source'][0]
    recent = y>=stop-4*rt.BLOCK
    groups = {}
    for k,part in aliases.items():
        take = (recent if part==1 else ~recent) if part else np.ones(len(y),bool)
        a = table[arm+'-covered'][0,take]
        b = table['Log-covered'][0,take]
        x = table[arm+'-won'][0,take]
        f = table['Log-won'][0,take]
        groups[k] = dict(n=int(take.sum()),reached=int(table[arm+'-reached'][0,take].sum()),
                         covered=int(a.sum()),winner=int(x.sum()),gained=int((a&~b).sum()),
                         lost=int((~a&b).sum()),won=int((x&~f).sum()),gave=int((~x&f).sum()),
                         present=float(table[arm][0,take].mean()),
                         missing=float(table[arm][1,take].mean()))
    visits = table[arm+'-slots']
    return dict(**groups,empty=int((visits==0).sum()),exposure=float(visits.mean()))


def summarize(table,cost,stop):
    complete = stop==rt.SIZE
    reference = 'Static' if complete else 'Log'
    x = table[reference]
    n = x.shape[1]
    rng = np.random.default_rng(4551 if complete else 4552)
    freq = np.array([np.bincount(rng.integers(n,size=n),minlength=n)
                     for _ in range(5000)],dtype='f8')
    def ci(z):
        return [float(z.mean()),*np.percentile(freq@z/n,[2.5,97.5]).tolist()]
    results = {}
    for name in (*tree.ARMS,'Static') if complete else tree.ARMS:
        y = table[name]
        r = stats(table,name,stop)
        r.update(present=ci(y[0]),delta=ci(y[0]-x[0]),missing=ci(y[1]),relative=ci(y[1]-x[1]),
                 coverage=ci(table[name+'-covered'][0].astype(float)-table[reference+'-covered'][0]),
                 overLog=ci(y[0]-table['Log'][0]),retained=float(y[0].mean()/x[0].mean()))
        if complete and name in CANDIDATES:
            work = cost[OWNER[name]]
            cheap = 4*work['dots']<=work['reference']
            r.update(keep95=ci(y[0]-.95*x[0]),keep90=ci(y[0]-.90*x[0]),cheap=cheap)
            r['verdict'] = prior.decide(r,cheap)
        results[name] = r
    return dict(effects=results,work=cost,comparison=reference,
                dots=sum(rt.budget(stop)),positions=1302)


def timing(archive):
    def spread(values):
        return [float(min(values)),float(np.median(values)),float(max(values))]
    rows = {}
    for name in tree.ARMS:
        samples = [turn[OWNER[name]] for bank in archive for turn in bank]
        assert len(samples)==6
        ws = [t['times'] for t in samples]
        rows[name] = dict(build=spread([t['initial']+sum(t['times']) for t in samples]),
                          worst=spread([max(w) for w in ws]),typical=spread([np.median(w) for w in ws]),
                          search={str(n):spread([t['queries'][str(n)][name] for t in samples])
                                  for n in tree.STOPS})
    return rows
