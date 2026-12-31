"""F460. Track exactly the same arrivals over four paired checkpoints."""
import numpy as np

import pageclose_panel as panel
import runstream_tree as rt
import runstream_probe as base

eq = np.testing.assert_array_equal
BLOCK = panel.BLOCK


def note(rows,name,record,reads,common,wave):
    label = name+'-'
    y = rows['source']
    hit = rows[label+'won'] = record['winner']==y
    eq(reads[label+'full'][hit],common['located'][hit])
    rows[name] = (common['recent']-reads[label+'mix']).mean(1)
    rows[label+'covered'] = (record['final']==y[:,None]).any(1)
    rows[label+'reached'] = (record['visited']==y[:,None]).any(1)
    rows[label+'accepted'] = record['accepted']
    rows[label+'slots'] = (record['visited']>=(wave-4)*BLOCK).sum(1)


def pair(records,data,wave):
    ids = np.concatenate([r['asked'] for r in records])
    y = np.concatenate([r['source'] for r in records])
    order = np.lexsort((ids,y<0)).reshape(2,-1)
    eq(ids[order],np.tile(np.arange(len(data['selected'])),(2,1)))
    assert (y[order][0]>=0).all() and (y[order][1]<0).all()
    order = order[:,y[order[0]]<wave*BLOCK]
    z = {k:np.concatenate([r[k] for r in records])[order] for k in records[0]}
    z['whole'] = data['new'][z['asked']]
    eq(z['recent'][0],z['recent'][1])
    eq(z['located'][0],z['located'][1])
    return z


def usage(ledger,reset):
    result = {}
    for k,records in ledger.items():
        r = base.work(k,records)
        del r['reset']
        r['reference'] = reset
        result[k] = r
    return result


def timings(record):
    def span(x):
        return [float(min(x)),float(np.median(x)),float(max(x))]
    out = {}
    for name in (*panel.ARMS,'Static'):
        a = [t[name] for bank in record for t in bank]
        assert len(a)==6
        out[name] = dict(total=span([t['initial']+sum(t['build']) for t in a]),
                         peak=span([max(t['build']) for t in a]),
                         queries={k:span([t['query'][k] for t in a]) for k in a[0]['query']})
    return out


def interval(n,seed):
    rng = np.random.default_rng(seed)
    freq = np.array([np.bincount(rng.integers(n,size=n),minlength=n)
                     for _ in range(5000)],dtype='f8')
    def ci(x):
        assert x.shape==(n,) and np.isfinite(x).all()
        return [float(x.mean()),*np.percentile(freq@x/n,[2.5,97.5]).tolist()]
    return ci


def compare(z,a,b,ci):
    diff = z[a]-z[b]
    return dict(delta=ci(diff[0]),missing=ci(z[a][1]),relative=ci(diff[1]),
                present=ci(z[a][0]),coverage=ci(z[a+'-covered'][0].astype(float)-z[b+'-covered'][0]))


def subset(z,k,take):
    present,missing = z[k][:,take]
    reached = z[k+'-reached'][0,take]
    covered = z[k+'-covered'][0,take]
    winner = z[k+'-won'][0,take]
    other = z['Pages-covered'][0,take]
    return dict(n=len(present),reached=int(reached.sum()),final=int(covered.sum()),
                winner=int(winner.sum()),present=float(present.mean()),missing=float(missing.mean()),
                gained=int((covered&~other).sum()),lost=int((~covered&other).sum()))


def decision(local):
    a,b,c = local['affected'],local['earlier'],local['all']
    if (a['coverage'][0]<.05 or a['delta'][0]<=0 or b['coverage'][0]<-.02 or
            min(c['missing'][0],c['relative'][0])<=-.001):
        return 'negative'
    if (min(a['coverage'][1],a['delta'][1])<=0 or b['coverage'][1]<-.05 or
            min(c['missing'][1],c['relative'][1])<=-.001):
        return 'inconclusive'
    return 'success'


def boundary(z,wave,work):
    address = z['source'][0]//BLOCK
    all_rows = np.ones(len(address),bool)
    ci = interval(len(address),4600+wave)
    slices = dict(all=all_rows,latest=address>=wave-4,first=(address>=48)&(address<52),
                  previous=address<48,whole=z['whole'][0],affected=(address>=48)&(address<56))
    result = {}
    arms = (*panel.ARMS,'Static') if wave==64 else panel.ARMS
    for k in arms:
        part = {name:subset(z,k,take) for name,take in slices.items()}
        slots = z[k+'-slots']
        part.update(stats=compare(z,k,'Pages',ci),exposure=float(slots.mean()),
                    empty=int((slots==0).sum()))
        result[k] = part
    record = dict(arms=result,dots=sum(rt.budget(wave*BLOCK)),positions=1302)
    if wave==56:
        local = dict(all=result['Half']['stats'])
        for tag,slice_name,seed in [('affected','affected',4657),('earlier','previous',4658)]:
            use = slices[slice_name]
            local[tag] = compare({k:v[:,use] for k,v in z.items()},'Half','Pages',interval(int(use.sum()),seed))
        local['verdict'] = decision(local)
        record['local'] = local
    if wave==64:
        d = compare(z,'Cap','Static',ci)
        x,y = z['Cap'][0],z['Static'][0]
        d.update(keep95=ci(x-.95*y),keep90=ci(x-.90*y),static=ci(y))
        good = d['static'][0]>=.01 and d['static'][1]>0
        cheap = work['Cap']['dots']*4<=work['Cap']['reference'] and work['Cap']['dots']<work['Catch']['dots']
        d.update(qualified=good,cheap=cheap,
                 verdict=base.decide(d,cheap) if good else 'inconclusive')
        record['transfer'] = d
    return record
