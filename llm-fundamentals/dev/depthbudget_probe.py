"""F467. Keep both support conditions together when comparing beam schedules."""
import numpy as np

from depthbudget_index import STOPS,ARMS,BLOCK,schedule
from pageclose_probe import interval,compare
from runstream_probe import decide

eq = np.testing.assert_array_equal
PANELS = ('F460','F455')
ANCHORS = {'F460':'Cap','F455':'Catch'}
SIZES = {'F460':(1692,1920),'F455':(1211,1396)}
SEEDS = {'F460':4670,'F455':4770}


def pair(records,wave,truth,anchor):
    y = np.concatenate([r['source'] for r in records])
    ids = np.concatenate([r['asked'] for r in records])
    order = np.lexsort((ids,y<0)).reshape(2,-1)
    assert (y[order[0]]>=0).all() and (y[order[1]]==-1).all()
    eq(ids[order[0]],ids[order[1]])
    order = order[:,y[order[0]]<wave*BLOCK]
    z = {k:np.concatenate([r[k] for r in records])[order] for k in records[0]}
    for k in ('asked','source','recent','located'):
        eq(z[k],truth[k],strict=True)
    for k in ('recent','located'):
        eq(z[k][0],z[k][1])
    for k in ('','-won','-covered','-reached','-accepted','-slots'):
        eq(z['Even'+k],truth[anchor+k],strict=True)
        if wave==64:
            z['Static'+k] = truth['Static'+k]
    assert (z['rank'][0]>0).all() and not z['rank'][1].any()
    for arm in ARMS:
        eq(z[arm+'-lost']==14,z[arm+'-reached'])
        assert not (z[arm+'-covered']&~z[arm+'-reached']).any()
        assert not (z[arm+'-won']&~z[arm+'-covered']).any()
        assert not z[arm+'-lost'][1].any()
        assert not (z[arm+'-reached'][0]&(z['rank'][0]<=2)&~z[arm+'-covered'][0]).any()
    return z


def counts(t,arm,select):
    def a(label):
        return t[arm+'-'+label][0,select]
    covered,win = a('covered'),a('won')
    orig = t['Even-covered'][0,select]
    old = t['Even-won'][0,select]
    top = t['rank'][0,select]<=2
    result = dict(n=int(select.sum()),reached=int(a('reached').sum()),
                  covered=int(covered.sum()),chosen=int(win.sum()),exact=int(top.sum()),
                  missed=int((top&~covered).sum()),promoted=int((covered&~top).sum()),
                  gains=int((covered&~orig).sum()),losses=int((~covered&orig).sum()),
                  wins=int((win&~old).sum()),displaced=int((~win&old).sum()),
                  present=float(t[arm][0,select].mean()),missing=float(t[arm][1,select].mean()))
    if arm!='Static':
        result['depth'] = np.bincount(a('lost'),minlength=15)[7:14].tolist()
        result['exact_depth'] = np.bincount(a('lost')[top],minlength=15)[7:14].tolist()
        assert sum(result['depth'])==result['n']-result['reached']
        assert sum(result['exact_depth'])==result['missed']
    assert result['exact']-result['missed']+result['promoted']==result['covered']
    return result


def assess(panel,wave,z,padded):
    n = z['source'].shape[1]
    ci = interval(n,SEEDS[panel]+wave)
    latest = z['source'][0] >= (wave-4)*BLOCK
    assert latest.any() and (~latest).any()
    every = np.ones(n,bool)
    out = dict(padded=padded,scans=int(z['checks'].sum())+n*wave*BLOCK,arms={})
    arms = (*ARMS,'Static') if wave==64 else ARMS
    for arm in arms:
        stats = dict(all=counts(z,arm,every),latest=counts(z,arm,latest),
                     even=compare(z,arm,'Even',ci))
        if arm!='Static':
            stats['cost'] = schedule(wave,arm)
            if wave==64:
                d = compare(z,arm,'Static',ci)
                x,y = z[arm][0],z['Static'][0]
                d.update(keep95=ci(x-.95*y),keep90=ci(x-.90*y),static=ci(y))
                ok = d['static'][0]>=.01 and d['static'][1]>0
                d.update(qualified=ok,verdict=decide(d,True) if ok else 'inconclusive')
                stats['static'] = d
        out['arms'][arm] = stats
    return out


def verdict(rows):
    # First panel tests a positive lower bound, the second a positive point.
    for row in rows:
        if (row['delta'][0]<=0 or row['coverage'][0]<-.02 or
                min(row['missing'][0],row['relative'][0])<=-.001):
            return 'negative'
    if rows[0]['delta'][1]<=0:
        return 'inconclusive'
    if any(r['coverage'][1]<-.05 or min(r['missing'][1],r['relative'][1])<=-.001
           for r in rows):
        return 'inconclusive'
    return 'success'


def decisions(result):
    return {a:verdict([result[p]['64']['arms'][a]['even'] for p in PANELS])
            for a in ARMS[1:]}


def timing(series):
    def span(v):
        assert len(v)==6 and min(v)>0
        return [float(min(v)),float(np.median(v)),float(max(v))]
    return {p:{w:{k:span(banks[0][w][k]+banks[1][w][k])
                  for k in ARMS} for w in ('56','64')} for p,banks in series.items()}
