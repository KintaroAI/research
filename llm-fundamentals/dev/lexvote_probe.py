"""F472. Do rescued second places improve the next 32 predictions?"""
import numpy as np

from depthbudget_index import BLOCK,STOPS
from depthbudget_probe import PANELS,SIZES
from lexvote_index import ARMS
from pageclose_probe import compare,interval

eq = np.testing.assert_array_equal


def position(short,source):
    hit = short==source[:,None]
    assert (hit.sum(1)<=1).all()
    return np.where(hit.any(1),hit.argmax(1)+1,0).astype('i1')


def pair(banks,orig,wave):
    y = np.concatenate([r['source'] for r in banks])
    ids = np.concatenate([r['asked'] for r in banks])
    order = np.lexsort((ids,y<0)).reshape(2,-1)
    eq(ids[order[0]],ids[order[1]])
    assert (y[order[0]]>=0).all() and (y[order[1]]<0).all()
    order = order[:,y[order[0]]<wave*BLOCK]
    table = {k:np.concatenate([r[k] for r in banks])[order] for k in banks[0]}
    for name,v in table.items():
        if name in orig and (name.startswith('Even') or '-' not in name):
            eq(v,orig[name],strict=True)
    if wave==64:
        table['Static'] = orig['Static']
    place = table['place']
    assert not place[1].any()
    for arm in ARMS:
        slot = table[arm+'-slot']
        assert slot.min()>=2 and slot.max()<=16
        eq(table[arm+'-covered'],(place==1)|(place==slot))
        assert not (table[arm+'-won']&~table[arm+'-covered']).any()
        eq(table[arm+'-reached'],table['Even-reached'])
    return table


def summary(z,k,take):
    def get(arm,field):
        return z[arm+'-'+field][0,take]
    hit,chosen = get(k,'covered'),get(k,'won')
    orig,winner = get('Even','covered'),get('Even','won')
    accepted = z[k+'-accepted'][:,take]
    slots = z[k+'-slot'][:,take]
    place = z['place'][0,take]
    return dict(n=int(take.sum()),reached=int(get(k,'reached').sum()),short=int((place>0).sum()),
                first=int((place==1).sum()),second=int((hit&(place>1)).sum()),
                covered=int(hit.sum()),chosen=int(chosen.sum()),
                gains=int((hit&~orig).sum()),losses=int((~hit&orig).sum()),
                wins=int((chosen&~winner).sum()),displaced=int((~chosen&winner).sum()),
                accepted=accepted.sum(1).tolist(),changed=(slots!=2).sum(1).tolist(),
                history=np.bincount(place,minlength=17).tolist(),
                present=float(z[k][0,take].mean()),missing=float(z[k][1,take].mean()))


def assess(z,p,wave):
    n = z['source'].shape[1]
    all_rows = np.ones(n,bool)
    newest = z['source'][0]>=(wave-4)*BLOCK
    assert newest.any() and (~newest).any()
    ci = interval(n,wave+(4720 if p=='F460' else 4820))
    result = {}
    for k in ARMS:
        r = dict(all=summary(z,k,all_rows),latest=summary(z,k,newest),
                 even=compare(z,k,'Even',ci))
        if wave==64:
            base = float(z['Static'][0].mean())
            assert base>=.01
            r.update(static=base,kept=r['all']['present']/base)
        if k=='Blend':
            r['shift'] = compare(z,k,'Shift',ci)
        result[k] = r
    return result


def decision(tables):
    cases = [tables[p]['64']['Blend'] for p in PANELS]
    for r in cases:
        even = r['even']
        if (min(even['delta'][0],r['shift']['delta'][0])<=0 or even['coverage'][0]<-.02
                or min(even['missing'][0],even['relative'][0])<=-.001):
            return 'negative'
    for r in cases:
        even = r['even']
        if even['coverage'][1]<-.05 or min(even['missing'][1],even['relative'][1])<=-.001:
            return 'inconclusive'
    if min(cases[0][k]['delta'][1] for k in ('even','shift'))<=0:
        return 'inconclusive'
    return 'success'


def clock(times):
    # Report wall time for extending a bank and looking up each prefix.
    # The latter includes padded copies for every query, on both banks.
    results = {}
    for panel,runs in times.items():
        d = results[panel] = {}
        for wave in ('56','64'):
            rows = [t[wave] for t in runs]
            d[wave] = dict(extend=[r['extend'] for r in rows],
                           lookup=sum(r['lookup'] for r in rows),
                           sort=sum(r['sort'] for r in rows),
                           choose={k:sum(r[k] for r in rows) for k in ARMS})
    return results
