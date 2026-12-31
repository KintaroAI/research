"""F478. Paired support, stratified uncertainty and three distinct questions."""
import numpy as np

from lexbank_index import ARMS
from lexvote_probe import position
from pageclose_probe import compare
from runstream_probe import decide

eq = np.testing.assert_array_equal
TESTS = [('Literal',b) for b in ('Even','Shift','Rare','RareKeys')]+[
    ('Rare','Literal'),('RareKeys','Literal'),('Blend','Even')]


def record(asked,y,candidates,choices,reads):
    """Start after both banks have committed every price and finalist."""
    rows = dict(asked=asked,source=y,recent=reads['recent'].mean(1),
                located=reads['located'].mean(1))
    for k in ARMS:
        choice = choices[k]
        rare = k.startswith('Rare')
        short = candidates['pool'][:,:16] if rare else candidates['short']
        opened = candidates['pool'] if rare else candidates['visited']
        covered = (choice['final']==y[:,None]).any(1)
        reached = (y>=0)&(opened==y[:,None]).any(1)
        hit = choice['winner']==y
        eq(reads[k+'-full'][hit],reads['located'][hit],strict=True)
        rows[k] = (reads['recent']-reads[k+'-mix']).mean(1)
        slot = position(short,choice['final'][:,1])
        place = position(short,y)
        assert (slot>=2).all() and (slot<=16).all()
        assert not ((place>0)&~reached).any() and not (hit&~covered).any()
        eq(covered,(place==1)|(place==slot))
        for field,value in dict(covered=covered,reached=reached,won=hit,place=place,
                                slot=slot,accepted=choice['accepted']).items():
            rows[k+'-'+field] = value
    return rows


def pair(banks):
    y = np.concatenate([r['source'] for r in banks])
    ids = np.concatenate([r['asked'] for r in banks])
    order = np.lexsort((ids,y<0)).reshape(2,-1)
    z = {k:np.concatenate([r[k] for r in banks])[order] for k in banks[0]}
    assert (z['source'][0]>=0).all() and (z['source'][1]==-1).all()
    eq(z['asked'],np.tile(np.arange(len(ids)//2),(2,1)))
    for k in ('recent','located'):
        eq(z[k][0],z[k][1])
    return z


def interval(n):
    rng = np.random.default_rng(4780)
    assert n%2==0
    draws = rng.integers(n//2,size=(5000,2,n//2))
    counts = np.array([np.bincount(side,minlength=n//2) for sample in draws for side in sample],
                      'f8').reshape(5000,n)
    del draws

    def ci(x):
        assert x.shape==(n,) and np.isfinite(x).all()
        return [float(x.mean()),*np.percentile(counts@x/n,[2.5,97.5]).tolist()]
    return ci


def evidence(t,k,take):
    def values(field):
        return t[k+'-'+field][0,take]
    place = values('place')
    slots = values('slot')
    hits = values('won')
    covered = values('covered')
    assert not ((place==0)&covered).any()
    return dict(n=len(place),reached=int(values('reached').sum()),short=int((place>0).sum()),
                first=int((place==1).sum()),second=int((place==slots).sum()),
                finalists=int(covered.sum()),chosen=int(hits.sum()),
                accepted=t[k+'-accepted'][:,take].sum(1).tolist(),
                changed=(t[k+'-slot'][:,take]!=2).sum(1).tolist(),
                present=float(t[k][0,take].mean()),missing=float(t[k][1,take].mean()))


def contrast(t,k,b,ci):
    d = compare(t,k,b,ci)
    x,y = t[k][0],t[b][0]
    d['shards'] = (x-y).reshape(2,-1).mean(1).tolist()
    for field in ('covered','won'):
        a,c = t[k+'-'+field][0],t[b+'-'+field][0]
        d[field] = [int((a&~c).sum()),int((c&~a).sum())]
    if b=='Literal':
        d.update(keep95=ci(x-.95*y),keep90=ci(x-.90*y),
                 retained=float(x.mean()/y.mean()) if y.mean()!=0 else None)
    return d


def advantage(rows,controls,guards):
    gains = [rows['Literal_'+k] for k in controls]
    checks = [rows['Literal_'+k] for k in guards]
    if any(min(x['delta'][0],*x['shards'])<=0 for x in gains):
        return 'negative'
    if any(x['coverage'][0]<-.02 or min(x['missing'][0],x['relative'][0])<=-.001
           for x in checks):
        return 'negative'
    if any(x['delta'][1]<=0 for x in gains):
        return 'inconclusive'
    if any(x['coverage'][1]<-.05 or min(x['missing'][1],x['relative'][1])<=-.001
           for x in checks):
        return 'inconclusive'
    return 'success'


def verdict(rows):
    others = ['Rare','RareKeys']
    source = rows['Literal_Even']['present']
    eligible = source[0]>=.010 and source[1]>0
    return dict(direct=advantage(rows,['Even','Shift'],['Even']),
                tree=advantage(rows,others,others),
                substitute={k:decide(rows[k+'_Literal'],True) if eligible else 'inconclusive'
                            for k in others})


def assess(t):
    n = t['source'].shape[1]
    assert n%2==0
    ci = interval(n)
    groups = dict(all=slice(None),s41=slice(0,n//2),s45=slice(n//2,n))
    details = {k:{label:evidence(t,k,take) for label,take in groups.items()} for k in ARMS}
    rows = {k+'_'+b:contrast(t,k,b,ci) for k,b in TESTS}
    recent = float(t['recent'][0].mean())
    located = ci(t['recent'][0]-t['located'][0])
    return dict(details=details,changes=rows,decision=verdict(rows),recent=recent,located=located)
