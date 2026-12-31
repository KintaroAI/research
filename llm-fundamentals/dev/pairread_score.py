"""F488. Decisions use visible prices. Losses and conditions are revealed later."""
import numpy as np

from pairread_data import METHODS,N,POLICIES
from silence_rule import read
from subword_silence import bits

eq = np.testing.assert_array_equal


def rank(observed,slots,cuts):
    assert observed.shape==slots.shape+(32,2) and slots.shape[1]==8
    cost = bits(observed).sum(2)
    assert np.isfinite(cost).all()
    order = np.argsort(cost,axis=1,kind='stable')
    price = np.take_along_axis(cost,order,axis=1)
    lead = price[:,1]-price[:,0]
    first = order[:,0]
    chosen = slots[np.arange(len(slots)),first]
    return dict(index=first,winner=chosen,gap=lead,
                Soft=np.where(lead>cuts['old'],.75,.0625),
                Selective=np.where(lead>cuts['cut'],.75,0.))


def outputs(group,labels,recent,located):
    y = labels['truth']
    rows = dict(where=y)
    for method in METHODS:
        refs = group[method]
        true = refs['winner']==y
        offered = (refs['slots']==y[:,None]).any(1)
        assert (true<=offered).all()
        other = bits(refs['future'])
        eq(located[true],other[true])
        work = labels[method+'Work']
        rows[method+'-hit'] = true
        rows[method+'-offer'] = offered
        for field,idx in [('visits',8 if method=='Pair' else 0),
                          ('tags',10 if method=='Pair' else 2)]:
            rows[method+'-'+field] = work[:,idx]
        if method=='Pair':
            rows['Pair-probes'] = work[:,12]
        for policy in POLICIES:
            r = read(recent,other,refs[policy])
            key = method+policy
            for field in ('Gain','High','Positions'):
                rows[key+field] = r[field]
            assert np.isfinite(r['Gain']).all() and np.all(-32*r['Gain']<=2+1.e-10)
            off = refs[policy]==0
            eq(r['Cost'][off],recent[off])
    return rows


def combine(banks):
    pair = {}
    for key in banks[0]:
        v = np.stack([r[key] for r in banks])
        order = np.arange(N)//768
        i = np.arange(N)
        pair[key] = np.stack((v[order,i],v[1-order,i]))
    assert (pair['where'][0]>=0).all() and (pair['where'][1]==-1).all()
    return pair


def interval():
    rng = np.random.default_rng(4881)
    draws = rng.integers(768,size=(5000,2,768))
    counts = np.array([np.bincount(g,minlength=768) for row in draws for g in row],
                      'f8').reshape(5000,N)

    def ci(x):
        assert x.shape==(N,) and np.isfinite(x).all()
        return [float(x.mean()),*np.percentile(counts@x/N,[2.5,97.5]).tolist()]
    return ci


def arm(table,k,policy,ci):
    key = k+policy
    true,offer = table[k+'-hit'],table[k+'-offer']
    high,gain = table[key+'High'],table[key+'Gain']
    harmed = -32*gain>1.e-10
    rows = {}
    for i,label in enumerate(('present','absent')):
        wrong = high[i]&~true[i]
        rows[label] = dict(
            offered=int(offer[i].sum()),chosen=int(true[i].sum()),
            rejected_true=int((true[i]&~high[i]).sum()),wrong_high=int(wrong.sum()),
            wrong_harmed=int((wrong&harmed[i]).sum()),high=int(high[i].sum()),
            harmed=int(harmed[i].sum()),worst=float(-32*gain[i].min()),
            positions=int(table[key+'Positions'][i].sum()),gain=ci(gain[i]),
            by_bank=gain[i].reshape(2,-1).mean(1).tolist(),
            visits=float(table[k+'-visits'][i].mean()),tags=float(table[k+'-tags'][i].mean()))
        if k=='Pair':
            rows[label]['probes'] = float(table['Pair-probes'][i].mean())
    rows['absent'].update(margin=ci(high[1].astype('f8')),harm=ci(harmed[1].astype('f8')))
    return rows


def status(point,low):
    return ('success' if low else 'inconclusive') if point else 'negative'


def preserve(r):
    if r['full'][0]<.010 or r['full'][1]<=0:
        return 'inconclusive'
    return status(r['keep95'][0]>=0 and r['missing'][0]>=-.001,
                  r['keep90'][1]>0 and r['missing'][1]>=-.001)


def singleton(r):
    return status(min(r['present'][0],*r['by_bank'])>0 and r['missing'][0]>=-.001,
                  r['present'][1]>0 and r['missing'][1]>=-.001)


def permission(rows):
    use = rows['arms']['PairSelective']
    miss = use['absent']
    r = rows['trust']
    return status(r[0]>=0 and miss['margin'][0]<=.03 and miss['harm'][0]<=.03
                  and miss['gain'][0]>=-.002 and max(y['worst'] for y in use.values())<=2+1.e-10,
                  r[1]>0 and miss['margin'][2]<=.03 and miss['gain'][1]>=-.002)


def assess(table,ci):
    arms = {k+p:arm(table,k,p,ci) for k in METHODS for p in POLICIES}
    transfer = {}
    for p in POLICIES:
        a,b = table['Pair'+p+'Gain'],table['Full'+p+'Gain']
        available = table['Pair-hit'][0]
        gold = table['Full-hit'][0]
        transfer[p] = dict(full=ci(b[0]),present=ci(a[0]-b[0]),missing=ci(a[1]-b[1]),
                           keep95=ci(a[0]-.95*b[0]),keep90=ci(a[0]-.9*b[0]),
                           gained=int((available&~gold).sum()),lost=int((~available&gold).sum()))
    diff = table['PairSelectiveGain']-table['Rescore32SelectiveGain']
    extra = dict(present=ci(diff[0]),missing=ci(diff[1]),by_bank=diff[0].reshape(2,-1).mean(1).tolist())
    trust = ci(table['PairSelectiveGain'][0]-.9*table['PairSoftGain'][0])
    result = dict(arms=arms,transfer=transfer,extra=extra,trust=trust)
    result['decision'] = dict(singleton=singleton(extra),permission=permission(result),
                              **{p:preserve(x) for p,x in transfer.items()})
    return result


def verdict(results):
    def join(k):
        states = [results[str(n)]['decision'][k] for n in (65536,524288)]
        return next(level for level in ('negative','inconclusive','success') if level in states)
    return dict(Selective=join('Selective'),Soft=join('Soft'),
                singleton=results['524288']['decision']['singleton'],permission=join('permission'))
