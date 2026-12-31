"""F483. Change permission to read the winning passage. Freeze all other computations."""
from pathlib import Path
import sys
import numpy as np

import silence_rule as rule
from subword_common import HERE,digest,load,observations,write
from test_subword_silence import tests

SPEC = HERE.parent/'tasks/00471-subword-silence.json'
MODULES = ('subword_silence','test_subword_silence','silence_rule','subword_common','audit257','audit483')
CAL = '603450843fe9d1ce1fde00140fb8107af046e489cdd61e8248e26c45aa795c62'
REPORT = '45b65300023bcb5b6e85055cc36f2e58f7f423211e03a694586620f51c7446a0'
eq = np.testing.assert_array_equal


def bits(a):
    return (a[...,0].astype('f8')-a[...,1].astype('f8'))/np.log(2.)


def lookup(z,key,codes):
    pool = z[key+'Code']
    loc = np.searchsorted(pool,codes)
    eq(pool[loc],codes)
    return bits(z[key+'Price'][loc])


def prices(z,group):
    prefix = group+'Rare8'
    ids = z[prefix+'List']
    index = np.arange(rule.N)*65536
    seen = lookup(z,'Observed',index[:,None]+z['payload'][ids])
    ranked = seen.sum(2).argsort(axis=1,kind='stable')
    ordered = np.take_along_axis(seen.sum(2),ranked,axis=1)
    slot = ids[np.arange(rule.N),ranked[:,0]]
    gap = ordered[:,1]-ordered[:,0]
    eq(slot,z[prefix+'Slot'])
    eq(gap,z[prefix+'Margin'])
    candidate = lookup(z,'Future',index+z['payload'][slot])
    return dict(Seen=seen,Slot=slot,Gap=gap,Future=candidate,IDs=ids)


def inputs(f476,f471):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for path,mark in [(f476,REPORT),(f471,CAL)]:
        assert digest(path/'verified.json')==digest(path/'scores.json')==mark
        r = load(path/'verified.json')
        assert r['raw']==digest(path/'records.npz') and r['setup']==digest(path/'setup.json')
    a,b = np.load(f471/'records.npz'),np.load(f476/'records.npz')
    cal = a['BookendsMissingRare8Gap']
    ids = a['MissingRare8']
    layer = 1+a['age'][:,ids]
    codes = np.arange(1536)[None,:,None]*65536+a['records'][layer,ids]
    prices_old = np.sort(lookup(a,'Observed',codes).sum(-1),axis=-1)
    eq(cal,prices_old[:,:,1]-prices_old[:,:,0])
    assert not set(map(bytes,a['text'][:,64:96])).intersection(map(bytes,b['text'][:,64:96]))
    old = load(f476/'setup.json')['cutoff']
    assert old==load(f471/'setup.json')['cutoff']
    cfg = dict(old=old,cut=rule.calibrate(cal),f476=REPORT,f471=CAL,numpy=np.__version__,
               cal=int((cal.max(0)>rule.calibrate(cal)).sum()),spec_sha256=digest(SPEC),
               code={k:digest(HERE/(k+'.py')) for k in MODULES})
    rows = {s:prices(b,s) for s in rule.CONDITIONS}
    recent = bits(b['Recent'])
    loc = b['loc']
    for k,row in rows.items():
        high = row['Gap']>old
        eq(high,b[k+'Rare8Keep'])
        baseline = rule.read(recent,row['Future'],np.where(high,.75,.0625))
        eq(baseline['Gain'],b[k+'Rare8Gain'])
        eq(loc==row['Slot'],b[k+'Rare8Offer'])
        assert np.isfinite(row['Seen']).all() and np.isfinite(row['Future']).all()
    a.close()
    b.close()
    return cfg,rows,recent,loc


def study(cfg,rows,recent,loc):
    raw = {'Location':loc,'Recent':recent}
    table = {}
    changes = {}
    for k,r in rows.items():
        raw.update({k+col:arr for col,arr in r.items()})
        changes[k] = {}
        for name,prices16 in zip(('first','last'),np.split(r['Seen'],2,axis=2),strict=True):
            choice = r['IDs'][np.arange(rule.N),prices16.sum(2).argmin(1)]
            raw[k+name] = choice
            changes[k][name] = dict(moved=int((choice!=r['Slot']).sum()),right=int((choice==loc).sum()))
        for p in rule.POLICIES:
            prior = rule.assignment(p,r['Gap'],cfg['old'],cfg['cut'])
            arr = rule.read(recent,r['Future'],prior)
            table[k+p] = rule.summarize(arr,r['Slot']==loc)
            raw.update({k+p+field:value for field,value in arr.items()})
            if p!='Hard':
                assert table[k+p]['worst']<=2+1.e-10
        assert table[k+'Selective']['positions']==table[k+'Reversed']['positions']
    ci = rule.bootstrap(raw)
    verdict = rule.judge(ci,max(table[s+'Selective']['worst'] for s in rule.CONDITIONS))
    return raw,dict(rows=table,changes=changes,decision=verdict,ci=ci)


def main(mode,out,test,cal):
    out.mkdir(parents=True,exist_ok=True)
    cfg,rows,recent,loc = inputs(test,cal)
    tests()
    setup = out/'setup.json'
    cfg['observations'] = observations(SPEC,dict(archives=(0,2),disjoint=(0,2),baseline=(0,2),
                                                 mixture=(0,4),work=(0,4),decisions=(0,4)))
    if mode=='preflight':
        write(setup,cfg)
        print('Replayed both sets of observations and baseline. Cutoffs',cfg['old'],cfg['cut'])
        return
    assert cfg==load(setup)
    raw,stats = study(cfg,rows,recent,loc)
    target = out/'records.npz'
    if mode=='run':
        with target.open('xb') as f:
            np.savez(f,**raw)
    else:
        with np.load(target) as old:
            assert set(old)==set(raw)
            for k,v in raw.items():
                eq(old[k],v,strict=True)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**stats,seed=4831,setup=digest(setup),raw=digest(target)))
    print(stats['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
