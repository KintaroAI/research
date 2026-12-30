"""CPU recount of scale, damage controls and answer pairs from the frozen reads in F397."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
import audit387
import audit393


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00385-subword-unitread.json'
HEADS = ('Unchanged','Blend','Text','Wrong','Latent')
eq = np.testing.assert_array_equal


def check_geometry(gram,reported):
    shape = gram.shape
    raw,unit,dot = gram.reshape(-1,3).T
    assert shape[1:]==(8,2,3) and np.isfinite(gram).all()
    assert min(np.min(raw),np.min(unit))>0
    cosine = (dot/np.sqrt(raw))/np.sqrt(unit)
    assert cosine.max()<=1+1e-11 and cosine.mean()>.99999
    assert abs(1-np.sqrt(unit)).max()<.001
    expected = dict(raw=np.sqrt(raw).mean(),mean=np.sqrt(unit).mean(),
                    deviation=abs(1-np.sqrt(unit)).max(),cosine=cosine.mean())
    for k,v in expected.items():
        assert abs(reported[k]-v)<1e-11


def check_bounds(metric,result):
    def contrast(k,other):
        return {s:2*metric[k][s]-2*metric[other][s] for s in ('joint','ids')}
    delta = dict(BlendText=contrast('BlendUnit','TextUnit'))
    for k in (*HEADS,'Amplified'):
        delta[k] = contrast(k+'Unit',k)
    diff = {s:2*metric['LatentUnit'][s]-metric['Latent'][s]-metric['Unchanged'][s]
            for s in ('joint','ids')}
    delta['Half'] = diff
    cols = {k+'_'+s:v for k,pair in delta.items() for s,v in pair.items()}
    assert cols.keys()==result['paired'].keys()
    values = np.stack(list(cols.values()))
    n = values.shape[1]
    rng = np.random.default_rng(3971)
    # Draw the identical story indices for every comparison.
    sims = np.stack([values[:,rng.choice(n,n)].sum(1) for _ in range(5000)])
    bounds = np.percentile(sims,[2.5,97.5],axis=0)
    checks = {}
    for i,(k,v) in enumerate(cols.items()):
        part = k.split('_')[-1]
        denom = n*2*(64 if part=='ids' else 8)
        expected = np.array([v.sum(),*bounds[:,i]])/denom
        eq(result['paired'][k],expected)
        if k.startswith('Half_'):
            checks[part] = expected[1]>0
    assert checks==result['checks']
    assert result['decision']==('success' if all(checks.values()) else 'negative')


def audit(out,f257,f348,f357,f381,f387,f393):
    past,pilot,ids,lr = audit393.inputs(f393,f257,f348,f357,f381,f387)
    archive = load(f393/'verified.json')
    assert archive['setup']==digest(f393/'setup.json') and archive==load(f393/'scores.json')
    assert archive['readout']==digest(f393/'results.npz') and archive['geometry']==digest(f393/'geometry.npz')
    audit393.fits(f393,f387,past,archive,pilot,lr)
    cfg = load(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256'] and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for k in ('f257','f348','f357','f381','f387','frozen','router','blend'):
        assert cfg[k]==past[k]
    assert cfg['f393']==digest(f393/'verified.json') and cfg['undo']>=.99
    assert cfg['steps']==dict(Text=16384,Blend=16384,Wrong=16384,Latent=4000)
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert digest(out/'results.npz')==result['readout'] and digest(out/'geometry.npz')==result['geometry']
    with np.load(out/'geometry.npz') as z,np.load(f393/'geometry.npz') as reference:
        assert set(z)==set(result['stats'])
        for k in z:
            check_geometry(z[k],result['stats'][k])
        for k in HEADS:
            eq(z[k+'Direct'][...,0],reference[k][...,0])
        for suffix in ('','Direct'):
            ratio = np.sqrt(z['Amplified'+suffix][...,0]/z['Unchanged'+suffix][...,0])
            assert abs(ratio-19.3).max()<.02
    target = ids.reshape(-1,8,16)[:,:,8:]
    direct = np.tile(np.arange(8),(len(target),1))
    rows,measure = {},{}
    with np.load(out/'results.npz') as z,np.load(f393/'results.npz') as old:
        loc = z['address']
        eq(loc,old['address'])
        for name in (*HEADS,'Amplified'):
            for suffix,where in [('',loc),('Direct',direct)]:
                if name in HEADS:
                    eq(z[name+suffix],old[name+suffix])
                for normalized in ('','Unit'):
                    label = name+normalized+suffix
                    pred = z[label]
                    assert pred.shape==target.shape and pred.max()<10000
                    ref = name+suffix if normalized else 'Unchanged'+suffix
                    rows[label],measure[label] = audit387.record(where,pred,target,z[ref])
                    eq(z[name+normalized][loc==direct],z[name+normalized+'Direct'][loc==direct])
        assert rows==result['rows']
        check_bounds(measure,result)
    print('F397 CPU audit passed',len(rows),'reads',len(target)*8,'questions',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    audit(*map(Path,sys.argv[1:]))
