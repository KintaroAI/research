"""F503. Reconstruct frequency formulas and scores separately on CPU."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest,stream

eq = np.testing.assert_array_equal


def interval(x):
    choices = np.random.default_rng(5031).choice(len(x),(5000,len(x)),replace=True)
    return [float(x.mean()),*np.percentile(x[choices].mean(axis=1),[2.5,97.5]).tolist()]


def strict(x):
    return np.logical_and(x[:,0,0]>x[:,0,1],x[:,1,0]<x[:,1,1]).astype(int)


def audit(out,f257,*folders):
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    spec = HERE.parent/'tasks/00491-recsa-position.json'
    assert cfg['spec_sha256']==digest(spec) and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    for module,val in cfg['code'].items():
        assert digest(HERE/(module+'.py'))==val
    for i,src in zip([257,415,423,420,431,433,435,480,492],[f257,*folders],strict=True):
        assert cfg['f'+str(i)]==digest(src/'verified.json') and load(src/'verified.json')==load(src/'scores.json')
    assert r['raw']==digest(out/'outputs.npz')
    a = dict(np.load(out/'outputs.npz'))
    seq = stream(f257,'report')
    eq(a['target'],np.stack([seq[end-511:end+1] for end in range(131072,30*65536,65536)]))
    with np.load(folders[-1]/'outputs.npz') as history:
        eq(a['reset'],history['DenseLong4096'])
        eq(a['Original_bits'],history['DenseLong16384'])
        eq(a['Original_choice'],history['DenseLong16384choice'])
    with np.load(folders[3]/'predictions.npz') as names:
        eq(a['tgt'],names['tgt'])
    ref = np.load(folders[-3]/'DenseLong.npz')
    eq(a['Lead4k'],ref['Lead4096_scores'])
    near = strict(a['Lead4k'])
    reset,orig = (a[key].mean(axis=1) for key in ['reset','Original_bits'])
    assert r['lead4k']==near.sum() and r['reset']==reset.mean()
    for arm in ['Original','Uniform','Graded','Bands']:
        j = np.arange(32)
        power = {'Original':0,'Uniform':1,'Graded':j/31,'Bands':np.clip((j-15)/9,0,1)}[arm]
        np.testing.assert_allclose(a[arm+'_freq'],10.**(-j/8)*.25**power,rtol=4e-7)
        cost = a[arm+'_bits']
        assert cost.shape==(28,512) and cost.min()>=0
        prices = cost.mean(axis=1)
        row = r['results'][arm]
        assert row['bits']==prices.mean() and row['extra']==interval(prices-reset)
        assert row['margin']==interval(orig-prices-.9*(orig-reset))
        assert row['restored']==(orig-prices).mean()/(orig-reset).mean()
        for case in ['Lead','Gap']:
            k = arm+'_'+case
            z = a[k+'_scores']
            assert z.shape==(128,2,2) and z.max()<=0
            eq(a['Original_'+case+'_scores'],ref[case+'16384_scores'])
            for item in ['q','cue']:
                eq(a[k+'_'+item],ref[case+'16384_'+item])
            assert np.all((a[k+'_q']//128-a[k+'_cue']//128>4)==(case=='Gap'))
            wins = strict(z)
            prob = (z[:,0,0]+z[:,1,1]-z[:,0,1]-z[:,1,0])*.5
            assert row[case]['pairs']==wins.sum() and row[case]['median']==np.median(prob)
            assert row[case]['gain']==interval((wins-strict(ref[case+'16384_scores']))*128)
            assert row[case]['positive']==np.count_nonzero(prob>0)
            assert row[case]['first']==np.count_nonzero(a[k+'_first']==a['tgt'])
            if case=='Lead':
                assert row[case]['retained']==np.count_nonzero(wins*near)
        ok = row['restored']>=.9 and row['Lead']['pairs']>=.9*r['lead4k'] and row['Lead']['gain'][0]>=10
        bound = row['Lead']['gain'][1]>0 and row['margin'][1]>0
        for name in ['recovery','practical']:
            if name=='practical':
                ok = ok and row['extra'][0]<.03
                bound = bound and row['extra'][2]<.03
            assert r['decision'][arm][name]==('negative' if not ok else 'success' if bound else 'inconclusive')
    print('F503 audit confirmed all archives, scales, 14,336 targets, both placements and decisions')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
