"""F514. Independent recount of the selected age and prior overlap."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest

eq = np.testing.assert_array_equal


def interval(z):
    ix = np.random.default_rng(5141).choice(384,(5000,384),replace=True)
    return [int(z.sum()),*np.percentile(z[ix].sum(1),[2.5,97.5]).tolist()]


def audit(out,*parents):
    setup = load(out/'setup.json')
    spec = HERE.parent/'tasks/00502-recsa-confirmage.json'
    assert digest(spec)==setup['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for key,h in setup['code'].items():
        assert digest(HERE/(key+'.py'))==h
    num = [257,415,423,420,431,433,435,480,492,503,505,506,510,452,494,511]
    for i,p in zip(num,parents,strict=True):
        assert digest(p/'verified.json')==setup['f'+str(i)]
        assert load(p/'verified.json')==load(p/'scores.json')
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'outputs.npz')==r['raw']
    assert digest(out/'setup.json')==r['setup']
    a = dict(np.load(out/'outputs.npz'))
    with np.load(parents[-1]/'outputs.npz') as saved:
        eq(np.sort(np.r_[saved['original_chosen'],a['chosen']]),np.arange(512))
        for k,v in a.items():
            if not k.startswith(('True128_','Wrong128_')):
                eq(v,saved['other_'+k])
    with np.load(parents[-2]/'outputs.npz') as ref:
        eq(a['chosen'],ref['chosen'])
        eq(a['q'],ref['Gap_q']+12288)
        eq(a['cue'],ref['Gap_cue'])
        eq(a['tgt'],ref['Gap_tgt'])
    start = a['True_source']
    eq(start,a['cue']-a['cue']%8)
    eq(a['Wrong_source'],start+np.where(start%128<64,64,-64))
    assert np.all(a['Wrong_source']//512==start//512)
    assert np.max(start)<8192 and np.min(a['q']//128)>=68
    assert (a['q']-128>start+7).all()
    wins = {}
    for k in ('Age4','TrueNear','True256','True128','Wrong128'):
        z = a[k+'_scores']
        assert z.shape==(384,2,2) and np.isfinite(z).all() and z.max()<=0
        aa,ab,ba,bb = z.reshape(384,4).T
        wins[k] = np.logical_and(aa>ab,bb>ba).astype(int)
        row = r['rows'][k]
        assert row['pairs']==wins[k].sum()
        correct = a[k+'_first']==a['tgt']
        assert row['first']==correct.sum() and row['both']==np.count_nonzero(correct.sum(1)==2)
        if k!='Age4':
            assert row['kept']==np.count_nonzero(wins[k]*wins['TrueNear'])
            p = a[k+'_attention']
            assert p.shape==(384,2,4,4,8) and p.min()>=0 and p.sum(-1).max()<=1.000001
            peak = np.stack([b[:,:,:,j%8].max((1,2)) for b,j in zip(p,a['cue'],strict=True)])
            assert row['peak']==peak.mean()
    assert wins['TrueNear'].sum()==238 and wins['True256'].sum()==153
    delta = {k:interval(wins['True128']-v) for k,v in wins.items() if k!='True128'}
    assert delta==r['change']
    good = (delta['Age4'][0]>=30 and delta['Wrong128'][0]>=30 and
            delta['True256'][0]>0 and r['rows']['True128']['kept']>=191)
    sure = all(delta[k][1]>0 for k in ('Age4','Wrong128','True256'))
    assert r['decision']==('negative' if not good else 'success' if sure else 'inconclusive')
    print('Confirmed all parent evidence, placements, paired scores, attention and retained identities')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
