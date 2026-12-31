"""F480. Independent local reach and outcomes, reusing the F435 checkpoint auditor."""
import sys
from pathlib import Path

import numpy as np

from audit257 import digest,load
from audit435 import recount


def main(out,corpus,*args):
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    for path,n in zip(args,(415,423,420,431,433,435),strict=True):
        assert load(out/'setup.json')[f'f{n}']==digest(path/'verified.json')
    old = args[-1]
    witness = load(old/'verified.json')
    n = load(corpus/'verified.json')['splits']['train']['tokens']
    idx = np.random.default_rng(4351).permutation((n-1)//4096)[:16384]
    rate = np.r_[np.linspace(0,1,257)[1:],np.ones(13056),np.linspace(1,.01,3073)[1:]]*.00005
    panels = {}
    assert r['orders']==dict(LocalFirstLong='LLTT',TreeFirstLong='TTLL',LocalLong='LLLL')
    for arm in ['Tree','Dense',*r['orders']]:
        ref = {'Tree':'LearnedLong','Dense':'DenseLong'}.get(arm)
        path = (old if ref else out)/((ref or arm)+'.npz')
        info = witness[ref] if ref else r[arm]
        rec = panels[arm] = recount(path,info,idx,rate)
        assert np.max(info['validation'])<4
        with np.load(path) as z:
            for k in rec:
                if k in ('short','long','tail'):
                    np.testing.assert_allclose(-rec[k].mean(),r[arm][k])
                    continue
                assert rec[k].sum()==r[arm][k]
                pos = z[k+'_q']
                first = pos-pos%128-512
                outside = z[k+'_cue']<first
                v = r[arm]['reach'][k]
                assert v['far']==outside.sum() and v['inside']==rec[k][~outside].sum()
                assert v['outside']==rec[k][outside].sum()
                if arm=='LocalLong':
                    assert v['outside']==0
                    both = z[k+'_scores'][outside]
                    np.testing.assert_array_equal(both[:,0],both[:,1])
    def status(passed,bound):
        return ('success' if bound>0 else 'inconclusive') if passed else 'negative'
    for arm in r['orders']:
        a = panels[arm]
        for name in ['Tree','Dense','Local']:
            b = panels['LocalLong' if name=='Local' else name]
            for k in a:
                diff = a[k]-b[k]
                samples = np.random.default_rng(4352).choice(diff,(5000,len(diff))).mean(1)
                values = [diff.mean(),*np.percentile(samples,[2.5,97.5])]
                np.testing.assert_allclose(values,r[arm]['paired'][name][k])
        t,l,d = [panels[k] for k in ['Tree','LocalLong','Dense']]
        keep = all(a[k].sum()>=.9*t[k].sum() for k in ('all','Lead4096','Lead16384'))
        enough = keep and (a['long']-t['long']).mean()>=.03 and (a['short']-t['short']).mean()>=-.03
        near = (a['long']-d['long']).mean()>=-.02
        beats = (a['all']-l['all']).sum()>=10 and (a['long']-l['long']).mean()>=-.03
        v = r[arm]['paired']
        quality = v['Tree']['long'][1]
        reach = r[arm]['reach']['all']['outside']>=5
        assert r['decision'][arm]==dict(quality=status(enough,quality),dense=status(enough and near,quality),
                    reach=status(beats and reach,v['Local']['all'][1]))
    print('F480 CPU verified 49,152 practice updates, checkpoints, causal reach, intervals and outcomes.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
