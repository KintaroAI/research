"""F518. Recount each permutation using the saved donor indices and strict decisions."""
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest

eq = np.testing.assert_array_equal


def audit(out,base):
    setup = load(out/'setup.json')
    spec = HERE.parent/'tasks/00506-recsa-stratify.json'
    assert setup['spec_sha256']==digest(spec) and load(spec)['plan_sha256']==digest(spec.with_suffix('.md'))
    for name,h in setup['code'].items():
        assert digest(HERE/(name+'.py'))==h
    assert setup['f517']==digest(base/'verified.json')
    assert load(base/'verified.json')['raw']==digest(base/'outputs.npz')
    r = load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert r['raw']==digest(out/'outputs.npz')
    a = dict(np.load(out/'outputs.npz'))
    ref = dict(np.load(base/'outputs.npz'))
    chosen = ref['chosen']
    eq(chosen,a['chosen'])
    s = np.searchsorted([128,256],chosen,side='right')
    eq(s,a['strata'])
    eq(np.bincount(s),[96,96,192])
    idx = a['assignments']
    assert idx.shape==(10000,384) and np.all(s[idx]==s)
    assert np.all(np.sort(idx,axis=1)==np.arange(384))
    score = np.zeros(len(idx),dtype=int)
    observed = 0
    expected = Fraction()
    for j,c in enumerate(('Lead','Gap')):
        def strict(k):
            aa,ab,ba,bb = ref[c+k+'_scores'].reshape(-1,4).T
            return ((aa>ab)&(bb>ba)).astype(int)
        left,right,actual = map(strict,('Local','Group','Choose'))
        h = ref[c+'hard']
        eq(h,a['hard'][:,j])
        eq(left,a['local'][:,j])
        eq(right,a['group'][:,j])
        eq(actual,left+(right-left)*h)
        observed += int(actual.sum())
        score += left.sum()+((right-left)*h[idx]).sum(1)
        for g,name in enumerate(('medium','far','transfer')):
            mask = s==g
            # Average over all recipient-donor pairs, including self-assignment.
            cross = np.where(h[mask,None],right[mask],left[mask])
            e = Fraction(int(cross.sum()),int(mask.sum()))
            expected += e
            assert r['table'][name][c]==dict(choose=int(actual[mask].sum()),n=int(mask.sum()),
                                           opens=int(h[mask].sum()),expected=float(e))
    eq(score,a['totals'])
    assert r['choose']==observed and Fraction(r['exact'])==expected and float(expected)==r['expected']
    delta = observed-expected
    exceed = np.count_nonzero(score>=observed)
    p = (1+exceed)/10001
    assert r['at_least']==exceed and p==r['p'] and r['average']==score.mean()
    assert float(delta)==r['advantage']
    assert r['decision']==('negative' if delta<5 else 'success' if p<.05 else 'inconclusive')
    print('All 10,000 paired assignments, exact marginal totals and two decision criteria passed')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
