"""F515. Compare full outputs with the two frozen archives and independently check all decisions."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,digest,load
from audit512 import slots,test_score,band,verdict


def audit(out,*args):
    f511,f512 = args[-2:]
    cfg,results = load(out/'setup.json'),load(out/'verified.json')
    assert results==load(out/'scores.json') and results['setup']==digest(out/'setup.json')
    spec = HERE.parent/'tasks/00503-recsa-closer.json'
    assert cfg['spec_sha256']==digest(spec) and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for key,value in cfg['code'].items():
        assert digest(HERE/(key+'.py'))==value
    for n,p in [(511,f511),(512,f512)]:
        assert cfg['f'+str(n)]==digest(p/'verified.json')
        assert load(p/'verified.json')['raw']==digest(p/'outputs.npz')
    assert results['raw']==digest(out/'outputs.npz')
    a,b,r = [dict(np.load(folder/'outputs.npz')) for folder in (out,f512,f511)]
    eq = np.testing.assert_array_equal
    assert set(a)==set(b)
    for key,v in a.items():
        if 'Age4' in key or 'GroupOld' in key or not key.endswith(('_scores','_first','_weights','_address')):
            eq(v,b[key],strict=True)
    for c in ('Gap','Lead'):
        q = a[c+'_q']
        table = results[c]
        scores = {k:test_score(a[c+k+'_scores']) for k in ('Age4','GroupOld','Group','Time','Shuffle','Scan')}
        base = scores['Age4']
        assert base.sum()==(83 if c=='Lead' else 0)
        for k,v in scores.items():
            p = c+k
            row = table[k]
            ok = a[p+'_first']==a['tgt']
            assert row['first']==ok.sum() and row['both']==ok.all(1).sum()
            assert row['wins']==sum(v) and row['same']==sum(v*base)
            assert row['gain']==band(v-base) and row['against']==band(scores['Group']-v)
            if k=='Age4':
                continue
            source,virtual,slot = a[p+'_address'].T
            eq(source,b[p+'_address'][:,0])
            eq(slot,b[p+'_address'][:,2])
            eq(virtual,source if k=='GroupOld' else q-128)
            prob = a[p+'_weights']
            assert np.isfinite(prob).all() and prob.min()>=0 and prob.sum(-1).max()<=1.00001
            assert row['active']==(slot>=0).sum()
            for i,s in enumerate(source):
                parts,cut = slots(int(q[i]))
                if slot[i]<0:
                    assert s>=cut and not prob[i].any()
                    eq(a[p+'_scores'][i],a[c+'Age4_scores'][i])
                    eq(a[p+'_first'][i],a[c+'Age4_first'][i])
                else:
                    start,end = parts[slot[i]]
                    assert start<=s and s+8<=end
            hit = (source<=a[c+'_cue'])&(a[c+'_cue']<source+8)
            assert row['hits']==sum(hit) and row['solved']==sum(v[hit])
            assert row['work']==sum(a[p+'_cost'])
            if k=='GroupOld':
                continue
            eq(b[p+'_address'][:,1],q-256)
            old = test_score(b[p+'_scores'])
            assert row['over256']==band(v-old) and row['held256']==sum(v*old)
            if c=='Gap':
                eq(hit,source==r['original_True_source'])
                assert row['oracle_bits']==abs(a[p+'_scores'][hit]-r['original_True128_scores'][hit]).max()
                assert row['oracle_changes']==np.count_nonzero(a[p+'_first'][hit]!=r['original_True128_first'][hit])
    gap = results['Gap']
    keep = results['Lead']['Group']['same']>=75
    assert results['primary']==verdict([gap[k]['against'] for k in ('Age4','GroupOld')],10,keep)
    assert results['grouping']==verdict([gap[k]['against'] for k in ('Time','Shuffle')],1)
    assert results['age']==verdict([gap['Group']['over256']],1,keep)
    print('Verified every age change, address, answer, oracle diagnostic and decision.')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
