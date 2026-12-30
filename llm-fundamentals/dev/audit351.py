"""F351. Check average linkage, votes and pair purity from stored word vectors."""
import sys
from pathlib import Path
import numpy as np
from audit257 import digest,load


from audit350 import check


def main(out,root):
    s=load(out/'verified.json')
    c=load(out/'setup.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert all(digest(Path(__file__).with_name(k+'.py'))==v for k,v in c['code'].items())
    rng=np.random.default_rng(3501)
    order=rng.permutation(64)
    labels=np.concatenate([rng.permuted(np.tile(np.arange(32)//4,(5000,1)),axis=1)
                           for _ in range(2)],axis=1)
    for name,sha in s['raw'].items():
        path=out/(name+'.npz')
        assert digest(path)==sha
        model,variant=name.split('-',1)
        with np.load(path) as a:
            np.testing.assert_array_equal(a['order'],order)
            check(a,s['views'][model][variant],labels)
    v=s['views']['Adjacent']['Context']
    delta=v['purity']-max(s['views'][n]['Context']['purity'] for n in ('Initial','Rotated'))
    point=(v['purity']>=.35 and delta>=.05-1e-12 and v['hit']>=.375 and min(v['by_bank'])>=.25
           and sum(x>.125 for x in v['by_group'])>=6)
    assert s['decision']==('negative' if not point else 'success' if v['purity']>v['q99'] else 'inconclusive')
    assert s['bag_gain']==v['purity']-s['views']['Bag']['Context']['purity']
    print('F351 independently counted 224 pairs per tree and all control placements.',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
