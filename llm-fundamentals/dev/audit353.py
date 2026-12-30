"""F353. Independently recount intervention targets, restored subwords and groupings."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit350 import check


def main(out,root):
    c=load(out/'setup.json')
    s=load(out/'verified.json')
    assert s==load(out/'scores.json') and digest(out/'setup.json')==s['setup']
    assert all(digest(Path(__file__).with_name(k+'.py'))==v for k,v in c['code'].items())
    older=np.load(root/'exp_00313/001_filtered/panel.npz')
    fresh=np.load(root/'exp_00330/001_referent/panel.npz')
    p=np.r_[fresh['pos'].ravel(),older['pos'].ravel()]
    natural=np.concatenate([z['ids'].reshape(768,16) for z in (fresh,older)])
    terms=np.r_[fresh['markers'].ravel(),older['markers'].ravel()]
    ids=np.load(out/'inputs.npz')['ids']
    np.testing.assert_array_equal(ids[:1536],natural)
    for i,k in enumerate(terms):
        section=natural[:768].copy()
        section[np.arange(768),p[:768]]=k
        np.testing.assert_array_equal(section,ids[1536+i*768:1536+(i+1)*768])
    rng=np.random.default_rng(3501)
    order=rng.permutation(64)
    labels=np.concatenate([rng.permuted(np.tile(np.arange(32)//4,(5000,1)),axis=1)
                           for _ in range(2)],axis=1)
    for name,sha in s['raw'].items():
        path=out/(name+'.npz')
        assert digest(path)==sha
        if name=='inputs':continue
        arm,_,variant=name.partition('-')
        with np.load(path) as a:
            if variant:
                np.testing.assert_array_equal(order,a['order'])
                check(a,s['views'][arm][variant],labels)
            else:
                ok=ids==a['read']
                assert dict(intact=ok[:1536].all(1).mean(),word=ok[np.arange(1536),p].mean(),
                     edited=ok[1536:].all(1).mean(),token=ok[1536:].mean())==s['views'][arm]['reads']
    for part in ('Key','Message'):
        k=part+'-Matched'
        v=s['views']['Paired'][k]
        reads=s['views']['Paired']['reads']
        gain=min(v['purity']-s['views'][i][k]['purity'] for i in ('Unpaired','Copy'))
        point=v['purity']>=.35 and gain>=.1-1e-12 and v['hit']>=.375 and min(v['by_bank'])>=.25
        point=point and sum(h>.125 for h in v['by_group'])>=6 and min(reads['intact'],reads['edited'])>=.95
        assert s[part.lower()]['decision']==('negative' if not point else
                                            'success' if v['purity']>v['q99'] else 'inconclusive')
    assert s['decision']==s['key']['decision']
    print('Recounted all 49 hierarchies, interventions and reads.',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
