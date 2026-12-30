"""F350. Check average linkage, votes and pair purity from stored word vectors."""
import sys
from pathlib import Path
import numpy as np
from audit257 import digest,load


def check(a,v,assignments):
    sim=a['data']@a['data'].T
    votes=np.zeros((64,32))
    for i in range(64):
        others=np.arange(32)+32*(i<32)
        y=sim[i,others]
        ok=y>=y.max()-1e-9
        votes[i,ok]=1./ok.sum()
    np.testing.assert_array_equal(a['votes'],votes)
    hit=np.array([x.reshape(8,4)[i//4%8].sum() for i,x in enumerate(votes)])
    np.testing.assert_allclose(hit,a['hit'])
    np.testing.assert_allclose(v['hit'],hit.mean())
    np.testing.assert_allclose(v['by_group'],hit.reshape(2,8,4).mean((0,2)))
    np.testing.assert_allclose(v['by_bank'],hit.reshape(2,32).mean(1))
    clusters={i:[j] for i,j in enumerate(a['order'])}
    membership=np.eye(64,dtype=float)[a['order']].tolist()
    groups=np.zeros(8)
    null=np.zeros(len(assignments))
    count=0
    for t,(left,right) in enumerate(a['tree'],start=64):
        # A normalized membership row represents an unweighted average.
        m=np.asarray([membership[i] for i in clusters])
        all_sim=m@sim@m.T
        np.fill_diagonal(all_sim,-np.inf)
        xs,ys=clusters.pop(left),clusters.pop(right)
        assert abs(sim[np.ix_(xs,ys)].mean()-all_sim.max())<1e-10
        z=clusters[t]=xs+ys
        membership.append((np.bincount(z,minlength=64)/len(z)).tolist())
        # Count same-label pairs that first join in the new cluster.
        for i in xs:
            for j in ys:
                if i//4%8==j//4%8:
                    hit=sum(int(k//4%8==i//4%8) for k in z)
                    groups[i//4%8]+=hit/len(z)
                    count+=1
        def counts(ix):
            bins=assignments[:,ix]+np.arange(len(assignments))[:,None]*8
            return np.bincount(bins.ravel(),minlength=8*len(assignments)).reshape(-1,8)
        null+=np.sum(counts(xs)*counts(ys)*counts(z),axis=1)/len(z)
    assert count==224
    np.testing.assert_allclose(groups/28,v['groups'])
    np.testing.assert_allclose(groups.sum()/224,v['purity'])
    np.testing.assert_allclose(null/224,a['null'])
    np.testing.assert_allclose(np.percentile(null/224,99),v['q99'])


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
    v=s['views']['Adjacent']['Binary-Matched']
    delta=v['purity']-max(s['views'][n]['Binary-Matched']['purity'] for n in ('Initial','Rotated'))
    point=(v['purity']>=.35 and delta>=.1-1e-12 and v['hit']>=.375 and min(v['by_bank'])>=.25
           and sum(x>.125 for x in v['by_group'])>=6)
    assert s['decision']==('negative' if not point else 'success' if v['purity']>v['q99'] else 'inconclusive')
    print('F350 independently counted 224 pairs per tree and all control placements.',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
