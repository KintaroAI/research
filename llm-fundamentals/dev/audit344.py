"""CPU recount with explicit source, destination and direction indices."""
import sys
from pathlib import Path
import numpy as np
from audit257 import load,digest


def main(out,root):
    c=load(out/'setup.json')
    r=load(out/'scores.json')
    assert r==load(out/'verified.json') and digest(out/'setup.json')==r['setup']
    assert all(digest(Path(__file__).with_name(k+'.py'))==v for k,v in c['code'].items())
    corpus=root/'exp_00257/001_corpus'
    pieces=[bytes.fromhex(x) for x in load(corpus/'pieces.json')]
    ids=np.fromfile(corpus/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    keep=np.array([b'\n\n' not in b''.join(pieces[j] for j in row) for row in ids])
    assert keep.sum()==c['kept']>=1000
    draws=np.random.default_rng(3441).integers(256,size=(5000,256),dtype='i4')
    count=keep.reshape(-1,8).sum(1)[draws].sum(1)
    def verify(x,ref):
        means=x.mean(1)*keep
        boots=means.reshape(-1,8).sum(1)[draws].sum(1)/count
        np.testing.assert_allclose(ref['ci95'],np.percentile(boots,[2.5,97.5]),rtol=0,atol=1e-12)
        assert abs(means.sum()/keep.sum()-ref['estimate'])<1e-12
        return min(ref['ci95'])
    bank=root/'exp_00332/001_align'
    all_scores={}
    for k,sha in r['raw'].items():
        assert digest(out/(k+'.npz'))==sha
        current=np.load(out/(k+'.npz'))
        original=np.load(bank/(k+'.npz'))
        np.testing.assert_array_equal(keep,current['keep'])
        np.testing.assert_array_equal(ids,original['ids'])
        p,f,y=(v.astype('f8').reshape(2048,4,512) for v in
               (original['pred'],current['reverse'],original['other']))
        same=np.arange(2048)
        nextrow=(same//8)*8+(same+1)%8
        def win(vec,i,j,l,rows=same):
            def sim(row,col):return np.einsum('ij,ij->i',vec[:,i],y[row,col])
            diff=sim(same,j)-sim(rows,l)
            return np.where(abs(diff)<=1e-9,.5,(diff>0).astype(float))
        def pair(x,z):return np.stack((x,z),1)
        a=pair(win(p,1,0,2),win(p,2,3,1))
        b=pair(win(f,1,2,0),win(f,2,1,3))
        scores=dict(original=a,reversed=b,balanced=(a+b)*.5,both=a*b,
                    left=pair(a[:,0],b[:,1]),right=pair(a[:,1],b[:,0]),
                    fixed=pair(win(y,1,0,2),win(y,2,3,1)),flips=np.abs(a+b-1)==1,
                    ties=np.stack((a==.5,b==.5)).mean(0),
                    other=pair(win(p,1,0,0,nextrow),win(p,2,3,3,nextrow)),
                    near=pair(win(p,0,1,3),win(p,3,2,0)))
        for name,values in scores.items():
            np.testing.assert_array_equal(values,current[name])
            verify(values,r['views'][k][name])
        all_scores[k]=scores['balanced']
    lower={}
    for k,g in r['gaps'].items():
        lower[k]=verify(all_scores['Mixed']-(.5 if k=='half' else all_scores[k]),g)
    v=r['views']['Mixed']
    point=v['balanced']['estimate']>=.60 and v['both']['estimate']>.2 and all(
        v[key]['estimate']>.5 for key in ('left','right','original','reversed'))
    del lower['Sibling']
    point=point and all(r['gaps'][k]['estimate']>0 for k in lower)
    assert r['decision']==('negative' if not point else 'success' if min(lower.values())>0 else 'inconclusive')
    print('F344 CPU checks passed',r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
