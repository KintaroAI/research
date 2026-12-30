"""F392. CPU recount from source address tables and per-ID probabilities."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest

eq=np.testing.assert_array_equal


def near(a,b):np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)


def validate(data,r):
    rng=np.random.default_rng(3923)
    means=np.concatenate([data[rng.integers(3840,size=(100,3840))].mean(1) for _ in range(50)])
    near(data.mean(),r['mean'])
    near(np.percentile(means,[2.5,97.5]),r['ci'])


def main(out,root):
    cfg=load(out/'setup.json')
    r=load(out/'scores.json')
    assert r==load(out/'verified.json') and r['setup']==digest(out/'setup.json')
    for k,sha in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==sha
    assert digest(out/'reads.npz')==r['raw']['reads']
    a=dict(np.load(out/'reads.npz'))
    d=root/'exp_00386/001_confirm'
    assert digest(d/'verified.json')==cfg['f386']
    for k,h in load(d/'verified.json')['raw'].items():assert digest(d/(k+'.npz'))==h
    bank=np.load(d/'bank.npz')
    q,b=bank['query'],bank['bank']
    ix=np.argsort(q,axis=1)+np.array([[0],[3840]])
    present=np.isin(np.arange(3840),b[0])
    assert np.all(present!=np.isin(np.arange(3840),b[1]))
    eq(np.where(present,*ix),a['present'])
    eq(np.where(present,*ix[::-1]),a['missing'])
    base=np.load(d/'references.npz')['suffix'][q.ravel()]
    eq(a['suffix'],base)
    for k,name,s,kind in [('Tree','Two','accepted','tree'),('Rare','Rare2','literal','rare')]:
        eq(np.load(d/('read-'+name+'.npz'))['forced'],a[k])
        c=np.load(d/('choice-'+name+'.npz'))
        eq(c['accepted'],a[s])
        with np.load(d/'trace.npz') as t:
            picks=t[kind].reshape(-1,4)[np.arange(7680),c['rank']]
        addr=b[np.arange(7680)//3840,picks]
        eq(a[k+'Index'],addr)
    original=a['TreeIndex']
    assert (original!=a['SwapIndex']).all()
    assert (q.ravel()!=a['SwapIndex']).all()
    for i in range(2):
        for opened in (False,True):
            rows=(np.arange(7680)//3840==i)&(a['accepted']==opened)
            eq(np.sort(original[rows]),np.sort(a['SwapIndex'][rows]))
    fill=a['FillIndex'][ix[0]]
    eq(fill,a['FillIndex'][ix[1]])
    assert len(set(fill))==3840 and set(fill)<=set(b[0])&set(b[1])
    gains={}
    for k in ['Tree','Rare','Fill','Swap','Rotate']:
        use=a['literal'] if k=='Rare' else a['accepted']
        s=a[k]
        # Compute the whole-sequence mixture from the two final likelihoods.
        w=np.where(use,.75,.0625)
        ratios=np.exp2((base-s).sum(1))
        soft=np.log2(1-w+w*ratios)/32
        fixed=np.where(use,np.log2(.5+.5*np.exp2(base-s)).mean(1),0)
        hard=np.where(use,(base-s).mean(1),0)
        gains[k]=soft
        for tag,x in [('Soft',soft),('Half',fixed),('Hard',hard)]:
            for label in ['present','missing']:
                idx=a[label]
                v=r['methods'][k+tag][label]
                near(v['saved'],x[idx].mean())
                assert v['opened']==use[idx].sum()
                near(v['accept'],x[idx[use[idx]]].sum()/3840)
                near(v['decline'],x[idx[~use[idx]]].sum()/3840)
    contrasts=r['contrasts']
    for k in ['Rare','Fill','Swap','Rotate']:
        for label in ['present','missing']:
            validate((gains['Tree']-gains[k])[a[label]],contrasts[k+label])
    for name,tag,threshold in [('decision','present',.005),('missing','missing',.0005)]:
        vals=[contrasts[w+tag] for w in ('Swap','Fill')]
        point=all(v['mean']>=threshold for v in vals)
        passed=all(v['ci'][0]>0 for v in vals)
        assert r[name]==('negative' if not point else 'success' if passed else 'inconclusive')
    y,n=contrasts['Rarepresent'],contrasts['Raremissing']
    point=y['mean']>0 and n['mean']>=-.001
    passed=y['ci'][0]>0 and n['ci'][0]>-.001
    assert r['lexical']==('negative' if not point else 'success' if passed else 'inconclusive')
    print('F392 verified controls, priors, word likelihoods and paired effects')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
