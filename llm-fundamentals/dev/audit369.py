"""Independent CPU re-ranking of F369, with path indices from Python tuples."""
from itertools import permutations
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit359 import verify_interval,solve


def metrics(x,path,perm,ref):
    pick=np.argmin(x,1)
    guess=path[pick]
    true=perm[np.arange(len(x))[:,None],guess].astype(int)
    hit=(true==range(4)).all(1)
    reverse=(true==range(3,-1,-1)).all(1)
    adjacent=true[:,1:]==true[:,:-1]+1
    precedence=np.stack([true[:,i]<true[:,j] for j in range(4) for i in range(j)])
    tied=(np.sort(x,1)[:,0]==x.min(1))&((x==x.min(1)[:,None]).sum(1)>1)
    assert hit.sum()==ref['count']
    values=dict(exact=hit,either=hit|reverse,edges=adjacent,precedence=precedence,
                first=true[:,0]==0,last=true[:,3]==3,tied=tied)
    for k,v in values.items():assert abs(v.mean()-ref['rates'][k])<1e-12
    return hit,guess


def main(out,data):
    c,s=load(out/'setup.json'),load(out/'scores.json')
    assert s==load(out/'verified.json') and digest(out/'setup.json')==s['setup']
    for name,sha in c['code'].items():assert digest(Path(__file__).with_name(name+'.py'))==sha
    p=data/'exp_00359/001_ordering'
    assert digest(p/'verified.json')==c['f359']
    ref=load(p/'verified.json')
    train=load(data/'exp_00257/001_corpus/verified.json')
    counts=np.asarray(train['splits']['train']['frequencies'])+1
    first=(-np.log2(counts/counts.sum())).astype('f4')
    f=np.load(data/'exp_00348/001_gap/panel.npz')
    source=f['windows'][f['arrival'].ravel()[512:]]
    paths=list(permutations(range(4)))
    for name,z in s['panels'].items():
        assert digest(out/(name+'.npz'))==s['raw'][name]
        for label in (name,name+'-Split'):assert digest(p/(label+'.npz'))==ref['raw'][label]
        a=np.load(out/(name+'.npz'))
        v=np.load(p/(name+'.npz'))
        perm,rows=v['perm'],v['rows']
        ids=np.stack([
                      source[rows[:,None],b[:,None]+np.arange(16)] for b in v['pos'].T],1)
        expected=ids[np.arange(len(rows))[:,None],perm]
        np.testing.assert_array_equal(v['ids'],expected)
        cost=a['cost'].astype(float)
        assert np.isfinite(cost).all() and (cost>=0).all()
        totals={k:[] for k in z['methods']}
        for j,path in enumerate(paths):
            np.testing.assert_array_equal(cost[:,j,0],first[expected[:,path[0],0]])
            x=cost[:,j]
            pair=x.copy()
            for b in [2,3]:
                refpath=next(t for t,q in enumerate(paths) if q[:2]==path[b-1:b+1])
                pair[:,16*b:16*b+16]=cost[:,refpath,16:32]
            cut=np.arange(64)%16<4
            for k,prices in (('Full',x),('Inside',x[:,~cut]),('Boundary',x[:,cut]),
                            ('Pairs',pair),('PairsInside',pair[:,~cut])):
                totals[k].append(prices.sum(1))
        hits={}
        for k,values in totals.items():
            hit,guess=metrics(np.stack(values,1),np.asarray(paths),perm,z['methods'][k])
            np.testing.assert_array_equal(guess,a[k])
            hits[k]=hit
        metrics(np.zeros((len(rows),24)),np.asarray(paths),perm,z['unigram'])
        hits['Split']=solve(np.load(p/(name+'-Split.npz'))['StudentSplit'],perm)[1]
        assert hits['Split'].sum()==z['split']
        full=hits['Full'].astype(float)
        verify_interval(full,z['full'])
        for k,test in z['gains'].items():verify_interval(full-hits[k],test)
        print(name,'reproduced',len(full),'five-way rankings')
    ok=s['panels']['Contiguous']['methods']['Full']['rates']['exact']>=.45
    for k,field in [('Gap','decision'),('Sentence','sentence')]:
        a=s['panels'][k]
        x=a['methods']['Full']['rates']
        margin=a['gains']['Split']
        point=x['exact']>=.10 and x['edges']>=.30 and margin['mean']>=.03
        answer='inconclusive' if not ok else 'negative' if not point else (
            'success' if margin['ci95'][0]>0 else 'inconclusive')
        assert s[field]==answer
    print('Verified both decisions')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
