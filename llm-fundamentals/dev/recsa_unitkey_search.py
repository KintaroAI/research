"""F547. Preserve tree visits, vary length of stored keys."""
import numpy as np
from beam_index import dot
from prekey_index import unit
from twotrees_index import descend
from recsa_chain_index import WIDTH

eq=np.testing.assert_array_equal
KINDS=('Sum','Unit','Displaced')


def alternatives(k):
    z=unit(k)
    length=np.linalg.norm(k.astype(float),axis=1)
    moved=z*np.roll(length,len(k)//2)[:,None]
    return dict(Sum=k,Unit=z.astype('f2'),Displaced=moved.astype('f2'),Exact=z)


def choose(k,q,idx,n):
    scores=dot(q,k,idx)
    order=np.lexsort((idx,-scores),axis=1)
    return np.take_along_axis(idx,order[:,:n],axis=1)


def scan(keys,query):
    k=keys.astype(float)
    top=[]
    for i in range(0,len(query),64):
        s=query[i:i+64]@k.T
        cutoff=np.partition(s,-8,axis=1)[:,-8]
        rows=[np.flatnonzero(x>=c) for x,c in zip(s,cutoff)]
        ids=np.stack([r[np.lexsort((r,v[r]*-1))[:8]] for r,v in zip(rows,s)])
        top.append(choose(keys,query[i:i+64],ids,8))
    return np.concatenate(top)


def search(m,old,f540,b,full):
    z,y,ids=m
    q=unit(z['v'])
    stem=str(b)+'_'
    tree=old[stem+'Fold_layout'],old[stem+'Fold_nodes']
    path,seen=descend(q,tree,WIDTH)
    eq(seen,f540[stem+'MeanNormal_leaves'])
    assert path.shape[1]==1150 and seen.shape==(3072,192)
    raw=dict(ask=ids,truth=y,visits=seen)
    keys=alternatives(z['key'])
    for name,k in keys.items():
        raw[name]=choose(k,q,seen,16)
    eq(raw['Sum'][:,:8],f540[stem+'MeanNormal_top'])
    raw['Restricted']=choose(keys['Exact'],q,raw['Sum'],8)
    if full:
        for k in ('Exact','Sum'):
            raw[k+'Scan']=scan(keys[k],q)
    return raw


def gather(raw):
    names=tuple(KINDS)+('Exact','Restricted','SumScan','ExactScan')
    aligned={}
    for name in names:
        votes=np.zeros((3072,3),bool)
        for row in raw:
            active=row['truth']>=0
            hits=row[name][active,:8]==row['truth'][active,None]
            votes[row['ask'][active]]=np.stack([hits[:,:i].any(1) for i in (1,2,8)],1)
        aligned[name]=votes
    return aligned
