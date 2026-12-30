"""F349. Query frozen keys without access to next IDs, then read the stored continuations."""
import numpy as np
import scale_index
import subword_beam as wire


METHODS=('Float','Packed','Beam','Literal')
OFFSETS=(160,168,176,184)


def observed(windows):
    # Four searches per story, with only the preceding 16 IDs as input.
    return np.stack([windows[:,p-16:p] for p in OFFSETS],axis=1).reshape(-1,16)


def exact(q,bank):
    """Top ten over a complete score scan. Earlier records win exact ties."""
    selected=np.empty((len(q),10),dtype='<i4')
    for start in range(0,len(q),128):
        matrix=q[start:start+128]@bank.T
        assert np.isfinite(matrix).all()
        threshold=np.partition(matrix,-10,axis=1)[:,-10]
        for j,row in enumerate(matrix):
            idx=np.flatnonzero(row>=threshold[j])
            selected[start+j]=idx[np.argsort(-row[idx],kind='stable')[:10]]
    return selected


def beam(q,codes,book,tree):
    """Look up only the survivors in the packet table."""
    paths,leaves=scale_index.query(q,tree,16)
    assert paths.shape==(len(q),382) and leaves.shape==(len(q),48)
    score=wire.use(book,codes,leaves,q)
    assert np.isfinite(score).all()
    rank=np.lexsort((leaves,-score),axis=1)
    return dict(Beam=np.take_along_axis(leaves,rank[:,:10],axis=1),visits=paths,leaves=leaves)


def keys(x):
    assert x.shape==(len(x),16)
    return np.ascontiguousarray(x,dtype='>u2').view('V32').ravel()


def literal(query,store):
    """Longest matching suffix is the longest common prefix with a sorted neighbor."""
    bank=store[:,::-1]
    words=query[:,::-1]
    raw=keys(bank)
    order=np.argsort(raw,kind='stable').astype('<i4')
    sorted_keys=raw[order]
    rank=sorted_keys.searchsorted(keys(words))
    length=np.zeros(len(query),dtype='i4')
    for candidate in (rank-1,rank):
        equal=words==bank[order[candidate.clip(0,len(order)-1)]]
        length=np.maximum(length,equal.cumprod(1).sum(1,dtype='i4'))
    keep=np.arange(16)[None,:]<length[:,None]
    left=sorted_keys.searchsorted(keys(np.where(keep,words,0)))
    right=sorted_keys.searchsorted(keys(np.where(keep,words,65535)),side='right')
    assert np.all(right>left)
    return dict(order=order,Literal=np.column_stack((length,left,right)).astype('<i4'))


def votes(selected,values,targets):
    """Read the target's mass in each distribution. The neighbors are already fixed."""
    answers=np.stack([values,np.random.default_rng(3491).permutation(values)])
    np.testing.assert_array_equal(np.sort(answers[0]),np.sort(answers[1]))
    result={}
    for k in METHODS:
        ids=selected[k]
        if k=='Literal':
            by_suffix=answers[:,selected['order']]
            share=np.empty((len(targets),2))
            for i,(_,start,stop) in enumerate(ids):
                share[i]=(by_suffix[:,start:stop]==targets[i]).mean(1)
        else:
            assert ids.shape==(len(targets),10)
            assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
            share=(answers[:,ids]==targets[None,:,None]).mean(2).T
        result['votes_'+k]=share
    return result
