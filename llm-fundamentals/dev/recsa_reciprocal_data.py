"""F536. Every query has a different answer among the same eight source passages."""
import numpy as np
from recsa_jointdata import TRAIN,VALID,TOTAL
from recsa_mentions import mask,QUERY,OFFSETS
from recsa_partition import levels
from subword_common import stream

eq=np.testing.assert_array_equal
METHODS=('Random','Cluster')


def pairings(keys):
    rng=np.random.default_rng(5361)
    raw=np.r_[rng.permutation(TRAIN),TRAIN+rng.permutation(VALID)].reshape(-1,512)
    cluster=np.stack([bank[levels(keys[bank],'Group',0)[1]] for bank in raw])
    return {k:x.reshape(-1,8) for k,x in zip(METHODS,[raw,cluster])}


def tables(groups,key,q,order,bank,h):
    eq(np.sort(groups[:TRAIN//8].ravel()),np.arange(TRAIN))
    eq(np.sort(groups[TRAIN//8:].ravel()),np.arange(TRAIN,TOTAL))
    which=np.argsort(groups.ravel())
    slot=which%8
    selected=groups[which//8]
    eq(selected[np.arange(TOTAL),slot],np.arange(TOTAL))
    assert np.sum(slot==0)==TOTAL//8
    cos=np.einsum('ij,ikj->ik',h,bank[selected])
    assert np.isfinite(cos).all()
    return dict(key=key[selected],query=q,order=order,slot=slot,cos=cos)


def load_data(root,f441,source):
    with np.load(source/'lists.npz') as f:
        ids=np.arange(TOTAL)
        key=f['key'][ids,f['slot']]
        pairs,q,order,bank,h=f['pairs'],f['query'],f['order'],f['bank'][:TOTAL].copy(),f['h']
        eq(f['selected'][ids,f['slot']],ids)
    assert pairs[TRAIN-1,1]+1<pairs[TRAIN,0]-24
    text=stream(root/'exp_00257/001_corpus','train')
    with np.load(f441/'pairs.npz') as f:
        lex={'labels':f['labels']}
    eq(mask(text[pairs[:,0,None]+OFFSETS],lex),key)
    eq(mask(text[pairs[:,1,None]+QUERY],lex),q)
    eq(np.sort(order.reshape(2,TRAIN),1),np.tile(np.arange(TRAIN),(2,1)))
    data=pairings(bank)
    mats={m:tables(v,key,q,order,bank,h) for m,v in data.items()}
    return data,mats
