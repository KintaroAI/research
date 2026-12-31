"""F557. Price only the shortlist. No row addresses enter the Found comparison."""
import numpy as np

import recsa_stream_read as read
import recsa_streamrank_data as found
from lexbank_index import decide
from prekey_index import unit

MODES=('Original','Exact','Cached','Recomputed')
eq=np.testing.assert_array_equal


def halves(writer,x):
    return read.encode(writer,x[:,:64]),read.encode(writer,x[:,64:])


def best(ids,score):
    ix=np.argsort(-score,axis=1,kind='stable')[:,:2]
    return np.take_along_axis(ids,ix,axis=1)


def exact(ids,key,v):
    return np.einsum('ijk,ik->ij',unit(key[ids]),unit(v))


def compare(x,q,key,v,ids,writer,ranker,cache):
    flat=ids.ravel()
    records=x[flat]
    # Both paths allocate a local copy of exactly 16 candidates per query.
    if cache is None:
        left,right=halves(writer,records)
    else:
        left,right=(bank[flat] for bank in cache)
    local=np.arange(len(flat),dtype='i4').reshape(ids.shape)
    feat=found.features(records,q,(key[flat],left,right),v,writer.prior,writer.letters,local)
    values=found.compare(ranker,feat)
    return dict(left=left,right=right,features=feat,scores=values)


def select(mode,x,q,key,v,ids,writer,ranker,cache=None):
    assert (cache is not None)==(mode=='Cached')
    extra={}
    if mode=='Original':
        choice=decide('RareKeys',q,None,None,ids,key,v)
    elif mode=='Exact':
        extra['sim']=exact(ids,key,v)
        choice=best(ids,extra['sim'])
    else:
        assert mode in ('Cached','Recomputed')
        extra=compare(x,q,key,v,ids,writer,ranker,cache)
        choice=best(ids,extra['scores'])
    return dict(choice=choice,records=x[choice],cos=read.cosine(key[choice],v),**extra)


def archive_mode(name):
    return 'Found' if name in ('Cached','Recomputed') else name


def check(mode,result,anchor,ix):
    top=anchor['pairs'][archive_mode(mode)][ix]
    eq(result['choice'],top)
    if 'features' in result:
        eq(result['features'],anchor['features'][ix])
        np.testing.assert_allclose(result['scores'],anchor['scores'][ix],rtol=0,atol=2.e-11)
    return top


def account(index,x,key,cache):
    extra=0 if cache is None else sum(a.nbytes for a in cache)
    return dict(postings=index.space()['storage'],text=x.nbytes,fold=key.nbytes,halves=extra)


def budgets():
    # Logical inputs per question, excluding fixed model weights or transient workspaces.
    return dict(extra_positions=dict(Cached=0,Recomputed=16*128),
                inputs=dict(candidates=16,raw_bytes=16*256,fold_bytes=16*256,half_bytes=16*512),
                overhead=dict(parameters=705,normalizers=40),base_batch=512)
