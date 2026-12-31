"""F543. Check only synthetic data before source interrogation."""
import numpy as np
import torch
import recsa_contstory as src
import recsa_contindex as index
import recsa_contmeasure as score
import recsa_protect as prior


def positions():
    x = np.arange(src.N+1,dtype='i8')%173
    lex = dict(target=np.arange(173)%7==1,complete=np.ones(173,bool),labels=np.arange(173)%9==0)
    pos,k,q = index.views(x,lex)
    assert pos[0]>=24 and pos.max()+24<src.BANK
    assert q.shape==(128,32) and k.shape==(len(pos),48)
    for j in (0,32,95,127):
        copy = x.copy()
        copy[src.Q[j]+1:] = 11
        p,b,queries = index.views(copy,lex)
        src.EQ(pos,p)
        src.EQ(k,b)
        src.EQ(q[:j+1],queries[:j+1])


def projection():
    rng = np.random.default_rng(5431)
    a = prior.probability(rng.normal(size=(8,10000)))
    r = prior.probability(rng.normal(size=a.shape))
    c = prior.factors(a,r,[.05])[.05]['Floor']
    p = prior.apply(a,r,'Floor',.05,c)
    estimate,scale = score.project(torch.from_numpy(a),torch.from_numpy(r))
    np.testing.assert_allclose(p,estimate.numpy(),atol=2.e-11,rtol=0.)
    np.testing.assert_allclose(c,scale.numpy(),atol=2.e-11,rtol=0.)


def search():
    rng = np.random.default_rng(5432)
    queries = rng.standard_normal((128,16))
    for count in (61,128,275):
        keys = rng.standard_normal((count,16))
        report = index.retrieve(keys,queries,True)
        src.EQ(report['chosen'][0],(queries@keys.T).argmax(1))
    keys = np.ones((31,16))
    # Exact arithmetic ties match the literal BLAS walk. The batched
    # ranking must still break ties by node on nonintegral queries.
    index.retrieve(keys,np.ones_like(queries),True)
    norm = keys/4
    lookup = index.retrieve(norm,queries)
    assert lookup['chosen'].max()==0


if __name__=='__main__':
    positions()
    projection()
    search()
    assert score.fixtures()>=5
    print('F543 position, projection, search and decision tests passed')
