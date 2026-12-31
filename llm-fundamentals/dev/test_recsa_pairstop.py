"""F578. Packed addresses, exact early completion, ties and resource boundaries."""
import numpy as np

import audit578_search as truth
import recsa_pairstop_index as native
import recsa_pairstop_stats as stats

eq = np.testing.assert_array_equal


def exercise(lib,raw,queries,limits,weights):
    records = np.asarray(raw,dtype='u2')
    tables,storage = native.make(records)
    expected,space = truth.rows(records.tolist())
    assert space==storage
    trips = [truth.check(expected,t.tolist(),b,weights) for t,b in zip(queries,limits,strict=True)]
    for k in native.NAMES:
        addresses,work = native.arguments(lib,tables,k,queries,limits,weights)()
        eq(addresses,[t[0] for t in trips])
        eq(work,[t[1][k] for t in trips])
        assert ((addresses!=-1).sum(1)<=limits).all()
    return tables


def tests(lib):
    seq = np.arange(16)
    words = np.r_[0,1,2,623,624,625,626,627,1248,1249,1250,1875,2500,6250,9375,9999]
    q = np.stack((words,seq,np.arange(912,928),words,words,words,seq))
    quotas = np.array([1,7,64,0,31,64,55])
    text = np.vstack((np.tile(words[:8],(93,1)),words[-8:],seq[:8],seq[-8:]))
    w = np.ones(10000)
    tables = exercise(lib,text,q,quotas,w)
    exercise(lib,text,q,quotas,np.arange(10000,dtype=float))
    rng = np.random.default_rng(5781)
    docs = np.array([rng.choice(41,8,replace=False) for _ in range(1024)])
    queries = np.array([np.sort(rng.choice(46,16,replace=False)) for _ in range(160)])
    exercise(lib,docs,queries,rng.integers(0,65,size=160),rng.random(10000))
    exercise(lib,np.full((24,8),65535),q,quotas,w)
    old = tables[0].copy()
    old['slots'] = old['slots'].copy()
    old['slots'][:5] = [0,255,256,65536,2**24-1]
    saved = native.compact(old)['slots']
    eq(saved[:15],[0,0,0,255,0,0,0,1,0,0,0,1,255,255,255])
    old['slots'][0] = 2**24
    with np.testing.assert_raises(AssertionError):
        native.compact(old)
    space = [[dict(bytes=100),dict(bytes=65)]]*2
    control = dict(bytes=[100],probes=[100])
    def score(cost=100,work=70):
        policy = dict(bytes=[cost],probes=[work])
        return stats.decision(space,dict(Original=control,Both=policy))['decision']
    assert score()=='success'
    assert score(101)=='negative' and score(work=71)=='negative'
    space[0][1]['bytes'] = 66
    assert score()=='negative'
    assert stats.timed(np.ones((2,8,4,2)))['Both']['ratio']==1
    check = np.arange(8).reshape(1,8)
    assert stats.section(check,'Both')['bytes']==[58,58]


if __name__=='__main__':
    assert __debug__
    tests(native.compile_module()[0])
    print('Packed postings, boundaries, ties, upper limits and zero quota passed')
