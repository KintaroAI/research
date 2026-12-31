"""F562. Exercise stale weights and fixed thresholds before the comparison."""
import unittest
import numpy as np

from recsa_fastpost_index import Posting,check,equivalent
from rare_index import events
import recsa_livepost_index as live
from recsa_livepost_bench import verdict


def boundaries():
    q={'insert':{'ratio':{'Eager':.1}},'query':{'ratio':{'Eager':1.2}},'total':{'ratio':{'Original':.5}}}
    counts=dict(table=128,post=1024,weights=4096)
    meta=dict(final=dict(counts),cold=counts,insert_calls=0,max_calls=191)
    def passes():
        return verdict({'478':{'49152':{'Query':q}}},{'bank':meta})['decision']=='success'
    assert passes()
    for name,z in q.items():
        r=z['ratio']
        k=next(iter(r))
        expected=r[k]
        r[k]=np.nextafter(expected,2.)
        assert not passes()
        r[k]=expected
    meta['final']['weights']+=1
    assert not passes()
    meta['final']['weights']-=1
    meta['max_calls']+=1
    assert not passes()


def checks(libs):
    boundaries()
    letters=np.ones(10000,bool)
    letters[0]=False
    x=np.ones((310,128),'u2')
    x[3]=2
    old=np.random.default_rng(5621)
    x[33:]=old.integers(3,10000,(277,128),dtype='u2')
    query=np.stack([np.full(96,id,'u2') for id in (0,1,2,3)])
    for mode in live.MODES:
        store=live.new(libs,mode,x,letters)
        previous=None
        for n in (16,17,18,32,33,100,310):
            calls=store.grow(n)
            ref=Posting(x[:n],letters)
            equivalent(store,ref)
            result=store.query(query)
            check(result,ref.batch(query))
            if mode!='Original':
                assert calls==(n if mode=='Eager' else 0)
                expected=[sum(t in ref.df for t in events(q,letters)) for q in query]
                np.testing.assert_array_equal(result['calls'],np.zeros(4) if mode=='Eager' else expected)
            assert np.array_equal(result['pool'][0,:16],np.arange(16))
            assert result['work'][1,2]==2*min(n-1,16)
            assert result['pool'][2,0]==3
            if previous is not None:
                # Token 2 and pair (2,2) retain document frequency 1.
                # Reusing the old weights despite new n must fail.
                broken={k:v.copy() for k,v in result.items()}
                broken['scores'][2,0]=previous
                try:
                    check(broken,result)
                except AssertionError:
                    pass
                else:
                    raise AssertionError('Stale logarithm matched')
            previous=result['scores'][2,0]


class Checks(unittest.TestCase):
    def test_growth(self):
        libs,_=live.compile_modules()
        checks(libs)


if __name__=='__main__':
    unittest.main()
