"""F550. Source-only fixtures for exact rounded ranking and growing dictionaries."""
import unittest

import numpy as np

import recsa_fastpost_index as index
from recsa_fastpost_time import verdict


def synthetic(lib):
    rng = np.random.default_rng(5501)
    letters = rng.random(10000)<.7
    letters[:3] = True
    letters[-1] = False
    x = rng.integers(0,400,(640,128),dtype='u2')
    # Equal records and repeating pairs must count at most once each.
    x[:21] = np.tile([1,2],64)
    q = np.vstack([x[:64,:96],x[128:192,:96],np.full((1,96),9999,'u2')]).astype('u2')
    growing = index.Native(lib,x,letters)
    for n in (32,256,640):
        growing.grow(n)
        py = index.Posting(x[:n],letters)
        index.equivalent(growing,py)
        ref = py.batch(q)
        result = growing.query(q)
        index.check(ref,result)
        assert np.array_equal(result['pool'][-1,:16],np.arange(16))
        assert (result['pool'][-1,16:]==-1).all() and (result['scores'][-1]==0.).all()
        assert result['work'][0,0]==4
        assert result['work'][0,2]==16*4
        assert np.array_equal(result['pool'][0,:16],np.arange(16))
    assert growing.space()['keys']>1000 and growing.space()['links']>growing.space()['keys']
    rebuilt = index.build(lib,x,letters,640)
    index.check(growing.query(q),rebuilt.query(q))
    broken = index.Posting(x,letters)
    broken.posting[1][0] = 100
    try:
        index.equivalent(growing,broken)
    except AssertionError:
        pass
    else:
        raise AssertionError('Damaged list survived')
    # Keys colliding in the first 16-slot table must coexist and survive growth.
    mask = lambda k: ((k*0x7feb352d)&0xffffffff)^(((k*0x7feb352d)&0xffffffff)>>15)
    colliders = [k for k in range(1,10000) if mask(k)&15==0][:24]
    collision = np.repeat(np.array(colliders,'u2')[:,None],128,axis=1)
    flags = np.ones(10000,bool)
    a = index.build(lib,collision,flags,len(collision))
    b = index.Posting(collision,flags)
    index.equivalent(a,b)
    index.check(a.query(collision[:,:96]),b.batch(collision[:,:96]))
    assert np.all(np.isfinite(result['scores']))
    report = dict(NativeShared=dict(search=dict(ratio=.25),total=dict(ratio=.5,faster=5)))
    base = dict(python=dict(storage=5),native=dict(storage=5))
    data = dict(test=dict(cold=base,growth=[base]))
    assert verdict({'478':report,'542':report},data)['decision']=='success'
    report['NativeShared']['total']['faster']=4
    assert verdict({'478':report},data)['decision']=='negative'
    base['native']['storage']=6
    assert not verdict({'478':report},data)['space_pass']


class Cases(unittest.TestCase):
    def test_rank(self):
        lib,_ = index.compile_module()
        synthetic(lib)


if __name__ == '__main__':
    unittest.main()
