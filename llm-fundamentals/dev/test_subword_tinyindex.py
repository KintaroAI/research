"""F338. Bit-level controls, a deliberate lookup failure and screening boundaries."""
import unittest

import numpy as np

import keyrate_codec as codec
import tinyindex_wire as wire
import tinyindex_probe as probe
from beam_probe import membership


def packing():
    for fields in (2,8,32):
        raw=np.tile(np.arange(4096,dtype='<u2')[:,None],(1,fields))
        encoded=codec.pack(raw)
        assert encoded.shape==(4096,3*fields//2)
        np.testing.assert_array_equal(codec.unpack(encoded),raw)
        changed=encoded.copy()
        changed[:,-1]^=128
        raw[:,-1]^=2048
        np.testing.assert_array_equal(codec.unpack(changed),raw)
    for b,limits in wire.QUANTIZED.items():
        levels=2**(b//64)
        expected=np.tile(np.arange(levels),512//levels)[None]
        levels_in=(expected//2+.5)*(.75 if b==192 else 1.)
        values=np.where(expected%2,levels_in,-levels_in)/np.sqrt(512)
        packet=wire.pack_scalar(values,b)
        assert packet.shape==(1,b)
        restored=wire.unpack_scalar(packet)
        np.testing.assert_array_equal(restored,(expected//2*2+1)*np.sign(values))
        assert wire.levels(np.array([0.]),b)[0]==1
        for j,level in enumerate(limits):
            x=level/np.sqrt(512)
            y=wire.levels(np.array([x*.99999,x*1.00001]),b)
            assert tuple(y)==(1+2*j,3+2*j)
    vectors=np.random.default_rng(3381).normal(size=(254,512)).astype('<f2')
    projection=codec.projection()
    sign=wire.write('Sign48',vectors,None,projection)
    for n in (3,12):
        np.testing.assert_array_equal(wire.write('Sign'+str(n),vectors,None,projection),sign[:,:n])
    return 4096


def controlled():
    table=np.zeros((32,4096,16),dtype='<f2')
    table[:,0]=1/np.sqrt(512)
    table[:,1]=-table[:,0]
    tree=np.arange(384,dtype='<i2').reshape(128,3)
    ids=np.ones((384,32),dtype='<u2')
    ids[:3]=0
    leaves=codec.pack(ids)
    parent=np.full((254,512),-1/np.sqrt(512),dtype='<f2')
    parent[2**np.arange(1,8)-2]*=-1
    return {48:table},tree,leaves,parent


def poison():
    books,tree,leaves,parent=controlled()
    for kind in ('Half','Sign48','Q128'):
        for sign,target in ((1,1),(-1,-1)):
            projection=codec.projection()
            encoded=wire.write(kind,sign*parent,books,projection)
            visits,chosen,similarity=wire.route(kind,encoded,leaves[:1],tree,leaves,books,projection,1)
            assert visits.shape==(1,14) and chosen.shape==(1,3)
            np.testing.assert_allclose(similarity,target,atol=1e-12)
            assert (0 in chosen[0])==(sign==1)
    return 3


def checks():
    np.testing.assert_allclose(membership(np.zeros((2,14))),10/14)
    assert not membership(np.full((1,24),-np.inf)).any()
    base=np.full((768,2),[.5,.4])
    same={k:base.copy() for k in wire.ALL}
    assert probe.consider(same)['winner']=='Fit3'
    for k in wire.CANDIDATES:
        same[k][:]=[.45,.37]
    assert probe.consider(same)['decision']=='success'
    for k in wire.CANDIDATES:
        same[k][:,1]=.4301
    assert probe.consider(same)['decision']=='negative'
    same['Q128'][:]=[.45,.4]
    same['Q128'][:384,0]=.35
    same['Q128'][384:,0]=.55
    assert probe.consider(same)['decision']=='inconclusive'
    assert probe.cost('Half',8)['payload']==81024
    assert probe.cost('Fit48',8)['payload']==4896
    assert probe.cost('Q128',8)['payload']==11136
    return 4


class Tests(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(packing(),4096)

    def test_damaged(self):
        self.assertEqual(poison(),3)

    def test_thresholds(self):
        self.assertEqual(checks(),4)

    def test_dictionaries(self):
        books,tree,leaves,parent=controlled()
        encoded=wire.write('Fit48',parent,books,None)
        x=wire.route('Fit48',encoded,leaves[:2],tree,leaves,books,None,1)
        np.testing.assert_array_equal(x[1],np.tile(np.arange(3),(2,1)))

    def test_occupied(self):
        books,_,leaves,_=controlled()
        ids=wire.occupied(leaves)
        self.assertTrue(all(len(g)==2 for g in ids))
        table=wire.scan(leaves[:2],leaves,books[48],ids)
        np.testing.assert_allclose(table[:,:3],1.)
        np.testing.assert_allclose(table[:,3:],-1.)
        ids[1]=ids[1][:1]
        with self.assertRaises(AssertionError):
            wire.scan(leaves[:1],leaves,books[48],ids)

    def test_order_sensitive_bits(self):
        x=np.ones((1,512))
        z=wire.pack_scalar(x,192)
        z[0,0]^=1
        out=wire.unpack_scalar(z)
        self.assertEqual((out<0).sum(),1)
        self.assertEqual(out[0,0],-7.)

    def test_budget(self):
        for b,n in zip(wire.BEAMS,(14,26,46,78,126,190,254,254),strict=True):
            self.assertEqual(probe.cost('Half',b)['scores'],n+3*b)

    def test_zero_vector(self):
        with self.assertRaises(AssertionError):
            wire.write('Q64',np.zeros((254,512),dtype='<f2'),None,None)


if __name__=='__main__':
    unittest.main()
