"""CPU checks for F343 fixed budgets, contiguous grouping, byte packing and counts."""
import unittest

import numpy as np
import torch

import audit343
from audit266 import pack_reference,unpack_reference
import subword_fixedbytes as study


class BreadthTests(unittest.TestCase):
    def test_layouts(self):
        for n,total in ((256,5),(512,9)):
            expected = set(audit343.definitions(n))
            layouts = study.layouts(n)
            actual = {(study.key(n,w,b),w,b,n//w*64*b) for w,b in layouts}
            self.assertEqual(actual,expected)
            self.assertEqual(len(actual),total)
            self.assertEqual(layouts[0],(256,16))
            self.assertEqual({y[-1] for y in actual},{1024} if n==256 else {1024,2048})

    def test_interleave(self):
        for width in (16,32,64,128,256):
            m = 256//width
            values = np.arange(3*2*m*1024,dtype='i4').reshape(3,2,m,1024)
            first,following = [values[:,j].reshape(-1,1024) for j in (0,1)]
            np.testing.assert_array_equal(study.join(first,None,width),first)
            np.testing.assert_array_equal(study.join(first,following,width),values.reshape(-1,1024))

    def test_bins(self):
        x = np.random.default_rng(44).normal(scale=1/16,size=(512,2,256)).astype('<f2')
        x[0] = 0
        for bits in (8,4,2,1):
            wire = study.pack(torch.from_numpy(x).float(),bits)
            np.testing.assert_array_equal(wire,pack_reference(x,bits))
            decoded = study.unpack(wire,bits,'cpu').numpy()
            np.testing.assert_allclose(decoded,unpack_reference(wire,bits),rtol=.00051,atol=1e-7)

    def test_scores(self):
        rng = np.random.default_rng(336)
        ids = rng.integers(0,200,size=(512,256),dtype='<u2')
        top = np.arange(100)
        got = ids.copy()
        got[19,127:130]+=1
        cost = rng.random(ids.shape)
        donor = np.roll(got,256,axis=0)
        wire = rng.integers(0,256,size=(512,1024),dtype='u1')
        item = study.measure(ids,top,128,8,got,cost,donor,wire)
        self.assertEqual((item['whole'],item['exact'],item['slots']),(511,1022,4))
        record = dict(wire=wire,pred=got,donor=donor,loss=cost)
        check = lambda:audit343.recount(record,item,ids,top,wire,256,128,8,1024)
        self.assertEqual(check().sum(),3)
        item['exact']+=1
        with self.assertRaises(AssertionError):
            check()

    def test_interval(self):
        a = np.ones((64,256),dtype=bool)
        b = a.copy()
        a[:4,:16] = False
        change = study.paired(a,b)
        self.assertEqual(change['estimate'],-1/256)
        audit343.interval((~b).sum(1),(~a).sum(1),256,change)
        with self.assertRaises(AssertionError):
            audit343.interval((~a).sum(1),(~b).sum(1),256,change)

    def test_gate(self):
        a = dict(acc=.9,shuffle=.5)
        pair = dict(estimate=.10,ci95=[.01,.2])
        check = lambda:study.criteria(a,pair,.95)['decision']
        self.assertEqual(check(),'success')
        for d,k,v in ((a,'acc',.899),(a,'shuffle',.61),(pair,'estimate',.099),(pair,'ci95',[0.,.2])):
            prior = d[k]
            d[k] = v
            self.assertEqual(check(),'negative')
            d[k] = prior
        self.assertEqual(study.criteria(a,pair,.96)['decision'],'negative')
        self.assertEqual(study.criteria(a,pair)['decision'],'success')


if __name__=='__main__':
    unittest.main()
