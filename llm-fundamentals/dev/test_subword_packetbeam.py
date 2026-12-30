"""Independent CPU comparisons on generated layouts and ties."""
import unittest

import numpy as np
import torch

import audit412
import packetbeam_index as index


class PacketTests(unittest.TestCase):
    def test_cost(self):
        for width,want in [(4,(86,16)),(16,(286,64)),(64,(894,256))]:
            self.assertEqual(index.cost(16384,width),want)
            self.assertEqual(audit412.cost(16384,width),want)
        self.assertEqual(sum(index.cost(16384,16))+32,382)
        with self.assertRaises(AssertionError):
            index.cost(16385,16)

    def test_layout_and_trace(self):
        rng = np.random.default_rng(4122)
        x = rng.normal(size=(1024,32)).astype('f4')
        q = rng.normal(size=(533,32)).astype('f4')
        dense = np.argsort(-(q.astype('f8')@x.astype('f8').T),axis=1,kind='stable')[:,:16]
        assigned = []
        for kind in index.KINDS:
            layout = index.build(x,kind)
            check = audit412.construct(x,kind)
            for a,b in zip(layout,check,strict=True):
                np.testing.assert_array_equal(a,b)
            for w in (4,16,64,256):
                actual,score,trace = index.search(torch.tensor(x),torch.tensor(q),layout,w)
                expected,proof = audit412.visit(x,q,check,w)
                self.assertEqual(trace,proof)
                np.testing.assert_array_equal(actual,expected)
                self.assertTrue(torch.all(score[:,:-1]>=score[:,1:]))
                if w==256:
                    np.testing.assert_array_equal(expected,dense)
                if w==16:
                    assigned.append(expected)
        self.assertFalse(np.array_equal(*assigned))

    def test_everything_tied(self):
        q = np.ones((8,16),dtype='f4')
        x = np.zeros((128,16),dtype='f4')
        for kind in index.KINDS:
            layout = index.build(x,kind)
            self.assertFalse(layout[1].any())
            ids,_,trace = index.search(torch.tensor(x),torch.tensor(q),layout,4)
            np.testing.assert_array_equal(ids,np.tile(np.arange(16),(8,1)))
            self.assertEqual(trace,audit412.visit(x,q,layout,4)[1])

    def test_placements(self):
        key = np.zeros((16,1))
        key[0,0] = .9
        child = np.zeros((16,2,1))
        child[1,1,0] = .75
        q = np.ones((1,1))
        selection = audit412.choose(np.arange(16)[None,:],q,key,q,child)
        self.assertEqual(selection.tolist(),[[0,1]])

    def test_thresholds(self):
        dense = np.ones((256,2),dtype=bool)
        sparse = dense.copy()
        sparse[::2] = False
        cases = dict(Grouped16=sparse,GroupedChild=sparse,Arrival16=np.zeros_like(dense))
        self.assertEqual(index.compare(cases,dense,512)['decision'],'success')
        self.assertEqual(index.compare(cases,dense,513)['decision'],'negative')
        sparse[1,1] = False
        self.assertEqual(index.compare(cases,dense,382)['decision'],'negative')
        sparse[1,1] = True
        cases['Arrival16'] = sparse.copy()
        self.assertEqual(index.compare(cases,dense,382)['decision'],'negative')


if __name__=='__main__':
    unittest.main()
