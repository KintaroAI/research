"""F463. Exact records, sign bottleneck and matched donor tests."""
import unittest

import numpy as np
import torch

from audit463 import verify_huffman, verify_report, keywords
import envelope_fit as fit
import envelope_score as score
import envelope_wire as wire
import repair_wire


class TestEnvelope(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.x = self.rng.integers(0,10000,(32,62),dtype='u2')

    def test_records(self):
        signs = self.rng.choice([-1,1],size=(32,28))
        signs[0,:14],signs[0,14:] = 1,-1
        v = self.rng.uniform(-1,1,(32,28)).astype('f2')
        for kind,code in [('JointBit',signs),('Soft',v),('Rare',self.x[:,4:6])]:
            data = wire.emit(kind,self.x,code)
            self.assertEqual(len(data),32*wire.STRIDE[kind])
            if kind=='JointBit':
                self.assertEqual(data[:3],bytes([255,252,0]))
            value,tail = wire.parse(kind,data,32)
            np.testing.assert_array_equal(value,code)
            np.testing.assert_array_equal(tail,self.x[:,-14:])
            with self.assertRaises(AssertionError):
                wire.parse(kind,data[:-1],32)
            if kind=='Soft':
                with self.assertRaises(AssertionError):
                    wire.parse(kind,data[:-1]+bytes([data[-1]+1]),32)
        for k,l in [('Raw14',14),('Raw16',16),('Raw62',62)]:
            packet = wire.emit(k,self.x)
            idx,y = wire.parse(k,packet,32)
            self.assertIsNone(idx)
            np.testing.assert_array_equal(y,self.x[:,-l:])
        with self.assertRaises(AssertionError):
            wire.parse('Raw16',bytes([255])*28,1)

    def test_huffman(self):
        book = repair_wire.lengths(np.arange(10000))
        data = wire.huffman(self.x,book)
        self.assertEqual(len(data),32*28)
        bits = np.unpackbits(np.frombuffer(data,dtype='u1').reshape(32,28),axis=1)
        mean = verify_huffman(bits,self.x,book)
        decoded = wire.suffixes(data,32,book)
        self.assertAlmostEqual(mean,np.mean(list(map(len,decoded))))
        for row,suffix in zip(self.x,decoded):
            self.assertEqual(row[-len(suffix):].tolist(),suffix)
        with self.assertRaises(AssertionError):
            wire.suffixes(bytes(28),1,book)

    def test_keywords(self):
        freq = np.ones(10000,dtype=int)
        x = self.x[:,:48]
        x[0] = 1
        x[1,-4:] = [1,3,4,3]
        x[2,:] = np.tile([2,7,5],16)
        freq[2] = 0
        picked = wire.keywords(x,freq)
        np.testing.assert_array_equal(picked,keywords(x,freq))
        np.testing.assert_array_equal(picked[:3],[[1,1],[4,3],[2,5]])

    def test_signs(self):
        x = torch.tensor([-.5,0.,.25],requires_grad=True)
        y = fit.sign(x.tanh())
        self.assertEqual(y.tolist(),[-1.,1.,1.])
        y.sum().backward()
        torch.testing.assert_close(x.grad,1-x.tanh().square())
        m = fit.Reader('JointBit',1.)
        z = m.emit(torch.randn(4,6,256))
        self.assertTrue((z.abs()==1).all())
        z.sum().backward()
        self.assertTrue(all(w.grad.abs().sum()>0 for w in m.writer.parameters()))

    def test_subgroups(self):
        rows = np.zeros((4,86),int)
        rows[0,:6] = [1,2,3,4,5,6]
        rows[2,17] = 3
        rows[0,44] = 6
        rows[0,62:70] = [1,1,2,3,4,5,6,7]
        letters = np.ones(8,bool)
        letters[4] = False
        counts = np.ones(8,int)
        counts[5] = 400001
        marks = score.groups(rows,letters,counts)
        np.testing.assert_array_equal(marks['early'][0],[1,0,1,0,0,0,0,0])
        np.testing.assert_array_equal(marks['new'][0],[0,0,0,0,0,0,0,1])

    def test_decisions(self):
        score.checks()
        def price(x):
            return np.full((32,16),float(x))
        data = {k:price(3) for k in wire.STRIDE}
        for k in score.MESSAGES:
            data[k+'Swap'] = price(4)
        data.update(JointBit=price(2.7),Raw62=price(2.1),Raw14=price(3.2))
        early = np.broadcast_to(np.arange(8)<4,(32,8))
        tags = dict(early=early,new=~early)
        r = score.evaluate(data,tags)
        self.assertEqual(r['compared']['JointBit'],'success')
        self.assertEqual(r['compared']['MeanBit'],'negative')
        self.assertEqual(r['learned'],'success')
        verify_report(data,r,score.control(data,tags),early,~early)


if __name__=='__main__':
    unittest.main()
