import unittest
import numpy as np
import context_utility as cost
from repair_wire import take14


class Tests(unittest.TestCase):
    def test_sequence_axis(self):
        import torch
        from subword_model import Reader
        model = Reader(layers=1).eval()
        for width in (16,79):
            x = torch.zeros((3,width),dtype=torch.long)
            select = (slice(None),slice(-16,None))
            with torch.no_grad():
                actual = model(x,select=select)
                expected = model(x)[:,-16:]
            self.assertEqual(actual.shape,(3,16,10000))
            torch.testing.assert_close(actual,expected,rtol=0.,atol=2e-6)

    def test_packing(self):
        x = np.arange(64*4).reshape(4,64)
        for k in range(1,65):
            y,wire = cost.tails(x,k)
            np.testing.assert_array_equal(y,x[:,-k:])
            self.assertEqual(wire.shape,(4,(14*k+7)//8))
            if 14*k%8:
                wire = wire.copy()
                wire[0,-1] |= 1
                with self.assertRaises(AssertionError):
                    take14(bytes(wire[0]),k)

    def test_donors(self):
        x = np.arange(8*64).reshape(8,64)
        r = {'Hybrid':(np.zeros((8,96),dtype='u1'),x+1,None)}
        c,w,_ = cost.contexts(x,r)
        self.assertEqual(w[cost.PRIMARY],110)
        self.assertEqual(cost.matched(110),'Last62')
        np.testing.assert_array_equal(c[cost.PRIMARY][:,-8:],x[:,-8:])
        np.testing.assert_array_equal(c['Swapped8tail'][:,:56],np.roll(x+1,4,axis=0)[:,:56])

    def test_paired(self):
        for value in (-1.,0.,1.):
            rec = cost.gap(np.full(128,value))
            self.assertEqual(rec['ci95'],[value,value])

    def test_gate(self):
        ref = np.zeros((20,16))
        rates = dict(Last64=1.,Last62=1.02,Last8=1.5,Swapped8tail=2.,Hybrid=3.,Hybrid8tail=1.04,
                     Last54=1.30)
        for target,decision,efficient in [(1.04,'success',False),(1.,'success',True),(1.08,'negative',False)]:
            rates[cost.PRIMARY] = target
            out = cost.summary({k:ref+v for k,v in rates.items()},{k:ref for k in rates},ref,
                               dict(Hybrid=96,Hybrid8tail=110))
            self.assertEqual(out['decision'],decision)
            self.assertEqual(out['efficient'],efficient)


if __name__=='__main__':
    unittest.main()
