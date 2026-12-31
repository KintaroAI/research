"""F484. Field boundaries, sign conventions, controls and stopping."""
import unittest
import numpy as np

import audit484
import edgepack_score as score
import edgepack_wire as wire


class TestPacking(unittest.TestCase):
    def test_zeros(self):
        x = np.zeros((3,2,28),dtype='f2')
        x[0,0] = -0.
        x[1,:] = -1
        x[2,:] = 1
        for b in wire.BITS:
            payload = wire.pack(x,b)
            self.assertEqual(len(payload),21*b)
            decoded = wire.decode(payload,3,b)
            self.assertTrue((decoded[0]==2.**-b).all())
            self.assertTrue((decoded[1]==-1+2.**-b).all())
            self.assertTrue((decoded[2]==1-2.**-b).all())
            if b==1:
                self.assertEqual(payload,bytes([255]*7+[0]*7+[255]*7))
                self.assertTrue((wire.decode(payload,3,b,True)[0]==1).all())

    def test_all(self):
        x = np.arange(0,2**16,dtype='u2').view('f2')
        x = np.resize(x[np.isfinite(x)&(np.abs(x)<=1)],(1200,2,28))
        for b in wire.BITS:
            payload = wire.pack(x,b)
            decoded = wire.decode(payload,len(x),b)
            self.assertEqual(wire.pack(decoded,b),payload)
            audit484.childbits(np.frombuffer(payload,'u1').reshape(len(x),-1),
                               x.reshape(len(x),56).astype('f4'),b)
            self.assertTrue(np.array_equal(decoded>=0,x>=0))
            self.assertLessEqual(np.max(abs(decoded.astype('f4')-x)),2.**-b)
            with self.assertRaises(AssertionError):
                wire.decode(payload[:-1],len(x),b)

    def test_fixed(self):
        with self.assertRaises(AssertionError):
            wire.pack(np.full((2,2,28),2.,dtype='f2'),2)
        with self.assertRaises(AssertionError):
            wire.pack(np.ones((2,2,28),dtype='f2'),5)
        x = np.full((1,2,28),-.125,dtype='f2')
        x[:,1] = .125
        self.assertEqual(wire.pack(x,4),bytes([17]*14+[153]*14))

    def test_decision(self):
        score.checks()
        def v(n):
            return np.full((64,8),float(n))
        x = {k:v(4) for k in ('Original','Raw16','Raw62','RawSwap2','Huffman')}
        x['Raw110'] = v(3.)
        x['Bit112'] = v(3.4)
        for k in (*score.LABELS,'Soft28','Direct'):
            x[k] = v(3.3 if k!='Q3' else 3.32)
            for tag in ('Swap','Broken','Latest'):
                x[k+tag] = v(3.6)
        old = np.broadcast_to(np.arange(8)<4,(64,8))
        tags = dict(old=old,new=~old)
        ctl = score.qualify(x,tags)
        result = score.assess(x,tags)
        audit484.verify(x,tags,result,ctl)
        self.assertEqual(score.combine(dict.fromkeys(score.PANEL,result))['shortest'],4)


if __name__=='__main__':
    unittest.main()
