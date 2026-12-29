"""CPU tests for F192 packed latent summaries."""
import unittest
import numpy as np
import latent_bits as b


class TestCode(unittest.TestCase):
    def setUp(self):
        self.table=np.array([[0.]*256,[1.]*256],dtype='f4')

    def test_known(self):
        x = np.tile(np.array([-3.,-.5,.5,3.],dtype='f4'),64).reshape(1,256)
        self.assertEqual(b.pack(x,2,self.table),bytes([228])*64)
        self.assertEqual(b.pack(x,1,self.table),bytes([204])*32)
        np.testing.assert_allclose(b.read(bytes([204])*32,1,self.table),.8*np.sign(x))

    def test_cost(self):
        x = np.random.default_rng(192).normal(size=(23,256)).astype('f4')
        for bits in b.BITS:
            raw=b.pack(x,bits,self.table)
            self.assertEqual(len(raw),23*bits*32)
            y=b.read(raw,bits,self.table)
            np.testing.assert_allclose(y,b.reference(raw,bits,self.table),atol=1e-6)
            if bits==32:
                np.testing.assert_array_equal(y,x)
            with self.assertRaises(ValueError):
                b.read(raw[1:],bits,self.table)

    def test_both_readers(self):
        def stats(a,x,e):
            return dict(unseen=dict(byte=a,exact=x),all=dict(relative=e))
        ref=stats(.98,.90,.04)
        self.assertTrue(b.qualifies(stats(.97,.86,.049),ref))
        for case in [(.95,.9,.04),(.98,.84,.04),(.98,.9,.051)]:
            self.assertFalse(b.qualifies(stats(*case),ref))


if __name__=='__main__':
    unittest.main()
