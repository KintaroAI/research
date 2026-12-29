import unittest
import numpy as np
import attention_allocate as a


class Allocation(unittest.TestCase):
    def setUp(self):
        self.row=np.random.default_rng(183).random((18,4,3,13))

    def test_options(self):
        self.assertEqual(len(set(map(tuple,a.OPTIONS))),13)
        self.assertTrue(np.all(a.SIZES[a.OPTIONS].sum(-1)==64))
        self.assertEqual(a.fixture(),10)

    def test_causal(self):
        self.assertEqual(a.controls(self.row,self.row[::-1]),18)
        hidden=self.row.copy()
        hidden[:,:,1:]=np.nan
        self.assertTrue(np.isfinite(a.decisions(a.fit(self.row),hidden)).all())

    def test_constant(self):
        self.row[:,:,:,7:]=0
        fit=a.fit(self.row)
        self.assertTrue(np.all(a.decisions(fit,self.row)==a.choose(a.gain(self.row).mean(0))))

    def test_gradient_free_reference(self):
        gains=a.gain(self.row)
        self.assertEqual(a.choose(gains).tolist(),list(map(a.reference,gains)))
        with self.assertRaises(ValueError):
            a.choose(gains[:,:2])


if __name__=='__main__':
    unittest.main()
