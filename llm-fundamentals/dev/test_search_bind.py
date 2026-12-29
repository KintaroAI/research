import unittest
import numpy as np
import search_records as r


class Binding(unittest.TestCase):
    def setUp(self):
        self.x=r.probe(775)
        self.ref=r.check_groups(self.x)

    def test_generator(self):
        np.testing.assert_array_equal(self.x,r.probe(775))
        self.assertFalse(np.array_equal(self.x,r.probe(776)))
        self.assertTrue(r.measure(self.x[:,-1],self.ref)['passed'])

    def test_corruptions(self):
        x=self.x.copy()
        x[0,-1]=123
        with self.assertRaises(AssertionError):
            r.parse(x)
        with self.assertRaises(AssertionError):
            r.parse(r.erase(self.x))

    def test_ignorant(self):
        ask_a=self.ref[::2,2].repeat(2)
        no_swap=self.ref[:,2].reshape(96,4)[:,[0,1,0,1]].reshape(-1)
        for response in (ask_a,no_swap):
            m=r.measure(response,self.ref)
            self.assertEqual((m['correct'],m['decoy'],m['whole']),(192,192,0))

    def test_band_boundary(self):
        labels=self.ref.copy()
        x=labels[:,2].copy()
        x[np.where(labels[:,0]<10)[0][:12]]=33
        self.assertTrue(r.measure(x,labels)['passed'])
        x[np.where(labels[:,0]<10)[0][12]]=33
        self.assertFalse(r.measure(x,labels)['passed'])


if __name__=='__main__':
    unittest.main()
