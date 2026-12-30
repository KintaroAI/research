"""F314. Paired synthetic training blocks exercise nested interventions."""
import unittest

import numpy as np
import torch

import subword_dose as dose


class Dose(unittest.TestCase):
    def setUp(self):
        self.train = np.arange(1000,dtype='<u2')
        self.starts = np.arange(64).reshape(2,32)%5
        self.draws = dict(pos=np.zeros_like(self.starts),ids=self.starts+500)
        self.extra = dose.extra(self.draws)

    def test_nested(self):
        b = dose.extra(self.draws)
        for k,x in b.items():
            np.testing.assert_array_equal(x,self.extra[k])
            np.testing.assert_array_equal(x[:,0],self.draws[k].ravel())
        self.assertEqual(len(set(b['pos'].ravel())),64)
        for row in b['pos']:
            self.assertEqual(len(set(row)),8)

    def test_both_copies(self):
        old = self.train.copy()
        for width in (4,8):
            rows,orig = dose.prepared(self.train,self.starts,self.extra,width)
            y = torch.as_tensor(rows.astype('i'))
            for i in range(2):
                out = dose.fit.batch(y,torch.arange(32)+32*i,'Uniform',
                                     *[torch.as_tensor(self.draws[k][i]) for k in ('pos','ids')])
                for j,start in enumerate(self.starts[i]):
                    r = i*32+j
                    src = old[start:start+64].copy()
                    for h in range(width):
                        p = self.extra['pos'][r,h]
                        self.assertEqual(orig[r,h],src[p])
                        src[p] = self.extra['ids'][r,h]
                    np.testing.assert_array_equal(src,out[j].numpy())
            np.testing.assert_array_equal(self.train,old)

    def test_exposure(self):
        for width in (4,8):
            rows,old = dose.prepared(self.train,self.starts,self.extra,width)
            for n in (1,2):
                counts = dose.exposure(rows,old,self.extra,n,width)
                truth = self.train[self.starts[:n].reshape(-1,1)+np.arange(64)]
                freq = lambda x:np.bincount(x.ravel(),minlength=10000)
                np.testing.assert_array_equal(freq(truth),counts['source'])
                actual = truth.copy()
                actual[np.arange(32*n)[:,None],self.extra['pos'][:32*n,:width]] = self.extra['ids'][:32*n,:width]
                np.testing.assert_array_equal(freq(actual),counts['actual'])
                self.assertEqual(counts['changed'],np.count_nonzero(actual!=truth))
                self.assertEqual(counts['positions'].sum(),32*n*width)

    def test_coincidences(self):
        self.extra['ids'] = self.train[self.starts.reshape(-1,1)+self.extra['pos']]
        rows,old = dose.prepared(self.train,self.starts,self.extra,8)
        counts = dose.exposure(rows,old,self.extra,2,8)
        self.assertEqual(counts['changed'],0)
        np.testing.assert_array_equal(counts['actual'],counts['source'])
        np.testing.assert_array_equal(counts['added'],counts['removed'])

    def test_screens(self):
        dose.controls()


if __name__=='__main__':
    unittest.main()
