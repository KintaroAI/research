import unittest

import numpy as np

import split_trees as x


class Trees(unittest.TestCase):
    def test_budget(self):
        xrows=x.st.samples(b'where my love is there shall you be '*5)
        blob,info=x.compress(xrows,920)
        self.assertLessEqual(len(blob),920)
        self.assertEqual(len(blob),info['spent'])
        self.assertGreater(info['kept_nonroot'],0)
        info={k:dict(spent=x.HALF,rows=200 if k=='Pooled' else 100) for k in x.TREES}
        self.assertEqual(x.memory(info)['Detected'],x.BUDGET)
        info['Detected2']['spent']+=1
        with self.assertRaises(AssertionError):
            x.memory(info)

    def test_weights(self):
        loss={k:np.full(12,3.) for k in x.TREES}
        loss['Detected1'][1:]=0.
        before=x.scores(loss)
        self.assertEqual(before['DetectedPrior'][1],.5)
        self.assertLess(before['DetectedPrior'][2],.5)
        loss['Detected2'][6:]=0.
        alt=x.scores(loss)
        np.testing.assert_array_equal(before['DetectedPrior'][:7],alt['DetectedPrior'][:7])
        np.testing.assert_array_equal(before['Detected'][:6],alt['Detected'][:6])
        self.assertNotEqual(before['Detected'][6],alt['Detected'][6])
        self.assertTrue(np.allclose(before['Exact'],3.))

    def test_balance(self):
        ids=np.array([3,3,4,3,4,4])
        labels=np.array([0,0,0,1,1,1])
        values={'p':np.array([1.,1.,2.,4.,3.,3.])}
        result=x.group_cost(values,ids,labels,np.ones(6,bool),np.array([3,4]))
        self.assertEqual(result,{'S':{'p':1.5},'G':{'p':3.5},'mean':{'p':2.5}})

    def test_per_source(self):
        def gate(d):
            return x.decision({k:dict(Pooled=1.,Detected=v) for k,v in
                               zip(('all','S','G'),(.97,.90,d),strict=True)})['passed']
        self.assertTrue(gate(1.01))
        self.assertFalse(gate(1.03))
