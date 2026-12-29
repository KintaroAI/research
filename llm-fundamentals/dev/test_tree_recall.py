import unittest

import numpy as np
import tree_recall as r


class TestNames(unittest.TestCase):
    def test_wrong_one_direction(self):
        rows=[{'original':0}]*2
        biased=np.array([[[1.,0.],[1.,0.]],[[0.,1.],[0.,1.]]])
        a=r.measure(biased,rows)
        self.assertEqual((a['both'],a['accuracy']),(0,.5))

    def test_disposition(self):
        a=np.tile(np.eye(2),(512,1,1))
        v={arm+'-1461':dict(scores=s) for arm,s in [('Tree',a),('Dense',a),('Erased',a*0)]}
        self.assertTrue(r.compare(v,1461)['passes'])
        v['Erased-1461']['scores']=a.copy()
        self.assertFalse(r.compare(v,1461)['passes'])

    def test_counterfactual(self):
        rows=[{'original':0}]
        scores=np.array([[[1.,2.],[2.,1.]]])
        a=r.measure(scores,rows)
        self.assertEqual((a['both'],a['reversed'],a['median']),(0,1,-1.))


if __name__=='__main__':
    unittest.main()
