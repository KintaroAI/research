import unittest
import numpy as np
import suffix_tree as tree


class Local(unittest.TestCase):
    def test_unseen(self):
        model = tree.Tree()
        model.train(np.array([[0]*8+[i] for i in [1,2,3]],np.int64))
        probe = np.array([[26]*8+[i] for i in range(27)],np.int64)
        scores = model.score(probe)
        for arm in tree.METHODS:
            self.assertAlmostEqual(np.exp2(-scores[arm]).sum(),1)
        q=(1+3/27)/6
        self.assertAlmostEqual(np.exp2(-scores['tree8'][1]),q)
        self.assertAlmostEqual(np.exp2(-scores['flat8'][1]),1/27)

    def test_online_equals_pooled(self):
        x = np.random.default_rng(17).integers(0,27,(1000,9),dtype=np.int64)
        a,b = tree.Tree(),tree.Tree()
        a.train(x[:300])
        a.train(x[300:])
        b.train(x)
        self.assertEqual(a.describe(),b.describe())
        for key,v in a.records().items():
            np.testing.assert_array_equal(v,b.records()[key])
        self.assertEqual(len(a.records()),45)

    def test_repeated(self):
        x = np.random.default_rng(0).integers(0,4,(250,9),dtype=np.int64)
        a,b = tree.Tree(), tree.Tree()
        a.train(x)
        b.train(np.tile(x,(4,1)))
        left,right=a.score(x),b.score(x)
        np.testing.assert_array_equal(left['counts'],right['flat4'])
        np.testing.assert_array_equal(left['repeat'],right['tree8'])

    def test_reject(self):
        s = {k:dict(tree8=1.) for k in 'SG'}
        self.assertFalse(tree.check_early(s,1.))
        s['G']['tree8']=np.log2(27)
        self.assertTrue(tree.check_early(s,6.))
        cases={f'{n}-{k}-{v}':dict(gain=.02,tree8=1.,flat8=2.,tree4=1.5)
               for n in (64,512) for k in 'SG' for v in ('both','chunks','ordered')}
        self.assertTrue(tree.decide(cases)['passed'])
        cases['512-S-ordered']['gain']=.01
        self.assertFalse(tree.decide(cases)['passed'])
