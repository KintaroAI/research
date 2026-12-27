import unittest
import numpy as np
import cautious as c


class Check(unittest.TestCase):
    def test_parent(self):
        model=c.st.Tree()
        model.train(np.array([[0]*9],np.int64))
        x=np.array([[0]*8+[1]],np.int64)
        old=model.score(x)
        newer=c.cautious(model).score(x)
        self.assertAlmostEqual(np.exp2(-newer['tree8'][0]),(8/9)**9/27)
        self.assertAlmostEqual(np.exp2(-old['tree8'][0]),.5**9/27)
        self.assertAlmostEqual(newer['counts'][0],old['counts'][0])
        self.assertEqual(model.score(x)['tree8'][0],old['tree8'][0])

    def test_vocabulary(self):
        model=c.st.Tree()
        model.train(np.array([[0]*8+[i] for i in range(27)],np.int64))
        changed=c.cautious(model)
        self.assertEqual(changed.levels[8]['distinct'].item(),216)

    def test_decision(self):
        a={k:{'tree8':2.} for k in 'SG'}
        b={k:{'tree8':1.89} for k in 'SG'}
        self.assertTrue(c.shifts(a,b)['passed'])
        b['G']['tree8']=2.051
        self.assertFalse(c.shifts(a,b)['passed'])
