"""CPU checks for F410 selection, ties, damage and interval boundaries."""
import unittest

import numpy as np
import torch

import audit410
import rerank_score as rule


class Tests(unittest.TestCase):
    def test_reference(self):
        gen = np.random.default_rng(4102)
        q,k,q2,k2 = [gen.normal(size=shape).astype('f4')
                     for shape in ((512,128),(256,128),(512,128),(256,2,128))]
        k[211:] = k[0]
        q[0] = 0
        q2[0] = 0
        expected,choice = audit410.choose(q,k,q2,k2)
        top,score = rule.shortlist(torch.tensor(q),torch.tensor(k),128)
        np.testing.assert_array_equal(top,expected)
        np.testing.assert_array_equal(top[0],np.arange(128))
        second = rule.strongest(torch.tensor(q2),torch.tensor(k2)[top])
        actual = rule.decide(top,score,second)
        for k in actual:
            np.testing.assert_array_equal(actual[k],choice[k])
            self.assertEqual(actual[k][0],0)

    def test_budget_and_tie(self):
        pos = torch.arange(127,-1,-1).repeat(8,1)
        z = torch.zeros_like(pos).float()
        child = z.clone()
        child[:,3] = .2
        child[:,4:6] = .5
        child[:,-1] = .8
        result = rule.decide(pos,z,child)
        for k,v in [('Sum1',127),('Sum4',124),('Sum16',123),('Sum128',0),('Child',123)]:
            self.assertTrue((result[k]==v).all())
        z[:,0] = 1
        changed = rule.decide(pos,z,child)
        self.assertTrue((changed['Sum16']==127).all())
        self.assertTrue((changed['Child']==123).all())
        self.assertTrue((result['Child']==123).all())

    def test_damage(self):
        n = 65536
        donor = rule.shifts(n)
        self.assertEqual(donor.shape,(n,16))
        self.assertTrue((donor!=np.arange(16)).all())
        np.testing.assert_array_equal(np.sort(donor,axis=1),np.tile(np.arange(16),(n,1)))
        np.testing.assert_array_equal(donor[:100],rule.shifts(100))
        self.assertEqual(np.unique(donor[:,0]).size,15)

    def test_gates(self):
        markers = {tag:np.zeros((256,2),dtype=bool) for tag in rule.LABELS}
        markers['Sum16'][::8] = True
        self.assertEqual(rule.outcome(markers)['decision'],'success')
        markers['Damaged'] = markers['Sum16'].copy()
        self.assertEqual(rule.outcome(markers)['decision'],'negative')
        markers['Damaged'][:] = False
        markers['Sum1'][:,1] = markers['Sum16'][:,1]
        self.assertFalse(rule.outcome(markers)['checks']['joint'])

    def test_gain_loss(self):
        a,b = np.array([[0,0,1,1,1],[0,1,0,0,1]],bool)
        self.assertEqual(rule.changes(a,b),dict(gained=1,lost=2))


if __name__=='__main__':
    unittest.main()
