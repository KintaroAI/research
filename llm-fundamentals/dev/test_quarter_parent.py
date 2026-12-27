import unittest

import numpy as np

import quarter_parent as q


class Cadence(unittest.TestCase):
    def test_clock(self):
        wins=0
        given=[]
        for k in (0,0,1,1,2,0,1,0,0,1,2,0,0,0):
            values=[2,2,2]
            values[k]=1
            leader,j=q.p.choose(values,0,q.policy(wins))
            wins+=int(leader==0)
            given.append(j)
        self.assertEqual(given,[-1,-1,1,1,2,-1,1,0,-1,1,2,-1,-1,0])

    def test_shared_prefix(self):
        base=dict(choice=np.full(9,-1),routed=np.ones(9),priors=np.ones(9),
                  leader=np.ones(9),losses=np.ones(9))
        log=dict(base,choice=np.array([-1,-1,-1,1,-1,-1,-1,1,-1]))
        self.assertEqual(q.check(log,1,base),4)
        log['routed']=np.zeros(9)
        with self.assertRaises(AssertionError):
            q.check(log,1,base)

    def test_budget(self):
        def loss(x,n):
            return dict(overall=x,G=x,X=x,updates=n)
        def ok(price,n):
            return q.decisions(loss(2,1024),loss(2.011,510),
                               dict(worst=.012,scores=loss(price,n)))['passed']
        self.assertTrue(ok(2.005,682))
        self.assertFalse(ok(2.005,683))
        self.assertFalse(ok(2.009,650))
        self.assertFalse(ok(2.012,600))
