"""F501. Exercise temporal routing, corruption, gradients, masks and locked decisions."""
import unittest

import numpy as np
import torch

import audit501
import edgepractice_fit as fit
import edgepractice_score as score
from subword_common import fingerprint


class Numeric:
    def __init__(self,kind='Tree'):
        self.label,self.message = kind,None

    def summary(self,x):
        return 3*x[:,0]+2*x[:,1]

    def terminal(self,x):
        return 5*x[:,0]-x[:,1]


class TestPractice(unittest.TestCase):
    def test_schedule(self):
        expected = fit.mixed.masks()
        actual = fit.schedule({k:fingerprint(v) for k,v in expected.items()})
        audit501.schedule(actual)
        self.assertTrue(np.array_equal(actual==4,~expected['Quarter']))
        self.assertTrue(np.array_equal(actual==2,expected['Eighth']))
        actual[0,0] = 12
        with self.assertRaises(AssertionError):
            audit501.schedule(actual)

    def test_route(self):
        x = torch.arange(24).reshape(6,4,1).expand(-1,-1,28)
        n = torch.tensor([2,3,4]*2)
        for kind in ('Tree','TreeLatest','TreeBroken'):
            a,b,c,d = x.unbind(1)
            old = b
            if kind=='TreeLatest':
                a,b,old = c,d,c
            if kind=='TreeBroken':
                a,b,old = a.roll(3,0),b.roll(3,0),b.roll(3,0)
            short = 5*c-d
            deep = 5*(3*a+2*b)-(3*c+2*d)
            for schedule in ('Right','Left'):
                triple = 5*old-3*c-2*d if schedule=='Right' else 5*(3*old+2*c)-d
                z = fit.route(Numeric(kind),x,n,schedule)
                for i,case in enumerate((short,triple,deep),2):
                    self.assertTrue(torch.equal(z[n==i],case[n==i]))

    def test_gradient(self):
        x = torch.randn(6,4,28,requires_grad=True)
        n = torch.tensor([2,3,4]*2)
        for name in ('Right','Left'):
            scores = fit.route(Numeric(),x,n,name)
            grad, = torch.autograd.grad(scores.sum(),x)
            active = (grad!=0).any(2).sum(1)
            self.assertTrue(torch.equal(active,n))

    def test_unchanged(self):
        x = torch.randn(6,4,28)
        for side in ('Left','Right'):
            model = Numeric()
            actual = fit.Three(model,side).emit(x)
            changed = x.clone()
            changed[:,0] += 1000
            self.assertTrue(torch.equal(actual,fit.Three(model,side).emit(changed)))
            self.assertTrue(torch.equal(actual,fit.route(model,x,torch.full((6,),3),side)))

    def test_decision(self):
        score.checks()
        def test(status):
            return dict(utility=status,matched=status,better=False,earlier=False)
        a = dict(tests={k+'Tree'+j:test('success' if k==j else 'negative')
                        for k in fit.NAMES for j in fit.NAMES},
                 retention={k+'Tree':dict(retained='inconclusive') for k in fit.NAMES})
        reports = dict.fromkeys(('base','other','novel'),a)
        reports['fresh'] = dict(a,retention={})
        result = score.combine(reports)
        self.assertEqual(result['decision'],'success')
        self.assertEqual(result['schedules']['Right']['held']['utility'],'negative')
        self.assertEqual(result['schedules']['Right']['all_practiced'],'inconclusive')


if __name__=='__main__':
    unittest.main()
