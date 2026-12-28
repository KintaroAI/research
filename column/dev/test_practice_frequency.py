from unittest import TestCase
import torch
from practice_frequency import WRONG, corrected, qualify, score


class Frequencies(TestCase):
    def test_mass_and_direction(self):
        x = torch.tensor([[1,1,1,1],[5,1,1,1],[4,4,1,1]], dtype=torch.float64)
        prev = x.clone()
        z = corrected(x,'Adjusted')
        self.assertTrue(torch.equal(z[:2],x[:2]))
        self.assertTrue(torch.allclose(z[2], torch.tensor([3.,5.,1.,1.], dtype=torch.float64)))
        self.assertTrue(torch.equal(x,prev))
        self.assertEqual(len(set(WRONG)),9)
        for k in WRONG:
            self.assertTrue(all(str(i)!=j for i,j in enumerate(k)))
            self.assertTrue(torch.allclose(corrected(x,k).sum(1),x.sum(1)))

    def test_balanced(self):
        counts = torch.tensor([[4,3,2,1],[1,2,3,4]], dtype=torch.float64)
        self.assertTrue(torch.allclose(corrected(counts,'Adjusted'),counts))

    def test_losses(self):
        p = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[.5,.5]],dtype=torch.float64)
        a = torch.tensor([True,False,True,False])
        b = torch.tensor([False,True,True,False])
        s = score(p,torch.zeros(4,dtype=torch.long),a,b)
        self.assertEqual(s, dict(total=4,correct=3,brier=.625,restored=1,damaged=1,
                                 retained=1,lost=1,gained=2,ties=1))

    def test_majority(self):
        t = {k:dict(brier=.3) for k in WRONG}
        t.update(Original=dict(brier=.5,correct=1,gained=2), Adjusted=dict(brier=.2,correct=2,retained=1))
        self.assertFalse(qualify(t))
        t['Adjusted']['retained'] = 2
        self.assertTrue(qualify(t))
        t['Adjusted']['brier'] = .4
        self.assertFalse(qualify(t))
